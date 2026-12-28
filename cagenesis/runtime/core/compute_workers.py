"""Persistent spawned processes isolate models/RNG; watchdogs bound each job."""
import atexit
import multiprocessing as mp
import os
from pathlib import Path
import signal
import threading
import time
import traceback

def _entry(conn, cancel):
    os.setsid()
    from rdkit import Chem
    import safe
    import torch
    from .capacity import snapshot, WORKER_MIB
    from .studio_schema import TaskRequest
    from .studio_tasks import execute
    from .config import settings
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.9, WORKER_MIB*1024**2/total), 0)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    active=settings.paths.work_root/'.active-compute'
    active.mkdir(exist_ok=True)
    marker=active/str(os.getpid())
    class Cancelled(Exception):pass
    while True:
        payload = conn.recv()
        if payload is None:return
        request, dest = payload
        def cb(stage, detail='', current=0, total=0):
            if cancel.is_set():raise Cancelled('任务已取消')
            state = snapshot()
            while not state['ready']:
                conn.send(('progress', ('waiting_resources', state['reason'], 0, 1)))
                if cancel.wait(2):raise Cancelled('任务已取消')
                state = snapshot()
            conn.send(('progress', (stage, detail, current, total)))
        try:
            marker.touch()
            torch.cuda.reset_peak_memory_stats()
            # [PROFILE] Per-job allocator high-water mark; no per-kernel instrumentation.
            result = execute(TaskRequest.model_validate(request), cb, dest)
            result.setdefault('stats', {}).update(worker_pid=os.getpid(), peak_gpu_allocated_mib=round(torch.cuda.max_memory_allocated()/1024**2, 1))
            conn.send(('result', result))
        except Cancelled:
            conn.send(('cancelled', None))
        except Exception as exc:
            oom = isinstance(exc, torch.cuda.OutOfMemoryError)
            conn.send(('error', ('显存预算不足，请减少候选数后重试' if oom else str(exc))+'\n'+traceback.format_exc()))
            if oom:return  # next request receives a clean model process
        finally:
            marker.unlink(missing_ok=True)
            torch.cuda.empty_cache()

class Worker:
    def __init__(self):
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.cancel = ctx.Event()
        self.process = ctx.Process(target=_entry, args=(child, self.cancel))
        self.process.start()
        child.close()

    def close(self):
        p = self.process
        if p.is_alive():
            # A separate session contains only this worker and its docking children.
            try:
                if os.getpgid(p.pid)==p.pid:os.killpg(p.pid, signal.SIGTERM)
                else:p.terminate()
            except ProcessLookupError:pass
            p.join(3)
            if p.is_alive():
                try:os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:pass
                p.join(2)
        # Reap/kill remaining docking descendants even if the worker already died.
        try:os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:pass
        self.conn.close()

    def run(self, request, cb, dest):
        self.cancel.clear()
        self.conn.send((request, dest))
        budget = int(os.environ.get('CAGEN_JOB_TIMEOUT_S', '900'))
        deadline = time.monotonic()+budget
        cancel_error = None
        cancel_at = None
        last_cb = 0.
        while True:
            now = time.monotonic()
            if now > deadline:
                self.close();raise RuntimeError(f'任务超过 {budget} 秒计算预算，已释放该计算进程；请缩小任务后重试')
            if cancel_at and now-cancel_at > 5:
                self.close();raise cancel_error
            try:
                rss = int(next(x for x in Path(f'/proc/{self.process.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')).split()[1])
                if rss > int(os.environ.get('CAGEN_WORKER_RSS_MIB', '8192'))*1024:
                    self.close();raise RuntimeError('任务超过进程内存预算，已释放计算进程')
            except (FileNotFoundError, StopIteration):pass
            if not self.process.is_alive() and not self.conn.poll():
                raise RuntimeError('计算进程退出，网站仍可用；请缩小任务后重试')
            if self.conn.poll(.2):
                try:kind, value = self.conn.recv()
                except EOFError:raise RuntimeError('计算进程已退出，请重新提交任务')
                if kind == 'progress':
                    if not cancel_error:
                        try:cb(*value)
                        except Exception as exc:
                            cancel_error=exc;cancel_at=now;self.cancel.set()
                    last_cb=now
                elif kind == 'result':
                    if cancel_error:raise cancel_error
                    return value
                elif kind == 'cancelled':
                    if cancel_error:raise cancel_error
                    raise RuntimeError('任务已取消')
                elif kind == 'error':raise RuntimeError(value)
            if now-last_cb > 1 and not cancel_error:
                try:cb(None)  # cancellation heartbeat; preserves displayed progress
                except Exception as exc:
                    cancel_error=exc;cancel_at=now;self.cancel.set()
                last_cb=now

_workers = {}
_lock = threading.Lock()

def execute_isolated(request, cb, dest, lane):
    with _lock:
        worker = _workers.get(lane)
        if worker is None or not worker.process.is_alive():
            if worker:worker.close()
            worker = _workers[lane] = Worker()
    try:return worker.run(request, cb, dest)
    except Exception:
        worker.close()
        with _lock:
            if _workers.get(lane) is worker:_workers.pop(lane)
        raise

def shutdown():
    with _lock:
        for worker in _workers.values():worker.close()
        _workers.clear()

atexit.register(shutdown)
