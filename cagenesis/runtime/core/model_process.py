"""Bounded external model processes, shared by optional scientific tools."""
import asyncio
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


@contextmanager
def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('此模型正在处理另一批请求，请稍后重试。') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def model_env(gpu=''):
    # API credentials and the web application's configuration never reach workers.
    names = ('PATH', 'HOME', 'LANG', 'LD_LIBRARY_PATH', 'SSL_CERT_FILE', 'SSL_CERT_DIR')
    env = {key: os.environ[key] for key in names if key in os.environ}
    env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2',
               TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled', PYTHONUNBUFFERED='1')
    return env


def run_process(command, *, cwd, log, env, cancel, timeout_s, health_check=None):
    started = time.monotonic()
    with Path(log).open('wb') as output:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            next_check = started + 5
            while process.poll() is None:
                if cancel.is_set():
                    raise InterruptedError('模型任务已取消')
                if time.monotonic() - started > timeout_s:
                    raise TimeoutError('模型任务超过运行时限')
                if output.tell() > 32 * 1024**2:
                    raise ValueError('模型日志超过大小限制')
                if health_check and time.monotonic() >= next_check:
                    health_check(process.pid)
                    next_check = time.monotonic() + 5
                cancel.wait(.2)
            if process.returncode:
                raise RuntimeError(f'模型进程退出，状态码 {process.returncode}；诊断日志已保存。')
        finally:
            # Also reap children after the parent exits; never leave a model on cancellation.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


async def cancellable(function, **kwargs):
    cancel = threading.Event()
    worker = asyncio.create_task(asyncio.to_thread(function, cancel=cancel, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel.set()
        try:
            await asyncio.shield(worker)
        except Exception:
            pass
        raise
