"""In-process async job queue + progress store (WebSocket-friendly).

A single background worker serializes GPU work (generation + docking share one
GPU on the dev box), while the FastAPI event loop stays responsive. Each job
carries a live `JobProgress`; subscribers (WebSocket connections) receive every
progress update through an asyncio queue. Deliberately dependency-free and
in-memory — swap `JobManager` for a Redis/RQ-backed one when productizing without
touching the pipeline or API layers.
"""
from __future__ import annotations

import asyncio
import traceback
import uuid
import json
import time
import threading
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .schemas import JobProgress, JobStatus
from .config import settings
from .capacity import classify

class QueueFull(ValueError):pass


@dataclass
class Job:
    job_id: str
    status: JobStatus = JobStatus.queued
    progress: JobProgress = field(default_factory=lambda: JobProgress(stage="queued"))
    result: Optional[dict] = None
    error: Optional[str] = None
    request: Optional[dict] = None
    _cancelled: bool = False
    created_at: float = field(default_factory=time.time)
    owner_id: Optional[str] = None
    lane: Optional[int] = None
    started_at: Optional[float] = None
    title: Optional[str] = None
    pinned: bool = False


class JobManager:
    def __init__(self, max_workers: int = 1):
        # single worker => GPU jobs run one at a time; raise only if the box has
        # the memory headroom for concurrent generation+docking.
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._jobs: Dict[str, Job] = {}
        self._subscribers: Dict[str, List[asyncio.Queue]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._disk_lock = threading.RLock()
        self._pending = []
        self._lanes = [None] * max_workers
        self._last_owner = [None] * max_workers
        self._closing = False
        self._wake_stop = threading.Event()
        self._admission = lambda: True
        self._watcher = None
        self._store = settings.paths.work_root / 'history'
        self._store.mkdir(parents=True, exist_ok=True)
        for path in self._store.glob('*.json'):
            try:
                data = json.loads(path.read_text())
                data['status'] = JobStatus(data['status'])
                data['progress'] = JobProgress(**data['progress'])
                job = Job(**data)
                if job.status in (JobStatus.queued, JobStatus.running):
                    job.status = JobStatus.error
                    job.error = '服务已重启；任务中断，可重新提交。'
                self._jobs[job.job_id] = job
            except (ValueError, TypeError, KeyError):
                continue

    def persist(self, job):
        with self._disk_lock:
            data = dict(job_id=job.job_id, status=job.status.value,
                        progress=job.progress.model_dump(), result=job.result,
                        error=job.error, request=job.request, created_at=job.created_at, owner_id=job.owner_id, started_at=job.started_at,
                        title=job.title, pinned=job.pinned)
            dest = self._store / f'{job.job_id}.json'
            tmp = dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
            tmp.replace(dest)

    def list(self):
        with self._disk_lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def update_history(self, job, changes):
        with self._disk_lock:
            for key, value in changes.items():
                if key not in ('title', 'pinned'): raise ValueError('未知历史属性')
                setattr(job, key, value)
            self.persist(job)

    def remove_finished(self, job):
        with self._disk_lock:
            if job.status in (JobStatus.queued, JobStatus.running) or job.job_id in self._lanes:
                raise ValueError('请先停止任务并等待结束后再删除')
            directory = settings.paths.work_root / 'jobs' / job.job_id
            if directory.is_symlink(): raise ValueError('任务目录无效')
            if directory.is_dir(): shutil.rmtree(directory)
            (self._store / (job.job_id + '.json')).unlink(missing_ok=True)
            self._jobs.pop(job.job_id, None)
            self._subscribers.pop(job.job_id, None)
            self._pending = [(j, fn) for j, fn in self._pending if j.job_id != job.job_id]

    def bind_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    # -- registry --------------------------------------------------------------
    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def create(self, request: Optional[dict] = None, owner_id=None, on_admit=None) -> Job:
        with self._disk_lock:
            pending = [j for j in self._jobs.values() if j.status in (JobStatus.queued, JobStatus.running)]
            if self._closing:raise QueueFull('服务正在维护，请稍后再试')
            if len(pending) >= int(os.environ.get('CAGEN_QUEUE_MAX', '24')) or (owner_id and sum(j.owner_id == owner_id for j in pending) >= 3):
                raise QueueFull('任务队列已满，或当前工作区已有 3 个任务等待完成，请稍后再试')
            if classify(request)=='long' and sum(classify(j.request)=='long' for j in pending)>=int(os.environ.get('CAGEN_LONG_QUEUE_MAX','6')):
                raise QueueFull('长任务队列已满，请稍后提交；性质预测和小批量生成仍可使用')
            if on_admit is not None:on_admit()
            return self._create(request, owner_id)

    def _create(self, request, owner_id):
        job = Job(job_id=uuid.uuid4().hex[:12], request=request, owner_id=owner_id)
        self._jobs[job.job_id] = job
        self._subscribers[job.job_id] = []
        self.persist(job)
        return job

    def cancel(self, job_id: str) -> bool:
        with self._disk_lock:
            job = self._jobs.get(job_id)
            if job and job.status in (JobStatus.queued, JobStatus.running):
                job._cancelled = True
                if job.status == JobStatus.queued:
                    job.status = JobStatus.cancelled
                    self.persist(job)
                return True
            return False

    def expire_queued(self, job_id: str, reason: str) -> bool:
        """Fail only a job that has not been dispatched; preserve running work."""
        with self._disk_lock:
            job = self._jobs.get(job_id)
            if not job or job.status != JobStatus.queued or job.started_at is not None:
                return False
            job._cancelled = True
            job.status = JobStatus.error
            job.error = reason
            job.progress = JobProgress(stage='queue_timeout', detail=reason)
            self._pending = [entry for entry in self._pending if entry[0].job_id != job_id]
            self.persist(job)
            self._broadcast(job_id, dict(type='error', job_id=job_id, status='error', error=reason))
            return True

    # -- progress pub/sub ------------------------------------------------------
    def subscribe(self, job_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue):
        subs = self._subscribers.get(job_id, [])
        if q in subs:
            subs.remove(q)

    def _broadcast(self, job_id: str, message: dict):
        """Thread-safe push to all subscribers of a job (called from worker thread)."""
        if self._loop is None:
            return
        for q in list(self._subscribers.get(job_id, [])):
            self._loop.call_soon_threadsafe(q.put_nowait, message)

    def _make_progress_cb(self, job: Job) -> Callable:
        def cb(stage: str, detail: str = "", current: int = 0, total: int = 0):
            if job._cancelled:
                raise _Cancelled()
            if stage is None:return
            frac = (current / total) if total else 0.0
            job.progress = JobProgress(stage=stage, detail=detail,
                                       current=current, total=total, fraction=frac)
            job.status = JobStatus.running
            self._broadcast(job.job_id, {
                "type": "progress", "job_id": job.job_id, "status": job.status.value,
                "progress": job.progress.model_dump(),
            })
        return cb

    # -- run -------------------------------------------------------------------
    def submit(self, job: Job, fn: Callable[[Callable], dict]):
        """Schedule `fn(progress_cb)` on the worker; `fn` returns the result dict."""
        with self._disk_lock:
            self._pending.append((job, fn))
            self._dispatch()

    def set_admission(self, check):
        self._admission=check
        def watch():
            while not self._wake_stop.wait(2):
                with self._disk_lock:self._dispatch()
        self._watcher=threading.Thread(target=watch,daemon=True,name='capacity-admission')
        self._watcher.start()

    def _dispatch(self):
        if self._closing:return
        self._pending=[entry for entry in self._pending if not entry[0]._cancelled]
        if not self._pending or not self._admission():return
        for lane, active in enumerate(self._lanes):
            if active is not None:continue
            eligible=[entry for entry in self._pending if len(self._lanes)==1 or lane>0 or classify(entry[0].request)=='interactive']
            if not eligible:continue
            if len(self._lanes)>1 and lane>0:
                long=[entry for entry in eligible if classify(entry[0].request)=='long']
                eligible=long or eligible
            fair=[entry for entry in eligible if entry[0].owner_id!=self._last_owner[lane]]
            job,fn=(fair or eligible)[0]
            self._pending.remove((job,fn))
            job.lane=lane;job.started_at=time.time()
            self._lanes[lane]=job.job_id;self._last_owner[lane]=job.owner_id
            self._executor.submit(self._run,job,fn)

    def capacity(self):
        jobs=self.list()
        return dict(workers=len(self._lanes), running=sum(j.status==JobStatus.running for j in jobs),
                    queued=sum(j.status==JobStatus.queued for j in jobs),
                    max_pending=int(os.environ.get('CAGEN_QUEUE_MAX','24')), max_long_pending=int(os.environ.get('CAGEN_LONG_QUEUE_MAX','6')))

    def shutdown(self):
        self._closing=True;self._wake_stop.set()
        for job in self.list():
            if job.status in (JobStatus.queued,JobStatus.running):self.cancel(job.job_id)
        from .compute_workers import shutdown
        shutdown()
        self._executor.shutdown(wait=True,cancel_futures=True)

    def _run(self, job: Job, fn: Callable[[Callable], dict]):
        cb = self._make_progress_cb(job)
        try:
            cb('loading', '加载模型与任务资源', 0, 1)
            result = fn(cb)
            if job._cancelled:
                raise _Cancelled()
            job.result = result
            job.status = JobStatus.done
            job.progress = JobProgress(stage="done", detail="complete",
                                       current=1, total=1, fraction=1.0)
            self._broadcast(job.job_id, {
                "type": "done", "job_id": job.job_id, "status": "done",
                "n_candidates": len(result.get("candidates", [])) if result else 0,
            })
        except _Cancelled:
            job.status = JobStatus.cancelled
            self._broadcast(job.job_id, {"type": "cancelled", "job_id": job.job_id,
                                         "status": "cancelled"})
        except Exception as e:
            job.status = JobStatus.error
            job.error = f"{e}\n{traceback.format_exc()}"
            self._broadcast(job.job_id, {"type": "error", "job_id": job.job_id,
                                         "status": "error", "error": str(e)})
        finally:
            self.persist(job)
            with self._disk_lock:
                if job.lane is not None:self._lanes[job.lane]=None
                self._dispatch()


class _Cancelled(Exception):
    pass


# module-level singleton the API imports
job_manager = JobManager(max_workers=int(os.environ.get('CAGEN_WORKERS', '1')))
