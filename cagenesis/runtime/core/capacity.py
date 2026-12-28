"""Admission checks for this deployment only; never change other GPU processes."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from .config import settings

ENABLED = os.environ.get('CAGEN_RESOURCE_GUARD') == '1'
RESERVE_MIB = int(os.environ.get('CAGEN_GPU_RESERVE_MIB', '16384'))
WORKER_MIB = int(os.environ.get('CAGEN_WORKER_GPU_MIB', '6144'))
HOST_RESERVE_MIB = max(8192, int(os.environ.get('CAGEN_HOST_RESERVE_MIB', '32768')))
DISK_MIN_GIB = max(1, int(os.environ.get('CAGEN_DISK_MIN_FREE_GIB', '20')))
_lock = threading.Lock()
_cached = None
_updated = 0.

def classify(request):
    r = request or {}
    if r.get('task') == 'predict':
        return 'interactive'
    if r.get('docking', 'none') != 'none' or r.get('task') == 'adafo':
        return 'long'
    if r.get('task') == 'edit':
        return 'interactive' if r.get('iterations', 3) <= 3 and r.get('children', 4) <= 4 else 'long'
    return 'interactive' if max(r.get('pool_size', 24), r.get('n', 8)) <= 32 else 'long'

def _query(args):
    return subprocess.check_output(['nvidia-smi', *args, '--format=csv,noheader,nounits'], text=True, timeout=3)

def _ours(pid):
    try:
        p = Path('/proc') / str(pid)
        root = os.environ.get('CAGEN_DEPLOY_ROOT', str(settings.paths.src_dir.parent))
        return p.stat().st_uid == os.getuid() and root.encode() in (p/'cmdline').read_bytes()
    except (OSError, ValueError):
        return False

def _starting(state, for_start):
    state=dict(state)
    if for_start and state['ready'] and state.get('gpu_free_mib',999999)<RESERVE_MIB+WORKER_MIB:
        state.update(ready=False,reason='保留显存安全余量，等待已有计算完成')
    return state

def _host_available_mib():
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(mem['MemAvailable'].split()[0])//1024

def _own_computing():
    # Killed workers may leave a marker; only a live owned process counts.
    return any(p.name.isdigit() and _ours(int(p.name)) for p in (settings.paths.work_root/'.active-compute').glob('*'))

def snapshot(for_start=False):
    global _cached, _updated
    if not ENABLED:
        return dict(ready=True, reason='', guarded=False)
    with _lock:
        if _cached and time.monotonic()-_updated < 5:
            return _starting(_cached,for_start)
        try:
            selected = os.environ.get('CAGEN_GPU_UUID') or os.environ.get('CUDA_VISIBLE_DEVICES', '0')
            raw = next(csv.reader(_query(['-i', selected, '--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu']).splitlines()))
            index, uuid, free, total, utilization = [x.strip() for x in raw]
            foreign = []
            for line in csv.reader(_query(['--query-compute-apps=gpu_uuid,pid']).splitlines()):
                if len(line) >= 2 and line[0].strip() == uuid and not _ours(int(line[1])):
                    foreign.append(int(line[1]))
            available = _host_available_mib()
            disk = shutil.disk_usage(settings.paths.work_root).free//(1024**3)
            other_load = 0
            process_metrics = True
            if foreign and os.environ.get('CAGEN_ALLOW_IDLE_SHARED')=='1':
                output=subprocess.check_output(['nvidia-smi','pmon','-i',index,'-s','u','-c','1'],text=True,timeout=4)
                measured=set()
                for line in output.splitlines():
                    bits=line.split()
                    if len(bits)>4 and bits[1].isdigit() and int(bits[1]) in foreign:
                        if bits[3].isdigit():other_load=max(other_load,int(bits[3]));measured.add(int(bits[1]))
                if measured!=set(foreign):
                    # '-' means unavailable, not zero. Aggregate load cannot be
                    # attributed to others while our own workers are computing.
                    process_metrics=False
                    if not measured:other_load=None
            reason = ''
            if (settings.paths.work_root/'.draining').exists():reason = '服务正在迁移，请稍后重试'
            elif foreign and os.environ.get('CAGEN_ALLOW_IDLE_SHARED') != '1':reason = '当前显卡有其他用户的计算任务，暂停启动新计算'
            elif other_load is not None and other_load>10:reason = '原有任务恢复计算，暂缓本服务计算以保留算力'
            elif foreign and not process_metrics and not _own_computing() and int(utilization)>10:reason = '原有任务恢复计算，暂缓本服务计算以保留算力'
            elif int(free) < RESERVE_MIB:reason = '显存余量不足，等待资源释放'
            elif available < HOST_RESERVE_MIB:reason = f'服务器可用内存不足 {HOST_RESERVE_MIB//1024} GiB，等待资源释放'
            elif disk < DISK_MIN_GIB:reason = f'工作目录剩余空间不足 {DISK_MIN_GIB} GiB，暂停新计算'
            _cached = dict(ready=not reason, reason=reason, guarded=True, gpu=int(index),
                           gpu_free_mib=int(free), gpu_total_mib=int(total), gpu_reserve_mib=RESERVE_MIB,
                           gpu_utilization=int(utilization), shared_gpu=bool(foreign), other_gpu_utilization=other_load,
                           process_utilization_supported=process_metrics,
                           host_available_mib=available, disk_free_gib=disk)
        except Exception:
            _cached = dict(ready=False, reason='暂时无法确认服务器资源，等待检查恢复', guarded=True)
        _updated = time.monotonic()
        return _starting(_cached,for_start)

def admission():
    return snapshot(for_start=True)['ready']
