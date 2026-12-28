"""Cheap bounded admission ahead of SQLite; single-process deployment by design."""
from collections import OrderedDict
import threading
import time
from fastapi import HTTPException

_buckets = OrderedDict()
_lock = threading.Lock()

def admit(key, rate, burst, cost=1):
    now = time.monotonic()
    with _lock:
        tokens, previous = _buckets.pop(key, (float(burst), now))
        tokens = min(float(burst), tokens + (now - previous) * rate)
        allowed = tokens >= cost
        _buckets[key] = (tokens - cost if allowed else tokens, now)
        while len(_buckets) > 8192: _buckets.popitem(last=False)
    if not allowed: raise HTTPException(429, '请求过于频繁，请稍后重试', headers={'Retry-After': '5'})
