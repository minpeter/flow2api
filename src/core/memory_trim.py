"""Linux glibc heap trimming helper for high-memory media requests."""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
import time
from typing import Callable, Optional

_TRIM_LOCK = threading.Lock()
_LAST_TRIM_MONO: float = 0.0
_MALLOC_TRIM_FN: Optional[Callable[[int], int]] = None
_MALLOC_TRIM_PROBED: bool = False

DEFAULT_MEMORY_TRIM_MIN_INTERVAL_SECONDS: float = 15.0
LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES: int = 2 * 1024 * 1024


def _resolve_malloc_trim() -> Optional[Callable[[int], int]]:
    global _MALLOC_TRIM_PROBED, _MALLOC_TRIM_FN
    if _MALLOC_TRIM_PROBED:
        return _MALLOC_TRIM_FN
    _MALLOC_TRIM_PROBED = True
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        fn = libc.malloc_trim
        fn.argtypes = [ctypes.c_size_t]
        fn.restype = ctypes.c_int
        _MALLOC_TRIM_FN = fn
    except Exception:
        _MALLOC_TRIM_FN = None
    return _MALLOC_TRIM_FN


def maybe_trim_process_memory(
    *,
    min_interval_seconds: float = DEFAULT_MEMORY_TRIM_MIN_INTERVAL_SECONDS,
    run_gc: bool = True,
    force: bool = False,
) -> bool:
    """Release fragmented freed heap pages back to the OS on Linux (throttled).

    After bursts of multi-megabyte 4K image / base64 payloads, glibc dynamically
    raises M_MMAP_THRESHOLD up to 32 MiB and leaves freed multi-MB buffers
    stranded in the brk() [heap] segment. Throttled malloc_trim(0) returns those
    freed pages to the kernel via madvise(MADV_DONTNEED) without restarting.
    """
    global _LAST_TRIM_MONO
    trim_fn = _resolve_malloc_trim()
    if trim_fn is None:
        return False

    now = time.monotonic()
    with _TRIM_LOCK:
        if (
            not force
            and min_interval_seconds > 0
            and _LAST_TRIM_MONO > 0.0
            and (now - _LAST_TRIM_MONO) < min_interval_seconds
        ):
            return False
        _LAST_TRIM_MONO = now

    try:
        if run_gc:
            gc.collect()
        return bool(trim_fn(0))
    except Exception:
        return False
