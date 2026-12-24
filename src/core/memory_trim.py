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
_TRAILING_TIMER: Optional[threading.Timer] = None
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


def _cancel_trailing_timer_locked() -> None:
    global _TRAILING_TIMER
    timer = _TRAILING_TIMER
    _TRAILING_TIMER = None
    if timer is not None:
        try:
            timer.cancel()
        except Exception:
            pass


def _run_trailing_trim(
    run_gc: bool,
    trim_fn: Callable[[int], int],
    timer_box: list[Optional[threading.Timer]],
) -> None:
    global _LAST_TRIM_MONO, _TRAILING_TIMER
    with _TRIM_LOCK:
        expected = timer_box[0] if timer_box else None
        if expected is not None and _TRAILING_TIMER is not expected:
            return
        _TRAILING_TIMER = None
        _LAST_TRIM_MONO = time.monotonic()
    try:
        if run_gc:
            gc.collect()
        trim_fn(0)
    except Exception:
        pass


def maybe_trim_process_memory(
    *,
    min_interval_seconds: float = DEFAULT_MEMORY_TRIM_MIN_INTERVAL_SECONDS,
    run_gc: bool = True,
    force: bool = False,
    schedule_trailing: bool = True,
) -> bool:
    """Release fragmented freed heap pages back to the OS on Linux (throttled).

    After bursts of multi-megabyte 4K image / base64 payloads, glibc dynamically
    raises M_MMAP_THRESHOLD up to 32 MiB and leaves freed multi-MB buffers
    stranded in the brk() [heap] segment. Throttled malloc_trim(0) returns those
    freed pages to the kernel via madvise(MADV_DONTNEED) without restarting.

    When multiple concurrent requests finish within `min_interval_seconds`, the
    first request trims while siblings still hold large buffers; subsequent
    throttled calls coalesce a single trailing-edge trim once the cooldown
    expires so the post-burst idle heap is reclaimed cleanly.
    """
    global _LAST_TRIM_MONO, _TRAILING_TIMER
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
            if schedule_trailing and _TRAILING_TIMER is None:
                delay = max(0.05, min_interval_seconds - (now - _LAST_TRIM_MONO) + 0.05)
                timer_box: list[Optional[threading.Timer]] = [None]
                timer = threading.Timer(
                    delay,
                    _run_trailing_trim,
                    kwargs={
                        "run_gc": run_gc,
                        "trim_fn": trim_fn,
                        "timer_box": timer_box,
                    },
                )
                timer.daemon = True
                timer_box[0] = timer
                _TRAILING_TIMER = timer
                timer.start()
            return False
        _cancel_trailing_timer_locked()
        _LAST_TRIM_MONO = now

    try:
        if run_gc:
            gc.collect()
        return bool(trim_fn(0))
    except Exception:
        return False
