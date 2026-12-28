"""Dedicated bounded FIFO generation request queue with separate image and video lanes."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import inspect
import math
import os
import time
from typing import Any, AsyncIterator, Callable, Deque, Dict, Optional

DEFAULT_IMAGE_QUEUE_CONCURRENCY = 4
DEFAULT_VIDEO_QUEUE_CONCURRENCY = 2
DEFAULT_QUEUE_MAX_DEPTH = 64
DEFAULT_QUEUE_WAIT_TIMEOUT_SECONDS = 300.0
DEFAULT_VIDEO_QUEUE_WAIT_TIMEOUT_SECONDS = 1200.0

IMAGE_QUEUE_CONCURRENCY_BOUNDS = (0, 64)
VIDEO_QUEUE_CONCURRENCY_BOUNDS = (0, 32)
QUEUE_MAX_DEPTH_BOUNDS = (0, 10000)
QUEUE_WAIT_TIMEOUT_BOUNDS = (0.01, 3600.0)


class GenerationQueueError(RuntimeError):
    """Base error raised by GenerationQueueManager."""


class GenerationQueueFullError(GenerationQueueError):
    """Raised immediately when a lane's waiting queue reaches max_depth."""


class GenerationQueueTimeoutError(GenerationQueueError):
    """Raised when a queued request exceeds wait_timeout_seconds before admission."""


class GenerationDrainingError(GenerationQueueError):
    """Raised immediately when the server is draining for maintenance/deploy."""

    def __init__(self, message: str, *, retry_after_seconds: int = 5):
        super().__init__(message)
        self.retry_after_seconds = max(1, int(retry_after_seconds or 5))


def _parse_env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return max(lo, min(hi, int(default)))
    try:
        value = int(str(raw).strip())
    except ValueError:
        return max(lo, min(hi, int(default)))
    return max(lo, min(hi, value))


def _parse_env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return max(lo, min(hi, float(default)))
    try:
        value = float(str(raw).strip())
    except ValueError:
        return max(lo, min(hi, float(default)))
    if not math.isfinite(value):
        return max(lo, min(hi, float(default)))
    return max(lo, min(hi, value))


def _resolve_lane_wait_timeout(
    *,
    lane_override: Optional[float],
    shared_override: Optional[float],
    lane_env: str,
    shared_env: str,
    default: float,
) -> float:
    lo, hi = QUEUE_WAIT_TIMEOUT_BOUNDS
    if lane_override is not None:
        val = float(lane_override)
        return max(lo, min(hi, val if math.isfinite(val) else default))
    if shared_override is not None:
        val = float(shared_override)
        return max(lo, min(hi, val if math.isfinite(val) else default))
    lane_raw = os.environ.get(lane_env)
    if lane_raw is not None and str(lane_raw).strip():
        return _parse_env_float(lane_env, default, lo, hi)
    shared_raw = os.environ.get(shared_env)
    if shared_raw is not None and str(shared_raw).strip():
        return _parse_env_float(shared_env, default, lo, hi)
    return max(lo, min(hi, float(default)))


@dataclass(frozen=True)
class GenerationQueueLease:
    """Represents an admitted slot lease for a generation request."""

    lane: str
    wait_ms: int
    initial_position: int
    admitted_at: float


@dataclass
class _QueueWaiter:
    future: asyncio.Future
    request_id: Optional[str]
    enqueued_at: float
    model: Optional[str] = None
    granted: bool = False


@dataclass
class _LaneState:
    name: str
    max_concurrency: int
    max_depth: int
    wait_timeout_seconds: float
    effective_concurrency: Optional[int] = None
    active: int = 0
    active_by_model: Dict[str, int] = field(default_factory=dict)
    model_caps: Dict[str, int] = field(default_factory=dict)
    waiters: Deque[_QueueWaiter] = field(default_factory=deque)
    total_admitted: int = 0
    total_completed: int = 0
    total_timeouts: int = 0
    total_rejected: int = 0
    total_cancelled: int = 0
    total_wait_ms: float = 0.0
    max_wait_ms: float = 0.0

    def current_limit(self) -> int:
        if self.max_concurrency <= 0:
            return 0
        if self.effective_concurrency is None:
            return self.max_concurrency
        return max(1, min(self.max_concurrency, int(self.effective_concurrency)))

    def model_limit(self, model: Optional[str]) -> int:
        lane_lim = self.current_limit()
        if lane_lim <= 0:
            return 0
        if not model:
            return lane_lim
        cap = self.model_caps.get(model)
        if cap is None:
            return lane_lim
        return max(1, min(lane_lim, int(cap)))

    def can_admit_model(self, model: Optional[str]) -> bool:
        lane_lim = self.current_limit()
        if lane_lim <= 0 or self.active >= lane_lim:
            return False
        if model:
            m_lim = self.model_limit(model)
            if self.active_by_model.get(model, 0) >= m_lim:
                return False
        return True

    def increment_active(self, model: Optional[str]) -> None:
        self.active += 1
        if model:
            self.active_by_model[model] = self.active_by_model.get(model, 0) + 1

    def decrement_active(self, model: Optional[str]) -> None:
        self.active = max(0, self.active - 1)
        if model:
            remaining = self.active_by_model.get(model, 0) - 1
            if remaining > 0:
                self.active_by_model[model] = remaining
            else:
                self.active_by_model.pop(model, None)

    def to_status(self) -> Dict[str, Any]:
        avg_wait = (
            round(self.total_wait_ms / self.total_admitted, 2)
            if self.total_admitted > 0
            else 0.0
        )
        return {
            "active": self.active,
            "queued": len(self.waiters),
            "max_concurrency": self.max_concurrency,
            "effective_concurrency": self.current_limit(),
            "max_depth": self.max_depth,
            "wait_timeout_seconds": self.wait_timeout_seconds,
            "total_admitted": self.total_admitted,
            "total_completed": self.total_completed,
            "total_timeouts": self.total_timeouts,
            "total_rejected": self.total_rejected,
            "total_cancelled": self.total_cancelled,
            "avg_wait_ms": avg_wait,
            "max_wait_ms": round(self.max_wait_ms, 2),
        }


class GenerationQueueTicket:
    """Two-phase ticket backing both `acquire()` and streaming `handle_generation()`.

    Allows callers (such as async generators) to emit queued notifications before
    blocking on `await ticket.wait()`, while guaranteeing leak-free cleanup via
    `abort()` / `release()`.
    """

    def __init__(
        self,
        manager: "GenerationQueueManager",
        state: _LaneState,
        *,
        initial_position: int,
        active_at_enqueue: int,
        waiter: Optional[_QueueWaiter],
        admitted_immediately: bool,
        passthrough: bool = False,
        model: Optional[str] = None,
    ):
        self._manager = manager
        self._state = state
        self.lane = state.name
        self.initial_position = initial_position
        self.active_at_enqueue = active_at_enqueue
        self.max_concurrency = state.max_concurrency
        self._waiter = waiter
        self._model = model
        self._admitted = admitted_immediately
        self._passthrough = passthrough
        self._released = False
        self._aborted = False
        self._lease: Optional[GenerationQueueLease] = (
            GenerationQueueLease(
                lane=state.name,
                wait_ms=0,
                initial_position=0,
                admitted_at=time.time(),
            )
            if admitted_immediately
            else None
        )

    async def wait(self) -> GenerationQueueLease:
        """Wait until admitted to the lane and return the GenerationQueueLease."""
        if self._lease is not None:
            return self._lease

        waiter = self._waiter
        state = self._state
        assert waiter is not None

        if not waiter.granted:
            elapsed = time.monotonic() - waiter.enqueued_at
            remaining = max(0.0, state.wait_timeout_seconds - elapsed)
            try:
                if hasattr(asyncio, "timeout"):
                    async with asyncio.timeout(remaining):
                        await waiter.future
                else:
                    await asyncio.wait_for(asyncio.shield(waiter.future), timeout=remaining)
            except (TimeoutError, asyncio.TimeoutError) as exc:
                self._cleanup_unadmitted(is_timeout=True)
                raise GenerationQueueTimeoutError(
                    f"Generation queue '{state.name}' wait timeout after "
                    f"{state.wait_timeout_seconds:.1f}s (initial_position={self.initial_position})"
                ) from exc
            except asyncio.CancelledError:
                self._cleanup_unadmitted(is_cancelled=True)
                raise
            except BaseException:
                self._cleanup_unadmitted()
                raise

        admitted_mono = time.monotonic()
        wait_ms_float = max(0.0, (admitted_mono - waiter.enqueued_at) * 1000.0)
        state.total_admitted += 1
        state.total_wait_ms += wait_ms_float
        if wait_ms_float > state.max_wait_ms:
            state.max_wait_ms = wait_ms_float

        self._admitted = True
        self._lease = GenerationQueueLease(
            lane=state.name,
            wait_ms=int(round(wait_ms_float)),
            initial_position=self.initial_position,
            admitted_at=time.time(),
        )
        return self._lease

    def _cleanup_unadmitted(
        self, *, is_timeout: bool = False, is_cancelled: bool = False
    ) -> None:
        if self._aborted or self._admitted:
            return
        self._aborted = True
        waiter = self._waiter
        state = self._state
        if waiter is not None:
            try:
                state.waiters.remove(waiter)
            except ValueError:
                pass
            if waiter.granted:
                # Slot was already transferred to us right as timeout/cancel fired;
                # hand it immediately to the next waiter or release active count.
                self._manager._handoff_or_decrement(state, model=self._model)
            elif not waiter.future.done():
                waiter.future.cancel()
        if is_timeout:
            state.total_timeouts += 1
        elif is_cancelled:
            state.total_cancelled += 1

    def abort(self, *, is_cancelled: bool = False) -> None:
        """Clean up a ticket if an error/cancellation happens before `wait()` completes."""
        if self._admitted:
            self.release()
            return
        self._cleanup_unadmitted(is_cancelled=is_cancelled)

    def release(self) -> None:
        """Release an admitted slot back to the lane (idempotent)."""
        if self._released or not self._admitted:
            return
        self._released = True
        state = self._state
        state.total_completed += 1
        if self._passthrough:
            state.decrement_active(self._model)
        else:
            self._manager._handoff_or_decrement(state, model=self._model)


class GenerationQueueManager:
    """Bounded FIFO admission queue with independent image and video lanes."""

    def __init__(
        self,
        *,
        image_concurrency: Optional[int] = None,
        video_concurrency: Optional[int] = None,
        max_depth: Optional[int] = None,
        wait_timeout_seconds: Optional[float] = None,
        image_wait_timeout_seconds: Optional[float] = None,
        video_wait_timeout_seconds: Optional[float] = None,
    ):
        img_conc = (
            _parse_env_int(
                "FLOW2API_IMAGE_QUEUE_CONCURRENCY",
                DEFAULT_IMAGE_QUEUE_CONCURRENCY,
                *IMAGE_QUEUE_CONCURRENCY_BOUNDS,
            )
            if image_concurrency is None
            else max(
                IMAGE_QUEUE_CONCURRENCY_BOUNDS[0],
                min(IMAGE_QUEUE_CONCURRENCY_BOUNDS[1], int(image_concurrency)),
            )
        )
        vid_conc = (
            _parse_env_int(
                "FLOW2API_VIDEO_QUEUE_CONCURRENCY",
                DEFAULT_VIDEO_QUEUE_CONCURRENCY,
                *VIDEO_QUEUE_CONCURRENCY_BOUNDS,
            )
            if video_concurrency is None
            else max(
                VIDEO_QUEUE_CONCURRENCY_BOUNDS[0],
                min(VIDEO_QUEUE_CONCURRENCY_BOUNDS[1], int(video_concurrency)),
            )
        )
        depth = (
            _parse_env_int(
                "FLOW2API_QUEUE_MAX_DEPTH",
                DEFAULT_QUEUE_MAX_DEPTH,
                *QUEUE_MAX_DEPTH_BOUNDS,
            )
            if max_depth is None
            else max(
                QUEUE_MAX_DEPTH_BOUNDS[0],
                min(QUEUE_MAX_DEPTH_BOUNDS[1], int(max_depth)),
            )
        )
        image_timeout = _resolve_lane_wait_timeout(
            lane_override=image_wait_timeout_seconds,
            shared_override=wait_timeout_seconds,
            lane_env="FLOW2API_IMAGE_QUEUE_WAIT_TIMEOUT_SECONDS",
            shared_env="FLOW2API_QUEUE_WAIT_TIMEOUT_SECONDS",
            default=DEFAULT_QUEUE_WAIT_TIMEOUT_SECONDS,
        )
        video_timeout = _resolve_lane_wait_timeout(
            lane_override=video_wait_timeout_seconds,
            shared_override=wait_timeout_seconds,
            lane_env="FLOW2API_VIDEO_QUEUE_WAIT_TIMEOUT_SECONDS",
            shared_env="FLOW2API_QUEUE_WAIT_TIMEOUT_SECONDS",
            default=DEFAULT_VIDEO_QUEUE_WAIT_TIMEOUT_SECONDS,
        )

        self._lanes: Dict[str, _LaneState] = {
            "image": _LaneState(
                name="image",
                max_concurrency=img_conc,
                max_depth=depth,
                wait_timeout_seconds=image_timeout,
            ),
            "video": _LaneState(
                name="video",
                max_concurrency=vid_conc,
                max_depth=depth,
                wait_timeout_seconds=video_timeout,
            ),
        }
        self._draining: bool = False
        self._drain_reason: str = ""
        self._drain_started_at: Optional[float] = None
        self._drain_started_mono: Optional[float] = None
        self._drain_retry_after: int = 5
        self._drain_max_duration: int = 600
        self._direct_active: int = 0
        self._direct_total_rejected: int = 0
        self._drain_total_rejected: int = 0

    def _maybe_expire_drain(self) -> None:
        if str(self._drain_reason or "").strip().lower() == "shutdown":
            return
        if (
            self._draining
            and self._drain_max_duration > 0
            and self._drain_started_mono is not None
            and (time.monotonic() - self._drain_started_mono) >= self._drain_max_duration
        ):
            self._draining = False
            self._drain_reason = ""
            self._drain_started_at = None
            self._drain_started_mono = None

    def is_draining(self) -> bool:
        """Return True when drain mode is active (auto-expiring after max_duration)."""
        self._maybe_expire_drain()
        return self._draining

    def get_drain_retry_after(self) -> int:
        return self._drain_retry_after

    def get_drain_message(self) -> str:
        suffix = f" ({self._drain_reason})" if self._drain_reason else ""
        return (
            f"Server is draining for maintenance/deploy{suffix}. "
            f"Please retry after {self._drain_retry_after}s."
        )

    def set_draining(
        self,
        enabled: bool,
        *,
        reason: Optional[str] = "",
        retry_after_seconds: Optional[int] = 5,
        max_duration_seconds: Optional[int] = 600,
    ) -> Dict[str, Any]:
        """Enable or disable graceful drain mode in memory."""
        if enabled:
            self._draining = True
            self._drain_reason = str(reason or "").strip()[:200]
            self._drain_started_at = time.time()
            self._drain_started_mono = time.monotonic()
            retry_after_val = 5 if retry_after_seconds is None else int(retry_after_seconds)
            max_duration_val = (
                600 if max_duration_seconds is None else int(max_duration_seconds)
            )
            self._drain_retry_after = max(1, min(120, retry_after_val or 5))
            self._drain_max_duration = max(0, min(3600, max_duration_val))
        else:
            self._draining = False
            self._drain_reason = ""
            self._drain_started_at = None
            self._drain_started_mono = None
        return self.get_drain_status()

    def in_flight_total(self) -> int:
        """Total active + queued generation jobs plus active direct media-tool calls."""
        lane_total = sum(
            state.active + len(state.waiters) for state in self._lanes.values()
        )
        return lane_total + self._direct_active

    def get_drain_status(self) -> Dict[str, Any]:
        """Return drain mode state and total in-flight request count."""
        self._maybe_expire_drain()
        in_flight = self.in_flight_total()
        remaining_seconds: Optional[float] = None
        if (
            self._draining
            and self._drain_max_duration > 0
            and self._drain_started_mono is not None
        ):
            elapsed = time.monotonic() - self._drain_started_mono
            remaining_seconds = round(max(0.0, self._drain_max_duration - elapsed), 1)
        return {
            "enabled": self._draining,
            "reason": self._drain_reason,
            "started_at": self._drain_started_at,
            "retry_after_seconds": self._drain_retry_after,
            "max_duration_seconds": self._drain_max_duration,
            "remaining_seconds": remaining_seconds,
            "direct_active": self._direct_active,
            "direct_total_rejected": self._direct_total_rejected,
            "total_rejected": self._drain_total_rejected,
            "in_flight_total": in_flight,
            "ready_for_restart": in_flight == 0,
        }

    def ensure_not_draining(self, *, lane: Optional[str] = None) -> None:
        """Raise GenerationDrainingError immediately if drain mode is active."""
        if not self.is_draining():
            return
        self._drain_total_rejected += 1
        if lane is not None:
            self._get_lane(lane).total_rejected += 1
        raise GenerationDrainingError(
            self.get_drain_message(),
            retry_after_seconds=self._drain_retry_after,
        )

    @asynccontextmanager
    async def track_direct_request(self, label: str = "direct") -> AsyncIterator[None]:
        """Gate and track non-queued media endpoints (TTS, V2V, upsample, image tools)."""
        if self.is_draining():
            self._direct_total_rejected += 1
            self._drain_total_rejected += 1
            raise GenerationDrainingError(
                self.get_drain_message(),
                retry_after_seconds=self._drain_retry_after,
            )
        self._direct_active += 1
        try:
            yield
        finally:
            self._direct_active = max(0, self._direct_active - 1)

    @staticmethod
    def _normalize_lane(lane: str) -> str:
        return "video" if str(lane or "").strip().lower() == "video" else "image"

    def _get_lane(self, lane: str) -> _LaneState:
        return self._lanes[self._normalize_lane(lane)]

    def _wake_waiters(self, state: _LaneState) -> int:
        """Promote queued FIFO waiters while active count and per-model caps allow."""
        limit = state.current_limit()
        if limit <= 0 or not state.waiters:
            return 0
        woken = 0
        remaining: Deque[_QueueWaiter] = deque()
        while state.waiters:
            next_waiter = state.waiters.popleft()
            if next_waiter.future.done():
                continue
            if state.can_admit_model(next_waiter.model):
                state.increment_active(next_waiter.model)
                next_waiter.granted = True
                next_waiter.future.set_result(None)
                woken += 1
            else:
                remaining.append(next_waiter)
        state.waiters = remaining
        return woken

    def _handoff_or_decrement(
        self, state: _LaneState, model: Optional[str] = None
    ) -> None:
        state.decrement_active(model)
        # If effective concurrency shrank below active count, active >= limit so
        # _wake_waiters() naturally drains down; if it grew, all newly available
        # slots are filled immediately in FIFO order.
        self._wake_waiters(state)

    def cancel_all_waiters(self, reason: str = "Server shutting down") -> int:
        """Fail all queued waiters immediately (used during graceful shutdown)."""
        cancelled = 0
        for state in self._lanes.values():
            while state.waiters:
                waiter = state.waiters.popleft()
                if not waiter.future.done():
                    waiter.future.set_exception(
                        GenerationDrainingError(
                            reason, retry_after_seconds=self._drain_retry_after
                        )
                    )
                    cancelled += 1
        return cancelled

    def set_effective_concurrency(
        self,
        lane: str,
        effective_concurrency: Optional[int],
        *,
        model: Optional[str] = None,
    ) -> int:
        """Update dynamic effective concurrency cap for a lane (or model) and wake waiters if raised."""
        state = self._get_lane(lane)
        normalized_model = str(model or "").strip() or None
        if normalized_model is not None:
            if effective_concurrency is None or state.max_concurrency <= 0:
                state.model_caps.pop(normalized_model, None)
            else:
                state.model_caps[normalized_model] = max(
                    1, min(state.max_concurrency, int(effective_concurrency))
                )
            self._wake_waiters(state)
            return state.model_limit(normalized_model)
        if effective_concurrency is None or state.max_concurrency <= 0:
            state.effective_concurrency = None
        else:
            state.effective_concurrency = max(
                1, min(state.max_concurrency, int(effective_concurrency))
            )
        self._wake_waiters(state)
        return state.current_limit()

    def reserve(
        self,
        lane: str,
        *,
        request_id: Optional[str] = None,
        effective_concurrency: Optional[int] = None,
        model: Optional[str] = None,
        model_concurrency: Optional[int] = None,
    ) -> GenerationQueueTicket:
        """Synchronously admit immediately or enqueue a FIFO waiter ticket."""
        state = self._get_lane(lane)
        normalized_model = str(model or "").strip() or None

        if self.is_draining():
            state.total_rejected += 1
            self._drain_total_rejected += 1
            raise GenerationDrainingError(
                self.get_drain_message(),
                retry_after_seconds=self._drain_retry_after,
            )

        # Concurrency 0 disables queueing for this lane (unlimited passthrough).
        if state.max_concurrency <= 0:
            state.increment_active(normalized_model)
            state.total_admitted += 1
            return GenerationQueueTicket(
                self,
                state,
                initial_position=0,
                active_at_enqueue=state.active,
                waiter=None,
                admitted_immediately=True,
                passthrough=True,
                model=normalized_model,
            )

        # Never reset an existing cap to unlimited when effective_concurrency is None;
        # callers must use set_effective_concurrency(lane, None) to explicitly reset.
        # When a model is provided without model_concurrency, apply effective_concurrency
        # to that model's cap so narrow/wide models never clobber each other's caps.
        if normalized_model is not None:
            if model_concurrency is not None:
                if effective_concurrency is not None:
                    state.effective_concurrency = max(
                        1, min(state.max_concurrency, int(effective_concurrency))
                    )
                state.model_caps[normalized_model] = max(
                    1, min(state.max_concurrency, int(model_concurrency))
                )
            elif effective_concurrency is not None:
                state.model_caps[normalized_model] = max(
                    1, min(state.max_concurrency, int(effective_concurrency))
                )
            if len(state.model_caps) > 256:
                queued_models = {w.model for w in state.waiters if w.model}
                for stale_model in list(state.model_caps):
                    if (
                        stale_model != normalized_model
                        and stale_model not in state.active_by_model
                        and stale_model not in queued_models
                    ):
                        state.model_caps.pop(stale_model, None)
        elif effective_concurrency is not None:
            state.effective_concurrency = max(
                1, min(state.max_concurrency, int(effective_concurrency))
            )

        # Wake already-queued FIFO waiters whenever capacity grew before deciding
        # admission for this call.
        self._wake_waiters(state)
        limit = state.model_limit(normalized_model)

        # Fast path: capacity available and no waiters of the same model (or untagged) ahead.
        if normalized_model is None:
            has_waiter_ahead = bool(state.waiters)
        else:
            has_waiter_ahead = any(
                w.model is None or w.model == normalized_model
                for w in state.waiters
            )
        if state.can_admit_model(normalized_model) and not has_waiter_ahead:
            state.increment_active(normalized_model)
            state.total_admitted += 1
            return GenerationQueueTicket(
                self,
                state,
                initial_position=0,
                active_at_enqueue=state.active,
                waiter=None,
                admitted_immediately=True,
                model=normalized_model,
            )

        # Enforce max waiting depth.
        if len(state.waiters) >= state.max_depth:
            state.total_rejected += 1
            raise GenerationQueueFullError(
                f"Generation queue '{state.name}' is full "
                f"(queued={len(state.waiters)}/{state.max_depth}, "
                f"active={state.active}/{limit})"
            )

        loop = asyncio.get_running_loop()
        waiter = _QueueWaiter(
            future=loop.create_future(),
            request_id=request_id,
            enqueued_at=time.monotonic(),
            model=normalized_model,
        )
        state.waiters.append(waiter)
        position = len(state.waiters)
        return GenerationQueueTicket(
            self,
            state,
            initial_position=position,
            active_at_enqueue=state.active,
            waiter=waiter,
            admitted_immediately=False,
            model=normalized_model,
        )

    @asynccontextmanager
    async def acquire(
        self,
        lane: str,
        *,
        request_id: Optional[str] = None,
        on_queued: Optional[Callable[[int, int, int], Any]] = None,
        effective_concurrency: Optional[int] = None,
        model: Optional[str] = None,
        model_concurrency: Optional[int] = None,
    ) -> AsyncIterator[GenerationQueueLease]:
        """Acquire a FIFO slot in the requested lane."""
        ticket = self.reserve(
            lane,
            request_id=request_id,
            effective_concurrency=effective_concurrency,
            model=model,
            model_concurrency=model_concurrency,
        )
        try:
            if ticket.initial_position > 0 and on_queued is not None:
                res = on_queued(
                    ticket.initial_position,
                    ticket.active_at_enqueue,
                    ticket.max_concurrency,
                )
                if inspect.isawaitable(res):
                    await res
            lease = await ticket.wait()
        except asyncio.CancelledError:
            ticket.abort(is_cancelled=True)
            raise
        except BaseException:
            ticket.abort()
            raise

        try:
            yield lease
        finally:
            ticket.release()

    def get_status(self) -> Dict[str, Dict[str, Any]]:
        """Return live per-lane queue depth, concurrency, and lifetime metrics."""
        return {name: state.to_status() for name, state in self._lanes.items()}
