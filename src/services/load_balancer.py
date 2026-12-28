"""Load balancing module for Flow2API with single-flight quota probing,
chaining-window awareness, AIMD pacing, cold-start warm-up, health scoring,
tier-overkill cost routing, and LRU/least-used spreading."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
import inspect
import os
import random
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Deque, Dict, Iterable, Optional

from ..core.account_tiers import (
    get_paygate_tier_label,
    get_paygate_tier_rank,
    get_required_paygate_tier_for_model,
    normalize_user_paygate_tier,
    supports_model_for_tier,
)
from ..core.config import config
from ..core.logger import debug_logger
from ..core.models import Token
from ..core.quota_models import (
    estimate_model_credit_cost,
    get_official_daily_cap,
    get_quota_unit_weight,
    normalize_quota_model_family,
)
from .concurrency_manager import ConcurrencyManager

# Adaptive daily/model quota cooldown ladder (2h -> 3h -> 4h cap):
# empirically Google Flow keeps per-model daily quota locked 3h-5h+ even as individual slots age out,
# so 2h avoids premature 15m hammering while preventing blind 6h idle lockouts when an account recovers early.
QUOTA_COOLDOWN_LADDER_SECONDS = (2 * 3600, 3 * 3600, 4 * 3600)
QUOTA_COOLDOWN_SECONDS = 4 * 3600
# Minimum interval between single-flight recovery probes once all candidates are in quota cooldown
QUOTA_PROBE_INTERVAL_SECONDS = 3600
# Single-flight probe lease duration (acquired before any await to prevent concurrent probe bursts)
QUOTA_PROBE_LEASE_SECONDS = 300
# Suggested Retry-After when all accounts are in quota cooldown
QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS = 60

# Hard risk (PUBLIC_ERROR_UNUSUAL_ACTIVITY / TOO_MUCH_TRAFFIC) escalating cooldown:
# 5m -> 15m -> 45m -> 60m
RISK_COOLDOWN_SECONDS = 300
RISK_COOLDOWN_MULTIPLIER = 3
RISK_COOLDOWN_MAX_SECONDS = 3600
# Remember last risk level for 30 minutes across natural cooldown expiries to stop flapping accounts
RISK_PENALTY_MEMORY_SECONDS = 1800

# Soft velocity throttle (PUBLIC_ERROR_USER_REQUESTS_THROTTLED / CONCURRENT_LIMIT_REACHED)
SOFT_THROTTLE_COOLDOWN_SECONDS = 35.0

# Per-account AIMD start-gap pacing ladder (ms), inspired by flow-fixer & flowgoogle2api
PACING_GEARS_MS = (400, 750, 1200, 2000, 3500, 5500, 9000)
PACING_JITTER_MAX_MS = 400
PACING_CLIMB_SUCCESS_STREAK = 8
# Conservative burst/warmup guards to prevent single-token / newly-added-token WAF bursts
WARMUP_GENERATION_COUNT = 5
WARMUP_MIN_PACING_GEAR = 3  # >= 2000ms + jitter during initial warm-up ramp
SINGLE_TOKEN_MIN_PACING_GEAR = 4  # >= 3500ms + jitter when only 1 token is eligible
UPSCALE_2K_EXTRA_DELAY_MIN_MS = 800
UPSCALE_2K_EXTRA_DELAY_MAX_MS = 1200

# Health score bounds & asymmetric feedback
HEALTH_MIN = 0.15
HEALTH_MAX = 1.0
HEALTH_RECOVERY_STEP = 0.08

# Soft-cap utilization ratio for deprioritizing accounts nearing daily cap (0.90 = 90%)
DEFAULT_SOFT_CAP_RATIO = 0.90

# Proactive credit-aware routing defaults (only apply to models with credit cost > 0)
DEFAULT_CREDIT_RESERVE_FLOOR = 0
DEFAULT_LOW_CREDIT_THRESHOLD = 1000
POST_RESET_CREDIT_REFRESH_THROTTLE_SECONDS = 60.0


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except Exception:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except Exception:
        return default


class LoadBalancer:
    """Token load balancer with load-aware, health-aware, and WAF-safe selection."""

    def __init__(
        self, token_manager, concurrency_manager: Optional[ConcurrencyManager] = None
    ):
        self.token_manager = token_manager
        self.concurrency_manager = concurrency_manager
        self._image_pending: Dict[int, int] = {}
        self._video_pending: Dict[int, int] = {}
        self._pending_lock = asyncio.Lock()
        self._round_robin_state: Dict[str, Optional[int]] = {
            "image": None,
            "video": None,
            "default": None,
        }
        self._rr_lock = asyncio.Lock()

        # (token_id, "image"/"video" or "image:<family>"/"video:<family>") -> monotonic expiry
        self._quota_cooldown: Dict[tuple[int, str], float] = {}
        # Credits snapshot at quota exhaustion; higher credits clears cooldown early
        self._quota_credits: Dict[tuple[int, str], int] = {}
        # Keys explicitly marked as quota / daily model limit exhausted
        self._quota_exhausted: set[tuple[int, str]] = set()
        # Consecutive quota exhaustion streak per (token_id, scope_key) for adaptive 2h->3h->4h backoff
        self._quota_hit_streak: Dict[tuple[int, str], int] = {}
        # Keys marked as soft velocity throttled (USER_REQUESTS_THROTTLED)
        self._soft_throttle_keys: set[tuple[int, str]] = set()
        # Last probe monotonic timestamp per quota-exhausted key
        self._quota_last_probe: Dict[tuple[int, str], float] = {}
        # Single-flight probe lease: key -> (lease_token, monotonic_expiry)
        self._quota_probe_inflight: Dict[tuple[int, str], tuple[object, float]] = {}
        # Consecutive hard risk rejections per (token_id, scope)
        self._risk_streak: Dict[tuple[int, str], int] = {}
        # Penalty memory: (token_id, scope) -> (last_streak, expires_mono)
        self._risk_penalty_memory: Dict[tuple[int, str], tuple[int, float]] = {}

        # Per-account runtime health, recency (LRU), AIMD pacing, warm-up ramp, and 24h window cache
        self._health_score: Dict[int, float] = {}
        self._last_used_mono: Dict[int, float] = {}
        self._pacing_gear: Dict[int, int] = {}
        self._pacing_ok_streak: Dict[int, int] = {}
        self._pacing_last_submit_mono: Dict[int, float] = {}
        self._pacing_locks: Dict[int, asyncio.Lock] = {}
        self._warm_tokens: set[int] = set()
        self._warmup_locks: Dict[int, asyncio.Lock] = {}
        self._token_success_counts: Dict[int, int] = {}
        # (token_id, "scope:family") -> active 24h chaining-window count (kept synced with deque)
        self._window_usage_counts: Dict[tuple[int, str], int] = {}
        # (token_id, "scope:family") -> deque[(unix_ts, weight)] for true 24h rolling decay
        self._window_usage_events: Dict[tuple[int, str], Deque[tuple[float, int]]] = {}
        # Throttle on-demand post-reset credit refreshes per token_id
        self._post_reset_refresh_mono: Dict[int, float] = {}
        # Track background DB sync tasks with strong refs so GC never drops them mid-flight
        self._pending_db_tasks: set[asyncio.Task] = set()
        # In-memory per-token credit escrow to eliminate concurrent overcommit without SQLite write convoys
        self._held_credits: Dict[int, int] = {}
        self._credit_leases: Dict[str, tuple[int, int]] = {}

    @staticmethod
    def _scope(for_image_generation: bool, for_video_generation: bool) -> Optional[str]:
        if for_image_generation:
            return "image"
        if for_video_generation:
            return "video"
        return None

    @staticmethod
    def _normalize_model(model: Optional[str]) -> Optional[str]:
        return normalize_quota_model_family(model)

    def _get_db(self):
        return getattr(self.token_manager, "db", None)

    def _schedule_db_task(self, coro) -> None:
        if not asyncio.iscoroutine(coro):
            return
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(coro)
            self._pending_db_tasks.add(task)

            def _swallow_exc(done_task: asyncio.Task) -> None:
                self._pending_db_tasks.discard(done_task)
                if done_task.cancelled():
                    return
                try:
                    exc = done_task.exception()
                    if exc is not None:
                        debug_logger.log_warning(
                            f"[LOAD_BALANCER] quota cooldown DB sync failed: {exc}"
                        )
                except Exception:
                    pass

            task.add_done_callback(_swallow_exc)
        except RuntimeError:
            coro.close()

    async def drain_db_tasks(self, timeout: float = 5.0) -> int:
        """Await pending background DB sync tasks on shutdown (bounded timeout)."""
        pending = [t for t in list(self._pending_db_tasks) if not t.done()]
        if not pending:
            return 0
        try:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            for t in pending:
                if not t.done():
                    t.cancel()
        return len(pending)

    # ------------------------------------------------------------------
    # In-memory per-token credit escrow
    # ------------------------------------------------------------------
    def get_held_credits(self, token_id: Optional[int]) -> int:
        if token_id is None:
            return 0
        return max(0, int(self._held_credits.get(int(token_id), 0)))

    def reserve_credits(
        self,
        token_id: int,
        amount: int,
        *,
        balance: Optional[int],
        reserve_floor: int = DEFAULT_CREDIT_RESERVE_FLOOR,
    ) -> Optional[str]:
        """Atomically hold credits in memory for an in-flight generation.

        Returns a lease_id when reserved, or None if effective available balance
        (balance - held_credits) cannot satisfy amount + reserve_floor.
        """
        req_amount = int(amount or 0)
        if req_amount <= 0 or balance is None or isinstance(balance, bool):
            return None
        tid = int(token_id)
        held = self._held_credits.get(tid, 0)
        available = int(balance) - held
        needed = req_amount + max(0, int(reserve_floor))
        if available < needed:
            return None
        lease_id = uuid.uuid4().hex
        self._held_credits[tid] = held + req_amount
        self._credit_leases[lease_id] = (tid, req_amount)
        return lease_id

    def release_credit_reservation(self, lease_id: Optional[str]) -> int:
        """Idempotently release an in-memory credit hold."""
        if not lease_id:
            return 0
        entry = self._credit_leases.pop(str(lease_id), None)
        if entry is None:
            return 0
        tid, amount = entry
        remaining = self._held_credits.get(tid, 0) - amount
        if remaining <= 0:
            self._held_credits.pop(tid, None)
        else:
            self._held_credits[tid] = remaining
        return amount

    # ------------------------------------------------------------------
    # Persistence & telemetry snapshots
    # ------------------------------------------------------------------
    async def load_persisted_cooldowns(self) -> int:
        """Restore active quota cooldowns & active 24h chaining-window usage from SQLite."""
        db = self._get_db()
        if db is None:
            return 0
        loaded = 0
        if hasattr(db, "get_active_token_quota_cooldowns"):
            try:
                rows = await db.get_active_token_quota_cooldowns()
            except Exception as exc:
                debug_logger.log_warning(
                    f"[LOAD_BALANCER] failed to load persisted quota cooldowns: {exc}"
                )
                rows = []
            wall_now = time.time()
            mono_now = time.monotonic()
            for row in rows:
                remaining = float(row.get("expires_at") or 0) - wall_now
                if remaining <= 0:
                    continue
                key = (int(row["token_id"]), str(row["scope_key"]))
                self._quota_cooldown[key] = mono_now + remaining
                self._quota_exhausted.add(key)
                # Treat restored cooldown as freshly probed so restarts never trigger a probe burst
                self._quota_last_probe[key] = mono_now
                credits = row.get("credits")
                if credits is not None:
                    self._quota_credits[key] = int(credits)
                loaded += 1
            if loaded:
                debug_logger.log_info(
                    f"[LOAD_BALANCER] Restored {loaded} persisted quota cooldown(s) from SQLite"
                )
        if hasattr(db, "get_active_window_usage_events"):
            try:
                events_map = await db.get_active_window_usage_events()
                if isinstance(events_map, dict):
                    now_ts = time.time()
                    cutoff = now_ts - 86400.0
                    for wkey, events in events_map.items():
                        dq = self._window_usage_events.setdefault(wkey, deque())
                        dq.clear()
                        total = 0
                        for ts, weight in events:
                            if float(ts) >= cutoff:
                                w = max(1, int(weight))
                                dq.append((float(ts), w))
                                total += w
                        self._window_usage_counts[wkey] = total
            except Exception as exc:
                debug_logger.log_warning(
                    f"[LOAD_BALANCER] failed to load active 24h window events: {exc}"
                )
        elif hasattr(db, "get_active_window_usage_map"):
            try:
                usage_map = await db.get_active_window_usage_map()
                if isinstance(usage_map, dict):
                    now_ts = time.time()
                    for wkey, count in usage_map.items():
                        c = max(0, int(count or 0))
                        self._window_usage_events[wkey] = deque([(now_ts, c)]) if c > 0 else deque()
                        self._window_usage_counts[wkey] = c
            except Exception as exc:
                debug_logger.log_warning(
                    f"[LOAD_BALANCER] failed to load active 24h window counts: {exc}"
                )
        return loaded

    def _get_rolling_window_usage(
        self, wkey: tuple[int, str], *, now_ts: Optional[float] = None
    ) -> int:
        """Prune entries older than 24h from rolling deque and return current active usage."""
        dq = self._window_usage_events.get(wkey)
        if dq is None:
            return int(self._window_usage_counts.get(wkey, 0) or 0)
        cutoff = (now_ts if now_ts is not None else time.time()) - 86400.0
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        total = sum(w for _, w in dq)
        if total > 0:
            self._window_usage_counts[wkey] = total
        else:
            self._window_usage_counts.pop(wkey, None)
            self._window_usage_events.pop(wkey, None)
        return total

    def _record_rolling_window_usage(
        self, wkey: tuple[int, str], weight: int, *, now_ts: Optional[float] = None
    ) -> int:
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - 86400.0
        dq = self._window_usage_events.setdefault(wkey, deque())
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        w = max(1, int(weight))
        dq.append((ts, w))
        total = sum(item_w for _, item_w in dq)
        self._window_usage_counts[wkey] = total
        return total

    def get_active_cooldowns_snapshot(self) -> list[dict]:
        """Return active quota, soft-throttle & risk cooldowns for monitoring API and Prometheus."""
        mono_now = time.monotonic()
        snapshot = []
        for key, expires_at in list(self._quota_cooldown.items()):
            remaining = expires_at - mono_now
            if remaining <= 0:
                self._expire_key(key)
                continue
            token_id, scope_key = key
            is_soft = key in self._soft_throttle_keys
            is_quota = (
                not is_soft
                and (
                    key in self._quota_exhausted
                    or key in self._quota_credits
                    or ":" in scope_key
                )
            )
            last_probe = self._quota_last_probe.get(key)
            next_probe = (
                max(0.0, QUOTA_PROBE_INTERVAL_SECONDS - (mono_now - last_probe))
                if (is_quota and last_probe is not None)
                else 0.0
            )
            snapshot.append(
                {
                    "token_id": token_id,
                    "scope_key": scope_key,
                    "remaining_seconds": int(remaining),
                    "next_probe_seconds": int(next_probe),
                    "is_quota": is_quota,
                    "is_soft_throttle": is_soft,
                    "risk_streak": int(self._risk_streak.get(key, 0)),
                }
            )
        snapshot.sort(key=lambda item: (item["token_id"], item["scope_key"]))
        return snapshot

    def get_token_runtime_health_snapshot(self) -> Dict[int, Dict[str, Any]]:
        """Expose per-token health score, AIMD pacing gear, and warm-up state."""
        mono_now = time.monotonic()
        token_ids = (
            set(self._health_score)
            | set(self._pacing_gear)
            | set(self._last_used_mono)
            | set(self._warm_tokens)
        )
        out: Dict[int, Dict[str, Any]] = {}
        for tid in token_ids:
            gear = max(0, min(len(PACING_GEARS_MS) - 1, int(self._pacing_gear.get(tid, 0))))
            last_used = self._last_used_mono.get(tid)
            out[tid] = {
                "health_score": round(float(self._health_score.get(tid, HEALTH_MAX)), 3),
                "pacing_gear": gear,
                "pacing_gap_ms": int(PACING_GEARS_MS[gear]),
                "is_warm": tid in self._warm_tokens,
                "last_used_age_s": round(mono_now - last_used, 1) if last_used is not None else None,
            }
        return out

    # ------------------------------------------------------------------
    # Health, AIMD pacing, and cold-start warm-up ramp
    # ------------------------------------------------------------------
    def get_token_health(self, token_id: int) -> float:
        return float(self._health_score.get(token_id, HEALTH_MAX))

    def _decay_health(self, token_id: int, factor: float) -> float:
        current = float(self._health_score.get(token_id, HEALTH_MAX))
        updated = max(HEALTH_MIN, min(HEALTH_MAX, current * factor))
        self._health_score[token_id] = updated
        return updated

    def mark_token_cold(self, token_id: int) -> None:
        """Re-arm serial cold-start warm-up ramp (e.g. after WAF strike or browser recycle)."""
        self._warm_tokens.discard(token_id)
        self._token_success_counts[token_id] = 0

    def _get_pacing_lock(self, token_id: int) -> asyncio.Lock:
        lock = self._pacing_locks.get(token_id)
        if lock is None:
            lock = asyncio.Lock()
            self._pacing_locks[token_id] = lock
        return lock

    def _get_warmup_lock(self, token_id: int) -> asyncio.Lock:
        lock = self._warmup_locks.get(token_id)
        if lock is None:
            lock = asyncio.Lock()
            self._warmup_locks[token_id] = lock
        return lock

    @asynccontextmanager
    async def warmup_gate(self, token_id: int):
        """Serialize submissions on a cold account until its first generation succeeds."""
        if not _env_bool("FLOW2API_COLD_WARMUP_ENABLED", True) or token_id in self._warm_tokens:
            yield
            return
        lock = self._get_warmup_lock(token_id)
        async with lock:
            yield

    def get_effective_pacing_gear(
        self, token_id: int, *, eligible_tokens: Optional[int] = None
    ) -> int:
        """Compute effective AIMD pacing gear with single-token and newly-added warmup floors."""
        gear = max(
            0, min(len(PACING_GEARS_MS) - 1, int(self._pacing_gear.get(token_id, 0)))
        )
        if _env_bool("FLOW2API_COLD_WARMUP_ENABLED", True):
            try:
                warmup_target = max(
                    0,
                    int(os.environ.get("FLOW2API_WARMUP_GENERATION_COUNT", str(WARMUP_GENERATION_COUNT))),
                )
            except Exception:
                warmup_target = WARMUP_GENERATION_COUNT
            if self._token_success_counts.get(token_id, 0) < warmup_target:
                gear = max(gear, WARMUP_MIN_PACING_GEAR)
        if (
            eligible_tokens is not None
            and int(eligible_tokens) <= 1
            and _env_bool("FLOW2API_SINGLE_TOKEN_GUARD_ENABLED", True)
        ):
            gear = max(gear, SINGLE_TOKEN_MIN_PACING_GEAR)
        return max(0, min(len(PACING_GEARS_MS) - 1, gear))

    async def pace_account_start(
        self,
        token_id: int,
        *,
        is_upscale_2k: bool = False,
        eligible_tokens: Optional[int] = None,
    ) -> int:
        """Enforce per-account AIMD inter-start gap with jitter (and extra delay before 2K upscale).

        Returns actual wait time in milliseconds.
        """
        if not _env_bool("FLOW2API_ACCOUNT_PACING_ENABLED", True):
            return 0
        lock = self._get_pacing_lock(token_id)
        waited_ms = 0
        async with lock:
            gear = self.get_effective_pacing_gear(
                token_id, eligible_tokens=eligible_tokens
            )
            base_gap_s = (
                PACING_GEARS_MS[gear] + random.uniform(0.0, float(PACING_JITTER_MAX_MS))
            ) / 1000.0
            if is_upscale_2k:
                extra_s = random.uniform(
                    UPSCALE_2K_EXTRA_DELAY_MIN_MS / 1000.0,
                    UPSCALE_2K_EXTRA_DELAY_MAX_MS / 1000.0,
                )
                now = time.monotonic()
                sleep_s = extra_s
                last_sub = self._pacing_last_submit_mono.get(token_id)
                if last_sub is not None:
                    min_gap_rem = max(0.0, base_gap_s - (now - last_sub))
                    sleep_s = max(sleep_s, min_gap_rem)
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
                    waited_ms = int(round(sleep_s * 1000.0))
                self._pacing_last_submit_mono[token_id] = time.monotonic()
                return waited_ms

            now = time.monotonic()
            last_sub = self._pacing_last_submit_mono.get(token_id)
            if last_sub is not None:
                elapsed = now - last_sub
                if elapsed < base_gap_s:
                    sleep_s = base_gap_s - elapsed
                    await asyncio.sleep(sleep_s)
                    waited_ms = int(round(sleep_s * 1000.0))
            self._pacing_last_submit_mono[token_id] = time.monotonic()
        return waited_ms

    def record_generation_success(
        self,
        token_id: int,
        scope: Optional[str] = None,
        model: Optional[str] = None,
    ) -> bool:
        """Update health, warm-up state, AIMD pacing, and 24h window cache on generation success."""
        cleared_quota = self.clear_quota_cooldown(token_id, scope=scope, model=model)
        self._warm_tokens.add(token_id)
        self._token_success_counts[token_id] = self._token_success_counts.get(token_id, 0) + 1
        current_health = float(self._health_score.get(token_id, HEALTH_MAX))
        self._health_score[token_id] = min(HEALTH_MAX, current_health + HEALTH_RECOVERY_STEP)

        # AIMD recovery: climb down 1 gear toward fastest after N consecutive clean generations
        streak = self._pacing_ok_streak.get(token_id, 0) + 1
        gear = int(self._pacing_gear.get(token_id, 0))
        if gear > 0 and streak >= PACING_CLIMB_SUCCESS_STREAK:
            self._pacing_gear[token_id] = gear - 1
            self._pacing_ok_streak[token_id] = 0
        else:
            self._pacing_ok_streak[token_id] = streak

        if scope and model:
            fam = self._normalize_model(model)
            if fam:
                wkey = (token_id, f"{scope}:{fam}")
                weight = get_quota_unit_weight(fam, model=model)
                self._record_rolling_window_usage(wkey, weight)
        return cleared_quota

    def _get_probe_lease(
        self, key: tuple[int, str], now: Optional[float] = None
    ) -> Optional[tuple[object, float]]:
        entry = self._quota_probe_inflight.get(key)
        if entry is None:
            return None
        if isinstance(entry, tuple) and len(entry) == 2:
            lease_token, expires_at = entry
        else:
            lease_token, expires_at = None, float(entry)
        current = time.monotonic() if now is None else now
        if expires_at <= current:
            self._quota_probe_inflight.pop(key, None)
            return None
        return lease_token, expires_at

    def _release_claimed_probe_keys(
        self, keys: Iterable[tuple[int, str]], lease_token: Optional[object]
    ) -> None:
        for qkey in keys:
            entry = self._quota_probe_inflight.get(qkey)
            if entry is None:
                continue
            if lease_token is not None:
                stored_token = (
                    entry[0] if isinstance(entry, tuple) and len(entry) == 2 else None
                )
                if stored_token != lease_token:
                    continue
            self._quota_probe_inflight.pop(qkey, None)

    def is_quota_probe_active(
        self,
        token_id: int,
        scope: str,
        *,
        model: Optional[str] = None,
        lease_token: Optional[object] = None,
    ) -> bool:
        """Return True when token_id has an active quota recovery probe lease; filters by lease_token if provided."""
        now = time.monotonic()
        for key in self._matching_cooldown_keys(token_id, scope, model=model):
            entry = self._get_probe_lease(key, now=now)
            if entry is None:
                continue
            if lease_token is None or entry[0] == lease_token:
                return True
        return False

    def release_probe_lease(
        self,
        token_id: int,
        scope: Optional[str] = None,
        model: Optional[str] = None,
        *,
        lease_token: Optional[object] = None,
        qkeys: Optional[Iterable[tuple[int, str]]] = None,
    ) -> None:
        """Release a quota recovery probe lease; when lease_token is set, only release matching leases."""
        if qkeys is not None:
            target_keys = [key for key in qkeys if key[0] == token_id]
        else:
            norm_model = self._normalize_model(model)
            target_keys = []
            for key in list(self._quota_probe_inflight):
                if key[0] != token_id:
                    continue
                if scope is None:
                    target_keys.append(key)
                elif norm_model and key[1] in {scope, f"{scope}:{norm_model}"}:
                    target_keys.append(key)
                elif not norm_model and (
                    key[1] == scope or key[1].startswith(f"{scope}:")
                ):
                    target_keys.append(key)
        self._release_claimed_probe_keys(target_keys, lease_token)

    release_quota_probe = release_probe_lease

    # ------------------------------------------------------------------
    # Cooldown key helpers & state transitions
    # ------------------------------------------------------------------
    @classmethod
    def _quota_scope_key(
        cls, token_id: int, scope: str, model: Optional[str] = None
    ) -> tuple[int, str]:
        norm_model = cls._normalize_model(model)
        if norm_model:
            return (token_id, f"{scope}:{norm_model}")
        return (token_id, scope)

    def _matching_cooldown_keys(
        self, token_id: int, scope: Optional[str], model: Optional[str] = None
    ) -> list[tuple[int, str]]:
        if scope is None:
            return []
        norm_model = self._normalize_model(model)
        if norm_model:
            return [(token_id, scope), (token_id, f"{scope}:{norm_model}")]
        prefix = f"{scope}:"
        keys = [(token_id, scope)]
        for key in list(self._quota_cooldown):
            if key[0] == token_id and key[1].startswith(prefix):
                keys.append(key)
        return keys

    def _expire_key(self, key: tuple[int, str]) -> None:
        """Expire a key naturally (preserving 30m risk penalty memory for anti-flap)."""
        streak = self._risk_streak.pop(key, 0)
        if streak > 0:
            self._risk_penalty_memory[key] = (
                streak,
                time.monotonic() + RISK_PENALTY_MEMORY_SECONDS,
            )
        self._quota_cooldown.pop(key, None)
        self._quota_credits.pop(key, None)
        self._quota_last_probe.pop(key, None)
        self._quota_probe_inflight.pop(key, None)
        self._quota_exhausted.discard(key)
        self._soft_throttle_keys.discard(key)

    def _is_key_in_cooldown(
        self, key: tuple[int, str], credits: Optional[int] = None
    ) -> bool:
        expires_at = self._quota_cooldown.get(key)
        if expires_at is None:
            return False
        if time.monotonic() >= expires_at:
            self._expire_key(key)
            return False
        exhausted_credits = self._quota_credits.get(key)
        if (
            exhausted_credits is not None
            and credits is not None
            and credits > exhausted_credits
        ):
            self._expire_key(key)
            db = self._get_db()
            if db is not None and hasattr(db, "delete_token_quota_cooldown"):
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(key[0], scope_key=key[1])
                )
            debug_logger.log_info(
                f"[LOAD_BALANCER] Token {key[0]} {key[1]} 余额回升 "
                f"({exhausted_credits} -> {credits})，已自动解除配额冷却"
            )
            return False
        return True

    def notify_credits_recovered(
        self,
        token_id: int,
        old_credits: Optional[int],
        new_credits: Optional[int],
    ) -> int:
        """Clear scope-level / credit-bound quota cooldowns when a token's credits increase."""
        if new_credits is None:
            return 0
        try:
            new_val = int(new_credits)
        except Exception:
            return 0
        if old_credits is not None:
            try:
                if new_val <= int(old_credits):
                    return 0
            except Exception:
                pass

        tid = int(token_id)
        cleared = 0
        db = self._get_db()
        for key in list(self._quota_cooldown):
            if key[0] != tid:
                continue
            recorded = self._quota_credits.get(key)
            is_credit_bound = recorded is not None and new_val > recorded
            is_scope_level_quota = (
                key in self._quota_exhausted and ":" not in key[1]
            )
            if not (is_credit_bound or is_scope_level_quota):
                continue
            self._expire_key(key)
            self._quota_hit_streak.pop(key, None)
            if db is not None and hasattr(db, "delete_token_quota_cooldown"):
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(tid, scope_key=key[1])
                )
            cleared += 1

        if cleared:
            debug_logger.log_info(
                f"[LOAD_BALANCER] Token {tid} 余额恢复 ({old_credits} -> {new_val})，"
                f"已自动解除 {cleared} 条配额/积分冷却"
            )
        return cleared

    def get_adaptive_quota_cooldown_seconds(
        self,
        token_id: int,
        scope: str,
        model: Optional[str] = None,
    ) -> float:
        """Return next adaptive quota cooldown TTL (2h -> 3h -> 4h) based on consecutive quota hits."""
        key = self._quota_scope_key(token_id, scope, model=model)
        streak = max(0, int(self._quota_hit_streak.get(key, 0)))
        idx = min(streak, len(QUOTA_COOLDOWN_LADDER_SECONDS) - 1)
        return float(QUOTA_COOLDOWN_LADDER_SECONDS[idx])

    def mark_quota_cooldown(
        self,
        token_id: int,
        scope: str,
        seconds: float = QUOTA_COOLDOWN_SECONDS,
        credits: Optional[int] = None,
        model: Optional[str] = None,
        *,
        force_update: bool = False,
    ) -> float:
        """Mark quota / per-model daily limit cooldown with CAS protection against burst extensions.

        With default ``skip_quota_exhausted=False``, the cooled token is ranked last as a
        fallback. When callers pass ``skip_quota_exhausted=True``, the token is skipped
        during cooldown and only eligible for a single-flight recovery probe once all
        candidates are cooled and ``allow_quota_probe=True``.
        """
        key = self._quota_scope_key(token_id, scope, model=model)
        now = time.monotonic()
        proposed_exp = now + float(seconds)
        existing_exp = self._quota_cooldown.get(key)
        was_active_quota = (
            existing_exp is not None
            and existing_exp > now
            and key in self._quota_exhausted
        )

        # CAS guard: if already in active quota cooldown and not forced, never extend longer from concurrent 429s
        if not force_update and was_active_quota:
            effective_exp = min(existing_exp, proposed_exp)
        else:
            effective_exp = proposed_exp

        if force_update or not was_active_quota:
            self._quota_hit_streak[key] = min(
                len(QUOTA_COOLDOWN_LADDER_SECONDS),
                int(self._quota_hit_streak.get(key, 0)) + 1,
            )

        effective_seconds = max(1.0, effective_exp - now)
        self._quota_cooldown[key] = effective_exp
        self._quota_exhausted.add(key)
        self._soft_throttle_keys.discard(key)
        self._quota_last_probe[key] = now
        self._quota_probe_inflight.pop(key, None)
        if credits is None:
            self._quota_credits.pop(key, None)
        else:
            self._quota_credits[key] = credits

        db = self._get_db()
        if db is not None and hasattr(db, "upsert_token_quota_cooldown"):
            self._schedule_db_task(
                db.upsert_token_quota_cooldown(
                    token_id,
                    key[1],
                    time.time() + effective_seconds,
                    credits=credits,
                    preserve_active=not force_update,
                )
            )
        target_label = (
            f"{scope}:{self._normalize_model(model)}"
            if self._normalize_model(model)
            else scope
        )
        debug_logger.log_warning(
            f"[LOAD_BALANCER] Token {token_id} {target_label} 配额耗尽 (余额: {credits})，"
            f"冷却 {int(effective_seconds)}s 内优先使用其他账号"
        )
        return effective_seconds

    def mark_soft_throttle(
        self,
        token_id: int,
        scope: str,
        seconds: float = SOFT_THROTTLE_COOLDOWN_SECONDS,
        model: Optional[str] = None,
    ) -> float:
        """Soft velocity throttle (USER_REQUESTS_THROTTLED): short backoff + downshift AIMD pacing gear."""
        key = self._quota_scope_key(token_id, scope, model=model)
        now = time.monotonic()
        duration = max(10.0, min(600.0, float(seconds)))
        expires_at = now + duration
        # Never shorten an existing longer quota or risk cooldown
        if self._quota_cooldown.get(key, 0.0) < expires_at:
            self._quota_cooldown[key] = expires_at
            if key not in self._quota_exhausted:
                self._soft_throttle_keys.add(key)
        # AIMD downshift: step up 2 pacing gears and reset clean streak
        cur_gear = int(self._pacing_gear.get(token_id, 0))
        self._pacing_gear[token_id] = min(len(PACING_GEARS_MS) - 1, cur_gear + 2)
        self._pacing_ok_streak[token_id] = 0
        self._decay_health(token_id, 0.88)
        debug_logger.log_warning(
            f"[LOAD_BALANCER] Token {token_id} {key[1]} 软限速 (USER_REQUESTS_THROTTLED)，"
            f"短暂避让 {int(duration)}s，pacing gear -> {self._pacing_gear[token_id]}"
        )
        return duration

    def mark_risk_cooldown(
        self, token_id: int, scope: str, seconds: Optional[float] = None
    ) -> float:
        """Hard risk cooldown (UNUSUAL_ACTIVITY): escalate with 30m penalty memory, never shorten quota cooldown."""
        key = (token_id, scope)
        now = time.monotonic()
        base_streak = self._risk_streak.get(key, 0)
        mem = self._risk_penalty_memory.get(key)
        if mem is not None:
            mem_streak, mem_exp = mem
            if now < mem_exp:
                base_streak = max(base_streak, mem_streak)
            else:
                self._risk_penalty_memory.pop(key, None)

        streak = base_streak + 1
        self._risk_streak[key] = streak
        self._risk_penalty_memory[key] = (streak, now + RISK_PENALTY_MEMORY_SECONDS)

        if seconds is None:
            seconds = min(
                RISK_COOLDOWN_MAX_SECONDS,
                RISK_COOLDOWN_SECONDS * RISK_COOLDOWN_MULTIPLIER ** (streak - 1),
            )
        expires_at = now + seconds
        if self._quota_cooldown.get(key, 0.0) < expires_at:
            self._quota_cooldown[key] = expires_at
            self._soft_throttle_keys.discard(key)

        # AIMD hard drop: slowest pacing gear + health decay + re-arm cold warm-up ramp
        self._pacing_gear[token_id] = len(PACING_GEARS_MS) - 1
        self._pacing_ok_streak[token_id] = 0
        self._decay_health(token_id, 0.65)
        self.mark_token_cold(token_id)

        debug_logger.log_warning(
            f"[LOAD_BALANCER] Token {token_id} {scope} 连续第 {streak} 次触发风控，"
            f"冷却 {int(seconds)}s 内优先使用其他账号"
        )
        return seconds

    def clear_quota_cooldown(
        self,
        token_id: int,
        scope: Optional[str] = None,
        model: Optional[str] = None,
    ) -> bool:
        norm_model = self._normalize_model(model)

        def _matches(key: tuple[int, str]) -> bool:
            if key[0] != token_id:
                return False
            if scope is None:
                return True
            if norm_model:
                return key[1] == scope or key[1] == f"{scope}:{norm_model}"
            return key[1] == scope or key[1].startswith(f"{scope}:")

        cleared_quota = False
        for key in list(self._quota_exhausted):
            if _matches(key):
                cleared_quota = True
                self._quota_exhausted.discard(key)

        for key in list(self._soft_throttle_keys):
            if _matches(key):
                self._soft_throttle_keys.discard(key)

        for state in (
            self._quota_cooldown,
            self._quota_credits,
            self._quota_hit_streak,
            self._risk_streak,
            self._risk_penalty_memory,
            self._quota_last_probe,
            self._quota_probe_inflight,
        ):
            for key in list(state):
                if _matches(key):
                    state.pop(key, None)

        db = self._get_db()
        if db is not None and hasattr(db, "delete_token_quota_cooldown"):
            if scope is None:
                self._schedule_db_task(db.delete_token_quota_cooldown(token_id))
            elif norm_model:
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(token_id, scope_key=scope)
                )
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(
                        token_id, scope_key=f"{scope}:{norm_model}"
                    )
                )
            else:
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(token_id, scope_prefix=scope)
                )
        return cleared_quota

    def _in_quota_cooldown(
        self,
        token_id: int,
        scope: Optional[str],
        credits: Optional[int] = None,
        model: Optional[str] = None,
    ) -> bool:
        if scope is None:
            return False
        for key in self._matching_cooldown_keys(token_id, scope, model=model):
            if self._is_key_in_cooldown(key, credits=credits):
                return True
        return False

    def _get_active_quota_exhausted_keys(
        self,
        token_id: int,
        scope: Optional[str],
        credits: Optional[int] = None,
        model: Optional[str] = None,
    ) -> list[tuple[int, str]]:
        if scope is None:
            return []
        active_keys = [
            key
            for key in self._matching_cooldown_keys(token_id, scope, model=model)
            if self._is_key_in_cooldown(key, credits=credits)
        ]
        scope_key = (token_id, scope)
        risk_streak = (
            self._risk_streak.get(scope_key, 0) if scope_key in active_keys else 0
        )
        return [
            key
            for key in active_keys
            if key not in self._soft_throttle_keys
            and (
                key in self._quota_exhausted
                or key in self._quota_credits
                or (key == scope_key and risk_streak == 0)
            )
        ]

    # ------------------------------------------------------------------
    # Concurrency & pending tracking
    # ------------------------------------------------------------------
    async def _get_pending_count(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ) -> int:
        async with self._pending_lock:
            if for_image_generation:
                return max(0, int(self._image_pending.get(token_id, 0)))
            if for_video_generation:
                return max(0, int(self._video_pending.get(token_id, 0)))
            return 0

    async def get_pending_snapshot(self) -> tuple[dict[int, int], dict[int, int]]:
        """Return a shallow snapshot of active per-token pending (image, video) counts."""
        async with self._pending_lock:
            return (
                {int(k): max(0, int(v)) for k, v in self._image_pending.items() if int(v or 0) > 0},
                {int(k): max(0, int(v)) for k, v in self._video_pending.items() if int(v or 0) > 0},
            )

    async def _add_pending(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ):
        async with self._pending_lock:
            if for_image_generation:
                self._image_pending[token_id] = (
                    max(0, int(self._image_pending.get(token_id, 0))) + 1
                )
            elif for_video_generation:
                self._video_pending[token_id] = (
                    max(0, int(self._video_pending.get(token_id, 0))) + 1
                )

    async def release_pending(
        self,
        token_id: int,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
    ):
        async with self._pending_lock:
            if for_image_generation:
                current = max(0, int(self._image_pending.get(token_id, 0)))
                if current <= 1:
                    self._image_pending.pop(token_id, None)
                else:
                    self._image_pending[token_id] = current - 1
            elif for_video_generation:
                current = max(0, int(self._video_pending.get(token_id, 0)))
                if current <= 1:
                    self._video_pending.pop(token_id, None)
                else:
                    self._video_pending[token_id] = current - 1

    async def _get_token_load(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ) -> tuple[int, Optional[int]]:
        if not self.concurrency_manager:
            return 0, None

        if for_image_generation:
            inflight = await self.concurrency_manager.get_image_inflight(token_id)
            remaining = await self.concurrency_manager.get_image_remaining(token_id)
            pending = await self._get_pending_count(token_id, True, False)
            effective_inflight = inflight + pending
            if remaining is not None:
                remaining = max(0, remaining - pending)
            return effective_inflight, remaining

        if for_video_generation:
            inflight = await self.concurrency_manager.get_video_inflight(token_id)
            remaining = await self.concurrency_manager.get_video_remaining(token_id)
            pending = await self._get_pending_count(token_id, False, True)
            effective_inflight = inflight + pending
            if remaining is not None:
                remaining = max(0, remaining - pending)
            return effective_inflight, remaining

        return 0, None

    async def _reserve_slot(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ) -> bool:
        if not self.concurrency_manager:
            return True

        if for_image_generation:
            return await self.concurrency_manager.acquire_image(token_id)

        if for_video_generation:
            return await self.concurrency_manager.acquire_video(token_id)

        return True

    async def _select_round_robin(
        self, tokens: list[dict], scenario: str
    ) -> Optional[dict]:
        if not tokens:
            return None

        tokens_sorted = sorted(tokens, key=lambda item: item["token"].id or 0)
        async with self._rr_lock:
            last_id = self._round_robin_state.get(scenario)
            start_idx = 0
            if last_id is not None:
                for idx, item in enumerate(tokens_sorted):
                    if (item["token"].id or 0) > last_id:
                        start_idx = idx
                        break
            selected = tokens_sorted[start_idx]
            self._round_robin_state[scenario] = selected["token"].id
        return selected

    async def _check_extension_route(self, token: Token) -> tuple[bool, str]:
        if config.captcha_method != "extension":
            return True, ""

        try:
            from .browser_captcha_extension import ExtensionCaptchaService

            service = await ExtensionCaptchaService.get_instance(
                getattr(self.token_manager, "db", None)
            )
            has_connection, route_key = await service.has_connection_for_token(token.id)
            if has_connection:
                return True, ""

            available = service.describe_routes() or "none"
            if route_key:
                return False, f"扩展路由 {route_key} 未连接（可用路由: {available}）"
            return False, f"扩展路由未配置或匿名插件未连接（可用路由: {available}）"
        except Exception as exc:
            return False, f"扩展路由检查失败: {exc}"

    @staticmethod
    def _parse_credits_reset_ts(token: Any) -> Optional[float]:
        raw = getattr(token, "credits_reset_at", None)
        if raw is None:
            return None
        if isinstance(raw, datetime):
            dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = float(raw)
            return val / 1000.0 if val > 10_000_000_000 else val
        if isinstance(raw, str):
            cleaned = raw.strip()
            if not cleaned:
                return None
            try:
                dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                return None
        return None

    @staticmethod
    def _resolve_model_credit_cost(
        model: Optional[str],
        *,
        user_paygate_tier: Optional[str] = None,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
    ) -> int:
        model_cfg = None
        if model:
            try:
                from .generation_handler import MODEL_CONFIG

                model_cfg = MODEL_CONFIG.get(model)
            except Exception:
                model_cfg = None
        return estimate_model_credit_cost(
            model,
            user_paygate_tier=user_paygate_tier,
            for_image_generation=for_image_generation,
            for_video_generation=for_video_generation,
            model_config=model_cfg,
        )

    def _evaluate_token_credits(
        self,
        token: Token,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
        normalized_tier: Optional[str] = None,
        reserve_floor: int = DEFAULT_CREDIT_RESERVE_FLOOR,
        low_credit_threshold: int = DEFAULT_LOW_CREDIT_THRESHOLD,
    ) -> tuple[bool, str, int, bool]:
        """Evaluate proactive credit eligibility & low-credit deprioritization.

        Returns (eligible, reason, required_credits, is_low_credit).
        Zero-credit models (images, TTS, 1080p/360p upsamplers) are never blocked or penalized.
        """
        if not _env_bool("FLOW2API_CREDIT_ROUTING_ENABLED", True):
            return True, "", 0, False

        required_credits = self._resolve_model_credit_cost(
            model,
            user_paygate_tier=normalized_tier or getattr(token, "user_paygate_tier", None),
            for_image_generation=for_image_generation,
            for_video_generation=for_video_generation,
        )
        if required_credits <= 0:
            return True, "", 0, False

        raw_credits = getattr(token, "credits", None)
        if raw_credits is None or isinstance(raw_credits, bool):
            return True, "", required_credits, False
        try:
            credits = int(raw_credits)
        except Exception:
            return True, "", required_credits, False

        held = self.get_held_credits(getattr(token, "id", None))
        effective_credits = credits - held
        needed = required_credits + max(0, int(reserve_floor))
        if effective_credits < needed:
            held_suffix = f", held={held}" if held > 0 else ""
            return (
                False,
                f"剩余积分不足 ({effective_credits} < {needed}{held_suffix})",
                required_credits,
                True,
            )

        is_low_credit = (
            low_credit_threshold > 0 and effective_credits < low_credit_threshold
        )
        return True, "", required_credits, is_low_credit

    async def _maybe_refresh_post_reset_credits(self, token: Token) -> Token:
        """If a credit-depleted token is past its credits_reset_at, refresh credits on demand (throttled)."""
        token_id = getattr(token, "id", None)
        if token_id is None:
            return token
        reset_ts = self._parse_credits_reset_ts(token)
        if reset_ts is None or reset_ts > time.time():
            return token

        now_mono = time.monotonic()
        last_try = self._post_reset_refresh_mono.get(int(token_id), 0.0)
        if now_mono - last_try < POST_RESET_CREDIT_REFRESH_THROTTLE_SECONDS:
            return token

        refresh_fn = getattr(self.token_manager, "refresh_credits", None)
        if not inspect.iscoroutinefunction(refresh_fn):
            return token

        self._post_reset_refresh_mono[int(token_id)] = now_mono
        old_credits = getattr(token, "credits", None)
        try:
            new_credits = await asyncio.wait_for(refresh_fn(int(token_id)), timeout=10.0)
        except Exception as exc:
            debug_logger.log_warning(
                f"[LOAD_BALANCER] Token {token_id} 重置时间已过但按需刷新积分失败: {exc}"
            )
            return token

        if new_credits is not None:
            try:
                token.credits = int(new_credits)
            except Exception:
                pass
            if old_credits is not None and token.credits is not None and token.credits > int(old_credits):
                self.notify_credits_recovered(int(token_id), int(old_credits), int(token.credits))
        get_tok_fn = getattr(self.token_manager, "get_token", None)
        if inspect.iscoroutinefunction(get_tok_fn):
            try:
                reloaded = await get_tok_fn(int(token_id))
                if reloaded is not None:
                    return reloaded
            except Exception:
                pass
        return token

    async def _check_static_eligibility(
        self,
        token: Token,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
        required_tier: Optional[str] = None,
    ) -> tuple[bool, str, str]:
        """Shared static eligibility check (tier, media capability, extension route)."""
        normalized_tier = normalize_user_paygate_tier(
            getattr(token, "user_paygate_tier", None)
        )
        if model and not supports_model_for_tier(model, normalized_tier):
            eff_tier = required_tier or get_required_paygate_tier_for_model(model)
            return (
                False,
                "账号等级不足，需要 " + get_paygate_tier_label(eff_tier),
                normalized_tier,
            )
        if for_image_generation and not getattr(token, "image_enabled", True):
            return False, "图片生成已禁用", normalized_tier
        if for_video_generation and not getattr(token, "video_enabled", False):
            return False, "视频生成已禁用", normalized_tier
        if for_image_generation or for_video_generation:
            route_ok, route_reason = await self._check_extension_route(token)
            if not route_ok:
                return False, route_reason, normalized_tier
        return True, "", normalized_tier

    def _get_soft_cap_state(
        self,
        token_id: int,
        scope: Optional[str],
        norm_family: str,
        normalized_tier: str,
        *,
        soft_cap_ratio: float,
    ) -> tuple[int, Optional[int], bool]:
        window_used = (
            self._get_rolling_window_usage((token_id, f"{scope}:{norm_family}"))
            if (scope and norm_family)
            else 0
        )
        official_cap = (
            get_official_daily_cap(norm_family, normalized_tier)
            if (scope == "image" and norm_family)
            else None
        )
        soft_capped = bool(
            soft_cap_ratio > 0
            and official_cap
            and official_cap > 0
            and window_used >= int(official_cap * soft_cap_ratio)
        )
        return window_used, official_cap, soft_capped

    @staticmethod
    def _is_soft_cap_hard_paused(
        *,
        soft_cap_hard_pause: bool,
        soft_capped: bool,
        quota_exhausted: bool,
    ) -> bool:
        return bool(soft_cap_hard_pause and soft_capped and not quota_exhausted)

    # ------------------------------------------------------------------
    # Main token selection
    # ------------------------------------------------------------------
    async def select_token(
        self,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
        reserve: bool = False,
        enforce_concurrency_filter: bool = True,
        track_pending: bool = False,
        exclude_token_ids: Optional[Iterable[int]] = None,
        preferred_token_id: Optional[int] = None,
        preferred_tiebreak_token_id: Optional[int] = None,
        skip_quota_exhausted: bool = False,
        allow_quota_probe: bool = False,
        required_token_id: Optional[int] = None,
        probe_lease_out: Optional[Dict[str, Any]] = None,
        credit_lease_out: Optional[Dict[str, Any]] = None,
    ) -> Optional[Token]:
        """Select a token using load-, health-, tier-, LRU-, and quota-window-aware balancing.

        When required_token_id is set, only the account owning the selected project is considered.
        When probe_lease_out is provided, it is populated with ``{"qkey", "qkeys", "lease_token"}``
        if and only if this call claimed a quota recovery probe lease.
        When credit_lease_out is provided, it is populated with ``{"lease_id", "token_id", "amount"}``
        when in-memory credit escrow holds credits for a paid model.
        """
        if probe_lease_out is not None:
            probe_lease_out.clear()
        if credit_lease_out is not None:
            credit_lease_out.clear()

        debug_logger.log_info(
            f"[LOAD_BALANCER] 开始选择Token (图片生成={for_image_generation}, "
            f"视频生成={for_video_generation}, 模型={model}, 预占槽位={reserve})"
        )

        active_tokens = await self.token_manager.get_active_tokens()
        debug_logger.log_info(
            f"[LOAD_BALANCER] 获取到 {len(active_tokens)} 个活跃Token"
        )

        if not active_tokens:
            debug_logger.log_info("[LOAD_BALANCER] ❌ 没有活跃的Token")
            return None

        available_tokens = []
        filtered_reasons = {}
        required_tier = get_required_paygate_tier_for_model(model)
        required_tier_rank = get_paygate_tier_rank(required_tier)
        excluded = set(exclude_token_ids or ())
        scope = self._scope(for_image_generation, for_video_generation)
        norm_family = self._normalize_model(model)
        soft_cap_ratio = max(0.0, min(1.0, _env_float("FLOW2API_SOFT_CAP_RATIO", DEFAULT_SOFT_CAP_RATIO)))
        soft_cap_hard_pause = _env_bool("FLOW2API_SOFT_CAP_HARD_PAUSE", False)
        credit_reserve_floor = max(
            0, _env_int("FLOW2API_CREDIT_RESERVE_FLOOR", DEFAULT_CREDIT_RESERVE_FLOOR)
        )
        low_credit_threshold = max(
            0, _env_int("FLOW2API_LOW_CREDIT_THRESHOLD", DEFAULT_LOW_CREDIT_THRESHOLD)
        )

        for token in active_tokens:
            if required_token_id is not None and token.id != required_token_id:
                continue
            if token.id in excluded:
                filtered_reasons[token.id] = "本次请求已失败过"
                continue
            eligible, reason, normalized_tier = await self._check_static_eligibility(
                token,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
                model=model,
                required_tier=required_tier,
            )
            if not eligible:
                filtered_reasons[token.id] = reason
                continue
            credit_ok, credit_reason, required_credits, low_credits = (
                self._evaluate_token_credits(
                    token,
                    for_image_generation=for_image_generation,
                    for_video_generation=for_video_generation,
                    model=model,
                    normalized_tier=normalized_tier,
                    reserve_floor=credit_reserve_floor,
                    low_credit_threshold=low_credit_threshold,
                )
            )
            if not credit_ok:
                token = await self._maybe_refresh_post_reset_credits(token)
                credit_ok, credit_reason, required_credits, low_credits = (
                    self._evaluate_token_credits(
                        token,
                        for_image_generation=for_image_generation,
                        for_video_generation=for_video_generation,
                        model=model,
                        normalized_tier=normalized_tier,
                        reserve_floor=credit_reserve_floor,
                        low_credit_threshold=low_credit_threshold,
                    )
                )
            if not credit_ok:
                filtered_reasons[token.id] = credit_reason
                continue
            if (
                for_image_generation
                and enforce_concurrency_filter
                and self.concurrency_manager
                and not await self.concurrency_manager.can_use_image(token.id)
            ):
                filtered_reasons[token.id] = "图片并发已满"
                continue
            if (
                for_video_generation
                and enforce_concurrency_filter
                and self.concurrency_manager
                and not await self.concurrency_manager.can_use_video(token.id)
            ):
                filtered_reasons[token.id] = "视频并发已满"
                continue

            inflight, remaining = await self._get_token_load(
                token.id,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
            )
            active_cooldown_keys = [
                k
                for k in self._matching_cooldown_keys(token.id, scope, model=model)
                if self._is_key_in_cooldown(k, getattr(token, "credits", None))
            ]
            in_cooldown = bool(active_cooldown_keys)
            scope_key = (token.id, scope) if scope is not None else None
            risk_streak = (
                self._risk_streak.get(scope_key, 0)
                if (in_cooldown and scope_key is not None and scope_key in active_cooldown_keys)
                else 0
            )
            soft_throttled = any(k in self._soft_throttle_keys for k in active_cooldown_keys)
            quota_exhausted_keys = [
                k
                for k in active_cooldown_keys
                if k not in self._soft_throttle_keys
                and (
                    k in self._quota_exhausted
                    or k in self._quota_credits
                    or (k == scope_key and risk_streak == 0)
                )
            ]
            quota_exhausted = bool(quota_exhausted_keys)
            # Rank order: healthy (0) < soft-throttled (1) < risk-cooled (2) < quota-exhausted (3)
            if not in_cooldown:
                cooldown_rank = (0, 0, 0)
            elif quota_exhausted:
                cooldown_rank = (3, 1, risk_streak)
            elif risk_streak > 0:
                cooldown_rank = (2, 0, risk_streak)
            elif soft_throttled:
                cooldown_rank = (1, 0, 0)
            else:
                cooldown_rank = (2, 0, 0)

            window_used, official_cap, soft_capped = self._get_soft_cap_state(
                token.id,
                scope,
                norm_family,
                normalized_tier,
                soft_cap_ratio=soft_cap_ratio,
            )
            if self._is_soft_cap_hard_paused(
                soft_cap_hard_pause=soft_cap_hard_pause,
                soft_capped=soft_capped,
                quota_exhausted=quota_exhausted,
            ):
                filtered_reasons[token.id] = (
                    f"达到软上限 ({window_used}/{official_cap})"
                )
                continue

            tier_overkill = max(
                0, get_paygate_tier_rank(normalized_tier) - required_tier_rank
            )
            health_score = self.get_token_health(token.id)
            last_used_mono = self._last_used_mono.get(token.id, 0.0)

            available_tokens.append(
                {
                    "token": token,
                    "inflight": inflight,
                    "remaining": remaining,
                    "needs_refresh": self.token_manager.needs_at_refresh(token),
                    "quota_cooldown": in_cooldown,
                    "quota_exhausted": quota_exhausted,
                    "quota_exhausted_keys": quota_exhausted_keys,
                    "soft_throttled": soft_throttled,
                    "soft_capped": soft_capped,
                    "low_credits": low_credits,
                    "required_credits": required_credits,
                    "tier_overkill": tier_overkill,
                    "health_score": health_score,
                    "last_used_mono": last_used_mono,
                    "window_used": window_used,
                    "risk_streak": risk_streak,
                    "cooldown_rank": cooldown_rank,
                    "random": random.random(),
                }
            )

        if filtered_reasons:
            debug_logger.log_info("[LOAD_BALANCER] 已过滤Token:")
            for token_id, reason in filtered_reasons.items():
                debug_logger.log_info(f"[LOAD_BALANCER]   - Token {token_id}: {reason}")

        if not available_tokens:
            debug_logger.log_info(
                f"[LOAD_BALANCER] ❌ 没有可用的Token (图片生成={for_image_generation}, 视频生成={for_video_generation})"
            )
            return None

        quota_probe_mode = False
        if skip_quota_exhausted:
            non_exhausted = [
                item for item in available_tokens if not item["quota_exhausted"]
            ]
            if non_exhausted:
                available_tokens = non_exhausted
            elif allow_quota_probe:
                now = time.monotonic()
                eligible_probes = []
                for item in available_tokens:
                    # Single-flight probe lease check: skip keys already being probed concurrently
                    if any(
                        self._get_probe_lease(k, now=now) is not None
                        for k in item["quota_exhausted_keys"]
                    ):
                        continue
                    last_probe = max(
                        (
                            self._quota_last_probe.get(k, 0.0)
                            for k in item["quota_exhausted_keys"]
                        ),
                        default=0.0,
                    )
                    if now - last_probe >= QUOTA_PROBE_INTERVAL_SECONDS:
                        eligible_probes.append((last_probe, item))
                if not eligible_probes:
                    debug_logger.log_info(
                        f"[LOAD_BALANCER] ❌ 所有候选Token均处于配额/每日限额冷却期且未到探测间隔或正在探测中"
                        f" (model={model}, scope={scope})"
                    )
                    return None
                eligible_probes.sort(key=lambda pair: (pair[0], pair[1]["token"].id or 0))
                available_tokens = [pair[1] for pair in eligible_probes]
                quota_probe_mode = True
                debug_logger.log_info(
                    f"[LOAD_BALANCER] 🔎 所有候选Token均处于配额冷却期，放行 {len(available_tokens)} 个到期探测候选"
                    f" (model={model}, scope={scope})"
                )
            else:
                debug_logger.log_info(
                    f"[LOAD_BALANCER] ❌ 剩余候选Token均处于配额/每日限额冷却期，跳过无效重试"
                    f" (model={model}, scope={scope})"
                )
                return None

        if not quota_probe_mode:
            call_mode = config.call_logic_mode
            if call_mode == "polling":
                scenario = "default"
                if for_image_generation:
                    scenario = "image"
                elif for_video_generation:
                    scenario = "video"

                ordered_candidates = []
                min_cooldown_rank = min(
                    item["cooldown_rank"] for item in available_tokens
                )
                rank_candidates = [
                    item
                    for item in available_tokens
                    if item["cooldown_rank"] == min_cooldown_rank
                ] or available_tokens
                min_overkill = min(
                    item["tier_overkill"] for item in rank_candidates
                )
                tier_candidates = [
                    item
                    for item in rank_candidates
                    if item["tier_overkill"] == min_overkill
                ] or rank_candidates
                round_robin_candidates = [
                    item for item in tier_candidates if not item["low_credits"]
                ] or tier_candidates
                first_candidate = await self._select_round_robin(
                    round_robin_candidates, scenario
                )
                if first_candidate is not None:
                    ordered_candidates.append(first_candidate)
                    ordered_candidates.extend(
                        item
                        for item in sorted(
                            available_tokens, key=lambda item: item["token"].id or 0
                        )
                        if item["token"].id != first_candidate["token"].id
                    )
                available_tokens = ordered_candidates
            else:
                # Multi-factor sort:
                # 1. ready (no AT refresh needed) -> 2. not soft-capped -> 3. cheapest qualifying tier ->
                # 4. has free concurrency slot -> 5. warm upload-cache affinity (saves 40-90s/req when healthy & free) ->
                # 6. lowest inflight -> 7. most remaining slots -> 8. healthier score bucket ->
                # 9. LRU (oldest last_used_mono) -> 10. least used in current 24h window -> 11. random tie-break
                healthy_pool = [
                    item
                    for item in available_tokens
                    if not item["needs_refresh"]
                    and not item["soft_capped"]
                    and not item["low_credits"]
                    and item["cooldown_rank"][0] == 0
                    and (item["remaining"] is None or item["remaining"] > 0)
                ] or [
                    item
                    for item in available_tokens
                    if not item["needs_refresh"]
                    and not item["soft_capped"]
                    and item["cooldown_rank"][0] == 0
                    and (item["remaining"] is None or item["remaining"] > 0)
                ] or available_tokens
                has_non_low_credit = any(
                    not item["low_credits"]
                    and not item["soft_capped"]
                    and item["cooldown_rank"][0] == 0
                    for item in available_tokens
                )
                min_inflight = min(item["inflight"] for item in healthy_pool)

                def _default_sort_key(item: Dict[str, Any]):
                    has_free_slot = item["remaining"] is None or item["remaining"] > 0
                    # Allow upload-cache affinity at equal load, or up to 1-request overlap
                    # (inflight=1 vs idle 0) so burst traffic spills across idle tokens even
                    # when per-token concurrency is unlimited (remaining is None).
                    within_affinity_load_cap = (
                        item["inflight"] <= min_inflight
                        or (
                            item["inflight"] == min_inflight + 1
                            and item["inflight"] < 2
                        )
                    )
                    is_affinity = (
                        preferred_tiebreak_token_id is not None
                        and item["token"].id == preferred_tiebreak_token_id
                        and has_free_slot
                        and within_affinity_load_cap
                        and not item["soft_capped"]
                        and (not item["low_credits"] or not has_non_low_credit)
                        and item["health_score"] >= 0.7
                        and item["cooldown_rank"][0] == 0
                    )
                    return (
                        1 if item["needs_refresh"] else 0,
                        1 if item["soft_capped"] else 0,
                        1 if item["low_credits"] else 0,
                        item["tier_overkill"],
                        0 if has_free_slot else 1,
                        0 if is_affinity else 1,
                        item["inflight"],
                        0 if item["remaining"] is None else 1,
                        -(item["remaining"] or 0),
                        -round(item["health_score"], 1),
                        item["last_used_mono"],
                        item["window_used"],
                        item["random"],
                    )

                available_tokens.sort(key=_default_sort_key)

            ready_candidates = [
                item for item in available_tokens if not item["needs_refresh"]
            ]
            refresh_candidates = [
                item for item in available_tokens if item["needs_refresh"]
            ]
            if ready_candidates and refresh_candidates:
                available_tokens = ready_candidates + refresh_candidates

            # Cooldown rank always wins (healthy < soft-throttled < risk < quota-exhausted)
            available_tokens.sort(key=lambda item: item["cooldown_rank"])

        if preferred_token_id is not None:
            available_tokens.sort(
                key=lambda item: 0 if item["token"].id == preferred_token_id else 1
            )

        debug_logger.log_info("[LOAD_BALANCER] 候选Token负载:")
        for item in available_tokens:
            token = item["token"]
            remaining = "unlimited" if item["remaining"] is None else item["remaining"]
            debug_logger.log_info(
                f"[LOAD_BALANCER]   - Token {token.id} ({token.email}) "
                f"inflight={item['inflight']}, remaining={remaining}, "
                f"health={item['health_score']:.2f}, win24h={item['window_used']}, "
                f"soft_cap={item['soft_capped']}, low_credits={item['low_credits']}, "
                f"cooldown={item['cooldown_rank']}, credits={token.credits}"
            )

        for item in available_tokens:
            token = item["token"]
            token_id = token.id
            claimed_probe_keys: list[tuple[int, str]] = []
            claimed_lease_token: Optional[str] = None

            # Atomically claim single-flight probe lease BEFORE any await!
            if quota_probe_mode and item.get("quota_exhausted_keys"):
                lease_now = time.monotonic()
                if any(
                    self._get_probe_lease(qkey, now=lease_now) is not None
                    for qkey in item["quota_exhausted_keys"]
                ):
                    continue
                claimed_lease_token = uuid.uuid4().hex
                lease_until = lease_now + QUOTA_PROBE_LEASE_SECONDS
                for qkey in item["quota_exhausted_keys"]:
                    self._quota_probe_inflight[qkey] = (
                        claimed_lease_token,
                        lease_until,
                    )
                    claimed_probe_keys.append(qkey)

            claimed_credit_lease_id: Optional[str] = None
            try:
                token = await self.token_manager.ensure_valid_token(token)
                if not token:
                    self._release_claimed_probe_keys(
                        claimed_probe_keys, claimed_lease_token
                    )
                    debug_logger.log_info(
                        f"[LOAD_BALANCER] 跳过 Token {token_id}: AT无效或已过期"
                    )
                    continue

                req_credits = int(item.get("required_credits") or 0)
                if (
                    credit_lease_out is not None
                    and req_credits > 0
                    and _env_bool("FLOW2API_CREDIT_ROUTING_ENABLED", True)
                    and isinstance(getattr(token, "credits", None), int)
                    and not isinstance(getattr(token, "credits", None), bool)
                ):
                    claimed_credit_lease_id = self.reserve_credits(
                        token.id,
                        req_credits,
                        balance=int(token.credits),
                        reserve_floor=credit_reserve_floor,
                    )
                    if claimed_credit_lease_id is None:
                        self._release_claimed_probe_keys(
                            claimed_probe_keys, claimed_lease_token
                        )
                        debug_logger.log_info(
                            f"[LOAD_BALANCER] 跳过 Token {token.id}: 并发积分预占不足"
                        )
                        continue

                if reserve and not await self._reserve_slot(
                    token.id, for_image_generation, for_video_generation
                ):
                    self.release_credit_reservation(claimed_credit_lease_id)
                    claimed_credit_lease_id = None
                    self._release_claimed_probe_keys(
                        claimed_probe_keys, claimed_lease_token
                    )
                    debug_logger.log_info(
                        f"[LOAD_BALANCER] 跳过 Token {token.id}: 预占槽位失败"
                    )
                    continue

                if track_pending:
                    await self._add_pending(
                        token.id, for_image_generation, for_video_generation
                    )
            except BaseException:
                self.release_credit_reservation(claimed_credit_lease_id)
                self._release_claimed_probe_keys(
                    claimed_probe_keys, claimed_lease_token
                )
                raise

            if credit_lease_out is not None and claimed_credit_lease_id is not None:
                credit_lease_out["lease_id"] = claimed_credit_lease_id
                credit_lease_out["token_id"] = token.id
                credit_lease_out["amount"] = int(item.get("required_credits") or 0)

            now_selected = time.monotonic()
            self._last_used_mono[token.id] = now_selected
            if quota_probe_mode and claimed_probe_keys:
                still_owned_keys = [
                    qkey
                    for qkey in claimed_probe_keys
                    if qkey in self._quota_exhausted
                    and (
                        self._quota_probe_inflight.get(qkey, (None, 0.0))[0]
                        == claimed_lease_token
                    )
                ]
                for qkey in still_owned_keys:
                    self._quota_last_probe[qkey] = now_selected
                if (
                    probe_lease_out is not None
                    and still_owned_keys
                    and claimed_lease_token is not None
                ):
                    probe_lease_out["qkey"] = still_owned_keys[0]
                    probe_lease_out["qkeys"] = list(still_owned_keys)
                    probe_lease_out["lease_token"] = claimed_lease_token

            debug_logger.log_info(
                f"[LOAD_BALANCER] ✅ 已选择Token {token.id} ({token.email}) - "
                f"余额: {token.credits}, inflight={item['inflight']}, health={item['health_score']:.2f}"
            )
            return token

        debug_logger.log_info(
            f"[LOAD_BALANCER] ❌ 候选Token均不可用 (图片生成={for_image_generation}, 视频生成={for_video_generation})"
        )
        return None

    async def get_quota_cooldown_retry_after(
        self,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
    ) -> Optional[int]:
        scope = self._scope(for_image_generation, for_video_generation)
        if scope is None:
            return None
        active_tokens = await self.token_manager.get_active_tokens()
        if not active_tokens:
            return None

        capability_tokens = []
        for token in active_tokens:
            normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)
            if model and not supports_model_for_tier(model, normalized_tier):
                continue
            if for_image_generation and not token.image_enabled:
                continue
            if for_video_generation and not token.video_enabled:
                continue
            capability_tokens.append(token)

        if not capability_tokens:
            return None

        now = time.monotonic()
        min_remaining: Optional[float] = None
        for token in capability_tokens:
            exhausted_keys = self._get_active_quota_exhausted_keys(
                token.id, scope, getattr(token, "credits", None), model=model
            )
            if not exhausted_keys:
                return None
            token_wait = max(
                max(0.0, self._quota_cooldown.get(k, now) - now)
                for k in exhausted_keys
            )
            if min_remaining is None or token_wait < min_remaining:
                min_remaining = token_wait

        if min_remaining is None:
            return None
        return max(5, min(QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS, int(min_remaining) or 5))

    async def get_unavailable_reason(
        self,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
    ) -> Optional[str]:
        active_tokens = await self.token_manager.get_active_tokens()
        if not active_tokens:
            return None

        required_tier = get_required_paygate_tier_for_model(model)
        supported_tokens = []
        for token in active_tokens:
            normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)
            if model and not supports_model_for_tier(model, normalized_tier):
                continue
            supported_tokens.append(token)

        if model and not supported_tokens:
            tier_label = get_paygate_tier_label(required_tier)
            return f"当前模型需要 {tier_label} 账号，但没有可用的 {tier_label} 账号: {model}"

        capability_tokens = []
        for token in supported_tokens:
            if for_image_generation and not token.image_enabled:
                continue
            if for_video_generation and not token.video_enabled:
                continue
            capability_tokens.append(token)

        if supported_tokens and not capability_tokens:
            if for_image_generation:
                return "当前有符合档位的账号，但图片生成功能已全部禁用。"
            if for_video_generation:
                return "当前有符合档位的账号，但视频生成功能已全部禁用。"

        scope = self._scope(for_image_generation, for_video_generation)
        if capability_tokens and scope is not None:
            credit_reserve_floor = max(
                0, _env_int("FLOW2API_CREDIT_RESERVE_FLOOR", DEFAULT_CREDIT_RESERVE_FLOOR)
            )
            credit_blocked_costs: list[int] = []
            for token in capability_tokens:
                normalized_tier = normalize_user_paygate_tier(
                    getattr(token, "user_paygate_tier", None)
                )
                credit_ok, _, req_cost, _ = self._evaluate_token_credits(
                    token,
                    for_image_generation=for_image_generation,
                    for_video_generation=for_video_generation,
                    model=model,
                    normalized_tier=normalized_tier,
                    reserve_floor=credit_reserve_floor,
                )
                if not credit_ok:
                    credit_blocked_costs.append(req_cost + credit_reserve_floor)
            if len(credit_blocked_costs) == len(capability_tokens):
                min_needed = min(credit_blocked_costs)
                if model:
                    return (
                        f"当前所有可用账号在模型 {model} 上剩余积分不足"
                        f"（需要 >= {min_needed} 积分），请等待积分重置或补充账号后重试。"
                    )
                return (
                    f"当前所有可用账号剩余积分不足（需要 >= {min_needed} 积分），"
                    "请等待积分重置或补充账号后重试。"
                )

            all_exhausted = all(
                bool(
                    self._get_active_quota_exhausted_keys(
                        token.id, scope, getattr(token, "credits", None), model=model
                    )
                )
                for token in capability_tokens
            )
            if all_exhausted:
                if model:
                    return (
                        f"当前所有可用账号在模型 {model} 上均处于配额/每日限额冷却期，请稍后重试。"
                    )
                return "当前所有可用账号均处于配额冷却期，请稍后重试。"

        return None

    def clear_token_state(self, token_id: int) -> None:
        """Purge all in-memory load balancer state associated with a deleted token."""
        tid = int(token_id)
        self._image_pending.pop(tid, None)
        self._video_pending.pop(tid, None)
        self._health_score.pop(tid, None)
        self._last_used_mono.pop(tid, None)
        self._pacing_gear.pop(tid, None)
        self._pacing_ok_streak.pop(tid, None)
        self._pacing_last_submit_mono.pop(tid, None)
        self._pacing_locks.pop(tid, None)
        self._warm_tokens.discard(tid)
        self._warmup_locks.pop(tid, None)
        self._token_success_counts.pop(tid, None)
        self._post_reset_refresh_mono.pop(tid, None)
        for key, val in list(self._round_robin_state.items()):
            if val == tid:
                self._round_robin_state[key] = None
        for mapping in (
            self._quota_cooldown,
            self._quota_credits,
            self._quota_hit_streak,
            self._quota_last_probe,
            self._quota_probe_inflight,
            self._risk_streak,
            self._risk_penalty_memory,
            self._window_usage_counts,
            self._window_usage_events,
        ):
            for k in list(mapping.keys()):
                if isinstance(k, tuple) and k and k[0] == tid:
                    mapping.pop(k, None)
        for s in (self._quota_exhausted, self._soft_throttle_keys):
            for k in list(s):
                if isinstance(k, tuple) and k and k[0] == tid:
                    s.discard(k)

    async def check_pre_queue_fast_fail(
        self,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
    ) -> tuple[Optional[str], int]:
        """Return (error_message, retry_after_seconds) if 0 eligible tokens exist or every eligible
        token is blocked in quota cooldown with no probe due, so callers fail fast instead of
        sitting in the 300s generation queue."""
        scope = self._scope(for_image_generation, for_video_generation)
        if scope is None:
            return None, 0

        active_tokens = await self.token_manager.get_active_tokens()
        if not active_tokens:
            return (
                "当前没有可用的活跃账号，请先在管理后台添加或启用账号后重试。",
                60,
            )

        norm_family = self._normalize_model(model)
        soft_cap_ratio = max(
            0.0, min(1.0, _env_float("FLOW2API_SOFT_CAP_RATIO", DEFAULT_SOFT_CAP_RATIO))
        )
        soft_cap_hard_pause = _env_bool("FLOW2API_SOFT_CAP_HARD_PAUSE", False)
        required_tier = get_required_paygate_tier_for_model(model)

        capability_tokens: list[tuple[Token, str]] = []
        route_blocked_reasons: list[str] = []
        for token in active_tokens:
            eligible, reason, normalized_tier = await self._check_static_eligibility(
                token,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
                model=model,
                required_tier=required_tier,
            )
            if not eligible:
                if "扩展路由" in reason:
                    route_blocked_reasons.append(reason)
                continue
            capability_tokens.append((token, normalized_tier))

        if not capability_tokens:
            if route_blocked_reasons:
                return (route_blocked_reasons[0], 60)
            return (
                f"当前没有支持模型 {model} 的可用账号，请检查账号权限或套餐等级。"
                if model
                else "当前没有支持该生成类型的可用账号。",
                60,
            )

        now = time.monotonic()
        now_wall = time.time()
        min_remaining: Optional[float] = None
        all_quota = True
        soft_cap_blocked = 0
        credit_blocked = 0
        min_credit_needed: Optional[int] = None
        credit_reserve_floor = max(
            0, _env_int("FLOW2API_CREDIT_RESERVE_FLOOR", DEFAULT_CREDIT_RESERVE_FLOOR)
        )
        for token, normalized_tier in capability_tokens:
            credit_ok, _, req_cost, _ = self._evaluate_token_credits(
                token,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
                model=model,
                normalized_tier=normalized_tier,
                reserve_floor=credit_reserve_floor,
            )
            if not credit_ok:
                reset_ts = self._parse_credits_reset_ts(token)
                if reset_ts is not None and reset_ts <= now_wall:
                    # Reset timestamp already passed: allow entry so select_token can refresh live credits.
                    return None, 0
                credit_blocked += 1
                needed = req_cost + credit_reserve_floor
                min_credit_needed = (
                    needed
                    if min_credit_needed is None
                    else min(min_credit_needed, needed)
                )
                if reset_ts is not None and reset_ts > now_wall:
                    cur_min = max(1.0, reset_ts - now_wall)
                    min_remaining = (
                        cur_min
                        if min_remaining is None
                        else min(min_remaining, cur_min)
                    )
                all_quota = False
                continue

            credits = getattr(token, "credits", None)
            quota_keys = self._get_active_quota_exhausted_keys(
                token.id, scope, credits, model=model
            )
            if quota_keys:
                probe_inflight = any(
                    self._get_probe_lease(k, now=now) is not None for k in quota_keys
                )
                last_probe = max(
                    (self._quota_last_probe.get(k, 0.0) for k in quota_keys),
                    default=0.0,
                )
                if not probe_inflight and (now - last_probe) >= QUOTA_PROBE_INTERVAL_SECONDS:
                    return None, 0
                rems = [
                    max(1.0, self._quota_cooldown.get(k, now) - now)
                    for k in quota_keys
                ]
                if rems:
                    cur_min = min(rems)
                    min_remaining = (
                        cur_min
                        if min_remaining is None
                        else min(min_remaining, cur_min)
                    )
                continue

            all_quota = False
            # Hard risk cooldown blocks token too; soft throttle is short (35s) so queueing is fine.
            scope_key = (token.id, scope)
            risk_exp = self._quota_cooldown.get(scope_key, 0.0)
            if (
                risk_exp > now
                and scope_key not in self._quota_exhausted
                and scope_key not in self._soft_throttle_keys
            ):
                cur_min = max(1.0, risk_exp - now)
                min_remaining = (
                    cur_min if min_remaining is None else min(min_remaining, cur_min)
                )
                continue

            _, _, soft_capped = self._get_soft_cap_state(
                token.id,
                scope,
                norm_family,
                normalized_tier,
                soft_cap_ratio=soft_cap_ratio,
            )
            if self._is_soft_cap_hard_paused(
                soft_cap_hard_pause=soft_cap_hard_pause,
                soft_capped=soft_capped,
                quota_exhausted=False,
            ):
                soft_cap_blocked += 1
                continue

            # At least one healthy (or merely soft-throttled) token exists -> enter queue normally.
            return None, 0

        if credit_blocked == len(capability_tokens):
            needed_label = min_credit_needed or 0
            msg = (
                f"当前所有可用账号在模型 {model} 上剩余积分不足"
                f"（需要 >= {needed_label} 积分），请等待积分重置或补充账号后重试。"
                if model
                else (
                    f"当前所有可用账号剩余积分不足（需要 >= {needed_label} 积分），"
                    "请等待积分重置或补充账号后重试。"
                )
            )
            return msg, QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS

        if soft_cap_blocked == len(capability_tokens):
            msg = (
                f"当前所有可用账号在模型 {model} 上均已达到软上限暂停，请稍后重试。"
                if model
                else "当前所有可用账号均已达到软上限暂停，请稍后重试。"
            )
            return msg, 60

        retry_after = (
            QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS
            if all_quota
            else int(max(15, min(300, round(min_remaining or 60))))
        )
        if all_quota:
            msg = (
                f"当前所有可用账号在模型 {model} 上均处于配额/每日限额冷却期，请稍后重试。"
                if model
                else "当前所有可用账号均处于配额冷却期，请稍后重试。"
            )
        else:
            msg = (
                f"当前所有可用账号在模型 {model} 上均处于冷却/风控冷却期，请稍后重试。"
                if model
                else "当前所有可用账号均处于冷却/风控冷却期，请稍后重试。"
            )
        return msg, retry_after

    async def count_eligible_tokens(
        self,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
    ) -> int:
        """Count currently active, capability-matched tokens not blocked in quota/risk/soft-cap pause."""
        scope = self._scope(for_image_generation, for_video_generation)
        if scope is None:
            return 0
        try:
            active_tokens = await self.token_manager.get_active_tokens()
        except Exception:
            return 0
        now = time.monotonic()
        now_wall = time.time()
        norm_family = self._normalize_model(model)
        soft_cap_ratio = max(
            0.0, min(1.0, _env_float("FLOW2API_SOFT_CAP_RATIO", DEFAULT_SOFT_CAP_RATIO))
        )
        soft_cap_hard_pause = _env_bool("FLOW2API_SOFT_CAP_HARD_PAUSE", False)
        credit_reserve_floor = max(
            0, _env_int("FLOW2API_CREDIT_RESERVE_FLOOR", DEFAULT_CREDIT_RESERVE_FLOOR)
        )
        required_tier = get_required_paygate_tier_for_model(model)
        eligible = 0
        for token in active_tokens or []:
            is_static_ok, _, normalized_tier = await self._check_static_eligibility(
                token,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
                model=model,
                required_tier=required_tier,
            )
            if not is_static_ok:
                continue
            credit_ok, _, _, _ = self._evaluate_token_credits(
                token,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
                model=model,
                normalized_tier=normalized_tier,
                reserve_floor=credit_reserve_floor,
            )
            if not credit_ok:
                reset_ts = self._parse_credits_reset_ts(token)
                if reset_ts is None or reset_ts > now_wall:
                    continue
            credits = getattr(token, "credits", None)
            if self._get_active_quota_exhausted_keys(
                token.id, scope, credits, model=model
            ):
                continue
            scope_key = (token.id, scope)
            risk_exp = self._quota_cooldown.get(scope_key, 0.0)
            if (
                risk_exp > now
                and scope_key not in self._quota_exhausted
                and scope_key not in self._soft_throttle_keys
            ):
                continue
            _, _, soft_capped = self._get_soft_cap_state(
                token.id,
                scope,
                norm_family,
                normalized_tier,
                soft_cap_ratio=soft_cap_ratio,
            )
            if self._is_soft_cap_hard_paused(
                soft_cap_hard_pause=soft_cap_hard_pause,
                soft_capped=soft_capped,
                quota_exhausted=False,
            ):
                continue
            eligible += 1
        return eligible

    def get_token_quota_exhausted_keys(
        self,
        token_id: int,
        scope: str,
        *,
        model: Optional[str] = None,
        credits: Optional[int] = None,
    ) -> list[tuple[int, str]]:
        """Return active quota-exhausted cooldown keys for token_id on (scope, model)."""
        try:
            return self._get_active_quota_exhausted_keys(
                int(token_id), scope, credits, model=model
            )
        except Exception:
            return []

    def is_token_quota_exhausted(
        self,
        token_id: int,
        scope: str,
        *,
        model: Optional[str] = None,
        credits: Optional[int] = None,
    ) -> bool:
        """Fast O(1) check whether token_id is currently in quota cooldown for (scope, model)."""
        return bool(
            self.get_token_quota_exhausted_keys(
                token_id, scope, model=model, credits=credits
            )
        )

    async def get_next_recovery_info(
        self,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
    ) -> tuple[Optional[int], Optional[str]]:
        """Return (earliest_remaining_seconds, earliest_recovery_iso_utc) across
        capability-matched active tokens currently in cooldown."""
        scope = self._scope(for_image_generation, for_video_generation)
        if scope is None:
            return None, None
        try:
            active_tokens = await self.token_manager.get_active_tokens()
        except Exception:
            return None, None
        now = time.monotonic()
        now_wall = time.time()
        credit_reserve_floor = max(
            0, _env_int("FLOW2API_CREDIT_RESERVE_FLOOR", DEFAULT_CREDIT_RESERVE_FLOOR)
        )
        min_remaining: Optional[float] = None
        for token in active_tokens or []:
            normalized_tier = normalize_user_paygate_tier(
                getattr(token, "user_paygate_tier", None)
            )
            if model and not supports_model_for_tier(model, normalized_tier):
                continue
            if for_image_generation and not getattr(token, "image_enabled", True):
                continue
            if for_video_generation and not getattr(token, "video_enabled", False):
                continue
            credits = getattr(token, "credits", None)
            credit_ok, _, _, _ = self._evaluate_token_credits(
                token,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
                model=model,
                normalized_tier=normalized_tier,
                reserve_floor=credit_reserve_floor,
            )
            active_keys = [
                k
                for k in self._matching_cooldown_keys(token.id, scope, model=model)
                if self._is_key_in_cooldown(k, credits)
            ]
            if credit_ok and not active_keys:
                return None, None
            waits: list[float] = []
            if active_keys:
                waits.append(
                    max(
                        1.0,
                        max(self._quota_cooldown.get(k, now) - now for k in active_keys),
                    )
                )
            if not credit_ok:
                reset_ts = self._parse_credits_reset_ts(token)
                if reset_ts is not None and reset_ts > now_wall:
                    waits.append(max(1.0, reset_ts - now_wall))
            if not waits:
                continue
            tok_rem = max(waits)
            min_remaining = (
                tok_rem if min_remaining is None else min(min_remaining, tok_rem)
            )
        if min_remaining is None:
            return None, None
        rem_sec = max(1, int(round(min_remaining)))
        eta_iso = datetime.fromtimestamp(
            time.time() + rem_sec, tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        return rem_sec, eta_iso
