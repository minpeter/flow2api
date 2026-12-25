"""Prometheus monitoring helpers for Flow2API."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Optional

try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )
except ModuleNotFoundError:
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"

    class _NoopMetric:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        def labels(self, **kwargs: Any) -> "_NoopMetric":
            return self

        def inc(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set(self, *args: Any, **kwargs: Any) -> None:
            return None

        def observe(self, *args: Any, **kwargs: Any) -> None:
            return None

        def clear(self) -> None:
            return None

    class CollectorRegistry:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

    Counter = Gauge = Histogram = _NoopMetric

    def generate_latest(registry: Any = None) -> bytes:
        return b"# prometheus_client is not installed; metrics are disabled\n"


from .config import config

_PROCESS_START_TIME = time.time()


def _to_utc_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    return None


def _to_timestamp(value: Any) -> float:
    dt = _to_utc_datetime(value)
    if dt is None:
        return 0.0
    return float(dt.timestamp())


async def _probe_remote_browser_health(
    base_url: str, timeout_seconds: float = 3.0
) -> tuple[bool, float]:
    normalized = (base_url or "").strip().rstrip("/")
    if not normalized:
        return False, 0.0

    url = f"{normalized}/api/v1/health"
    started_at = time.perf_counter()

    def do_request() -> tuple[int, str]:
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json"},
            method="GET",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=max(0.5, float(timeout_seconds))) as response:
            status_code = int(getattr(response, "status", 0) or response.getcode() or 0)
            body = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
            return status_code, body.decode(charset, errors="replace")

    try:
        status_code, body_text = await asyncio.to_thread(do_request)
        ok = 200 <= status_code < 300
        if ok and body_text:
            try:
                payload = json.loads(body_text)
            except Exception:
                payload = None
            if isinstance(payload, dict) and payload.get("ok") is False:
                ok = False
        latency = time.perf_counter() - started_at
        return ok, latency
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        latency = time.perf_counter() - started_at
        return False, latency
    except Exception:
        latency = time.perf_counter() - started_at
        return False, latency


MAIN_REGISTRY = CollectorRegistry(auto_describe=True)

MAIN_UP = Gauge(
    "flow2api_up",
    "Whether the Flow2API service process is running.",
    registry=MAIN_REGISTRY,
)
MAIN_PROCESS_START_TIME = Gauge(
    "flow2api_process_start_time_seconds",
    "Flow2API process start time since unix epoch in seconds.",
    registry=MAIN_REGISTRY,
)
GENERATION_REQUESTS_TOTAL = Counter(
    "flow2api_generation_requests_total",
    "Logical generation request outcomes handled by Flow2API.",
    ["generation_type", "result"],
    registry=MAIN_REGISTRY,
)
GENERATION_DURATION_SECONDS = Histogram(
    "flow2api_generation_duration_seconds",
    "Generation request duration in seconds.",
    ["generation_type", "result"],
    buckets=(0.1, 0.3, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800),
    registry=MAIN_REGISTRY,
)
TOKEN_REFRESH_TOTAL = Counter(
    "flow2api_token_refresh_total",
    "Token refresh attempts grouped by kind and result.",
    ["kind", "result"],
    registry=MAIN_REGISTRY,
)
TOKENS_TOTAL = Gauge(
    "flow2api_tokens_total",
    "Total number of configured tokens.",
    registry=MAIN_REGISTRY,
)
TOKENS_ACTIVE = Gauge(
    "flow2api_tokens_active",
    "Number of active tokens.",
    registry=MAIN_REGISTRY,
)
TOKENS_INACTIVE = Gauge(
    "flow2api_tokens_inactive",
    "Number of inactive tokens.",
    registry=MAIN_REGISTRY,
)
TOKENS_MISSING_AT = Gauge(
    "flow2api_tokens_missing_at",
    "Number of tokens without an access token.",
    registry=MAIN_REGISTRY,
)
TOKENS_EXPIRED = Gauge(
    "flow2api_tokens_expired",
    "Number of tokens whose access token is already expired.",
    registry=MAIN_REGISTRY,
)
TOKENS_EXPIRING_SOON = Gauge(
    "flow2api_tokens_expiring_within_hour",
    "Number of tokens whose access token will expire within the next hour.",
    registry=MAIN_REGISTRY,
)
TOKENS_BANNED_429 = Gauge(
    "flow2api_tokens_banned_429",
    "Number of tokens currently disabled because of 429 rate limit bans.",
    registry=MAIN_REGISTRY,
)
TOKENS_CREDITS_TOTAL = Gauge(
    "flow2api_token_credits_total",
    "Sum of credits across all tokens.",
    registry=MAIN_REGISTRY,
)
ACTIVE_TOKENS_CREDITS_TOTAL = Gauge(
    "flow2api_active_token_credits_total",
    "Sum of credits across active tokens.",
    registry=MAIN_REGISTRY,
)
TOKENS_ERROR_TOTAL = Gauge(
    "flow2api_token_error_total",
    "Sum of historical token errors across all tokens.",
    registry=MAIN_REGISTRY,
)
TOKENS_TODAY_ERROR_TOTAL = Gauge(
    "flow2api_token_today_error_total",
    "Sum of today's token errors across all tokens.",
    registry=MAIN_REGISTRY,
)
IMAGE_INFLIGHT_TOTAL = Gauge(
    "flow2api_image_inflight_total",
    "Total in-flight image requests tracked by the concurrency manager.",
    registry=MAIN_REGISTRY,
)
VIDEO_INFLIGHT_TOTAL = Gauge(
    "flow2api_video_inflight_total",
    "Total in-flight video requests tracked by the concurrency manager.",
    registry=MAIN_REGISTRY,
)
DASHBOARD_TOTAL_IMAGES = Gauge(
    "flow2api_dashboard_total_images",
    "Dashboard total image count from persisted token statistics.",
    registry=MAIN_REGISTRY,
)
DASHBOARD_TOTAL_VIDEOS = Gauge(
    "flow2api_dashboard_total_videos",
    "Dashboard total video count from persisted token statistics.",
    registry=MAIN_REGISTRY,
)
DASHBOARD_TOTAL_ERRORS = Gauge(
    "flow2api_dashboard_total_errors",
    "Dashboard total error count from persisted token statistics.",
    registry=MAIN_REGISTRY,
)
DASHBOARD_TODAY_IMAGES = Gauge(
    "flow2api_dashboard_today_images",
    "Dashboard today image count from persisted token statistics.",
    registry=MAIN_REGISTRY,
)
DASHBOARD_TODAY_VIDEOS = Gauge(
    "flow2api_dashboard_today_videos",
    "Dashboard today video count from persisted token statistics.",
    registry=MAIN_REGISTRY,
)
DASHBOARD_TODAY_ERRORS = Gauge(
    "flow2api_dashboard_today_errors",
    "Dashboard today error count from persisted token statistics.",
    registry=MAIN_REGISTRY,
)
REMOTE_BROWSER_CONFIGURED = Gauge(
    "flow2api_remote_browser_configured",
    "Whether remote_browser mode has a target base URL configured.",
    registry=MAIN_REGISTRY,
)
REMOTE_BROWSER_TARGET_UP = Gauge(
    "flow2api_remote_browser_target_up",
    "Whether the configured remote_browser target responded successfully.",
    registry=MAIN_REGISTRY,
)
REMOTE_BROWSER_TARGET_LATENCY_SECONDS = Gauge(
    "flow2api_remote_browser_target_latency_seconds",
    "Probe latency of the configured remote_browser target in seconds.",
    registry=MAIN_REGISTRY,
)
TOKEN_ACTIVE = Gauge(
    "flow2api_token_active",
    "Whether a token is active.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_AT_EXPIRES_TIMESTAMP = Gauge(
    "flow2api_token_at_expires_timestamp_seconds",
    "AT expiration time for a token since unix epoch in seconds.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_EXPIRED = Gauge(
    "flow2api_token_expired",
    "Whether a token access token is expired.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_EXPIRING_SOON = Gauge(
    "flow2api_token_expiring_within_hour",
    "Whether a token access token will expire within the next hour.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_MISSING_AT = Gauge(
    "flow2api_token_missing_at",
    "Whether a token is missing an access token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_BANNED = Gauge(
    "flow2api_token_banned",
    "Whether a token is banned.",
    ["token_id", "reason"],
    registry=MAIN_REGISTRY,
)
TOKEN_CREDITS = Gauge(
    "flow2api_token_credits",
    "Current credits for a token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_CREDITS_RESET_TIMESTAMP = Gauge(
    "flow2api_token_credit_reset_timestamp_seconds",
    "Unix timestamp when a token's credits next reset (0 if unknown).",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_ERROR_TOTAL = Gauge(
    "flow2api_token_error_count",
    "Historical total error count for a token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_TODAY_ERROR_TOTAL = Gauge(
    "flow2api_token_today_error_count",
    "Today's error count for a token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_CONSECUTIVE_ERROR_TOTAL = Gauge(
    "flow2api_token_consecutive_error_count",
    "Current consecutive error count for a token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_LAST_USED_TIMESTAMP = Gauge(
    "flow2api_token_last_used_timestamp_seconds",
    "Last-used timestamp for a token since unix epoch in seconds.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_LAST_ERROR_TIMESTAMP = Gauge(
    "flow2api_token_last_error_timestamp_seconds",
    "Last-error timestamp for a token since unix epoch in seconds.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_IMAGE_INFLIGHT = Gauge(
    "flow2api_token_image_inflight",
    "Current in-flight image requests for a token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_VIDEO_INFLIGHT = Gauge(
    "flow2api_token_video_inflight",
    "Current in-flight video requests for a token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_MODEL_ROLLING_1H_SUCCESS = Gauge(
    "flow2api_token_model_rolling_1h_success",
    "Successful generations in the trailing 1 hour per token and model family.",
    ["token_id", "model_family"],
    registry=MAIN_REGISTRY,
)
TOKEN_MODEL_ROLLING_24H_SUCCESS = Gauge(
    "flow2api_token_model_rolling_24h_success",
    "Successful generations in the trailing 24 hours per token and model family.",
    ["token_id", "model_family"],
    registry=MAIN_REGISTRY,
)
TOKEN_MODEL_OBSERVED_24H_CEILING = Gauge(
    "flow2api_token_model_observed_24h_ceiling",
    "Observed median trailing-24h success count when quota exhaustion occurred.",
    ["token_id", "model_family"],
    registry=MAIN_REGISTRY,
)
TOKEN_QUOTA_EVENTS_7D = Gauge(
    "flow2api_token_quota_events_7d",
    "Quota/risk events recorded in the trailing 7 days per token and model family.",
    ["token_id", "model_family", "event_type"],
    registry=MAIN_REGISTRY,
)
TOKEN_MODEL_COOLDOWN_REMAINING_SECONDS = Gauge(
    "flow2api_token_model_cooldown_remaining_seconds",
    "Remaining cooldown seconds for a token and scope/model-family key.",
    ["token_id", "scope_key"],
    registry=MAIN_REGISTRY,
)
TOKEN_MODEL_WINDOW_USED = Gauge(
    "flow2api_token_model_window_used",
    "Successful generations in the active first-gen-anchored 24h chaining window.",
    ["token_id", "model_family"],
    registry=MAIN_REGISTRY,
)
TOKEN_MODEL_WINDOW_RESET_SECONDS = Gauge(
    "flow2api_token_model_window_reset_seconds",
    "Seconds until the active first-gen-anchored 24h chaining window resets.",
    ["token_id", "model_family"],
    registry=MAIN_REGISTRY,
)
TOKEN_HEALTH_SCORE = Gauge(
    "flow2api_token_health_score",
    "Continuous multiplicative health score (0.15-1.0) per token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
TOKEN_PACING_GEAR = Gauge(
    "flow2api_token_pacing_gear",
    "Current AIMD pacing gear (0=fastest..6=slowest) per token.",
    ["token_id"],
    registry=MAIN_REGISTRY,
)
UPLOAD_DURATION_SECONDS = Histogram(
    "flow2api_upload_duration_seconds",
    "Image upload duration in seconds (cache-miss uploads).",
    buckets=(0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0),
    registry=MAIN_REGISTRY,
)
RECAPTCHA_DURATION_SECONDS = Histogram(
    "flow2api_recaptcha_duration_seconds",
    "reCAPTCHA solve duration in seconds by action.",
    ["action"],
    buckets=(0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 60.0),
    registry=MAIN_REGISTRY,
)
UPLOAD_CACHE_TOTAL = Counter(
    "flow2api_upload_cache_total",
    "Total image upload cache hits and misses.",
    ["result"],
    registry=MAIN_REGISTRY,
)
BROWSER_WARM_TAB_TOTAL = Counter(
    "flow2api_browser_warm_tab_total",
    "Total browser captcha resident warm-tab hits and misses.",
    ["result"],
    registry=MAIN_REGISTRY,
)
WAF_RETRY_TOTAL = Counter(
    "flow2api_waf_retry_total",
    "Total first-attempt WAF/UNUSUAL_ACTIVITY hits and whether retry recovered.",
    ["operation", "recovered"],
    registry=MAIN_REGISTRY,
)
POOL_EXHAUSTED_TOTAL = Counter(
    "flow2api_pool_exhausted_total",
    "Total requests rejected due to pool exhaustion / all tokens in cooldown.",
    ["generation_type"],
    registry=MAIN_REGISTRY,
)

_RUNTIME_PERF_COUNTERS: dict[str, int] = {
    "upload_cache_hits": 0,
    "upload_cache_misses": 0,
    "warm_tab_hits": 0,
    "warm_tab_misses": 0,
    "waf_retries_recovered": 0,
    "waf_retries_failed": 0,
    "pool_exhausted": 0,
}

MAIN_UP.set(1.0)
MAIN_PROCESS_START_TIME.set(_PROCESS_START_TIME)


def record_upload_cache(hits: int = 0, misses: int = 0, duration_seconds: Optional[float] = None) -> None:
    if hits and hits > 0:
        UPLOAD_CACHE_TOTAL.labels(result="hit").inc(int(hits))
        _RUNTIME_PERF_COUNTERS["upload_cache_hits"] += int(hits)
    if misses and misses > 0:
        UPLOAD_CACHE_TOTAL.labels(result="miss").inc(int(misses))
        _RUNTIME_PERF_COUNTERS["upload_cache_misses"] += int(misses)
        if duration_seconds is not None and duration_seconds >= 0:
            UPLOAD_DURATION_SECONDS.observe(float(duration_seconds))


def record_recaptcha_duration(action: str, duration_seconds: Optional[float]) -> None:
    if duration_seconds is None or duration_seconds < 0:
        return
    normalized_action = str(action or "UNKNOWN").strip().upper()[:40] or "UNKNOWN"
    RECAPTCHA_DURATION_SECONDS.labels(action=normalized_action).observe(
        float(duration_seconds)
    )


def record_browser_warm_tab(hit: bool) -> None:
    label = "hit" if hit else "miss"
    BROWSER_WARM_TAB_TOTAL.labels(result=label).inc()
    key = "warm_tab_hits" if hit else "warm_tab_misses"
    _RUNTIME_PERF_COUNTERS[key] += 1


def record_waf_retry(operation: str, recovered: bool) -> None:
    norm_op = str(operation or "unknown").strip()[:32] or "unknown"
    WAF_RETRY_TOTAL.labels(
        operation=norm_op, recovered="true" if recovered else "false"
    ).inc()
    key = "waf_retries_recovered" if recovered else "waf_retries_failed"
    _RUNTIME_PERF_COUNTERS[key] += 1


def record_pool_exhausted(generation_type: str) -> None:
    norm_type = generation_type if generation_type in {"image", "video"} else "unknown"
    POOL_EXHAUSTED_TOTAL.labels(generation_type=norm_type).inc()
    _RUNTIME_PERF_COUNTERS["pool_exhausted"] += 1


def get_runtime_perf_summary() -> dict[str, Any]:
    up_hits = _RUNTIME_PERF_COUNTERS["upload_cache_hits"]
    up_misses = _RUNTIME_PERF_COUNTERS["upload_cache_misses"]
    wt_hits = _RUNTIME_PERF_COUNTERS["warm_tab_hits"]
    wt_misses = _RUNTIME_PERF_COUNTERS["warm_tab_misses"]
    return {
        **dict(_RUNTIME_PERF_COUNTERS),
        "upload_cache_hit_rate": round(up_hits / (up_hits + up_misses), 4)
        if (up_hits + up_misses) > 0
        else None,
        "warm_tab_hit_rate": round(wt_hits / (wt_hits + wt_misses), 4)
        if (wt_hits + wt_misses) > 0
        else None,
    }


def record_generation_result(
    generation_type: str, result: str, duration_seconds: Optional[float]
) -> None:
    normalized_type = (
        generation_type if generation_type in {"image", "video"} else "unknown"
    )
    normalized_result = (
        result
        if result in {"success", "failed", "cancelled", "no_token", "invalid"}
        else "unknown"
    )
    GENERATION_REQUESTS_TOTAL.labels(
        generation_type=normalized_type,
        result=normalized_result,
    ).inc()
    if duration_seconds is not None and duration_seconds >= 0:
        GENERATION_DURATION_SECONDS.labels(
            generation_type=normalized_type,
            result=normalized_result,
        ).observe(float(duration_seconds))


def record_token_refresh(kind: str, result: str) -> None:
    normalized_kind = kind if kind in {"at", "st"} else "unknown"
    normalized_result = result if result in {"success", "failure"} else "unknown"
    TOKEN_REFRESH_TOTAL.labels(kind=normalized_kind, result=normalized_result).inc()


async def update_main_runtime_metrics(
    db: Any,
    concurrency_manager: Optional[Any] = None,
    load_balancer: Optional[Any] = None,
) -> None:
    rows = await db.get_all_tokens_with_stats()
    now = datetime.now(timezone.utc)

    TOKEN_ACTIVE.clear()
    TOKEN_AT_EXPIRES_TIMESTAMP.clear()
    TOKEN_EXPIRED.clear()
    TOKEN_EXPIRING_SOON.clear()
    TOKEN_MISSING_AT.clear()
    TOKEN_BANNED.clear()
    TOKEN_CREDITS.clear()
    TOKEN_CREDITS_RESET_TIMESTAMP.clear()
    TOKEN_ERROR_TOTAL.clear()
    TOKEN_TODAY_ERROR_TOTAL.clear()
    TOKEN_CONSECUTIVE_ERROR_TOTAL.clear()
    TOKEN_LAST_USED_TIMESTAMP.clear()
    TOKEN_LAST_ERROR_TIMESTAMP.clear()
    TOKEN_IMAGE_INFLIGHT.clear()
    TOKEN_VIDEO_INFLIGHT.clear()

    total_tokens = len(rows)
    active_tokens = 0
    inactive_tokens = 0
    missing_at_tokens = 0
    expired_tokens = 0
    expiring_soon_tokens = 0
    banned_429_tokens = 0
    total_credits = 0
    active_total_credits = 0
    total_errors = 0
    total_today_errors = 0
    total_image_inflight = 0
    total_video_inflight = 0
    lb_image_pending: dict[int, int] = {}
    lb_video_pending: dict[int, int] = {}
    if load_balancer is not None and hasattr(load_balancer, "get_pending_snapshot"):
        try:
            snap = load_balancer.get_pending_snapshot()
            if hasattr(snap, "__await__"):
                snap = await snap
            if isinstance(snap, tuple) and len(snap) == 2:
                lb_image_pending, lb_video_pending = snap
        except Exception:
            lb_image_pending, lb_video_pending = {}, {}

    for row in rows:
        token_id = str(row.get("id") or "")
        if not token_id:
            continue

        is_active = bool(row.get("is_active"))
        at_value = str(row.get("at") or "").strip()
        at_expires = _to_utc_datetime(row.get("at_expires"))
        ban_reason = str(row.get("ban_reason") or "").strip() or "none"
        credits = int(row.get("credits") or 0)
        credits_reset_ts = _to_timestamp(row.get("credits_reset_at"))
        error_count = int(row.get("error_count") or 0)
        today_error_count = int(row.get("today_error_count") or 0)
        consecutive_error_count = int(row.get("consecutive_error_count") or 0)
        last_used_at = _to_timestamp(row.get("last_used_at"))
        last_error_at = _to_timestamp(row.get("last_error_at"))

        expired = False
        expiring_soon = False
        if at_expires is not None:
            expired = at_expires <= now
            expiring_soon = not expired and (at_expires - now).total_seconds() < 3600

        if is_active:
            active_tokens += 1
            active_total_credits += credits
        else:
            inactive_tokens += 1

        if not at_value:
            missing_at_tokens += 1
        if expired:
            expired_tokens += 1
        if expiring_soon:
            expiring_soon_tokens += 1
        if (not is_active) and ban_reason == "429_rate_limit":
            banned_429_tokens += 1

        total_credits += credits
        total_errors += error_count
        total_today_errors += today_error_count

        image_inflight = 0
        video_inflight = 0
        tid_int = int(token_id)
        if concurrency_manager is not None:
            image_inflight = int(
                await concurrency_manager.get_image_inflight(tid_int)
            )
            video_inflight = int(
                await concurrency_manager.get_video_inflight(tid_int)
            )
        image_inflight += max(0, int(lb_image_pending.get(tid_int, 0)))
        video_inflight += max(0, int(lb_video_pending.get(tid_int, 0)))
        total_image_inflight += image_inflight
        total_video_inflight += video_inflight

        TOKEN_ACTIVE.labels(token_id=token_id).set(1.0 if is_active else 0.0)
        TOKEN_AT_EXPIRES_TIMESTAMP.labels(token_id=token_id).set(
            _to_timestamp(at_expires)
        )
        TOKEN_EXPIRED.labels(token_id=token_id).set(1.0 if expired else 0.0)
        TOKEN_EXPIRING_SOON.labels(token_id=token_id).set(1.0 if expiring_soon else 0.0)
        TOKEN_MISSING_AT.labels(token_id=token_id).set(1.0 if not at_value else 0.0)
        TOKEN_BANNED.labels(token_id=token_id, reason=ban_reason).set(
            1.0 if (not is_active and ban_reason != "none") else 0.0
        )
        TOKEN_CREDITS.labels(token_id=token_id).set(float(credits))
        TOKEN_CREDITS_RESET_TIMESTAMP.labels(token_id=token_id).set(credits_reset_ts)
        TOKEN_ERROR_TOTAL.labels(token_id=token_id).set(float(error_count))
        TOKEN_TODAY_ERROR_TOTAL.labels(token_id=token_id).set(float(today_error_count))
        TOKEN_CONSECUTIVE_ERROR_TOTAL.labels(token_id=token_id).set(
            float(consecutive_error_count)
        )
        TOKEN_LAST_USED_TIMESTAMP.labels(token_id=token_id).set(last_used_at)
        TOKEN_LAST_ERROR_TIMESTAMP.labels(token_id=token_id).set(last_error_at)
        TOKEN_IMAGE_INFLIGHT.labels(token_id=token_id).set(float(image_inflight))
        TOKEN_VIDEO_INFLIGHT.labels(token_id=token_id).set(float(video_inflight))

    TOKENS_TOTAL.set(float(total_tokens))
    TOKENS_ACTIVE.set(float(active_tokens))
    TOKENS_INACTIVE.set(float(inactive_tokens))
    TOKENS_MISSING_AT.set(float(missing_at_tokens))
    TOKENS_EXPIRED.set(float(expired_tokens))
    TOKENS_EXPIRING_SOON.set(float(expiring_soon_tokens))
    TOKENS_BANNED_429.set(float(banned_429_tokens))
    TOKENS_CREDITS_TOTAL.set(float(total_credits))
    ACTIVE_TOKENS_CREDITS_TOTAL.set(float(active_total_credits))
    TOKENS_ERROR_TOTAL.set(float(total_errors))
    TOKENS_TODAY_ERROR_TOTAL.set(float(total_today_errors))
    IMAGE_INFLIGHT_TOTAL.set(float(total_image_inflight))
    VIDEO_INFLIGHT_TOTAL.set(float(total_video_inflight))

    dashboard_stats = await db.get_dashboard_stats()
    DASHBOARD_TOTAL_IMAGES.set(float(dashboard_stats.get("total_images") or 0))
    DASHBOARD_TOTAL_VIDEOS.set(float(dashboard_stats.get("total_videos") or 0))
    DASHBOARD_TOTAL_ERRORS.set(float(dashboard_stats.get("total_errors") or 0))
    DASHBOARD_TODAY_IMAGES.set(float(dashboard_stats.get("today_images") or 0))
    DASHBOARD_TODAY_VIDEOS.set(float(dashboard_stats.get("today_videos") or 0))
    DASHBOARD_TODAY_ERRORS.set(float(dashboard_stats.get("today_errors") or 0))

    remote_browser_base_url = (config.remote_browser_base_url or "").strip()
    remote_browser_configured = config.captcha_method == "remote_browser" and bool(
        remote_browser_base_url
    )
    REMOTE_BROWSER_CONFIGURED.set(1.0 if remote_browser_configured else 0.0)

    if remote_browser_configured:
        remote_browser_up, remote_browser_latency = await _probe_remote_browser_health(
            remote_browser_base_url
        )
        REMOTE_BROWSER_TARGET_UP.set(1.0 if remote_browser_up else 0.0)
        REMOTE_BROWSER_TARGET_LATENCY_SECONDS.set(float(remote_browser_latency))
    else:
        REMOTE_BROWSER_TARGET_UP.set(0.0)
        REMOTE_BROWSER_TARGET_LATENCY_SECONDS.set(0.0)

    TOKEN_MODEL_ROLLING_1H_SUCCESS.clear()
    TOKEN_MODEL_ROLLING_24H_SUCCESS.clear()
    TOKEN_MODEL_OBSERVED_24H_CEILING.clear()
    TOKEN_QUOTA_EVENTS_7D.clear()
    TOKEN_MODEL_COOLDOWN_REMAINING_SECONDS.clear()
    TOKEN_MODEL_WINDOW_USED.clear()
    TOKEN_MODEL_WINDOW_RESET_SECONDS.clear()
    TOKEN_HEALTH_SCORE.clear()
    TOKEN_PACING_GEAR.clear()

    active_cooldowns = (
        load_balancer.get_active_cooldowns_snapshot()
        if load_balancer is not None and hasattr(load_balancer, "get_active_cooldowns_snapshot")
        else []
    )
    runtime_health = (
        load_balancer.get_token_runtime_health_snapshot()
        if load_balancer is not None and hasattr(load_balancer, "get_token_runtime_health_snapshot")
        else {}
    )
    for tid_int, h_info in runtime_health.items():
        TOKEN_HEALTH_SCORE.labels(token_id=str(tid_int)).set(
            float(h_info.get("health_score", 1.0))
        )
        TOKEN_PACING_GEAR.labels(token_id=str(tid_int)).set(
            float(h_info.get("pacing_gear", 0))
        )
    for cd in active_cooldowns:
        TOKEN_MODEL_COOLDOWN_REMAINING_SECONDS.labels(
            token_id=str(cd.get("token_id") or ""),
            scope_key=str(cd.get("scope_key") or ""),
        ).set(float(cd.get("remaining_seconds") or 0))

    if hasattr(db, "get_quota_telemetry_summary"):
        try:
            quota_summary = await db.get_quota_telemetry_summary(
                active_cooldowns=active_cooldowns,
                token_runtime_health=runtime_health,
            )
            for row in quota_summary.get("per_account_models") or ():
                tid = str(row.get("token_id") or "")
                fam = str(row.get("model_family") or "")
                if not tid or not fam:
                    continue
                TOKEN_MODEL_ROLLING_1H_SUCCESS.labels(
                    token_id=tid, model_family=fam
                ).set(float(row.get("last_1h_ok") or 0))
                TOKEN_MODEL_ROLLING_24H_SUCCESS.labels(
                    token_id=tid, model_family=fam
                ).set(float(row.get("last_24h_ok") or 0))
                TOKEN_MODEL_WINDOW_USED.labels(
                    token_id=tid, model_family=fam
                ).set(float(row.get("window_used") or 0))
                TOKEN_MODEL_WINDOW_RESET_SECONDS.labels(
                    token_id=tid, model_family=fam
                ).set(float(row.get("window_reset_in_seconds") or 0))
                TOKEN_QUOTA_EVENTS_7D.labels(
                    token_id=tid, model_family=fam, event_type="quota"
                ).set(float(row.get("quota_hits_7d") or 0))
                TOKEN_QUOTA_EVENTS_7D.labels(
                    token_id=tid, model_family=fam, event_type="soft_throttle"
                ).set(float(row.get("soft_throttle_hits_7d") or 0))
                TOKEN_QUOTA_EVENTS_7D.labels(
                    token_id=tid, model_family=fam, event_type="risk"
                ).set(float(row.get("risk_hits_7d") or 0))
                ceiling = row.get("observed_24h_ceiling")
                if isinstance(ceiling, dict) and ceiling.get("median") is not None:
                    TOKEN_MODEL_OBSERVED_24H_CEILING.labels(
                        token_id=tid, model_family=fam
                    ).set(float(ceiling["median"]))
        except Exception:
            pass


async def render_main_metrics(
    db: Any,
    concurrency_manager: Optional[Any] = None,
    load_balancer: Optional[Any] = None,
) -> bytes:
    await update_main_runtime_metrics(
        db, concurrency_manager=concurrency_manager, load_balancer=load_balancer
    )
    return generate_latest(MAIN_REGISTRY)


async def build_public_health_snapshot(db: Any) -> dict[str, Any]:
    rows = await db.get_all_tokens_with_stats()
    now = datetime.now(timezone.utc)

    active_tokens = 0
    missing_at_tokens = 0
    expired_tokens = 0
    expiring_soon_tokens = 0
    banned_429_tokens = 0

    for row in rows:
        if bool(row.get("is_active")):
            active_tokens += 1
        if not str(row.get("at") or "").strip():
            missing_at_tokens += 1

        at_expires = _to_utc_datetime(row.get("at_expires"))
        if at_expires is not None:
            if at_expires <= now:
                expired_tokens += 1
            elif (at_expires - now).total_seconds() < 3600:
                expiring_soon_tokens += 1

        if (not bool(row.get("is_active"))) and str(
            row.get("ban_reason") or ""
        ).strip() == "429_rate_limit":
            banned_429_tokens += 1

    return {
        "backend_running": True,
        "has_active_tokens": active_tokens > 0,
        "total_tokens": len(rows),
        "active_tokens": active_tokens,
        "tokens_missing_at": missing_at_tokens,
        "tokens_expired": expired_tokens,
        "tokens_expiring_within_1h": expiring_soon_tokens,
        "banned_429_tokens": banned_429_tokens,
        "captcha_method": config.captcha_method,
        "remote_browser_configured": (
            config.captcha_method == "remote_browser"
            and bool((config.remote_browser_base_url or "").strip())
        ),
    }
