"""Generation handler for Flow2API"""

import asyncio
import base64
from collections import OrderedDict
import contextlib
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
import random
import re
import sys
import time
from types import SimpleNamespace
import weakref
from pathlib import Path
from typing import Optional, AsyncGenerator, List, Dict, Any, Tuple, Union, Iterable
try:
    import anyio
except ImportError:  # pragma: no cover - optional fallback outside Starlette runtime
    anyio = None
from ..core.logger import debug_logger
from ..core.memory_trim import (
    LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES,
    maybe_trim_process_memory,
)
from ..core.config import config
from ..core.monitoring import (
    record_generation_result,
    record_pool_exhausted,
    record_upload_cache,
)
from ..core.models import Task, RequestLog
from ..core.account_tiers import (
    PAYGATE_TIER_NOT_PAID,
    PAYGATE_TIER_ONE,
    PAYGATE_TIER_TIER1P5,
    get_paygate_tier_label,
    get_paygate_tier_rank,
    get_required_paygate_tier_for_model,
    normalize_user_paygate_tier,
    supports_model_for_tier,
)
from ..core.quota_models import (
    classify_request_media_type,
    estimate_model_credit_cost,
    get_official_daily_cap,
    normalize_quota_model_family,
    parse_upstream_reset_seconds,
)
from .file_cache import FileCache
from .egress_failover import is_proxy_transport_error, PROXY_TRANSPORT_ERROR_MARKERS
from .flow_client import TRANSPORT_FAULT_MARKERS
from .flow_current import ImageResultError, is_content_policy_error
from .flow_entities import extract_character_and_audio_refs
from .generation_queue import (
    GenerationDrainingError,
    GenerationQueueFullError,
    GenerationQueueManager,
    GenerationQueueTimeoutError,
)
from .token_manager import is_fatal_session_auth_error

NON_TOKEN_FAULT_MARKERS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            "failed to obtain recaptcha token",
            "recaptcha evaluation failed",
            "recaptcha 验证失败",
            "recaptcha 错误",
            "public_error_unusual_activity",
            "public_error_unusual_activity_too_much_traffic",
            "public_error_user_requests_throttled",
            "public_error_concurrent_limit_reached",
            "public_error_user_quota_reached",
            "public_error_per_model_daily_quota_reached",
            "public_error_per_model_daily_quota_reached_upgradeable",
            "public_error_daily_quota_reached",
            "public_error_insufficient_credits",
            "insufficient_credits",
            "not_enough_credits",
            "out_of_credits",
            "credits_exhausted",
            "credit_balance_insufficient",
            "error_insufficient_credits",
            "public_error_unsafe_generation",
            "public_error_prominent_people_filter_failed",
            "invalid_argument",
            "too much traffic",
            "error_no_slot_available",
            "打码服务资源不足",
            "打码服务资源阻塞",
            "browser captcha",
            "browser captcha queue wait timeout",
            "queue wait timeout",
            "yescaptcha",
            "flow2api_team",
            "capsolver",
            "captcharun",
            "twocaptcha",
            "2captcha",
            "capmonster",
            "ezcaptcha",
            "视频生成超时",
            "视频状态查询超时",
            "deprecated_model_key",
            "没有可用的token进行",
            *PROXY_TRANSPORT_ERROR_MARKERS,
            *TRANSPORT_FAULT_MARKERS,
        )
    )
)

# media_id -> (token_id, project_id) of completed videos. Extend must run on the same account and project
# as the source clip, otherwise Google returns NOT_FOUND (code=[5]) when projects or tokens rotate.
_VIDEO_MEDIA_ORIGINS: Dict[str, Tuple[Optional[int], str]] = {}
_VIDEO_MEDIA_ORIGINS_MAX = 5000

# Per-request response metadata propagated to _create_stream_chunk / _create_completion_response
_ACTIVE_RESPONSE_MODEL: ContextVar[str] = ContextVar(
    "flow2api_active_response_model", default="flow2api"
)
_ACTIVE_PROMPT_TOKENS: ContextVar[int] = ContextVar(
    "flow2api_active_prompt_tokens", default=0
)
_ACTIVE_VIDEO_JOB_CALLBACKS: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "flow2api_active_video_job_callbacks", default=None
)


def _normalize_video_aspect_ratio_override(
    raw_aspect: Optional[str], fallback: str
) -> str:
    """Normalize an explicit video aspect ratio override into a Flow enum."""
    raw = str(raw_aspect or "").strip().lower()
    if not raw:
        return fallback
    if raw in {
        "1:1",
        "square",
        "video_aspect_ratio_square",
        "image_aspect_ratio_square",
    }:
        return "VIDEO_ASPECT_RATIO_SQUARE"
    if raw in {
        "9:16",
        "portrait",
        "video_aspect_ratio_portrait",
        "image_aspect_ratio_portrait",
    }:
        return "VIDEO_ASPECT_RATIO_PORTRAIT"
    if raw in {
        "16:9",
        "landscape",
        "video_aspect_ratio_landscape",
        "image_aspect_ratio_landscape",
    }:
        return "VIDEO_ASPECT_RATIO_LANDSCAPE"
    return fallback

# L1 LRU cache + singleflight table for uploaded reference images:
# (token_id, project_id, image_sha256) -> (media_id, updated_at)
_UPLOADED_IMAGE_CACHE: "OrderedDict[Tuple[int, str, str], Tuple[str, float]]" = (
    OrderedDict()
)
_UPLOADED_IMAGE_CACHE_MAX = 4000
_UPLOADED_IMAGE_CACHE_DEFAULT_TTL_SECONDS = 86400
_UPLOADED_IMAGE_INFLIGHT: Dict[Tuple[int, str, str], asyncio.Future] = {}
_SINGLEFLIGHT_OWNER_CANCELLED = object()
_UPLOAD_COOKIE_PERSIST_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[int, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)
_CLEANUP_SHIELD_TIMEOUT_SECONDS = 5.0


def _shield_cancel_scope():
    if anyio is not None:
        return anyio.CancelScope(shield=True)
    return contextlib.nullcontext()


async def _run_shielded_cleanup(
    coro,
    timeout: Optional[float] = _CLEANUP_SHIELD_TIMEOUT_SECONDS,
):
    """Run async cleanup shielded from an active cancelled anyio.CancelScope."""
    with _shield_cancel_scope():
        if timeout is None:
            return await coro
        return await asyncio.wait_for(coro, timeout=timeout)


def _get_upload_cookie_persist_lock(token_id: int) -> asyncio.Lock:
    """Return a per-event-loop, per-token lock serializing rotated cookie CAS writes."""
    loop = asyncio.get_running_loop()
    loop_locks = _UPLOAD_COOKIE_PERSIST_LOCKS.get(loop)
    if loop_locks is None:
        loop_locks = {}
        _UPLOAD_COOKIE_PERSIST_LOCKS[loop] = loop_locks
    normalized_id = int(token_id)
    lock = loop_locks.get(normalized_id)
    if lock is None:
        lock = asyncio.Lock()
        loop_locks[normalized_id] = lock
    return lock


def evict_uploaded_image_cache_for_token(token_id: int) -> int:
    """Evict all L1 cached uploaded reference image entries belonging to token_id."""
    try:
        normalized_id = int(token_id)
    except (TypeError, ValueError):
        return 0
    stale_keys = [
        key for key in _UPLOADED_IMAGE_CACHE.keys() if key[0] == normalized_id
    ]
    for key in stale_keys:
        _UPLOADED_IMAGE_CACHE.pop(key, None)
    for loop_locks in list(_UPLOAD_COOKIE_PERSIST_LOCKS.values()):
        lock = loop_locks.get(normalized_id)
        if lock is not None and not lock.locked():
            loop_locks.pop(normalized_id, None)
    return len(stale_keys)


def evict_uploaded_image_cache_for_project(project_id: str) -> int:
    """Evict all L1 cached uploaded reference image entries belonging to project_id."""
    normalized_project_id = str(project_id or "").strip()
    if not normalized_project_id:
        return 0
    stale_keys = [
        key
        for key in _UPLOADED_IMAGE_CACHE.keys()
        if key[1] == normalized_project_id
    ]
    for key in stale_keys:
        _UPLOADED_IMAGE_CACHE.pop(key, None)
    return len(stale_keys)


_STALE_MEDIA_HTTP_EXCLUDE_RE = re.compile(r"\b(?:401|403|429)\b")
_STALE_MEDIA_GRPC_NOT_FOUND_RE = re.compile(r"code\s*=\s*\[\s*5(?:\b|,|\])")

_STALE_MEDIA_EXCLUDE_MARKERS: Tuple[str, ...] = (
    "unauthenticated",
    "unauthorized",
    "permission_denied",
    "permission denied",
    "invalid_credentials",
    "access token",
    "session expired",
    "cookie",
    "quota",
    "public_error_user_quota_reached",
    "public_error_unusual_activity",
    "resource_exhausted",
    "too much traffic",
    "rate limit",
    "credit",
    "insufficient",
    "recaptcha",
    "captcha",
    "yescaptcha",
    "capsolver",
    "captcharun",
    "twocaptcha",
    "2captcha",
    "capmonster",
    "ezcaptcha",
    "打码",
    "deprecated_model_key",
    "flow_sdk_required",
    "model_requirement_mismatch",
    "outcome_unknown",
    "submission_uncertain",
)


def _get_upload_cache_ttl_seconds() -> int:
    raw = os.environ.get("FLOW2API_UPLOAD_CACHE_TTL_SECONDS")
    if raw is None or not str(raw).strip():
        return _UPLOADED_IMAGE_CACHE_DEFAULT_TTL_SECONDS
    try:
        value = int(str(raw).strip())
    except ValueError:
        return _UPLOADED_IMAGE_CACHE_DEFAULT_TTL_SECONDS
    return max(0, value)


def _get_upload_concurrency() -> int:
    raw = os.environ.get("FLOW2API_UPLOAD_CONCURRENCY")
    if raw is not None and str(raw).strip():
        try:
            value = int(str(raw).strip())
        except ValueError:
            return 6
        return max(1, min(8, value))
    # Default 6 concurrent HTTP uploads per request (covers 5-6 reference image batches
    # in a single wave instead of stalling image #5 behind wave 1's 7-10s HTTP upload).
    # In browser warm-tab mode, flow_current.upload_image() releases the browser slot
    # right after the ~0.6s reCAPTCHA solve and _select_browser_id() serializes warm-tab
    # solves on the token's own slot, pipelining reCAPTCHA + parallel HTTP uploads.
    return 6


def _should_fallback_from_native_2k(exc: Exception) -> bool:
    """Return True only when a native 2K failure looks like an unsupported
    resolution/parameter error rather than WAF, quota, auth, captcha, or proxy errors."""
    if getattr(exc, "outcome_unknown", False) or getattr(
        exc, "submission_uncertain", False
    ):
        return False
    if is_content_policy_error(exc):
        return False
    if is_fatal_session_auth_error(exc):
        return False
    msg = str(exc or "").lower()
    if not msg:
        return False
    non_fallback_markers = (
        "unusual_activity",
        "too_much_traffic",
        "user_requests_throttled",
        "concurrent_limit",
        "per_model_daily_quota",
        "daily_quota_reached",
        "user_quota_reached",
        "quota",
        "recaptcha",
        "captcha",
        "connect tunnel failed",
        "curl: (56)",
        "proxy",
        "http 502",
        "response 502",
        "http 503",
        "response 503",
        "http 504",
        "response 504",
        "http 429",
        "code=429",
        "401",
        "unauthenticated",
        "unauthorized",
        "timed out",
        "timeout",
        "connection reset",
        "safety",
        "policy",
        "prohibited",
        "prominent_people",
        "blocked",
    )
    if any(marker in msg for marker in non_fallback_markers):
        return False
    fallback_markers = (
        "invalid_argument",
        "invalid argument",
        "unimplemented",
        "code=3",
        "code=[3]",
        "code=12",
        "code=[12]",
        "unsupported",
        "resolution",
        "image_size",
        "imagesize",
        "2k",
    )
    return any(marker in msg for marker in fallback_markers)


def _is_stale_uploaded_media_error(exc: Exception) -> bool:
    """Return True when generation failed because a cached uploaded media_id is missing/invalid."""
    if exc is None:
        return False
    if getattr(exc, "outcome_unknown", False) or getattr(
        exc, "submission_uncertain", False
    ):
        return False
    if is_content_policy_error(exc):
        return False
    if is_fatal_session_auth_error(exc):
        return False

    text = str(exc or "").strip().lower()
    if not text:
        return False
    if any(
        marker in text for marker in _STALE_MEDIA_EXCLUDE_MARKERS
    ) or _STALE_MEDIA_HTTP_EXCLUDE_RE.search(text):
        return False

    if "media not found" in text:
        return True
    if "not_found" in text or _STALE_MEDIA_GRPC_NOT_FOUND_RE.search(text):
        return True
    if "invalid_argument" in text and any(
        token in text for token in ("media", "image", "reference", "asset")
    ):
        return True
    return False


def _video_poll_attempt_budget(
    timeout_seconds: float,
    poll_interval: float,
    *,
    upsample: bool = False,
) -> int:
    interval = max(0.1, float(poll_interval or 0))
    timeout = max(interval, float(timeout_seconds or 0))
    attempts = max(1, math.ceil(timeout / interval))
    return attempts * (3 if upsample else 1)


# 账号配额耗尽/风控时，单个请求最多尝试的账号数（含首个账号）
MAX_TOKEN_FAILOVER_ATTEMPTS = 6
# 其中因风控 (UNUSUAL_ACTIVITY) 失败的账号数上限：每次风控要耗费两轮打码，
# 而配额耗尽的账号会立即失败，不占用这部分额度
MAX_RISK_FAILOVER_ATTEMPTS = 3
# 提交前发生的代理/传输异常或浏览器打码队列等待超时的最大安全重试次数
MAX_TRANSPORT_FAILOVER_ATTEMPTS = 2
CAPTCHA_QUEUE_RETRY_BACKOFF_MIN_SECONDS = 0.5
CAPTCHA_QUEUE_RETRY_BACKOFF_MAX_SECONDS = 1.0


# Model configuration
MODEL_CONFIG = {
    # 图片生成 - GEM_PIX_2 (Gemini 3.0 Pro)
    "gemini-3.0-pro-image-landscape": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    },
    "gemini-3.0-pro-image-portrait": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
    },
    "gemini-3.0-pro-image-square": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
    },
    "gemini-3.0-pro-image-four-three": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
    },
    "gemini-3.0-pro-image-three-four": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
    },
    # 图片生成 - GEM_PIX_2 (Gemini 3.0 Pro) 2K 放大版
    "gemini-3.0-pro-image-landscape-2k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.0-pro-image-portrait-2k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.0-pro-image-square-2k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.0-pro-image-four-three-2k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.0-pro-image-three-four-2k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    # 图片生成 - GEM_PIX_2 (Gemini 3.0 Pro) 4K 放大版
    "gemini-3.0-pro-image-landscape-4k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.0-pro-image-portrait-4k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.0-pro-image-square-4k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.0-pro-image-four-three-4k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.0-pro-image-three-four-4k": {
        "type": "image",
        "model_name": "GEM_PIX_2",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    # 图片生成 - BELUGA (Nano Banana 2.1)
    "gemini-3.1-flash-image-landscape": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    },
    "gemini-3.1-flash-image-portrait": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
    },
    "gemini-3.1-flash-image-square": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
    },
    "gemini-3.1-flash-image-four-three": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
    },
    "gemini-3.1-flash-image-three-four": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
    },
    "gemini-3.1-flash-image-landscape-2k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.1-flash-image-portrait-2k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.1-flash-image-square-2k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.1-flash-image-four-three-2k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.1-flash-image-three-four-2k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
    },
    "gemini-3.1-flash-image-landscape-4k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.1-flash-image-portrait-4k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.1-flash-image-square-4k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.1-flash-image-four-three-4k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    "gemini-3.1-flash-image-three-four-4k": {
        "type": "image",
        "model_name": "BELUGA",
        "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
        "upsample": "UPSAMPLE_IMAGE_RESOLUTION_4K",
    },
    # ========== 文生视频 (T2V - Text to Video) ==========
    # 不支持上传图片，只使用文本提示词生成
    # veo_3_1_t2v_fast_portrait (竖屏)
    # 上游模型名: veo_3_1_t2v_fast_portrait
    "veo_3_1_t2v_fast_portrait": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    # veo_3_1_t2v_fast_landscape (横屏)
    # 上游模型名: veo_3_1_t2v_fast
    "veo_3_1_t2v_fast_landscape": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    # veo_3_1_t2v_fast_ultra (横竖屏)
    "veo_3_1_t2v_fast_portrait_ultra": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    "veo_3_1_t2v_fast_ultra": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    # veo_3_1_t2v_fast_ultra_relaxed (横竖屏)
    "veo_3_1_t2v_fast_portrait_ultra_relaxed": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait_ultra_relaxed",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    "veo_3_1_t2v_fast_ultra_relaxed": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_ultra_relaxed",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    # veo_3_1_t2v (横竖屏)
    "veo_3_1_t2v_portrait": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    "veo_3_1_t2v_landscape": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "use_v2_model_config": True,
    },
    # veo_3_1_t2v_lite（横竖屏）
    "veo_3_1_t2v_lite_portrait": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_lite",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
    },
    "veo_3_1_t2v_lite_landscape": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_lite",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
    },
    # ========== 首尾帧模型 (I2V - Image to Video) ==========
    # 支持1-2张图片：1张作为首帧，2张作为首尾帧
    # veo_3_1_i2v_s_fast_fl (需要新增横竖屏)
    "veo_3_1_i2v_s_fast_portrait_fl": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_portrait_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    "veo_3_1_i2v_s_fast_fl": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    # veo_3_1_i2v_s_fast_ultra (横竖屏)
    "veo_3_1_i2v_s_fast_portrait_ultra_fl": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_portrait_ultra_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    "veo_3_1_i2v_s_fast_ultra_fl": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_ultra_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    # veo_3_1_i2v_s_fast_ultra_relaxed (需要新增横竖屏)
    "veo_3_1_i2v_s_fast_portrait_ultra_relaxed": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_portrait_ultra_relaxed",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    "veo_3_1_i2v_s_fast_ultra_relaxed": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_ultra_relaxed",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    # veo_3_1_i2v_s (需要新增横竖屏)
    "veo_3_1_i2v_s_portrait": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    "veo_3_1_i2v_s_landscape": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
    },
    # veo_3_1_i2v_lite（横竖屏，仅首帧）
    "veo_3_1_i2v_lite_portrait": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_lite",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 1,
        "max_images": 1,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
    },
    "veo_3_1_i2v_lite_landscape": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_lite",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 1,
        "max_images": 1,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
    },
    # veo_3_1_interpolation_lite（横竖屏，首尾帧）
    "veo_3_1_interpolation_lite_portrait": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_interpolation_lite",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 2,
        "max_images": 2,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
    },
    "veo_3_1_interpolation_lite_landscape": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_interpolation_lite",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 2,
        "max_images": 2,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
    },
    # ========== 多图生成 (R2V - Reference Images to Video) ==========
    # 当前上游协议最多支持 3 张参考图
    # veo_3_1_r2v_fast (横竖屏)
    "veo_3_1_r2v_fast_portrait": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_portrait",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
    },
    "veo_3_1_r2v_fast": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_landscape",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
    },
    # veo_3_1_r2v_fast_ultra (横竖屏)
    "veo_3_1_r2v_fast_portrait_ultra": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_portrait_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
    },
    "veo_3_1_r2v_fast_ultra": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_landscape_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
    },
    # veo_3_1_r2v_fast_ultra_relaxed (横竖屏)
    "veo_3_1_r2v_fast_portrait_ultra_relaxed": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_portrait_ultra_relaxed",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
    },
    "veo_3_1_r2v_fast_ultra_relaxed": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_landscape_ultra_relaxed",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
    },
    # ========== 视频放大 (Video Upsampler) ==========
    # 仅 3.1 支持，需要先生成视频后再放大，可能需要 30 分钟
    # T2V 4K 放大版
    "veo_3_1_t2v_fast_portrait_4k": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    "veo_3_1_t2v_fast_4k": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    "veo_3_1_t2v_fast_portrait_ultra_4k": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    "veo_3_1_t2v_fast_ultra_4k": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    # T2V 1080P 放大版
    "veo_3_1_t2v_fast_portrait_1080p": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    "veo_3_1_t2v_fast_1080p": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    "veo_3_1_t2v_fast_portrait_ultra_1080p": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_portrait_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    "veo_3_1_t2v_fast_ultra_1080p": {
        "type": "video",
        "video_type": "t2v",
        "model_key": "veo_3_1_t2v_fast_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    # I2V 4K 放大版
    "veo_3_1_i2v_s_fast_portrait_ultra_fl_4k": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_portrait_ultra_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    "veo_3_1_i2v_s_fast_ultra_fl_4k": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_ultra_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    # I2V 1080P 放大版
    "veo_3_1_i2v_s_fast_portrait_ultra_fl_1080p": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_portrait_ultra_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    "veo_3_1_i2v_s_fast_ultra_fl_1080p": {
        "type": "video",
        "video_type": "i2v",
        "model_key": "veo_3_1_i2v_s_fast_ultra_fl",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 1,
        "max_images": 2,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    # R2V 4K 放大版
    "veo_3_1_r2v_fast_portrait_ultra_4k": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_portrait_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    "veo_3_1_r2v_fast_ultra_4k": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_landscape_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_4K",
            "model_key": "veo_3_1_upsampler_4k",
        },
    },
    # R2V 1080P 放大版
    "veo_3_1_r2v_fast_portrait_ultra_1080p": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_portrait_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    "veo_3_1_r2v_fast_ultra_1080p": {
        "type": "video",
        "video_type": "r2v",
        "model_key": "veo_3_1_r2v_fast_landscape_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 0,
        "max_images": 3,
        "upsample": {
            "resolution": "VIDEO_RESOLUTION_1080P",
            "model_key": "veo_3_1_upsampler_1080p",
        },
    },
    # ========== 视频续写 (Extend - Video Continuation) ==========
    # 基于已生成的视频续写7秒，最多续写20次（最长148秒）
    # 需要提供源视频的 mediaGenerationId
    # VEO 3.1 Extend (横竖屏)
    "veo_3_1_extend_portrait": {
        "type": "video",
        "video_type": "extend",
        "model_key": "veo_3_1_extend_fast_portrait_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": False,
        "requires_video_id": True,
    },
    "veo_3_1_extend": {
        "type": "video",
        "video_type": "extend",
        "model_key": "veo_3_1_extend_fast_ultra",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": False,
        "requires_video_id": True,
    },
    # ========== Gemini Omni Flash ==========
    # 2026-11-08 实测上游真实请求：
    # - 纯文本 -> YhhmEf, videoModelKey=macaron_cookie_t2v_8s
    # - 参考图 -> MZZa6b, videoModelKey=macaron_cookie_r2v_8s
    # - 上一代 Omni 1.1 (abra) 上游已标记 "Leaving Dec 5"，2026-12-05 下线
    "omni": {
        "type": "video",
        "video_type": "omni",
        "model_key": "macaron_cookie_t2v_8s",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        "supports_images": True,
        "min_images": 0,
        "max_images": 5,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
        "reference_model_key": "macaron_cookie_r2v_8s",
        "reference_duration": 8,
        "reference_model_display_name": "Omni 1.2 Flash",
    },
    "omni_portrait": {
        "type": "video",
        "video_type": "omni",
        "model_key": "macaron_cookie_t2v_8s",
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "supports_images": True,
        "min_images": 0,
        "max_images": 5,
        "use_v2_model_config": True,
        "allow_tier_upgrade": False,
        "reference_model_key": "macaron_cookie_r2v_8s",
        "reference_duration": 8,
        "reference_model_display_name": "Omni 1.2 Flash",
    },
}


def _make_t2v_config(
    model_key: str,
    aspect_ratio: str,
    *,
    use_v2_model_config: bool = False,
    allow_tier_upgrade: bool = True,
    upsample: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "type": "video",
        "video_type": "t2v",
        "model_key": model_key,
        "aspect_ratio": aspect_ratio,
        "supports_images": False,
    }
    if use_v2_model_config:
        cfg["use_v2_model_config"] = True
    if not allow_tier_upgrade:
        cfg["allow_tier_upgrade"] = False
    if upsample:
        cfg["upsample"] = upsample
    return cfg


def _make_i2v_config(
    model_key: str,
    aspect_ratio: str,
    *,
    min_images: int = 1,
    max_images: int = 2,
    use_v2_model_config: bool = False,
    allow_tier_upgrade: bool = True,
    upsample: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "type": "video",
        "video_type": "i2v",
        "model_key": model_key,
        "aspect_ratio": aspect_ratio,
        "supports_images": True,
        "min_images": min_images,
        "max_images": max_images,
    }
    if use_v2_model_config:
        cfg["use_v2_model_config"] = True
    if not allow_tier_upgrade:
        cfg["allow_tier_upgrade"] = False
    if upsample:
        cfg["upsample"] = upsample
    return cfg


def _apply_veo_3_1_model_updates():
    """Keep the public aliases aligned with the current Veo 3.1 model families."""
    landscape = "VIDEO_ASPECT_RATIO_LANDSCAPE"
    portrait = "VIDEO_ASPECT_RATIO_PORTRAIT"

    def add_alias(alias: str, target: str):
        MODEL_CONFIG[alias] = dict(MODEL_CONFIG[target])

    def add_default_duration_aliases(
        base_alias: str,
        landscape_target: str,
        portrait_target: str,
        *,
        fl_suffix: bool = False,
    ):
        if fl_suffix:
            add_alias(f"{base_alias}_8s_fl", landscape_target)
            add_alias(f"{base_alias}_portrait_8s_fl", portrait_target)
            add_alias(f"{base_alias}_landscape_8s_fl", landscape_target)
            return

        add_alias(f"{base_alias}_8s", landscape_target)
        add_alias(f"{base_alias}_portrait_8s", portrait_target)
        add_alias(f"{base_alias}_landscape_8s", landscape_target)

    def add_default_duration_upsample_aliases(
        base_alias: str,
        resolution_name: str,
        landscape_target: str,
        portrait_target: str,
    ):
        add_alias(f"{base_alias}_8s_{resolution_name}", landscape_target)
        add_alias(f"{base_alias}_portrait_8s_{resolution_name}", portrait_target)
        add_alias(f"{base_alias}_landscape_8s_{resolution_name}", landscape_target)

    # Non-fast/non-lite Veo 3.1 aliases must call Quality upstream keys.
    MODEL_CONFIG["veo_3_1_t2v_landscape"].update({"model_key": "veo_3_1_t2v"})
    MODEL_CONFIG["veo_3_1_t2v_portrait"].update({"model_key": "veo_3_1_t2v_portrait"})
    MODEL_CONFIG["veo_3_1_i2v_s_landscape"].update({"model_key": "veo_3_1_i2v_s_fl"})
    MODEL_CONFIG["veo_3_1_i2v_s_portrait"].update(
        {"model_key": "veo_3_1_i2v_s_portrait_fl"}
    )
    MODEL_CONFIG["veo_3_1_extend"].update({"model_key": "veo_3_1_extend_landscape"})
    MODEL_CONFIG["veo_3_1_extend_portrait"].update(
        {"model_key": "veo_3_1_extend_portrait"}
    )

    for seconds in (4, 6):
        suffix = f"{seconds}s"

        # T2V duration variants.
        MODEL_CONFIG[f"veo_3_1_t2v_fast_{suffix}"] = _make_t2v_config(
            f"veo_3_1_t2v_fast_{suffix}", landscape
        )
        MODEL_CONFIG[f"veo_3_1_t2v_fast_portrait_{suffix}"] = _make_t2v_config(
            f"veo_3_1_t2v_fast_{suffix}", portrait
        )
        MODEL_CONFIG[f"veo_3_1_t2v_lite_{suffix}_landscape"] = _make_t2v_config(
            f"veo_3_1_t2v_lite_{suffix}",
            landscape,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
        )
        MODEL_CONFIG[f"veo_3_1_t2v_lite_{suffix}_portrait"] = _make_t2v_config(
            f"veo_3_1_t2v_lite_{suffix}",
            portrait,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
        )
        MODEL_CONFIG[f"veo_3_1_t2v_{suffix}"] = _make_t2v_config(
            f"veo_3_1_t2v_quality_{suffix}", landscape
        )
        MODEL_CONFIG[f"veo_3_1_t2v_portrait_{suffix}"] = _make_t2v_config(
            f"veo_3_1_t2v_quality_{suffix}", portrait
        )

        # I2V duration variants. FL keys are used for 2 images; the single-image path strips "_fl".
        MODEL_CONFIG[f"veo_3_1_i2v_s_fast_{suffix}_fl"] = _make_i2v_config(
            f"veo_3_1_i2v_s_fast_{suffix}_fl", landscape
        )
        MODEL_CONFIG[f"veo_3_1_i2v_s_fast_portrait_{suffix}_fl"] = _make_i2v_config(
            f"veo_3_1_i2v_s_fast_{suffix}_fl", portrait
        )
        MODEL_CONFIG[f"veo_3_1_i2v_lite_{suffix}_landscape"] = _make_i2v_config(
            f"veo_3_1_i2v_s_lite_{suffix}",
            landscape,
            min_images=1,
            max_images=1,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
        )
        MODEL_CONFIG[f"veo_3_1_i2v_lite_{suffix}_portrait"] = _make_i2v_config(
            f"veo_3_1_i2v_s_lite_{suffix}",
            portrait,
            min_images=1,
            max_images=1,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
        )
        MODEL_CONFIG[f"veo_3_1_interpolation_lite_{suffix}_landscape"] = (
            _make_i2v_config(
            f"veo_3_1_i2v_s_lite_{suffix}_fl",
            landscape,
            min_images=2,
            max_images=2,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
        )
        )
        MODEL_CONFIG[f"veo_3_1_interpolation_lite_{suffix}_portrait"] = (
            _make_i2v_config(
            f"veo_3_1_i2v_s_lite_{suffix}_fl",
            portrait,
            min_images=2,
            max_images=2,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
        )
        )
        MODEL_CONFIG[f"veo_3_1_i2v_s_{suffix}"] = _make_i2v_config(
            f"veo_3_1_i2v_s_quality_{suffix}_fl", landscape
        )
        MODEL_CONFIG[f"veo_3_1_i2v_s_portrait_{suffix}"] = _make_i2v_config(
            f"veo_3_1_i2v_s_quality_{suffix}_fl", portrait
        )

        for resolution_name, resolution, upsampler_model_key in (
            ("4k", "VIDEO_RESOLUTION_4K", "veo_3_1_upsampler_4k"),
            ("1080p", "VIDEO_RESOLUTION_1080P", "veo_3_1_upsampler_1080p"),
        ):
            upsample = {"resolution": resolution, "model_key": upsampler_model_key}
            MODEL_CONFIG[f"veo_3_1_t2v_{suffix}_{resolution_name}"] = _make_t2v_config(
                f"veo_3_1_t2v_quality_{suffix}", landscape, upsample=upsample
            )
            MODEL_CONFIG[f"veo_3_1_t2v_portrait_{suffix}_{resolution_name}"] = (
                _make_t2v_config(
                f"veo_3_1_t2v_quality_{suffix}", portrait, upsample=upsample
            )
            )
            MODEL_CONFIG[f"veo_3_1_i2v_s_{suffix}_{resolution_name}"] = (
                _make_i2v_config(
                f"veo_3_1_i2v_s_quality_{suffix}_fl", landscape, upsample=upsample
            )
            )
            MODEL_CONFIG[f"veo_3_1_i2v_s_portrait_{suffix}_{resolution_name}"] = (
                _make_i2v_config(
                f"veo_3_1_i2v_s_quality_{suffix}_fl", portrait, upsample=upsample
            )
            )

    for resolution_name, resolution, upsampler_model_key in (
        ("4k", "VIDEO_RESOLUTION_4K", "veo_3_1_upsampler_4k"),
        ("1080p", "VIDEO_RESOLUTION_1080P", "veo_3_1_upsampler_1080p"),
    ):
        upsample = {"resolution": resolution, "model_key": upsampler_model_key}
        MODEL_CONFIG[f"veo_3_1_t2v_{resolution_name}"] = _make_t2v_config(
            "veo_3_1_t2v", landscape, upsample=upsample
        )
        MODEL_CONFIG[f"veo_3_1_t2v_portrait_{resolution_name}"] = _make_t2v_config(
            "veo_3_1_t2v_portrait", portrait, upsample=upsample
        )
        MODEL_CONFIG[f"veo_3_1_i2v_s_{resolution_name}"] = _make_i2v_config(
            "veo_3_1_i2v_s_fl", landscape, upsample=upsample
        )
        MODEL_CONFIG[f"veo_3_1_i2v_s_portrait_{resolution_name}"] = _make_i2v_config(
            "veo_3_1_i2v_s_portrait_fl", portrait, upsample=upsample
        )

    for seconds in (4, 6):
        suffix = f"{seconds}s"

        # Explicit landscape names for /v1/models; short landscape names remain compatible.
        add_alias(f"veo_3_1_t2v_fast_landscape_{suffix}", f"veo_3_1_t2v_fast_{suffix}")
        add_alias(f"veo_3_1_t2v_landscape_{suffix}", f"veo_3_1_t2v_{suffix}")
        add_alias(
            f"veo_3_1_i2v_s_fast_landscape_{suffix}_fl",
            f"veo_3_1_i2v_s_fast_{suffix}_fl",
        )
        add_alias(f"veo_3_1_i2v_s_landscape_{suffix}", f"veo_3_1_i2v_s_{suffix}")

        add_alias(
            f"veo_3_1_t2v_lite_landscape_{suffix}",
            f"veo_3_1_t2v_lite_{suffix}_landscape",
        )
        add_alias(
            f"veo_3_1_t2v_lite_portrait_{suffix}", f"veo_3_1_t2v_lite_{suffix}_portrait"
        )
        add_alias(
            f"veo_3_1_i2v_lite_landscape_{suffix}",
            f"veo_3_1_i2v_lite_{suffix}_landscape",
        )
        add_alias(
            f"veo_3_1_i2v_lite_portrait_{suffix}", f"veo_3_1_i2v_lite_{suffix}_portrait"
        )
        add_alias(
            f"veo_3_1_interpolation_lite_landscape_{suffix}",
            f"veo_3_1_interpolation_lite_{suffix}_landscape",
        )
        add_alias(
            f"veo_3_1_interpolation_lite_portrait_{suffix}",
            f"veo_3_1_interpolation_lite_{suffix}_portrait",
        )

        for resolution_name in ("4k", "1080p"):
            add_alias(
                f"veo_3_1_t2v_landscape_{suffix}_{resolution_name}",
                f"veo_3_1_t2v_{suffix}_{resolution_name}",
            )
            add_alias(
                f"veo_3_1_i2v_s_landscape_{suffix}_{resolution_name}",
                f"veo_3_1_i2v_s_{suffix}_{resolution_name}",
            )

    for resolution_name in ("4k", "1080p"):
        add_alias(
            f"veo_3_1_t2v_landscape_{resolution_name}", f"veo_3_1_t2v_{resolution_name}"
        )
        add_alias(
            f"veo_3_1_i2v_s_landscape_{resolution_name}",
            f"veo_3_1_i2v_s_{resolution_name}",
        )

    add_alias("veo_3_1_r2v_fast_landscape", "veo_3_1_r2v_fast")
    add_alias("veo_3_1_r2v_fast_landscape_ultra", "veo_3_1_r2v_fast_ultra")
    add_alias(
        "veo_3_1_r2v_fast_landscape_ultra_relaxed", "veo_3_1_r2v_fast_ultra_relaxed"
    )
    add_alias("veo_3_1_r2v_fast_landscape_ultra_4k", "veo_3_1_r2v_fast_ultra_4k")
    add_alias("veo_3_1_r2v_fast_landscape_ultra_1080p", "veo_3_1_r2v_fast_ultra_1080p")

    add_default_duration_aliases(
        "veo_3_1_t2v_fast",
        "veo_3_1_t2v_fast_landscape",
        "veo_3_1_t2v_fast_portrait",
    )
    add_default_duration_aliases(
        "veo_3_1_t2v",
        "veo_3_1_t2v_landscape",
        "veo_3_1_t2v_portrait",
    )
    add_default_duration_aliases(
        "veo_3_1_i2v_s_fast",
        "veo_3_1_i2v_s_fast_fl",
        "veo_3_1_i2v_s_fast_portrait_fl",
        fl_suffix=True,
    )
    add_default_duration_aliases(
        "veo_3_1_i2v_s",
        "veo_3_1_i2v_s_landscape",
        "veo_3_1_i2v_s_portrait",
    )
    add_default_duration_aliases(
        "veo_3_1_r2v_fast",
        "veo_3_1_r2v_fast",
        "veo_3_1_r2v_fast_portrait",
    )
    add_alias("veo_3_1_r2v_fast_ultra_8s", "veo_3_1_r2v_fast_ultra")
    add_alias("veo_3_1_r2v_fast_portrait_ultra_8s", "veo_3_1_r2v_fast_portrait_ultra")
    add_alias("veo_3_1_r2v_fast_landscape_ultra_8s", "veo_3_1_r2v_fast_ultra")
    add_alias(
        "veo_3_1_r2v_fast_ultra_relaxed_8s",
        "veo_3_1_r2v_fast_ultra_relaxed",
    )
    add_alias(
        "veo_3_1_r2v_fast_portrait_ultra_relaxed_8s",
        "veo_3_1_r2v_fast_portrait_ultra_relaxed",
    )
    add_alias(
        "veo_3_1_r2v_fast_landscape_ultra_relaxed_8s",
        "veo_3_1_r2v_fast_ultra_relaxed",
    )

    add_alias("veo_3_1_t2v_lite_8s_landscape", "veo_3_1_t2v_lite_landscape")
    add_alias("veo_3_1_t2v_lite_8s_portrait", "veo_3_1_t2v_lite_portrait")
    add_alias("veo_3_1_t2v_lite_landscape_8s", "veo_3_1_t2v_lite_landscape")
    add_alias("veo_3_1_t2v_lite_portrait_8s", "veo_3_1_t2v_lite_portrait")
    add_alias("veo_3_1_i2v_lite_8s_landscape", "veo_3_1_i2v_lite_landscape")
    add_alias("veo_3_1_i2v_lite_8s_portrait", "veo_3_1_i2v_lite_portrait")
    add_alias("veo_3_1_i2v_lite_landscape_8s", "veo_3_1_i2v_lite_landscape")
    add_alias("veo_3_1_i2v_lite_portrait_8s", "veo_3_1_i2v_lite_portrait")
    add_alias(
        "veo_3_1_interpolation_lite_8s_landscape",
        "veo_3_1_interpolation_lite_landscape",
    )
    add_alias(
        "veo_3_1_interpolation_lite_8s_portrait",
        "veo_3_1_interpolation_lite_portrait",
    )
    add_alias(
        "veo_3_1_interpolation_lite_landscape_8s",
        "veo_3_1_interpolation_lite_landscape",
    )
    add_alias(
        "veo_3_1_interpolation_lite_portrait_8s",
        "veo_3_1_interpolation_lite_portrait",
    )

    for resolution_name in ("4k", "1080p"):
        add_default_duration_upsample_aliases(
            "veo_3_1_t2v",
            resolution_name,
            f"veo_3_1_t2v_{resolution_name}",
            f"veo_3_1_t2v_portrait_{resolution_name}",
        )
        add_default_duration_upsample_aliases(
            "veo_3_1_i2v_s",
            resolution_name,
            f"veo_3_1_i2v_s_{resolution_name}",
            f"veo_3_1_i2v_s_portrait_{resolution_name}",
        )


_apply_veo_3_1_model_updates()


def _apply_current_flow_model_catalog():
    """Expose the current Flow model families while retaining hidden legacy aliases."""
    landscape = "VIDEO_ASPECT_RATIO_LANDSCAPE"
    portrait = "VIDEO_ASPECT_RATIO_PORTRAIT"

    for config_entry in MODEL_CONFIG.values():
        config_entry["listed"] = False

    def register(
        model_id: str,
        config_entry: Dict[str, Any],
        display_name: str,
        *,
        listed: bool = False,
    ):
        config_entry = dict(config_entry)
        config_entry["listed"] = listed
        config_entry["display_name"] = display_name
        MODEL_CONFIG[model_id] = config_entry

    IMAGE_ASPECT_CONFIGS = (
        ("landscape", "IMAGE_ASPECT_RATIO_LANDSCAPE"),
        ("portrait", "IMAGE_ASPECT_RATIO_PORTRAIT"),
        ("square", "IMAGE_ASPECT_RATIO_SQUARE"),
        ("four-three", "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE"),
        ("three-four", "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR"),
        ("two-three", "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE"),
        ("three-two", "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO"),
        ("four-five", "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE"),
        ("five-four", "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR"),
        ("ultrawide", "IMAGE_ASPECT_RATIO_ULTRAWIDE"),
        ("one-four", "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_FOUR"),
        ("four-one", "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_ONE"),
        ("one-eight", "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_EIGHT"),
        ("eight-one", "IMAGE_ASPECT_RATIO_LANDSCAPE_EIGHT_ONE"),
    )
    IMAGE_SIZE_CONFIGS = (
        ("", None),
        ("-2k", "UPSAMPLE_IMAGE_RESOLUTION_2K"),
        ("-4k", "UPSAMPLE_IMAGE_RESOLUTION_4K"),
        ("-8k", "UPSAMPLE_IMAGE_RESOLUTION_E"),
    )

    _IMAGE_UPSAMPLE_MODEL_KEY_MAP = {
        "UPSAMPLE_IMAGE_RESOLUTION_2K": "GEM_PIX_2_UPSAMPLE_2K",
        "UPSAMPLE_IMAGE_RESOLUTION_4K": "GEM_PIX_2_UPSAMPLE_4K",
        "UPSAMPLE_IMAGE_RESOLUTION_E": "UPSAMPLER_E",
    }

    def _register_image_family(
        prefix: str,
        upstream_model: str,
        display_name: str,
        *,
        is_listed: bool,
        thinking_level: Optional[str] = None,
        native_2k: bool = False,
        sunset_date: Optional[str] = None,
        replacement: Optional[str] = None,
    ) -> None:
        for aspect_suffix, aspect_enum in IMAGE_ASPECT_CONFIGS:
            for size_suffix, upsample_enum in IMAGE_SIZE_CONFIGS:
                entry: Dict[str, Any] = {
                    "type": "image",
                    "model_name": upstream_model,
                    "aspect_ratio": aspect_enum,
                    "listed": is_listed,
                    "display_name": display_name,
                }
                if upsample_enum:
                    entry["upsample"] = upsample_enum
                    up_model_key = _IMAGE_UPSAMPLE_MODEL_KEY_MAP.get(upsample_enum)
                    if up_model_key:
                        entry["upsample_model_key"] = up_model_key
                if thinking_level is not None:
                    entry["thinking_level"] = thinking_level
                if native_2k:
                    entry["native_2k"] = True
                if sunset_date:
                    entry["sunset_date"] = sunset_date
                if replacement:
                    entry["replacement"] = replacement
                MODEL_CONFIG[f"{prefix}-{aspect_suffix}{size_suffix}"] = entry

    _register_image_family(
        "gemini-3.0-pro-image",
        "GEM_PIX_2",
        "Nano Banana Pro",
        is_listed=False,
        sunset_date="2026-12-22",
        replacement="nano-banana-3",
    )
    _register_image_family(
        "gemini-3.1-flash-image",
        "BELUGA",
        "Nano Banana 2.1",
        is_listed=False,
    )
    _register_image_family(
        "gemini-3.1-flash-lite-image",
        "HARBOR_SEAL",
        "Nano Banana 2 Lite",
        is_listed=False,
    )
    _register_image_family(
        "gemini-3.1-flash-image-thinking-low",
        "BELUGA_THINKING_MED",
        "Nano Banana 3 Thinking (Low)",
        is_listed=False,
        thinking_level="low",
        native_2k=True,
    )
    _register_image_family(
        "gemini-3.1-flash-image-thinking-medium",
        "BELUGA_THINKING_MED",
        "Nano Banana 3 Thinking (Medium)",
        is_listed=False,
        thinking_level="medium",
        native_2k=True,
    )
    _register_image_family(
        "gemini-3.1-flash-image-thinking-high",
        "BELUGA_THINKING_MED",
        "Nano Banana 3 Thinking (High)",
        is_listed=False,
        thinking_level="high",
        native_2k=True,
    )

    register(
        "nano-banana-3",
        {
            "type": "image",
            "model_name": "BELUGA_THINKING_MED",
            "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
            "thinking_level": "medium",
            "native_2k": True,
        },
        "Nano Banana 3",
        listed=True,
    )
    register(
        "gemini-3.1-flash-image",
        {
            "type": "image",
            "model_name": "BELUGA",
            "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
        },
        "Nano Banana 2.1",
        listed=True,
    )
    register(
        "gemini-3.1-flash-lite-image",
        {
            "type": "image",
            "model_name": "HARBOR_SEAL",
            "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
        },
        "Nano Banana 2 Lite",
        listed=True,
    )
    register(
        "gemini-3.0-pro-image",
        {
            "type": "image",
            "model_name": "GEM_PIX_2",
            "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
            "sunset_date": "2026-12-22",
            "replacement": "nano-banana-3",
        },
        "Nano Banana Pro (Sunset 2026-12-22 -> nano-banana-3)",
        listed=True,
    )
    register(
        "gemini-flow-svg",
        {"type": "svg", "model_name": "FLOW_SVG"},
        "Flow Layered SVG",
        listed=True,
    )
    register(
        "gemini-flow-layers",
        {"type": "layers", "model_name": "FLOW_LAYERS"},
        "Flow Image to Layers",
        listed=True,
    )
    register(
        "gemini-flow-segments",
        {"type": "segments", "model_name": "FLOW_SEGMENTS"},
        "Flow Object Segmentation",
        listed=True,
    )

    def t2v(model_key: str, aspect_ratio: str) -> Dict[str, Any]:
        return _make_t2v_config(
            model_key,
            aspect_ratio,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
        )

    def i2v(
        model_key: str,
        aspect_ratio: str,
        max_images: int = 2,
        *,
        min_images: int = 1,
        start_model_key: Optional[str] = None,
        upsample: Optional[Dict[str, str]] = None,
        resolution: Optional[str] = None,
    ) -> Dict[str, Any]:
        cfg = _make_i2v_config(
            model_key,
            aspect_ratio,
            min_images=min_images,
            max_images=max_images,
            use_v2_model_config=True,
            allow_tier_upgrade=False,
            upsample=upsample,
        )
        if start_model_key:
            cfg["start_model_key"] = start_model_key
        if resolution:
            cfg["resolution"] = resolution
        return cfg

    def r2v(model_key: str, aspect_ratio: str) -> Dict[str, Any]:
        return {
            "type": "video",
            "video_type": "r2v",
            "model_key": model_key,
            "aspect_ratio": aspect_ratio,
            "supports_images": True,
            "min_images": 1,
            "max_images": 3,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
        }

    def extend(
        model_key: str,
        aspect_ratio: str,
        *,
        resolution: Optional[str] = None,
    ) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "type": "video",
            "video_type": "extend",
            "model_key": model_key,
            "aspect_ratio": aspect_ratio,
            "supports_images": False,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
        }
        if resolution:
            entry["resolution"] = resolution
        return entry

    def edit(
        model_key: str,
        aspect_ratio: str,
        *,
        resolution: Optional[str] = None,
    ) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "type": "video",
            "video_type": "edit",
            "model_key": model_key,
            "aspect_ratio": aspect_ratio,
            "supports_images": True,
            "min_images": 0,
            "max_images": 5,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
        }
        if resolution:
            entry["resolution"] = resolution
        return entry

    # Veo 3.1 Lite (standard + low_priority/relaxed queue variants).
    for seconds, key, low_prio_key in (
        (4, "veo_3_1_t2v_lite_4s", "veo_3_1_t2v_lite_4s_low_priority"),
        (6, "veo_3_1_t2v_lite_6s", "veo_3_1_t2v_lite_6s_low_priority"),
        (8, "veo_3_1_t2v_lite", "veo_3_1_t2v_lite_low_priority"),
    ):
        for orientation, ratio in (("landscape", landscape), ("portrait", portrait)):
            register(
                f"veo-3.1-lite-{seconds}s-{orientation}",
                t2v(key, ratio),
                f"Veo 3.1 - Lite · {seconds}s · {orientation}",
            )
            register(
                f"veo-3.1-lite-{seconds}s-{orientation}-relaxed",
                t2v(low_prio_key, ratio),
                f"Veo 3.1 - Lite Relaxed · {seconds}s · {orientation}",
            )

    # Veo 3.1 Fast. Current 4s/6s consumer access uses relaxed usage keys.
    for seconds, landscape_key, portrait_key in (
        (4, "veo_3_1_t2v_fast_4s_relaxed", "veo_3_1_t2v_fast_4s_relaxed"),
        (6, "veo_3_1_t2v_fast_6s_relaxed", "veo_3_1_t2v_fast_6s_relaxed"),
        (8, "veo_3_1_t2v_fast", "veo_3_1_t2v_fast_portrait"),
    ):
        register(
            f"veo-3.1-fast-{seconds}s-landscape",
            t2v(landscape_key, landscape),
            f"Veo 3.1 - Fast · {seconds}s · landscape",
        )
        register(
            f"veo-3.1-fast-{seconds}s-portrait",
            t2v(portrait_key, portrait),
            f"Veo 3.1 - Fast · {seconds}s · portrait",
        )

    # Veo 3.1 Quality.
    for seconds, landscape_key, portrait_key in (
        (4, "veo_3_1_t2v_quality_4s", "veo_3_1_t2v_quality_4s"),
        (6, "veo_3_1_t2v_quality_6s", "veo_3_1_t2v_quality_6s"),
        (8, "veo_3_1_t2v", "veo_3_1_t2v_portrait"),
    ):
        register(
            f"veo-3.1-quality-{seconds}s-landscape",
            t2v(landscape_key, landscape),
            f"Veo 3.1 - Quality · {seconds}s · landscape",
        )
        register(
            f"veo-3.1-quality-{seconds}s-portrait",
            t2v(portrait_key, portrait),
            f"Veo 3.1 - Quality · {seconds}s · portrait",
        )

    # Omni 1.1 Flash (upstream family key: abra). This is verified by a live
    # generation using abra_t2v_4s. Upstream marks this family "Leaving Dec 5"
    # (removed on 2026-12-05); kept until then for existing callers.
    for seconds in (4, 6, 8, 10):
        for orientation, ratio in (("landscape", landscape), ("portrait", portrait)):
            register(
                f"omni-1.1-flash-{seconds}s-{orientation}",
                {
                    "type": "video",
                    "video_type": "omni",
                    "model_key": f"abra_t2v_{seconds}s",
                    "reference_model_key": f"abra_r2v_{seconds}s",
                    "reference_duration": seconds,
                    "aspect_ratio": ratio,
                    "supports_images": True,
                    "min_images": 0,
                    "max_images": 3,
                    "use_v2_model_config": True,
                    "allow_tier_upgrade": False,
                },
                f"Omni 1.1 Flash · {seconds}s · {orientation}",
            )

    # Omni 1.2 Flash (upstream family key: macaron_cookie). Verified by a live
    # generation captured on 2026-11-08: YhhmEf with videoModelKey
    # macaron_cookie_t2v_8s. Both orientations support 3s-15s; 11s-15s require
    # a Google AI Plus, Pro, or Ultra subscription. Flow defaults to 720p; GetModels
    # (2026-12-15) lists a *_360p key for every variant, exposed as "-360p" models.
    # "-1080p" and "-4k" variants chain the p0UkFb video upsampler after generation
    # (gracefully falling back to the 720p clip if upstream rejects upsampling).
    for model_suffix, key_suffix, label, upsample_cfg, base_resolution in (
        ("", "", "", None, None),
        ("-360p", "_360p", " · 360p", None, "VIDEO_RESOLUTION_360P"),
        (
            "-360p-720p",
            "_360p",
            " · 360p->720p",
            {
                "resolution": "VIDEO_RESOLUTION_720P",
                "model_key": "omni_upsampler_360p",
            },
            "VIDEO_RESOLUTION_360P",
        ),
        (
            "-1080p",
            "",
            " · 1080p",
            {
                "resolution": "VIDEO_RESOLUTION_1080P",
                "model_key": "veo_3_1_upsampler_1080p",
            },
            None,
        ),
        (
            "-4k",
            "",
            " · 4K",
            {
                "resolution": "VIDEO_RESOLUTION_4K",
                "model_key": "veo_3_1_upsampler_4k",
            },
            None,
        ),
    ):
        for seconds in range(3, 16):
            for orientation, ratio in (("landscape", landscape), ("portrait", portrait)):
                cfg = {
                    "type": "video",
                    "video_type": "omni",
                    "model_key": f"macaron_cookie_t2v_{seconds}s{key_suffix}",
                    "reference_model_key": f"macaron_cookie_r2v_{seconds}s{key_suffix}",
                    "reference_duration": seconds,
                    "aspect_ratio": ratio,
                    "supports_images": True,
                    "min_images": 0,
                    "max_images": 5,
                    "use_v2_model_config": True,
                    "allow_tier_upgrade": False,
                }
                if base_resolution:
                    cfg["resolution"] = base_resolution
                if upsample_cfg is not None:
                    cfg["upsample"] = dict(upsample_cfg)
                register(
                    f"omni-1.2-flash-{seconds}s-{orientation}{model_suffix}",
                    cfg,
                    f"Omni 1.2 Flash · {seconds}s · {orientation}{label}",
                )

    # Omni 1.2 Flash Start-Frame I2V (eb1hJf, macaron_cookie_i2v_{3..15}s[_360p])
    # and First+Last Frame Interpolation (nprQif, macaron_cookie_i2v_fl_{3..10}s[_360p]).
    for model_suffix, key_suffix, label, upsample_cfg, base_resolution in (
        ("", "", "", None, None),
        ("-360p", "_360p", " · 360p", None, "VIDEO_RESOLUTION_360P"),
        (
            "-1080p",
            "",
            " · 1080p",
            {
                "resolution": "VIDEO_RESOLUTION_1080P",
                "model_key": "veo_3_1_upsampler_1080p",
            },
            None,
        ),
        (
            "-4k",
            "",
            " · 4K",
            {
                "resolution": "VIDEO_RESOLUTION_4K",
                "model_key": "veo_3_1_upsampler_4k",
            },
            None,
        ),
    ):
        for seconds in range(3, 16):
            for orientation, ratio in (("landscape", landscape), ("portrait", portrait)):
                start_key = f"macaron_cookie_i2v_{seconds}s{key_suffix}"
                if seconds <= 10:
                    fl_key = f"macaron_cookie_i2v_fl_{seconds}s{key_suffix}"
                    register(
                        f"omni-1.2-flash-i2v-{seconds}s-{orientation}{model_suffix}",
                        i2v(
                            fl_key,
                            ratio,
                            max_images=2,
                            start_model_key=start_key,
                            upsample=dict(upsample_cfg) if upsample_cfg else None,
                            resolution=base_resolution,
                        ),
                        f"Omni 1.2 Flash I2V · {seconds}s · {orientation}{label}",
                    )
                    register(
                        f"omni-1.2-flash-fl-{seconds}s-{orientation}{model_suffix}",
                        i2v(
                            fl_key,
                            ratio,
                            min_images=2,
                            max_images=2,
                            start_model_key=start_key,
                            upsample=dict(upsample_cfg) if upsample_cfg else None,
                            resolution=base_resolution,
                        ),
                        f"Omni 1.2 Flash First+Last Frame · {seconds}s · {orientation}{label}",
                    )
                else:
                    register(
                        f"omni-1.2-flash-i2v-{seconds}s-{orientation}{model_suffix}",
                        i2v(
                            start_key,
                            ratio,
                            max_images=1,
                            start_model_key=start_key,
                            upsample=dict(upsample_cfg) if upsample_cfg else None,
                            resolution=base_resolution,
                        ),
                        f"Omni 1.2 Flash I2V · {seconds}s · {orientation}{label}",
                    )
    # Current image-to-video and reference-video variants.
    for seconds, lite_key, fast_key, quality_key in (
        (
            4,
            "veo_3_1_i2v_s_lite_4s_fl",
            "veo_3_1_i2v_s_fast_4s_fl_relaxed",
            "veo_3_1_i2v_s_quality_4s_fl",
        ),
        (
            6,
            "veo_3_1_i2v_s_lite_6s_fl",
            "veo_3_1_i2v_s_fast_6s_fl_relaxed",
            "veo_3_1_i2v_s_quality_6s_fl",
        ),
    ):
        for family, key in (
            ("lite", lite_key),
            ("fast", fast_key),
            ("quality", quality_key),
        ):
            for orientation, ratio in (
                ("landscape", landscape),
                ("portrait", portrait),
            ):
                register(
                    f"veo-3.1-{family}-i2v-{seconds}s-{orientation}",
                    i2v(key, ratio),
                    f"Veo 3.1 - {family.title()} I2V · {seconds}s · {orientation}",
                )

    # Veo 3.1 Lite Low-Priority / Relaxed I2V (4s, 6s, 8s) and R2V.
    for seconds, fl_key, start_key in (
        (4, "veo_3_1_i2v_s_lite_4s_fl_low_priority", "veo_3_1_i2v_s_lite_4s_low_priority"),
        (6, "veo_3_1_i2v_s_lite_6s_fl_low_priority", "veo_3_1_i2v_s_lite_6s_low_priority"),
        (8, "veo_3_1_interpolation_lite_low_priority", "veo_3_1_i2v_lite_low_priority"),
    ):
        for orientation, ratio in (("landscape", landscape), ("portrait", portrait)):
            register(
                f"veo-3.1-lite-i2v-{seconds}s-{orientation}-relaxed",
                i2v(fl_key, ratio, max_images=2, start_model_key=start_key),
                f"Veo 3.1 - Lite Relaxed I2V · {seconds}s · {orientation}",
            )

    for orientation, ratio, fast_key in (
        ("landscape", landscape, "veo_3_1_r2v_fast_landscape"),
        ("portrait", portrait, "veo_3_1_r2v_fast_portrait"),
    ):
        register(
            f"veo-3.1-fast-r2v-8s-{orientation}",
            r2v(fast_key, ratio),
            f"Veo 3.1 - Fast R2V · 8s · {orientation}",
        )
        register(
            f"veo-3.1-lite-r2v-8s-{orientation}",
            r2v("veo_3_1_r2v_lite", ratio),
            f"Veo 3.1 - Lite R2V · 8s · {orientation}",
        )
        register(
            f"veo-3.1-lite-r2v-8s-{orientation}-relaxed",
            r2v("veo_3_1_r2v_lite_low_priority", ratio),
            f"Veo 3.1 - Lite Relaxed R2V · 8s · {orientation}",
        )

    for orientation, ratio, fast_key, quality_key in (
        (
            "landscape",
            landscape,
            "veo_3_1_extend_fast_landscape_ultra_relaxed",
            "veo_3_1_extend_landscape",
        ),
        (
            "portrait",
            portrait,
            "veo_3_1_extend_fast_portrait_ultra_relaxed",
            "veo_3_1_extend_portrait",
        ),
    ):
        register(
            f"veo-3.1-fast-extend-8s-{orientation}",
            extend(fast_key, ratio),
            f"Veo 3.1 - Fast Extend · {orientation}",
        )
        register(
            f"veo-3.1-quality-extend-8s-{orientation}",
            extend(quality_key, ratio),
            f"Veo 3.1 - Quality Extend · {orientation}",
        )
        register(
            f"veo-3.1-lite-extend-8s-{orientation}",
            extend("veo_3_1_extension_lite", ratio),
            f"Veo 3.1 - Lite Extend · {orientation}",
        )
        # Omni 1.2 Flash native extend (fZytfe, macaron_cookie_extend_{3..10}s) returns the cumulative clip
        # with audio, vocal timbre and beat continued in one take.
        for seconds in range(3, 11):
            for model_suffix, key_suffix, label, base_res in (
                ("", "", "", None),
                ("-360p", "_360p", " · 360p", "VIDEO_RESOLUTION_360P"),
            ):
                register(
                    f"omni-1.2-flash-extend-{seconds}s-{orientation}{model_suffix}",
                    extend(
                        f"macaron_cookie_extend_{seconds}s{key_suffix}",
                        ratio,
                        resolution=base_res,
                    ),
                    f"Omni 1.2 Flash Extend · {seconds}s · {orientation}{label}",
                )

        # Omni 1.2 Flash V2V / Video Edit (jIps6, macaron_cookie_edit[_360p] & edit_entry[_360p])
        register(
            f"omni-1.2-flash-edit-{orientation}",
            edit("macaron_cookie_edit", ratio),
            f"Omni 1.2 Flash Edit · {orientation}",
        )
        register(
            f"omni-1.2-flash-edit-{orientation}-360p",
            edit(
                "macaron_cookie_edit_360p",
                ratio,
                resolution="VIDEO_RESOLUTION_360P",
            ),
            f"Omni 1.2 Flash Edit · {orientation} · 360p",
        )
        register(
            f"omni-1.2-flash-edit-entry-{orientation}",
            edit("macaron_cookie_edit_entry", ratio),
            f"Omni 1.2 Flash Edit Entry · {orientation}",
        )
        register(
            f"omni-1.2-flash-edit-entry-{orientation}-360p",
            edit(
                "macaron_cookie_edit_entry_360p",
                ratio,
                resolution="VIDEO_RESOLUTION_360P",
            ),
            f"Omni 1.2 Flash Edit Entry · {orientation} · 360p",
        )

    register(
        "omni-1.2-flash",
        {
            "type": "video",
            "video_type": "omni",
            "model_key": "macaron_cookie_t2v_8s",
            "reference_model_key": "macaron_cookie_r2v_8s",
            "reference_duration": 8,
            "aspect_ratio": landscape,
            "supports_images": True,
            "min_images": 0,
            "max_images": 5,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
        },
        "Omni 1.2 Flash",
        listed=True,
    )
    register(
        "omni-1.2-flash-1080p",
        {
            "type": "video",
            "video_type": "omni",
            "model_key": "macaron_cookie_t2v_8s",
            "reference_model_key": "macaron_cookie_r2v_8s",
            "reference_duration": 8,
            "aspect_ratio": landscape,
            "supports_images": True,
            "min_images": 0,
            "max_images": 5,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
            "upsample": {
                "resolution": "VIDEO_RESOLUTION_1080P",
                "model_key": "veo_3_1_upsampler_1080p",
            },
        },
        "Omni 1.2 Flash · 1080p",
    )
    register(
        "omni-1.2-flash-4k",
        {
            "type": "video",
            "video_type": "omni",
            "model_key": "macaron_cookie_t2v_8s",
            "reference_model_key": "macaron_cookie_r2v_8s",
            "reference_duration": 8,
            "aspect_ratio": landscape,
            "supports_images": True,
            "min_images": 0,
            "max_images": 5,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
            "upsample": {
                "resolution": "VIDEO_RESOLUTION_4K",
                "model_key": "veo_3_1_upsampler_4k",
            },
        },
        "Omni 1.2 Flash · 4K",
    )
    register(
        "omni-1.2-flash-360p-720p",
        {
            "type": "video",
            "video_type": "omni",
            "model_key": "macaron_cookie_t2v_8s_360p",
            "reference_model_key": "macaron_cookie_r2v_8s_360p",
            "reference_duration": 8,
            "aspect_ratio": landscape,
            "resolution": "VIDEO_RESOLUTION_360P",
            "supports_images": True,
            "min_images": 0,
            "max_images": 5,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
            "upsample": {
                "resolution": "VIDEO_RESOLUTION_720P",
                "model_key": "omni_upsampler_360p",
            },
        },
        "Omni 1.2 Flash · 360p->720p",
    )
    register(
        "omni-1.2-flash-i2v",
        i2v(
            "macaron_cookie_i2v_fl_8s",
            landscape,
            max_images=2,
            start_model_key="macaron_cookie_i2v_8s",
        ),
        "Omni 1.2 Flash I2V (Start / Start+End Frame)",
        listed=True,
    )
    register(
        "omni-1.2-flash-fl",
        i2v(
            "macaron_cookie_i2v_fl_8s",
            landscape,
            min_images=2,
            max_images=2,
            start_model_key="macaron_cookie_i2v_8s",
        ),
        "Omni 1.2 Flash First+Last Frame Interpolation",
        listed=True,
    )
    register(
        "omni-1.2-flash-extend",
        extend("macaron_cookie_extend_8s", landscape),
        "Omni 1.2 Flash Extend",
        listed=True,
    )
    register(
        "omni-1.2-flash-edit",
        edit("macaron_cookie_edit", landscape),
        "Omni 1.2 Flash Edit",
        listed=True,
    )
    register(
        "omni-1.2-flash-edit-entry",
        edit("macaron_cookie_edit_entry", landscape),
        "Omni 1.2 Flash Edit Entry",
    )
    register(
        "gemini-tts",
        {
            "type": "audio",
            "model_key": "gemini_v4s_tts_flow",
            "supports_images": False,
        },
        "Gemini TTS (Flow Speech Synthesis · /v1/audio/speech)",
        listed=True,
    )
    register(
        "veo-3.1-fast",
        t2v("veo_3_1_t2v_fast", landscape),
        "Veo 3.1 Fast",
        listed=True,
    )
    register(
        "veo-3.1-quality",
        t2v("veo_3_1_t2v", landscape),
        "Veo 3.1 Quality",
        listed=True,
    )
    register(
        "veo-3.1-lite",
        t2v("veo_3_1_t2v_lite", landscape),
        "Veo 3.1 Lite",
        listed=True,
    )
    register(
        "veo-3.1-lite-relaxed",
        t2v("veo_3_1_t2v_lite_low_priority", landscape),
        "Veo 3.1 Lite (Relaxed / Low Priority)",
        listed=True,
    )
    register(
        "veo-3.1-fast-extend",
        extend("veo_3_1_extend_fast_landscape_ultra_relaxed", landscape),
        "Veo 3.1 Fast Extend",
        listed=True,
    )
    register(
        "veo-3.1-quality-extend",
        extend("veo_3_1_extend_landscape", landscape),
        "Veo 3.1 Quality Extend",
        listed=True,
    )
    register(
        "veo-3.1-lite-extend",
        extend("veo_3_1_extension_lite", landscape),
        "Veo 3.1 Lite Extend",
        listed=True,
    )
    register(
        "omni-1.1-flash",
        {
            "type": "video",
            "video_type": "omni",
            "model_key": "abra_t2v_8s",
            "reference_model_key": "abra_r2v_8s",
            "reference_duration": 8,
            "aspect_ratio": landscape,
            "supports_images": True,
            "min_images": 0,
            "max_images": 3,
            "use_v2_model_config": True,
            "allow_tier_upgrade": False,
        },
        "Omni 1.1 Flash · 8s · landscape",
    )


_apply_current_flow_model_catalog()


def _is_active_flow_video_model_key(model_key: str) -> bool:
    """Return True if an upstream Flow video model key is still active in Flow's catalog.

    Verified against live Flow HTrJv MODEL_CONFIG (Dec 2026):
    - Omni 1.2 Flash (`macaron_cookie_*`) replaced Omni 1.1 (`abra_*`), Veo 3.1 Fast, and Veo 3.1 Quality.
    - Veo 3.1 Lite remains active for T2V/I2V/R2V/interpolation, without extend (`veo_3_1_extension_lite` is retired).
    """
    key = str(model_key or "").strip().lower()
    if not key:
        return False
    if key.startswith("macaron_cookie"):
        return True
    if key.startswith("veo_3_1_") and "lite" in key and "extension" not in key and "extend" not in key:
        return True
    return False


def _mark_deprecated_flow_models() -> None:
    """Mark retired Flow video models so /v1/models hides them and requests fail fast before token use."""
    for model_id, cfg in MODEL_CONFIG.items():
        if cfg.get("type") != "video":
            continue
        model_key = str(cfg.get("model_key") or "")
        reference_model_key = str(cfg.get("reference_model_key") or "")
        start_model_key = str(cfg.get("start_model_key") or "")
        if (
            _is_active_flow_video_model_key(model_key)
            and (
                not reference_model_key
                or _is_active_flow_video_model_key(reference_model_key)
            )
            and (
                not start_model_key
                or _is_active_flow_video_model_key(start_model_key)
            )
        ):
            continue
        cfg["listed"] = False
        cfg["deprecated"] = True
        cfg["replacement"] = (
            "omni-1.2-flash-extend"
            if cfg.get("video_type") == "extend"
            else "omni-1.2-flash"
        )


_mark_deprecated_flow_models()


_KNOWN_VIDEO_MODEL_KEYS_CACHE: tuple[int, frozenset[str]] = (0, frozenset())


def _known_video_model_keys() -> frozenset[str]:
    global _KNOWN_VIDEO_MODEL_KEYS_CACHE
    cached_len, cached_keys = _KNOWN_VIDEO_MODEL_KEYS_CACHE
    current_len = len(MODEL_CONFIG)
    if cached_len == current_len and cached_keys:
        return cached_keys
    keys = frozenset(
        cfg["model_key"]
        for cfg in MODEL_CONFIG.values()
        if cfg.get("type") == "video" and cfg.get("model_key")
    )
    _KNOWN_VIDEO_MODEL_KEYS_CACHE = (current_len, keys)
    return keys


def _resolve_tier_two_model_key(model_key: str) -> str:
    """Only upgrade to an ultra key when that exact upstream key is known valid."""
    if "ultra" in model_key:
        return model_key
    if "_fl" in model_key:
        candidate = model_key.replace("_fl", "_ultra_fl")
    else:
        candidate = model_key + "_ultra"
    return candidate if candidate in _known_video_model_keys() else model_key


def source_video_validation_error(model_config: dict, count: int) -> Optional[str]:
    if not count:
        return None
    if model_config.get("video_type") != "omni":
        return "仅 Omni 模型支持源视频。"
    if model_config["model_key"].endswith("_360p"):
        return "Omni 视频编辑不支持 360p 输出。"
    if count > 1:
        return f"Omni 视频编辑仅支持 1 个源视频，当前提供了 {count} 个。"
    return None


class GenerationHandler:
    """统一生成处理器"""

    def __init__(
        self,
        flow_client,
        token_manager,
        load_balancer,
        db,
        concurrency_manager,
        proxy_manager,
        generation_queue: Optional[GenerationQueueManager] = None,
        alert_notifier=None,
    ):
        cache_dir = Path(__file__).resolve().parents[2] / "tmp"
        self.flow_client = flow_client
        self.token_manager = token_manager
        self.load_balancer = load_balancer
        self.db = db
        self.concurrency_manager = concurrency_manager
        self.proxy_manager = proxy_manager
        self.generation_queue = (
            generation_queue
            if generation_queue is not None
            else GenerationQueueManager()
        )
        self.file_cache = FileCache(
            cache_dir=str(cache_dir),
            default_timeout=config.cache_timeout,
            proxy_manager=proxy_manager,
            flow_client=flow_client,
        )
        self.model_catalog_sync = None
        self.alert_notifier = alert_notifier

    def _maybe_handle_deprecated_model_key_error(
        self,
        error: Any,
        model: str,
        model_config: Optional[Dict[str, Any]],
        images: Optional[List[bytes]] = None,
    ) -> None:
        text = str(error or "")
        lowered = text.lower()
        is_deprecated = "deprecated_model_key" in lowered
        if not is_deprecated and isinstance(model_config, dict):
            sunset_raw = str(model_config.get("sunset_date") or "").strip()
            if sunset_raw:
                try:
                    sunset_dt = datetime.strptime(sunset_raw, "%Y-%m-%d").date()
                    if datetime.now(timezone.utc).date() >= sunset_dt and any(
                        marker in lowered
                        for marker in (
                            "not_found",
                            "not found",
                            "code=[5]",
                            "code=5",
                            "model_access_denied",
                            "unsupported",
                        )
                    ):
                        is_deprecated = True
                except Exception:
                    pass
        if not is_deprecated:
            return
        sync_mgr = getattr(self, "model_catalog_sync", None)
        if sync_mgr is None or not hasattr(sync_mgr, "mark_model_key_deprecated_runtime"):
            return
        if not isinstance(model_config, dict):
            return
        ref_key = str(model_config.get("reference_model_key") or "").strip()
        start_key = str(model_config.get("start_model_key") or "").strip()
        base_key = str(
            model_config.get("model_key") or model_config.get("model_name") or ""
        ).strip()
        target_keys: List[str] = []
        if ref_key and (ref_key in text or images):
            target_keys.append(ref_key)
        if start_key and (start_key in text or (images and len(images) == 1)):
            target_keys.append(start_key)
        if base_key and (not target_keys or base_key in text):
            target_keys.append(base_key)
        for key in target_keys:
            sync_mgr.mark_model_key_deprecated_runtime(key, model)

    @staticmethod
    def _extract_video_media_id_from_url(video_url: Optional[str]) -> str:
        match = re.search(
            r"/video/([0-9a-fA-F-]{36}(?:_[A-Za-z0-9_]+)?)", video_url or ""
        )
        return match.group(1) if match else ""

    @staticmethod
    def _cache_video_media_origin(
        media_id: str, token_id: Optional[int], project_id: str
    ) -> None:
        normalized_media_id = str(media_id or "").strip()
        normalized_project_id = str(project_id or "").strip()
        if not normalized_media_id or not normalized_project_id:
            return
        _VIDEO_MEDIA_ORIGINS.pop(normalized_media_id, None)
        while len(_VIDEO_MEDIA_ORIGINS) >= _VIDEO_MEDIA_ORIGINS_MAX:
            oldest_key = next(iter(_VIDEO_MEDIA_ORIGINS))
            _VIDEO_MEDIA_ORIGINS.pop(oldest_key, None)
        _VIDEO_MEDIA_ORIGINS[normalized_media_id] = (token_id, normalized_project_id)

    async def _get_video_media_origin(
        self, media_id: Optional[str]
    ) -> Optional[Tuple[Optional[int], str]]:
        normalized_media_id = str(media_id or "").strip()
        if not normalized_media_id:
            return None

        cached = _VIDEO_MEDIA_ORIGINS.get(normalized_media_id)
        if cached is not None:
            return cached

        db = getattr(self, "db", None)
        getter = getattr(db, "get_video_media_origin", None)
        if not callable(getter):
            return None

        try:
            origin = await getter(normalized_media_id)
        except Exception as exc:
            debug_logger.log_warning(
                f"[VIDEO_ORIGIN] Failed to load origin for {normalized_media_id}: {exc}"
            )
            return None

        if origin is not None:
            self._cache_video_media_origin(normalized_media_id, origin[0], origin[1])
        return origin

    async def _record_video_media_origin(
        self,
        media_id: Optional[str],
        token_id: Optional[int],
        project_id: Optional[str],
    ) -> None:
        normalized_media_id = str(media_id or "").strip()
        normalized_project_id = str(project_id or "").strip()
        if not normalized_media_id or not normalized_project_id:
            return

        self._cache_video_media_origin(
            normalized_media_id, token_id, normalized_project_id
        )

        db = getattr(self, "db", None)
        upserter = getattr(db, "upsert_video_media_origin", None)
        if not callable(upserter):
            return

        try:
            await upserter(
                normalized_media_id,
                token_id,
                normalized_project_id,
                max_entries=_VIDEO_MEDIA_ORIGINS_MAX,
            )
        except Exception as exc:
            debug_logger.log_warning(
                f"[VIDEO_ORIGIN] Failed to persist origin for {normalized_media_id}: {exc}"
            )

    async def evict_video_media_origins(self, media_ids: Iterable[str]) -> None:
        """Evict deleted media IDs from in-memory and DB video origin caches."""
        normalized_ids = [
            str(mid or "").strip() for mid in (media_ids or []) if str(mid or "").strip()
        ]
        if not normalized_ids:
            return
        for mid in normalized_ids:
            _VIDEO_MEDIA_ORIGINS.pop(mid, None)
        db = getattr(self, "db", None)
        deleter = getattr(db, "delete_video_media_origins", None)
        if callable(deleter):
            try:
                await deleter(normalized_ids)
            except Exception as exc:
                debug_logger.log_warning(
                    f"[VIDEO_ORIGIN] Failed to delete origins for {normalized_ids}: {exc}"
                )

    def _create_generation_result(self) -> Dict[str, Any]:
        """????????????????"""
        return dict(
            success=False,
            error_message=None,
            error_code=None,
            error_emitted=False,
            count_token_error=True,
            status_code=500,
        )

    def _create_response_state(self) -> Dict[str, Any]:
        """为单次请求创建独立的响应状态，避免并发请求互相污染。"""
        return {
            "url": None,
            "generated_assets": None,
            "base_url": None,
        }

    def _mark_generation_failed(
        self,
        generation_result: Optional[Dict[str, Any]],
        error_message: str,
        count_token_error: Optional[bool] = None,
        status_code: int = 500,
        error_code: Optional[str] = None,
        cause: Optional[Exception] = None,
    ):
        """保存响应状态；轮询异常转成用户提示前，按原始异常判断错误归属。"""
        if isinstance(generation_result, dict):
            resolved_status = int(status_code or 500)
            if count_token_error is None:
                resolved_count = (
                    resolved_status != 400
                    and error_code != "content_policy_violation"
                    and self._should_count_token_error(
                        cause if cause is not None else error_message
                    )
                )
            else:
                resolved_count = bool(count_token_error)
            generation_result.update(
                success=False,
                error_message=error_message,
                error_code=error_code,
                error_emitted=True,
                status_code=resolved_status,
                count_token_error=resolved_count,
            )

    def _generation_error_response(
        self,
        generation_result: Optional[Dict[str, Any]],
        message: str,
        status_code: int,
        *,
        error_code: Optional[str] = None,
        cause: Optional[Exception] = None,
    ) -> str:
        self._mark_generation_failed(
            generation_result,
            message,
            status_code=status_code,
            error_code=error_code,
            cause=cause,
        )
        return self._create_error_response(
            message, status_code=status_code, error_code=error_code
        )

    @staticmethod
    def _resolve_quota_fallback_model(model: str) -> Optional[str]:
        """Optional opt-in quota fallback mapping via FLOW2API_QUOTA_MODEL_FALLBACK_MAP JSON."""
        raw = str(os.environ.get("FLOW2API_QUOTA_MODEL_FALLBACK_MAP") or "").strip()
        if not raw:
            return None
        try:
            mapping = json.loads(raw)
        except Exception:
            return None
        if not isinstance(mapping, dict):
            return None
        target = str(mapping.get(model) or "").strip()
        if target and target != model and target in MODEL_CONFIG:
            return target
        return None

    def _notify_pool_alert(
        self,
        *,
        event: str,
        severity: str,
        message: str,
        dedupe_key: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        notifier = getattr(self, "alert_notifier", None)
        if notifier is None or not hasattr(notifier, "notify"):
            return
        try:
            notifier.notify(
                event,
                severity=severity,
                message=message,
                details=details or {},
                dedup_key=dedupe_key,
            )
        except Exception as exc:
            debug_logger.log_warning(
                f"[GENERATION] Failed to send pool alert '{event}': {exc}"
            )

    async def _get_next_recovery_headers(
        self,
        *,
        for_image_generation: bool,
        for_video_generation: bool,
        model: Optional[str],
    ) -> Tuple[Optional[int], Optional[str]]:
        lb = getattr(self, "load_balancer", None)
        if lb is None or not hasattr(lb, "get_next_recovery_info"):
            return None, None
        try:
            return await lb.get_next_recovery_info(
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
                model=model,
            )
        except Exception:
            return None, None

    def _mark_generation_succeeded(self, generation_result: Optional[Dict[str, Any]]):
        """???????"""
        if isinstance(generation_result, dict):
            generation_result["success"] = True
            generation_result["error_message"] = None
            generation_result["error_emitted"] = False
            generation_result["count_token_error"] = False

    async def _resolve_video_asset(
        self,
        token,
        operation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """按当前上游逻辑解析视频资产：状态由 media 决定，URL 通过 redirect 二段获取。"""
        metadata = (operation.get("operation") or {}).get("metadata", {}) or {}
        video_info = (
            metadata.get("video", {}) if isinstance(metadata.get("video"), dict) else {}
        )
        project_id = (
            str(operation.get("projectId") or video_info.get("projectId") or "").strip()
            or None
        )
        media_name = (
            operation.get("mediaName")
            or video_info.get("mediaName")
        )
        # as29s indexes by generation operation id, not mediaName; the two are
        # distinct UUIDs and the wrong one comes back as code=[5] (NOT_FOUND).
        media_generation_id = (
            video_info.get("mediaGenerationId")
            or operation.get("name")
            or (operation.get("operation") or {}).get("name")
        )
        media_lookup_id = media_generation_id or media_name

        # jwpduf 轮询响应可能已携带带签名的 flow-content 直链（与图片路径一致），
        # 直接复用；仅在没有直链时才通过 as29s 换取（部分模型如 abra 的
        # media 名不被 as29s 接受，会返回 code=[5]）。
        video_url = str(video_info.get("fifeUrl") or "").strip()
        if not video_url and media_lookup_id:
            video_url = (
                await self.flow_client.get_media_url_redirect(
                    getattr(token, "st", ""),
                    media_lookup_id,
                    media_url_type="MEDIA_URL_TYPE_FULL_MEDIA",
                    google_cookies=getattr(token, "google_cookies", None),
                    token_id=getattr(token, "id", None),
                    project_id=project_id,
                )
                or ""
            )

        video_media_id = (
            self._extract_video_media_id_from_url(video_url)
            or str(media_generation_id or media_lookup_id or "")
        )

        return {
            "media_name": media_name or media_generation_id,
            "video_url": video_url,
            "video_media_id": video_media_id,
            "aspect_ratio": video_info.get("aspectRatio", "VIDEO_ASPECT_RATIO_LANDSCAPE"),
            "model": video_info.get("model"),
            "duration": video_info.get("duration"),
            "metadata": metadata,
            "video_info": video_info,
        }

    async def poll_video_operation_result(
        self,
        token,
        project_id: str,
        submission: Dict[str, Any],
        *,
        upsample: bool = False,
    ) -> Dict[str, Any]:
        """Poll a submitted Flow video RPC (upsample/edit/etc.) to completion and record origin."""
        direct_video_url = str((submission or {}).get("video_url") or "").strip()
        if (submission or {}).get("direct_media") and direct_video_url:
            direct_media_id = (
                str(submission.get("media_id") or "").strip()
                or str(submission.get("mediaGenerationId") or "").strip()
                or self._extract_video_media_id_from_url(direct_video_url)
            )
            if direct_media_id:
                await self._record_video_media_origin(
                    direct_media_id,
                    getattr(token, "id", None),
                    project_id,
                )
            return {
                "media_id": direct_media_id,
                "video_url": direct_video_url,
                "aspect_ratio": submission.get("aspectRatio"),
            }

        operations = (submission or {}).get("operations") or []
        if not operations:
            raise RuntimeError("Flow video RPC returned no generation operations")

        poll_interval = max(0.1, float(config.poll_interval))
        max_attempts = _video_poll_attempt_budget(
            config.video_timeout,
            poll_interval,
            upsample=upsample,
        )
        poll_deadline = time.monotonic() + (max_attempts * poll_interval)
        consecutive_poll_errors = 0
        last_poll_error: Optional[Exception] = None
        max_consecutive_poll_errors = 3

        for _ in range(max_attempts):
            remaining = poll_deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(poll_interval, remaining))
            remaining = poll_deadline - time.monotonic()
            if remaining <= 0:
                break

            try:
                status_payload = await asyncio.wait_for(
                    self.flow_client.check_video_status(
                        token.at,
                        operations,
                        token_id=getattr(token, "id", None),
                        google_cookies=getattr(token, "google_cookies", None),
                    ),
                    timeout=remaining,
                )
                consecutive_poll_errors = 0
                last_poll_error = None
            except asyncio.TimeoutError:
                break
            except Exception as poll_err:
                consecutive_poll_errors += 1
                last_poll_error = poll_err
                if consecutive_poll_errors >= max_consecutive_poll_errors:
                    raise poll_err
                continue

            checked_operations = (status_payload or {}).get("operations") or []
            if not checked_operations:
                continue

            operation = checked_operations[0]
            status = str(operation.get("status") or "")
            if status == "MEDIA_GENERATION_STATUS_SUCCESSFUL":
                resolved_video = await self._resolve_video_asset(token, operation)
                video_url = str(resolved_video.get("video_url") or "").strip()
                video_media_id = str(resolved_video.get("video_media_id") or "").strip()
                if not video_url:
                    raise RuntimeError("Flow video operation completed without video URL")
                if video_media_id:
                    await self._record_video_media_origin(
                        video_media_id,
                        getattr(token, "id", None),
                        project_id,
                    )
                return {
                    "media_id": video_media_id,
                    "video_url": video_url,
                    "aspect_ratio": resolved_video.get("aspect_ratio"),
                    "media_name": resolved_video.get("media_name"),
                }

            if status == "MEDIA_GENERATION_STATUS_FAILED":
                op_error = (operation.get("operation") or {}).get("error") or {}
                error_code = str(op_error.get("code") or "").strip()
                error_message = str(op_error.get("message") or "").strip()
                detail = error_message or error_code or "Flow video generation failed"
                if error_code and error_code not in detail:
                    detail = f"{detail} ({error_code})"
                raise RuntimeError(detail)

        if last_poll_error is not None:
            raise last_poll_error
        effective_timeout = int(round(max_attempts * poll_interval))
        raise TimeoutError(f"Flow video operation timed out after {effective_timeout}s")

    def _normalize_error_message(self, error_message: Any, max_length: int = 1000) -> str:
        """归一化错误文本，避免写入超长内容。"""
        text = str(error_message or "").strip() or "未知错误"
        if len(text) <= max_length:
            return text
        return f"{text[:max_length - 3]}..."

    def _resolve_video_model_key_for_tier(self, model_config: Dict[str, Any], user_tier: str) -> tuple[str, Optional[str]]:
        """根据账号层级调整视频模型 key。"""
        model_key = model_config["model_key"]
        allow_tier_upgrade = bool(model_config.get("allow_tier_upgrade", True))

        if user_tier == "PAYGATE_TIER_TWO":
            if allow_tier_upgrade and "ultra" not in model_key:
                upgraded_model_key = _resolve_tier_two_model_key(model_key)
                if upgraded_model_key != model_key:
                    return (
                        upgraded_model_key,
                        f"TIER_TWO 账号自动切换到 ultra 模型: {upgraded_model_key}",
                    )
            return model_key, None

        if user_tier == "PAYGATE_TIER_ONE" and "ultra" in model_key:
            model_key = model_key.replace("_ultra_fl", "_fl").replace("_ultra", "")
            return model_key, f"TIER_ONE 账号自动切换到标准模型: {model_key}"

        return model_key, None

    async def _fail_video_task(
        self, operations: Optional[List[Dict[str, Any]]], error_message: str
    ):
        """将视频任务收口到失败态，避免残留 processing。"""
        if not operations:
            return

        operation = operations[0] if operations else {}
        task_id = (operation.get("operation") or {}).get("name")
        if not task_id:
            return

        try:
            await self.db.update_task(
                task_id,
                status="failed",
                error_message=self._normalize_error_message(error_message),
                completed_at=time.time(),
            )
        except Exception as exc:
            debug_logger.log_error(f"[VIDEO] 更新任务失败状态失败: {exc}")

    async def check_token_availability(self, is_image: bool, is_video: bool) -> bool:
        """检查Token可用性

        Args:
            is_image: 是否检查图片生成Token
            is_video: 是否检查视频生成Token

        Returns:
            True表示有可用Token, False表示无可用Token
        """
        token_obj = await self.load_balancer.select_token(
            for_image_generation=is_image, for_video_generation=is_video
        )
        return token_obj is not None

    async def handle_generation(
        self,
        model: str,
        prompt: str,
        images: Optional[List[bytes]] = None,
        stream: bool = False,
        base_url_override: Optional[str] = None,
        video_media_id: Optional[str] = None,
        thinking_level: Optional[str] = None,
        segment_edits: Optional[List[Any]] = None,
        aspect_ratio_override: Optional[str] = None,
        count: int = 1,
        image_count: Optional[int] = None,
        seed: Optional[int] = None,
        video_bytes: Optional[bytes] = None,
        video_mime_type: Optional[str] = None,
        video_duration_seconds: Optional[float] = None,
        source_videos: Optional[List[bytes]] = None,
        requested_model: Optional[str] = None,
        project_id_override: Optional[str] = None,
        project_name_override: Optional[str] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_id: Optional[str] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> AsyncGenerator:
        """统一生成入口

        Args:
            model: 模型名称
            prompt: 提示词
            images: 图片列表 (bytes格式)
            stream: 是否流式输出
            source_videos: Omni 视频编辑的源视频 (bytes, 最多 1 个)
        """
        response_model_name = (str(requested_model or model or "").strip() or "flow2api")
        prompt_text_for_tokens = str(prompt or "")
        estimated_prompt_tokens = (
            max(1, (len(prompt_text_for_tokens) + 3) // 4)
            if prompt_text_for_tokens.strip()
            else 0
        )
        model_ctx_token = _ACTIVE_RESPONSE_MODEL.set(response_model_name)
        prompt_tokens_ctx_token = _ACTIVE_PROMPT_TOKENS.set(estimated_prompt_tokens)
        try:
            async with contextlib.aclosing(
                self._handle_generation_inner(
                    model=model,
                    prompt=prompt,
                    images=images,
                    stream=stream,
                    base_url_override=base_url_override,
                    video_media_id=video_media_id,
                    thinking_level=thinking_level,
                    segment_edits=segment_edits,
                    aspect_ratio_override=aspect_ratio_override,
                    count=count,
                    image_count=image_count,
                    seed=seed,
                    video_bytes=video_bytes,
                    video_mime_type=video_mime_type,
                    video_duration_seconds=video_duration_seconds,
                    source_videos=source_videos,
                    project_id_override=project_id_override,
                    project_name_override=project_name_override,
                    character_ids=character_ids,
                    reference_audio_id=reference_audio_id,
                    reference_audio_ids=reference_audio_ids,
                )
            ) as inner_gen:
                async for chunk in inner_gen:
                    yield chunk
        finally:
            _ACTIVE_RESPONSE_MODEL.reset(model_ctx_token)
            _ACTIVE_PROMPT_TOKENS.reset(prompt_tokens_ctx_token)

    def _validate_early_request_inputs(
        self,
        model_config: Dict[str, Any],
        images: Optional[List[bytes]],
        video_media_id: Optional[str],
        video_bytes: Optional[bytes],
    ) -> Optional[str]:
        """Validate obvious client input errors before entering queue or reserving tokens."""
        gen_type = model_config.get("type")
        image_count = len(images) if images else 0

        if gen_type == "video":
            video_type = model_config.get("video_type")
            min_images = model_config.get("min_images", 0)
            max_images = model_config.get("max_images", 0)
            if video_type == "i2v":
                if image_count < min_images or image_count > max_images:
                    return (
                        f"首尾帧模型需要 {min_images}-{max_images} 张图片，"
                        f"当前提供了 {image_count} 张"
                    )
            elif video_type == "omni":
                if max_images is not None and image_count > max_images:
                    return (
                        f"Omni 模型最多支持 {max_images} 张参考图，"
                        f"当前提供了 {image_count} 张"
                    )
            elif video_type == "r2v":
                if max_images is not None and image_count > max_images:
                    return (
                        f"多图视频模型最多支持 {max_images} 张参考图，"
                        f"当前提供了 {image_count} 张"
                    )
            elif video_type == "edit":
                if not video_media_id and not video_bytes:
                    return (
                        "视频编辑需要提供源视频的 mediaGenerationId，"
                        "请在 image_url 中传入 edit://VIDEO_MEDIA_ID（或 extend://VIDEO_MEDIA_ID）"
                        "或调用 POST /v1/flow/videos/edit"
                    )
                if max_images is not None and image_count > max_images:
                    return (
                        f"视频编辑模型最多支持 {max_images} 张参考图，"
                        f"当前提供了 {image_count} 张"
                    )
            elif video_type == "extend":
                if not video_media_id and not video_bytes:
                    return (
                        "视频续写需要提供源视频的 mediaGenerationId，"
                        "请在 image_url 中传入 extend://VIDEO_MEDIA_ID"
                    )
        elif gen_type == "layers":
            if image_count < 1:
                return f"图像拆图层需要至少提供 1 张输入图片，当前提供了 {image_count} 张"
        elif gen_type == "segments":
            if image_count < 1:
                return f"对象分割需要至少提供 1 张输入图片，当前提供了 {image_count} 张"

        return None

    async def _handle_generation_inner(
        self,
        *,
        model: str,
        prompt: str,
        images: Optional[List[bytes]] = None,
        stream: bool = False,
        base_url_override: Optional[str] = None,
        video_media_id: Optional[str] = None,
        thinking_level: Optional[str] = None,
        segment_edits: Optional[List[Any]] = None,
        aspect_ratio_override: Optional[str] = None,
        count: int = 1,
        image_count: Optional[int] = None,
        seed: Optional[int] = None,
        video_bytes: Optional[bytes] = None,
        video_mime_type: Optional[str] = None,
        video_duration_seconds: Optional[float] = None,
        source_videos: Optional[List[bytes]] = None,
        project_id_override: Optional[str] = None,
        project_name_override: Optional[str] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_id: Optional[str] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> AsyncGenerator:
        start_time = time.time()
        token = None
        generation_type = None
        pending_token_state = {"active": False}
        request_id = f"gen-{int(start_time * 1000)}-{id(asyncio.current_task())}"
        perf_trace: Dict[str, Any] = {
            "request_id": request_id,
            "model": model,
            "status": "processing",
        }
        generation_result = self._create_generation_result()
        response_state = self._create_response_state()
        response_state["base_url"] = (base_url_override or "").strip().rstrip(
            "/"
        ) or None
        request_log_state: Dict[str, Any] = {
            "id": None,
            "progress": 0,
            "finalized": False,
        }

        # 防止并发链路复用到上一次请求的指纹上下文
        if hasattr(self.flow_client, "clear_request_fingerprint"):
            self.flow_client.clear_request_fingerprint()

        # 1. 验证模型
        if model not in MODEL_CONFIG:
            error_msg = f"不支持的模型: {model}"
            debug_logger.log_error(error_msg)
            record_generation_result("unknown", "invalid", time.time() - start_time)
            yield self._create_error_response(error_msg, status_code=400)
            return

        model_config = MODEL_CONFIG[model]
        if model_config.get("deprecated"):
            replacement = model_config.get("replacement") or "omni-1.2-flash"
            error_msg = (
                f"Model '{model}' has been deprecated by Google Flow "
                f"(DEPRECATED_MODEL_KEY). Use '{replacement}' instead."
            )
            debug_logger.log_warning(f"[GENERATION] {error_msg}")
            record_generation_result(
                model_config["type"], "invalid", time.time() - start_time
            )
            yield self._create_error_response(error_msg, status_code=410)
            return

        if model_config.get("sunset_date"):
            sunset_date = model_config["sunset_date"]
            replacement = model_config.get("replacement") or "nano-banana-3"
            debug_logger.log_warning(
                f"[SUNSET] Model '{model}' ({model_config.get('model_name') or model_config.get('model_key')}) "
                f"is scheduled to sunset on {sunset_date}; migrate to '{replacement}'."
            )

        generation_type = model_config["type"]
        if generation_type == "audio":
            error_msg = (
                f"Model '{model}' is an audio TTS model. "
                "Use POST /v1/audio/speech instead."
            )
            record_generation_result("audio", "invalid", time.time() - start_time)
            yield self._create_error_response(error_msg, status_code=400)
            return
        video_type_for_op = model_config.get("video_type", "")
        request_operation = (
            "edit_video"
            if video_type_for_op == "edit"
            else (
                "extend_video"
                if video_type_for_op == "extend"
                else f"generate_{generation_type}"
            )
        )
        prompt_for_log = (
            prompt if len(prompt) <= 2000 else f"{prompt[:2000]}...(truncated)"
        )
        request_payload = {
            "model": model,
            "prompt": prompt_for_log,
            "has_images": images is not None and len(images) > 0,
        }

        early_validation_error = self._validate_early_request_inputs(
            model_config,
            images=images,
            video_media_id=video_media_id,
            video_bytes=video_bytes,
        )
        if early_validation_error:
            duration = time.time() - start_time
            debug_logger.log_warning(
                f"[GENERATION] 请求参数校验失败 (early 400): {early_validation_error}"
            )
            record_generation_result(generation_type, "invalid", duration)
            await self._log_request(
                None,
                request_operation,
                request_payload,
                {"error": early_validation_error},
                400,
                duration,
                status_text="invalid_request",
                progress=0,
                request_id=request_id,
            )
            if stream:
                yield self._create_stream_chunk(f"{early_validation_error}\n")
            yield self._create_error_response(early_validation_error, status_code=400)
            return

        debug_logger.log_info(
            f"[GENERATION] 开始生成 - 模型: {model}, 类型: {generation_type}, Prompt: {prompt[:50]}..."
        )

        extend_origin = (
            await self._get_video_media_origin(video_media_id)
            if video_media_id and video_type_for_op == "extend"
            else None
        )
        required_token_id = None
        if project_id_override or project_name_override:
            try:
                project = await self.token_manager.find_generation_project(
                    project_id_override, project_name_override
                )
            except ValueError as exc:
                yield self._create_error_response(str(exc), status_code=400)
                return
            if project:
                project_id_override = project.project_id
                required_token_id = project.token_id
            if extend_origin:
                origin_token_id, origin_project_id = extend_origin
                if project_id_override != origin_project_id or (
                    origin_token_id is not None
                    and required_token_id is not None
                    and required_token_id != origin_token_id
                ):
                    yield self._create_error_response(
                        "指定项目与续写视频的来源项目或账号不一致", status_code=400
                    )
                    return
                required_token_id = required_token_id or origin_token_id

        # 向用户展示开始信息
        if stream:
            yield self._create_stream_chunk(
                f"✨ {'视频' if generation_type == 'video' else '图片'}生成任务已启动\n",
                role="assistant",
            )
            request_log_state["id"] = await self._log_request(
                token_id=None,
                operation=request_operation,
                request_data=request_payload,
                response_data={
                    "status": "processing",
                    "status_text": "started",
                    "progress": 0,
                    "request_id": request_id,
                },
                status_code=102,
                duration=0,
                status_text="started",
                progress=0,
            )

        # 1.5 进入生成队列（按 image / video 独立 FIFO 通道排队）
        queue_lane = "video" if generation_type == "video" else "image"
        queue_manager = getattr(self, "generation_queue", None)
        queue_ticket = None
        # Pre-queue fast-fail: if every eligible token is already in cooldown (and no probe is due),
        # reject immediately with 503 + Retry-After instead of making clients wait 300s in queue.
        if self.load_balancer is not None and hasattr(
            self.load_balancer, "check_pre_queue_fast_fail"
        ):
            try:
                fast_fail_msg, fast_fail_retry = (
                    await self.load_balancer.check_pre_queue_fast_fail(
                        for_image_generation=(generation_type != "video"),
                        for_video_generation=(generation_type == "video"),
                        model=model,
                    )
                )
            except Exception:
                fast_fail_msg, fast_fail_retry = None, 0
            if fast_fail_msg:
                fallback_model = self._resolve_quota_fallback_model(model)
                if fallback_model and hasattr(self.load_balancer, "count_eligible_tokens"):
                    try:
                        fb_eligible = await self.load_balancer.count_eligible_tokens(
                            for_image_generation=(generation_type != "video"),
                            for_video_generation=(generation_type == "video"),
                            model=fallback_model,
                        )
                    except Exception:
                        fb_eligible = 0
                    if fb_eligible > 0:
                        perf_trace["quota_fallback_from"] = model
                        perf_trace["quota_fallback_to"] = fallback_model
                        debug_logger.log_warning(
                            f"[GENERATION] 模型 {model} 池耗尽，按配置自动降级至 {fallback_model} (eligible={fb_eligible})"
                        )
                        model = fallback_model
                        model_config = MODEL_CONFIG[model]
                        perf_trace["model"] = model
                        fast_fail_msg = None
            if fast_fail_msg:
                duration = time.time() - start_time
                next_rec_sec, next_rec_at = await self._get_next_recovery_headers(
                    for_image_generation=(generation_type != "video"),
                    for_video_generation=(generation_type == "video"),
                    model=model,
                )
                perf_trace["status"] = "failed"
                perf_trace["total_ms"] = int(duration * 1000)
                perf_trace["error"] = fast_fail_msg
                perf_trace["fast_failed_pre_queue"] = True
                if next_rec_at:
                    perf_trace["next_recovery_at"] = next_rec_at
                debug_logger.log_warning(
                    f"[GENERATION] 队列前快速失败 (all tokens in cooldown): {fast_fail_msg}"
                )
                record_generation_result(generation_type, "no_token", duration)
                record_pool_exhausted(generation_type)
                self._notify_pool_alert(
                    event="pool_exhausted",
                    severity="critical",
                    message=f"All eligible tokens exhausted for {queue_lane} model {model}",
                    dedupe_key=f"pool_exhausted:{queue_lane}:{model}",
                    details={
                        "model": model,
                        "lane": queue_lane,
                        "retry_after": fast_fail_retry,
                        "next_recovery_at": next_rec_at,
                    },
                )
                request_log_state["finalized"] = True
                await self._log_request(
                    token_id=None,
                    operation=request_operation,
                    request_data=request_payload,
                    response_data={"error": fast_fail_msg, "performance": perf_trace},
                    status_code=429,
                    duration=duration,
                    log_id=request_log_state.get("id"),
                    status_text="failed",
                    progress=request_log_state.get("progress", 0),
                )
                if stream:
                    yield self._create_stream_chunk(f"错误: {fast_fail_msg}\n")
                yield self._create_error_response(
                    fast_fail_msg,
                    status_code=429,
                    retry_after=fast_fail_retry,
                    next_recovery_at=next_rec_at,
                    next_recovery_seconds=next_rec_sec,
                )
                return

        queue_ctx = None
        queue_lease = None
        eligible_token_count: Optional[int] = None
        if queue_manager is not None:
            queue_wait_started_at = time.monotonic()
            model_effective_concurrency: Optional[int] = None
            lane_effective_concurrency: Optional[int] = None
            queue_model_key = normalize_quota_model_family(model) or model
            if self.load_balancer is not None and hasattr(
                self.load_balancer, "count_eligible_tokens"
            ):
                try:
                    per_tok_safe = max(
                        1,
                        min(
                            16,
                            int(
                                os.environ.get(
                                    "FLOW2API_PER_TOKEN_SAFE_CONCURRENCY", "2"
                                )
                                or 2
                            ),
                        ),
                    )
                except Exception:
                    per_tok_safe = 2
                try:
                    single_cap = max(
                        1,
                        int(
                            os.environ.get(
                                "FLOW2API_SINGLE_TOKEN_MAX_CONCURRENCY", "1"
                            )
                            or 1
                        ),
                    )
                except Exception:
                    single_cap = 1

                def _compute_cap_from_count(count_val: int) -> int:
                    if count_val <= 0:
                        return 1
                    if count_val == 1:
                        return min(per_tok_safe, single_cap)
                    return max(1, count_val * per_tok_safe)

                try:
                    eligible_token_count = await self.load_balancer.count_eligible_tokens(
                        for_image_generation=(generation_type != "video"),
                        for_video_generation=(generation_type == "video"),
                        model=model,
                    )
                    if eligible_token_count is not None:
                        perf_trace["eligible_tokens"] = eligible_token_count
                        if eligible_token_count == 1:
                            self._notify_pool_alert(
                                event="pool_low_capacity",
                                severity="warning",
                                message=f"Only 1 eligible token remaining for {queue_lane} model {model}",
                                dedupe_key=f"pool_low:{queue_lane}:{model}",
                                details={"model": model, "lane": queue_lane, "eligible_tokens": 1},
                            )
                        model_effective_concurrency = _compute_cap_from_count(
                            int(eligible_token_count)
                        )
                        perf_trace["effective_queue_concurrency"] = (
                            model_effective_concurrency
                        )
                except Exception:
                    eligible_token_count = None

                try:
                    lane_eligible_count = await self.load_balancer.count_eligible_tokens(
                        for_image_generation=(generation_type != "video"),
                        for_video_generation=(generation_type == "video"),
                        model=None,
                    )
                    if lane_eligible_count is not None:
                        lane_effective_concurrency = _compute_cap_from_count(
                            int(lane_eligible_count)
                        )
                        if model_effective_concurrency is not None:
                            lane_effective_concurrency = max(
                                lane_effective_concurrency,
                                model_effective_concurrency,
                            )
                except Exception:
                    lane_effective_concurrency = None
            try:
                if hasattr(queue_manager, "reserve"):
                    reserve_sig = inspect.signature(queue_manager.reserve)
                    reserve_has_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in reserve_sig.parameters.values()
                    )
                    reserve_kwargs: Dict[str, Any] = {"request_id": request_id}
                    accepts_eff = (
                        "effective_concurrency" in reserve_sig.parameters
                        or reserve_has_var_kw
                    )
                    accepts_model = (
                        "model" in reserve_sig.parameters or reserve_has_var_kw
                    )
                    accepts_model_conc = (
                        "model_concurrency" in reserve_sig.parameters
                        or reserve_has_var_kw
                    )
                    if accepts_eff:
                        reserve_kwargs["effective_concurrency"] = (
                            lane_effective_concurrency
                            if accepts_model_conc
                            else model_effective_concurrency
                        )
                    if accepts_model:
                        reserve_kwargs["model"] = queue_model_key
                    if accepts_model_conc:
                        reserve_kwargs["model_concurrency"] = (
                            model_effective_concurrency
                        )
                    queue_ticket = queue_manager.reserve(
                        queue_lane, **reserve_kwargs
                    )
                    if (
                        isinstance(perf_trace, dict)
                        and getattr(queue_ticket, "max_concurrency", 0) > 0
                    ):
                        raw_eff = perf_trace.get("effective_queue_concurrency")
                        if raw_eff is not None:
                            perf_trace["effective_queue_concurrency"] = max(
                                1, min(int(queue_ticket.max_concurrency), int(raw_eff))
                            )
                        else:
                            perf_trace["effective_queue_concurrency"] = int(
                                queue_ticket.max_concurrency
                            )
                    if queue_ticket.initial_position > 0:
                        await self._update_request_log_progress(
                            request_log_state,
                            status_text=f"queued (#{queue_ticket.initial_position})",
                            progress=2,
                        )
                        if stream:
                            yield self._create_stream_chunk(
                                f"排队中 (第 {queue_ticket.initial_position} 位)...\n"
                            )
                    queue_lease = await queue_ticket.wait()
                else:
                    queued_positions: List[int] = []

                    async def _on_queued(position: int, _active: int, _max_conc: int):
                        queued_positions.append(position)
                        await self._update_request_log_progress(
                            request_log_state,
                            status_text=f"queued (#{position})",
                            progress=2,
                        )

                    queue_ctx = queue_manager.acquire(
                        queue_lane, request_id=request_id, on_queued=_on_queued
                    )
                    queue_lease = await queue_ctx.__aenter__()
                    if stream and queued_positions:
                        yield self._create_stream_chunk(
                            f"排队中 (第 {queued_positions[0]} 位)...\n"
                        )
            except (
                GenerationDrainingError,
                GenerationQueueFullError,
                GenerationQueueTimeoutError,
            ) as q_err:
                if queue_ticket is not None:
                    queue_ticket.abort()
                error_msg = str(q_err)
                retry_after = int(getattr(q_err, "retry_after_seconds", 5) or 5)
                duration = time.time() - start_time
                perf_trace["queue_wait_ms"] = int(
                    round((time.monotonic() - queue_wait_started_at) * 1000.0)
                )
                perf_trace["queue_position"] = (
                    queue_ticket.initial_position if queue_ticket is not None else 0
                )
                perf_trace["status"] = "failed"
                perf_trace["total_ms"] = int(duration * 1000)
                perf_trace["error"] = error_msg
                debug_logger.log_warning(f"[GENERATION] 队列拒绝/超时: {error_msg}")
                record_generation_result(generation_type, "failed", duration)
                request_log_state["finalized"] = True
                await self._log_request(
                    token_id=None,
                    operation=request_operation,
                    request_data=request_payload,
                    response_data={"error": error_msg, "performance": perf_trace},
                    status_code=503,
                    duration=duration,
                    log_id=request_log_state.get("id"),
                    status_text="failed",
                    progress=request_log_state.get("progress", 0),
                )
                if stream:
                    yield self._create_stream_chunk(f"错误: {error_msg}\n")
                yield self._create_error_response(
                    error_msg, status_code=503, retry_after=retry_after
                )
                return
            except (asyncio.CancelledError, GeneratorExit):
                if queue_ticket is not None:
                    queue_ticket.abort(is_cancelled=True)
                if (
                    not request_log_state.get("finalized")
                    and not request_log_state.get("cancelled_recorded")
                ):
                    request_log_state["cancelled_recorded"] = True
                    request_log_state["finalized"] = True
                    error_msg = "生成已取消: 客户端连接已断开"
                    duration = time.time() - start_time
                    record_generation_result(
                        generation_type or "unknown", "cancelled", duration
                    )
                    perf_trace["queue_wait_ms"] = int(
                        round((time.monotonic() - queue_wait_started_at) * 1000.0)
                    )
                    perf_trace["queue_position"] = (
                        queue_ticket.initial_position if queue_ticket is not None else 0
                    )
                    perf_trace["status"] = "cancelled"
                    perf_trace["total_ms"] = int(duration * 1000)
                    perf_trace["error"] = error_msg
                    try:
                        logged_id = await self._log_request(
                            token_id=None,
                            operation=request_operation,
                            request_data=request_payload,
                            response_data={"error": error_msg, "performance": perf_trace},
                            status_code=499,
                            duration=duration,
                            log_id=request_log_state.get("id"),
                            status_text="cancelled",
                            progress=request_log_state.get("progress", 0),
                        )
                        if logged_id and not request_log_state.get("id"):
                            request_log_state["id"] = logged_id
                    except Exception:
                        pass
                raise
            except BaseException as exc:
                if queue_ticket is not None:
                    queue_ticket.abort(is_cancelled=isinstance(exc, GeneratorExit))
                raise

            if queue_lease is not None:
                perf_trace["queue_wait_ms"] = queue_lease.wait_ms
                perf_trace["queue_position"] = queue_lease.initial_position

        try:
            async with contextlib.aclosing(
                self._run_generation_attempts(
                    model=model,
                    model_config=model_config,
                    prompt=prompt,
                    images=images,
                    stream=stream,
                    video_media_id=video_media_id,
                    thinking_level=thinking_level,
                    segment_edits=segment_edits,
                    aspect_ratio_override=aspect_ratio_override,
                    count=count,
                    image_count=image_count,
                    seed=seed,
                    video_bytes=video_bytes,
                    video_mime_type=video_mime_type,
                    video_duration_seconds=video_duration_seconds,
                    source_videos=source_videos,
                    project_id_override=project_id_override,
                    project_name_override=project_name_override,
                    required_token_id=required_token_id,
                    extend_origin=extend_origin,
                    extend_origin_looked_up=True,
                    character_ids=character_ids,
                    reference_audio_id=reference_audio_id,
                    reference_audio_ids=reference_audio_ids,
                    generation_type=generation_type,
                    request_operation=request_operation,
                    request_payload=request_payload,
                    request_id=request_id,
                    start_time=start_time,
                    perf_trace=perf_trace,
                    response_state=response_state,
                    request_log_state=request_log_state,
                )
            ) as attempts_gen:
                async for chunk in attempts_gen:
                    yield chunk
        except (asyncio.CancelledError, GeneratorExit):
            if (
                not request_log_state.get("finalized")
                and not request_log_state.get("cancelled_recorded")
            ):
                request_log_state["cancelled_recorded"] = True
                request_log_state["finalized"] = True
                error_msg = "生成已取消: 客户端连接已断开"
                duration = time.time() - start_time
                record_generation_result(
                    generation_type or "unknown", "cancelled", duration
                )
                perf_trace["status"] = "cancelled"
                perf_trace["total_ms"] = int(duration * 1000)
                perf_trace["error"] = error_msg
                try:
                    logged_id = await self._log_request(
                        token_id=None,
                        operation=request_operation,
                        request_data=request_payload,
                        response_data={"error": error_msg, "performance": perf_trace},
                        status_code=499,
                        duration=duration,
                        log_id=request_log_state.get("id"),
                        status_text="cancelled",
                        progress=request_log_state.get("progress", 0),
                    )
                    if logged_id and not request_log_state.get("id"):
                        request_log_state["id"] = logged_id
                except Exception:
                    pass
            raise
        finally:
            if queue_ticket is not None:
                queue_ticket.release()
            elif queue_ctx is not None:
                await queue_ctx.__aexit__(None, None, None)
            _input_binary_bytes = (
                sum(len(b) for b in images if isinstance(b, (bytes, bytearray)))
                if images
                else 0
            ) + (
                len(video_bytes)
                if isinstance(video_bytes, (bytes, bytearray))
                else 0
            ) + (
                sum(
                    len(b)
                    for b in source_videos
                    if isinstance(b, (bytes, bytearray))
                )
                if source_videos
                else 0
            )
            if (
                _input_binary_bytes >= LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES
                or model_config.get("upsample") == "UPSAMPLE_IMAGE_RESOLUTION_4K"
            ):
                maybe_trim_process_memory()

    async def _run_generation_attempts(
        self,
        *,
        model: str,
        model_config: Dict[str, Any],
        prompt: str,
        images: Optional[List[bytes]],
        stream: bool,
        video_media_id: Optional[str],
        thinking_level: Optional[str],
        segment_edits: Optional[List[Any]],
        aspect_ratio_override: Optional[str],
        count: int = 1,
        image_count: Optional[int] = None,
        seed: Optional[int] = None,
        video_bytes: Optional[bytes] = None,
        video_mime_type: Optional[str] = None,
        video_duration_seconds: Optional[float] = None,
        source_videos: Optional[List[bytes]] = None,
        project_id_override: Optional[str] = None,
        project_name_override: Optional[str] = None,
        required_token_id: Optional[int] = None,
        extend_origin: Optional[Tuple[Optional[int], str]] = None,
        extend_origin_looked_up: bool = False,
        character_ids: Optional[List[str]] = None,
        reference_audio_id: Optional[str] = None,
        reference_audio_ids: Optional[List[str]] = None,
        generation_type: str,
        request_operation: str,
        request_payload: Dict[str, Any],
        request_id: str,
        start_time: float,
        perf_trace: Dict[str, Any],
        response_state: Dict[str, Any],
        request_log_state: Dict[str, Any],
    ) -> AsyncGenerator:
        # 2. 选择Token（账号配额耗尽/代理异常时自动切换到其他账号重试）
        failed_token_ids: set = set()
        promoted_proxy_token_ids: set = set()
        last_failover_error: Optional[str] = None
        failover_summary: List[str] = []
        risk_failures = 0
        transport_failures = 0
        if (
            not extend_origin_looked_up
            and extend_origin is None
            and generation_type == "video"
            and video_media_id
            and model_config.get("video_type") in {"extend", "edit"}
        ):
            extend_origin = await self._get_video_media_origin(video_media_id)
        image_sha256s: Optional[set[str]] = None
        if images:
            image_sha256s = {hashlib.sha256(img).hexdigest() for img in images if img}

        async def _finalize_generation_success(current_token) -> None:
            if request_log_state.get("finalized"):
                return
            is_video = generation_type == "video"
            usage_scope = "video" if is_video else "image"
            if current_token is not None:
                await self.token_manager.record_usage(current_token.id, is_video=is_video)
                # 重置错误计数 (请求成功时递增成功计数并清空连续错误计数)
                await self.token_manager.record_success(current_token.id)
                was_quota_recovered = bool(
                    self.load_balancer.record_generation_success(
                        current_token.id, usage_scope, model=model
                    )
                    if hasattr(self.load_balancer, "record_generation_success")
                    else self.load_balancer.clear_quota_cooldown(
                        current_token.id, usage_scope, model=model
                    )
                )
                await self._record_quota_telemetry_success(
                    current_token, usage_scope, model, recovered=was_quota_recovered
                )
                estimated_cost = estimate_model_credit_cost(
                    model,
                    user_paygate_tier=getattr(current_token, "user_paygate_tier", None),
                    for_image_generation=(not is_video),
                    for_video_generation=is_video,
                    model_config=model_config,
                )
                if estimated_cost > 0:
                    new_balance: Optional[int] = None
                    deduct_fn = getattr(self.token_manager, "deduct_credits", None)
                    if inspect.iscoroutinefunction(deduct_fn):
                        try:
                            new_balance = await deduct_fn(current_token.id, estimated_cost)
                        except Exception:
                            new_balance = None
                    if new_balance is not None:
                        current_token.credits = new_balance
                    elif isinstance(getattr(current_token, "credits", None), int):
                        current_token.credits = max(
                            0, int(current_token.credits) - estimated_cost
                        )
                        new_balance = current_token.credits
                    post_gen_refresh_thresh = 60
                    try:
                        raw_refresh = os.environ.get(
                            "FLOW2API_POST_GEN_CREDIT_REFRESH_THRESHOLD", ""
                        )
                        if raw_refresh.strip():
                            post_gen_refresh_thresh = max(0, int(raw_refresh.strip()))
                    except Exception:
                        post_gen_refresh_thresh = 60
                    effective_refresh_thresh = (
                        max(post_gen_refresh_thresh, estimated_cost * 2)
                        if post_gen_refresh_thresh > 0
                        else 0
                    )
                    if (
                        new_balance is not None
                        and effective_refresh_thresh > 0
                        and new_balance <= effective_refresh_thresh
                    ):
                        self._schedule_low_credit_refresh(current_token.id)
                egress_mgr = getattr(self, "egress_failover_manager", None)
                if egress_mgr is not None and hasattr(
                    egress_mgr, "record_generation_success"
                ):
                    try:
                        egress_mgr.record_generation_success(
                            current_token.id,
                            proxy_url=getattr(current_token, "proxy_url", None),
                        )
                    except TypeError:
                        egress_mgr.record_generation_success(current_token.id)

            debug_logger.log_info(f"[GENERATION] ✅ 生成成功完成")

            # 7. 记录成功日志
            duration = time.time() - start_time
            record_generation_result(generation_type, "success", duration)
            perf_trace["status"] = "success"
            perf_trace["total_ms"] = int(duration * 1000)
            captcha_ms = self._extract_total_captcha_ms(perf_trace)
            if captcha_ms is not None:
                perf_trace["captcha_ms"] = captcha_ms
            # 日志中保留更完整的 prompt，避免管理页只看到过短内容
            prompt_for_log_final = (
                prompt if len(prompt) <= 2000 else f"{prompt[:2000]}...(truncated)"
            )

            # 构建响应数据，包含生成的URL
            response_data = {
                "status": "success",
                "model": model,
                "prompt": prompt_for_log_final,
                "performance": perf_trace,
            }

            # 添加生成的URL（如果有）
            if response_state.get("url"):
                response_data["url"] = response_state["url"]
            if response_state.get("generated_assets"):
                response_data["generated_assets"] = response_state["generated_assets"]
            image_perf = (
                perf_trace.get("image_generation", {})
                if isinstance(perf_trace, dict)
                else {}
            )
            video_perf = (
                perf_trace.get("video_generation", {})
                if isinstance(perf_trace, dict)
                else {}
            )
            debug_logger.log_info(
                f"[PERF] [{request_id}] total={perf_trace.get('total_ms', 0)}ms, "
                f"select={perf_trace.get('token_select_ms', 0)}ms, "
                f"ensure_at={perf_trace.get('ensure_at_ms', 0)}ms, "
                f"project={perf_trace.get('ensure_project_ms', 0)}ms, "
                f"pipeline={perf_trace.get('generation_pipeline_ms', 0)}ms, "
                f"captcha={perf_trace.get('captcha_ms', 0)}ms, "
                f"slot_wait={image_perf.get('slot_wait_ms', 0)}ms, "
                f"launch_queue={image_perf.get('launch_queue_wait_ms', 0)}ms, "
                f"launch_stagger={image_perf.get('launch_stagger_wait_ms', 0)}ms, "
                f"video_slot_wait={video_perf.get('slot_wait_ms', 0)}ms"
            )

            request_log_state["finalized"] = True
            await self._log_request(
                current_token.id if current_token is not None else selected_token_id,
                request_operation,
                request_payload,
                response_data,
                200,
                duration,
                log_id=request_log_state.get("id"),
                status_text="completed",
                progress=100,
            )

        for token_attempt in range(MAX_TOKEN_FAILOVER_ATTEMPTS):
            token = None
            selected_token_id = None
            selected_token_ref = None
            probe_lease: Dict[str, Any] = {}
            credit_lease: Dict[str, Any] = {}
            is_quota_probe = False
            generation_result = self._create_generation_result()
            pending_token_state = {"active": False}
            supports_credit_lease = bool(
                self.load_balancer
                and hasattr(self.load_balancer, "release_credit_reservation")
            )
            try:
                if token_attempt > 0 and hasattr(
                    self.flow_client, "clear_request_fingerprint"
                ):
                    self.flow_client.clear_request_fingerprint()
                # 选择本次尝试的 Token
                debug_logger.log_info(f"[GENERATION] 正在选择可用Token...")
                token_select_started_at = time.time()

                if generation_type != "video":
                    preferred_tiebreak_token_id = (
                        await self._find_upload_cache_affinity_token_id_async(
                            image_sha256s, exclude_token_ids=failed_token_ids
                        )
                        if image_sha256s
                        else None
                    )
                    select_kwargs: Dict[str, Any] = {
                        "for_image_generation": True,
                        "model": model,
                        "reserve": False,
                        "enforce_concurrency_filter": False,
                        "track_pending": True,
                        "exclude_token_ids": failed_token_ids,
                        "skip_quota_exhausted": True,
                        "allow_quota_probe": token_attempt == 0,
                        "probe_lease_out": probe_lease,
                    }
                    if required_token_id is not None:
                        select_kwargs["required_token_id"] = required_token_id
                    if preferred_tiebreak_token_id is not None:
                        select_kwargs["preferred_tiebreak_token_id"] = (
                            preferred_tiebreak_token_id
                        )
                    if supports_credit_lease:
                        select_kwargs["credit_lease_out"] = credit_lease
                    token = await self.load_balancer.select_token(**select_kwargs)
                else:
                    video_preferred_tiebreak_id = (
                        await self._find_upload_cache_affinity_token_id_async(
                            image_sha256s, exclude_token_ids=failed_token_ids
                        )
                        if (image_sha256s and not extend_origin)
                        else None
                    )
                    video_select_kwargs: Dict[str, Any] = {
                        "for_video_generation": True,
                        "model": model,
                        "reserve": False,
                        "enforce_concurrency_filter": False,
                        "track_pending": True,
                        "exclude_token_ids": failed_token_ids,
                        "preferred_token_id": extend_origin[0] if extend_origin else None,
                        "skip_quota_exhausted": True,
                        "allow_quota_probe": (token_attempt == 0),
                        "probe_lease_out": probe_lease,
                    }
                    if required_token_id is not None:
                        video_select_kwargs["required_token_id"] = required_token_id
                    if video_preferred_tiebreak_id is not None:
                        video_select_kwargs["preferred_tiebreak_token_id"] = (
                            video_preferred_tiebreak_id
                        )
                    if supports_credit_lease:
                        video_select_kwargs["credit_lease_out"] = credit_lease
                    token = await self.load_balancer.select_token(**video_select_kwargs)
                perf_trace["token_select_ms"] = int(
                    (time.time() - token_select_started_at) * 1000
                )
                if not token and promoted_proxy_token_ids:
                    # No other healthy token is available, so retry token(s) whose egress
                    # proxy just failed over to a freshly probed healthy slot.
                    failed_token_ids.difference_update(promoted_proxy_token_ids)
                    promoted_proxy_token_ids.clear()
                    probe_lease.clear()
                    if generation_type != "video":
                        retry_kwargs = dict(select_kwargs)
                        retry_kwargs["exclude_token_ids"] = failed_token_ids
                        retry_kwargs["probe_lease_out"] = probe_lease
                        token = await self.load_balancer.select_token(**retry_kwargs)
                    else:
                        retry_kwargs = dict(video_select_kwargs)
                        retry_kwargs["exclude_token_ids"] = failed_token_ids
                        retry_kwargs["probe_lease_out"] = probe_lease
                        token = await self.load_balancer.select_token(**retry_kwargs)

                if not token:
                    error_msg = (
                        "指定项目所属账号不可用" if required_token_id is not None else None
                    )
                    no_token_retry_after = 10
                    if not error_msg and self.load_balancer and hasattr(
                        self.load_balancer, "get_unavailable_reason"
                    ):
                        error_msg = await self.load_balancer.get_unavailable_reason(
                            for_image_generation=(generation_type != "video"),
                            for_video_generation=(generation_type == "video"),
                            model=model,
                        )
                    if self.load_balancer and hasattr(
                        self.load_balancer, "get_quota_cooldown_retry_after"
                    ):
                        cooldown_retry = (
                            await self.load_balancer.get_quota_cooldown_retry_after(
                                for_image_generation=(generation_type != "video"),
                                for_video_generation=(generation_type == "video"),
                                model=model,
                            )
                        )
                        if cooldown_retry is not None:
                            no_token_retry_after = cooldown_retry
                    if not error_msg:
                        error_msg = self._get_no_token_error_message(generation_type)
                    if last_failover_error:
                        error_msg = (
                            f"{last_failover_error}（已尝试 {len(failed_token_ids)} 个账号均失败: "
                            f"{', '.join(failover_summary)}；没有其他可切换的账号）"
                        )
                    next_rec_sec, next_rec_at = await self._get_next_recovery_headers(
                        for_image_generation=(generation_type != "video"),
                        for_video_generation=(generation_type == "video"),
                        model=model,
                    )
                    if next_rec_at:
                        perf_trace["next_recovery_at"] = next_rec_at
                    duration = time.time() - start_time
                    perf_trace["status"] = "failed"
                    perf_trace["total_ms"] = int(duration * 1000)
                    perf_trace["error"] = error_msg
                    debug_logger.log_error(f"[GENERATION] {error_msg}")
                    record_generation_result(
                        generation_type, "no_token", duration
                    )
                    record_pool_exhausted(generation_type)
                    self._notify_pool_alert(
                        event="pool_exhausted",
                        severity="critical",
                        message=f"No eligible token available for {generation_type} model {model}",
                        dedupe_key=f"pool_exhausted:{generation_type}:{model}",
                        details={
                            "model": model,
                            "retry_after": no_token_retry_after,
                            "next_recovery_at": next_rec_at,
                        },
                    )
                    no_token_status_code = 503 if required_token_id is not None else 429
                    request_log_state["finalized"] = True
                    await self._log_request(
                        None,
                        request_operation,
                        request_payload,
                        {"error": error_msg, "performance": perf_trace},
                        no_token_status_code,
                        duration,
                        log_id=request_log_state.get("id"),
                        status_text="failed",
                        progress=request_log_state.get("progress", 0),
                    )
                    if stream:
                        yield self._create_stream_chunk(f"错误: {error_msg}\n")
                    yield self._create_error_response(
                        error_msg,
                        status_code=no_token_status_code,
                        retry_after=no_token_retry_after,
                        next_recovery_at=next_rec_at,
                        next_recovery_seconds=next_rec_sec,
                    )
                    return

                selected_token_id = token.id
                selected_token_ref = token
                is_quota_probe = bool(probe_lease.get("lease_token"))
                debug_logger.log_info(f"[GENERATION] 已选择Token: {selected_token_id} ({token.email})")
                try:
                    from .egress_failover import extract_proxy_policy

                    egress_slot = extract_proxy_policy(getattr(token, "proxy_url", None))
                    if egress_slot:
                        perf_trace["egress_slot"] = egress_slot
                except Exception:
                    pass
                pending_token_state["active"] = True

                await self._update_request_log_progress(
                    request_log_state,
                    token_id=selected_token_id,
                    status_text="token_selected",
                    progress=8,
                    response_extra={"token_email": token.email},
                )

                # 3. 确保AT有效
                debug_logger.log_info(f"[GENERATION] 检查Token AT有效性...")
                if stream:
                    yield self._create_stream_chunk("初始化生成环境...\n")

                await self._update_request_log_progress(
                    request_log_state,
                    token_id=selected_token_id,
                    status_text="token_ready",
                    progress=15,
                )
                ensure_at_started_at = time.time()
                token = await self.token_manager.ensure_valid_token(token)
                perf_trace["ensure_at_ms"] = int(
                    (time.time() - ensure_at_started_at) * 1000
                )
                if not token:
                    error_msg = "Token AT无效或刷新失败"
                    duration = time.time() - start_time
                    debug_logger.log_error(f"[GENERATION] {error_msg}")
                    record_generation_result(
                        generation_type, "failed", duration
                    )
                    perf_trace["status"] = "failed"
                    perf_trace["total_ms"] = int(duration * 1000)
                    perf_trace["error"] = error_msg
                    request_log_state["finalized"] = True
                    await self._log_request(
                        selected_token_id,
                        request_operation,
                        request_payload,
                        {"error": error_msg, "performance": perf_trace},
                        503,
                        duration,
                        log_id=request_log_state.get("id"),
                        status_text="failed",
                        progress=request_log_state.get("progress", 0),
                    )
                    if stream:
                        yield self._create_stream_chunk(f"错误: {error_msg}\n")
                    yield self._create_error_response(error_msg, status_code=503)
                    return

                # 4. 确保Project存在
                debug_logger.log_info(f"[GENERATION] 检查/创建Project...")

                if not supports_model_for_tier(model, token.user_paygate_tier):
                    required_tier = get_required_paygate_tier_for_model(model)
                    error_msg = (
                        "当前模型需要 "
                        + get_paygate_tier_label(required_tier)
                        + " 账号: "
                        + model
                    )
                    duration = time.time() - start_time
                    debug_logger.log_error(f"[GENERATION] {error_msg}")
                    record_generation_result(
                        generation_type, "failed", duration
                    )
                    perf_trace["status"] = "failed"
                    perf_trace["total_ms"] = int(duration * 1000)
                    perf_trace["error"] = error_msg
                    request_log_state["finalized"] = True
                    await self._log_request(
                        selected_token_id,
                        request_operation,
                        request_payload,
                        {"error": error_msg, "performance": perf_trace},
                        403,
                        duration,
                        log_id=request_log_state.get("id"),
                        status_text="failed",
                        progress=request_log_state.get("progress", 0),
                    )
                    if stream:
                        yield self._create_stream_chunk(f"错误: {error_msg}\n")
                    yield self._create_error_response(error_msg, status_code=403)
                    return

                ensure_project_started_at = time.time()
                explicit_project_id = str(project_id_override or "").strip() or None
                explicit_project_name = str(project_name_override or "").strip() or None
                if explicit_project_id or explicit_project_name:
                    if hasattr(self.token_manager, "resolve_or_create_project"):
                        project_id, _, _ = (
                            await self.token_manager.resolve_or_create_project(
                                token.id,
                                project_id=explicit_project_id,
                                project_name=explicit_project_name,
                            )
                        )
                        required_token_id = token.id
                    elif explicit_project_id:
                        project_id = explicit_project_id
                    else:
                        project_id = await self.token_manager.ensure_project_exists(
                            token.id
                        )
                else:
                    affinity_project_id = (
                        await self._find_upload_cache_affinity_project_id_async(
                            token.id, image_sha256s
                        )
                        if (image_sha256s and not extend_origin)
                        else None
                    )
                    if affinity_project_id:
                        project_id = affinity_project_id
                    else:
                        project_id = await self.token_manager.ensure_project_exists(
                            token.id
                        )
                if extend_origin and not explicit_project_id:
                    origin_token_id, origin_project_id = extend_origin
                    if origin_token_id is None or origin_token_id == token.id:
                        project_id = origin_project_id or project_id
                    else:
                        debug_logger.log_warning(
                            f"[VIDEO_ORIGIN] Extend media {video_media_id} belongs to token {origin_token_id}, "
                            f"which is unavailable; falling back to token {token.id} with project {project_id}"
                        )
                perf_trace["ensure_project_ms"] = int(
                    (time.time() - ensure_project_started_at) * 1000
                )
                debug_logger.log_info(f"[GENERATION] Project ID: {project_id}")
                await self._update_request_log_progress(
                    request_log_state,
                    token_id=token.id,
                    status_text="project_ready",
                    progress=22,
                    response_extra={"project_id": project_id},
                )
                prefill_action = (
                    "IMAGE_GENERATION" if generation_type != "video" else "VIDEO_GENERATION"
                )
                await self.flow_client.prefill_remote_browser_pool(
                    project_id=project_id,
                    action=prefill_action,
                    token_id=token.id,
                )

                # 5. 根据类型处理
                generation_pipeline_started_at = time.time()
                if generation_type == "image":
                    debug_logger.log_info(f"[GENERATION] 开始图片生成流程...")
                    async with contextlib.aclosing(
                        self._handle_image_generation(
                            token,
                            project_id,
                            model_config,
                            prompt,
                            images,
                            stream,
                            perf_trace=perf_trace,
                            generation_result=generation_result,
                            response_state=response_state,
                            request_log_state=request_log_state,
                            pending_token_state=pending_token_state,
                            thinking_level=thinking_level,
                            segment_edits=segment_edits,
                            aspect_ratio_override=aspect_ratio_override,
                            image_count=image_count,
                            seed=seed,
                            character_ids=character_ids,
                            is_quota_probe=is_quota_probe,
                        )
                    ) as pipeline_gen:
                        async for chunk in pipeline_gen:
                            yield chunk
                elif generation_type == "svg":
                    debug_logger.log_info(f"[GENERATION] 开始分层 SVG 生成流程...")
                    async with contextlib.aclosing(
                        self._handle_svg_generation(
                            token,
                            project_id,
                            prompt,
                            images,
                            stream,
                            aspect_ratio=aspect_ratio_override,
                            generation_result=generation_result,
                            response_state=response_state,
                        )
                    ) as pipeline_gen:
                        async for chunk in pipeline_gen:
                            yield chunk
                elif generation_type == "layers":
                    debug_logger.log_info(f"[GENERATION] 开始图像拆图层流程...")
                    async with contextlib.aclosing(
                        self._handle_layers_generation(
                            token,
                            project_id,
                            prompt,
                            images,
                            stream,
                            generation_result=generation_result,
                            response_state=response_state,
                        )
                    ) as pipeline_gen:
                        async for chunk in pipeline_gen:
                            yield chunk
                elif generation_type == "segments":
                    debug_logger.log_info(f"[GENERATION] 开始图像对象分割流程...")
                    async with contextlib.aclosing(
                        self._handle_segments_generation(
                            token,
                            project_id,
                            images,
                            stream,
                            generation_result=generation_result,
                            response_state=response_state,
                        )
                    ) as pipeline_gen:
                        async for chunk in pipeline_gen:
                            yield chunk
                else:  # video
                    debug_logger.log_info(f"[GENERATION] 开始视频生成流程...")
                    async with contextlib.aclosing(
                        self._handle_video_generation(
                            token,
                            project_id,
                            model_config,
                            prompt,
                            images,
                            stream,
                            perf_trace=perf_trace,
                            generation_result=generation_result,
                            response_state=response_state,
                            request_log_state=request_log_state,
                            pending_token_state=pending_token_state,
                            video_media_id=video_media_id,
                            video_bytes=video_bytes,
                            video_mime_type=video_mime_type,
                            video_duration_seconds=video_duration_seconds,
                            source_videos=source_videos,
                            aspect_ratio_override=aspect_ratio_override,
                            count=count,
                            seed=seed,
                            character_ids=character_ids,
                            reference_audio_id=reference_audio_id,
                            reference_audio_ids=reference_audio_ids,
                            is_quota_probe=is_quota_probe,
                        )
                    ) as pipeline_gen:
                        async for chunk in pipeline_gen:
                            yield chunk
                perf_trace["generation_pipeline_ms"] = int(
                    (time.time() - generation_pipeline_started_at) * 1000
                )

                # 6. 记录使用
                if not generation_result.get("success"):
                    raw_error_msg = generation_result.get("error_message") or ""
                    error_msg = raw_error_msg or "生成未成功完成"
                    debug_logger.log_warning(
                        f"[GENERATION] 生成未成功，不扣次数: {error_msg}"
                    )
                    policy_refused = (
                        generation_result.get("error_code") == "content_policy_violation"
                        or is_content_policy_error(error_msg)
                    )
                    logged_status_code = (
                        400
                        if policy_refused
                        else int(generation_result.get("status_code") or 500)
                    )
                    failure_error_code = generation_result.get("error_code") or (
                        "content_policy_violation"
                        if policy_refused
                        else "generation_failed"
                    )
                    self._maybe_handle_deprecated_model_key_error(
                        error_msg, model, model_config, images
                    )
                    if token:
                        if is_proxy_transport_error(error_msg):
                            mgr = getattr(self, "egress_failover_manager", None)
                            if mgr is not None:
                                await mgr.record_proxy_failure(
                                    token.id,
                                    error_msg,
                                    failed_proxy_url=getattr(token, "proxy_url", None),
                                )
                        should_count = (
                            generation_result.get("count_token_error", True)
                            and not policy_refused
                            and self._should_count_token_error(raw_error_msg)
                        )
                        if should_count:
                            quarantined = await self._maybe_quarantine_expired_token(
                                token, raw_error_msg
                            )
                            if not quarantined:
                                await self.token_manager.record_error(token.id)
                        else:
                            debug_logger.log_info(
                                f"[GENERATION] 跳过 token 错误计数: token_id={token.id}, reason={str(raw_error_msg)[:200]}"
                            )
                    duration = time.time() - start_time
                    is_client_invalid = (
                        400 <= logged_status_code < 500
                        and logged_status_code not in (429, 499)
                    )
                    record_generation_result(
                        generation_type,
                        "invalid" if is_client_invalid else "failed",
                        duration,
                    )
                    perf_trace["status"] = "failed"
                    perf_trace["total_ms"] = int(duration * 1000)
                    perf_trace["error"] = error_msg
                    prompt_for_log = (
                        prompt if len(prompt) <= 2000 else f"{prompt[:2000]}...(truncated)"
                    )
                    request_log_state["finalized"] = True
                    await self._log_request(
                        token.id if token else selected_token_id,
                        request_operation,
                        request_payload,
                        {"error": error_msg, "performance": perf_trace},
                        logged_status_code,
                        duration,
                        log_id=request_log_state.get("id"),
                        status_text="invalid_request" if is_client_invalid else "failed",
                        progress=request_log_state.get("progress", 0),
                    )
                    if not generation_result.get("error_emitted"):
                        if stream:
                            yield self._create_stream_chunk(f"错误: {error_msg}\n")
                        yield self._create_error_response(
                            error_msg,
                            status_code=logged_status_code,
                            error_code=failure_error_code,
                        )
                    return

                await _finalize_generation_success(token)

            except (asyncio.CancelledError, GeneratorExit):
                if (
                    not request_log_state.get("finalized")
                    and not request_log_state.get("cancelled_recorded")
                ):
                    if generation_result.get("success"):
                        try:
                            await _run_shielded_cleanup(
                                _finalize_generation_success(
                                    token if token is not None else selected_token_ref
                                )
                            )
                        except Exception:
                            pass
                    else:
                        request_log_state["cancelled_recorded"] = True
                        request_log_state["finalized"] = True
                        error_msg = "生成已取消: 客户端连接已断开"
                        debug_logger.log_warning(f"[GENERATION] ⚠️ {error_msg}")
                        duration = time.time() - start_time
                        record_generation_result(
                            generation_type or "unknown", "cancelled", duration
                        )
                        perf_trace["status"] = "cancelled"
                        perf_trace["total_ms"] = int(duration * 1000)
                        perf_trace["error"] = error_msg
                        try:
                            logged_id = await _run_shielded_cleanup(
                                self._log_request(
                                    token.id if token is not None else selected_token_id,
                                    request_operation if generation_type else "generate_unknown",
                                    request_payload if "request_payload" in locals() else {"model": model},
                                    {"error": error_msg, "performance": perf_trace},
                                    499,
                                    duration,
                                    log_id=request_log_state.get("id"),
                                    status_text="cancelled",
                                    progress=request_log_state.get("progress", 0),
                                )
                            )
                            if logged_id and not request_log_state.get("id"):
                                request_log_state["id"] = logged_id
                        except Exception:
                            pass
                raise
            except Exception as e:
                error_msg = f"生成失败: {str(e)}"
                debug_logger.log_error(f"[GENERATION] 生成失败: {error_msg}")
                policy_refused = is_content_policy_error(e)
                is_quota_error = self._is_quota_exhausted_error(e)
                is_soft_throttle = self._is_soft_throttle_error(e)
                is_risk_error = self._is_unusual_activity_error(e)
                is_proxy_err = is_proxy_transport_error(e)
                exc_captcha_ms = self._extract_total_captcha_ms(None, exc=e)
                if exc_captcha_ms is not None:
                    perf_trace['captcha_ms'] = int(perf_trace.get('captcha_ms') or 0) + exc_captcha_ms
                is_captcha_queue_err = self._is_captcha_queue_timeout_error(e)
                err_low_for_cat = str(e or "").lower()
                is_captcha_err = (
                    not is_captcha_queue_err
                    and (
                        "failed to obtain recaptcha" in err_low_for_cat
                        or "recaptcha" in err_low_for_cat
                        or "验证码" in str(e or "")
                    )
                )
                if (
                    token
                    and not policy_refused
                    and (is_quota_error or is_soft_throttle or is_risk_error)
                    # 提交结果不确定时换号可能导致重复生成
                    and not getattr(e, "submission_uncertain", False)
                    and not getattr(e, "outcome_unknown", False)
                ):
                    scope = "image" if generation_type != "video" else "video"
                    if is_quota_error:
                        err_lower = str(e or "").lower()
                        is_credit_error = self._is_credit_exhausted_error(e)
                        is_per_model_daily = (
                            not is_credit_error
                            and "per_model_daily_quota_reached" in err_lower
                        )
                        is_daily_model_quota = (
                            not is_credit_error
                            and (
                                is_per_model_daily
                                or "daily_quota_reached" in err_lower
                            )
                        )
                        credits = (
                            None
                            if is_daily_model_quota
                            else await self._refresh_token_credits(token)
                        )
                        if credits is not None:
                            token.credits = credits
                        token_reset_at = getattr(token, "credits_reset_at", None)
                        if not is_daily_model_quota:
                            get_tok_fn = getattr(self.token_manager, "get_token", None)
                            if inspect.iscoroutinefunction(get_tok_fn):
                                try:
                                    refreshed_tok = await get_tok_fn(token.id)
                                    if refreshed_tok is not None:
                                        token_reset_at = getattr(
                                            refreshed_tok, "credits_reset_at", token_reset_at
                                        )
                                        if getattr(refreshed_tok, "credits", None) is not None:
                                            credits = int(refreshed_tok.credits)
                                            token.credits = credits
                                except Exception:
                                    pass
                        cooldown_seconds = await self._compute_smart_quota_cooldown_seconds(
                            token.id,
                            scope,
                            model,
                            e,
                            is_daily_model_quota=is_daily_model_quota,
                            tier=getattr(token, "user_paygate_tier", None),
                            credits=credits,
                            credits_reset_at=token_reset_at,
                            is_credit_error=is_credit_error,
                        )
                        self.load_balancer.mark_quota_cooldown(
                            token.id,
                            scope,
                            seconds=cooldown_seconds,
                            credits=credits,
                            model=model if is_daily_model_quota else None,
                        )
                        event_type = (
                            "insufficient_credits"
                            if is_credit_error
                            else (
                                "per_model_daily_quota"
                                if is_per_model_daily
                                else ("daily_quota" if is_daily_model_quota else "user_quota")
                            )
                        )
                        await self._record_quota_telemetry_event(
                            token,
                            scope,
                            model,
                            event_type,
                            credits=credits if credits is not None else getattr(token, "credits", None),
                            detail=str(e)[:240],
                        )
                        failover_reason = (
                            "积分不足"
                            if is_credit_error
                            else ("每日模型限额" if is_daily_model_quota else "配额耗尽")
                        )
                        failover_notice = (
                            "当前账号剩余积分不足，正在切换其他账号重试...\n"
                            if is_credit_error
                            else "当前账号配额已用尽，正在切换其他账号重试...\n"
                        )
                    elif is_soft_throttle:
                        throttle_s = parse_upstream_reset_seconds(e) or 35.0
                        if hasattr(self.load_balancer, "mark_soft_throttle"):
                            self.load_balancer.mark_soft_throttle(
                                token.id, scope, seconds=throttle_s, model=model
                            )
                        else:
                            self.load_balancer.mark_risk_cooldown(
                                token.id, scope, seconds=throttle_s
                            )
                        await self._record_quota_telemetry_event(
                            token,
                            scope,
                            model,
                            "soft_throttle",
                            credits=getattr(token, "credits", None),
                            detail=str(e)[:240],
                        )
                        failover_reason = "触发软限速"
                        failover_notice = "当前账号请求频率受限，正在切换其他账号重试...\n"
                    else:
                        risk_failures += 1
                        self.load_balancer.mark_risk_cooldown(token.id, scope)
                        await self._record_quota_telemetry_event(
                            token,
                            scope,
                            model,
                            "risk_cooldown",
                            credits=getattr(token, "credits", None),
                            detail=str(e)[:240],
                        )
                        await self._notify_browser_unusual_activity(token.id, str(e))
                        egress_mgr = getattr(self, "egress_failover_manager", None)
                        if egress_mgr is not None and hasattr(egress_mgr, "record_risk_rejection"):
                            try:
                                await egress_mgr.record_risk_rejection(
                                    token.id,
                                    str(e),
                                    failed_proxy_url=getattr(token, "proxy_url", None),
                                )
                            except Exception as ef_err:
                                debug_logger.log_warning(
                                    f"[GENERATION] egress risk rotation check failed for token {token.id}: {ef_err}"
                                )
                        failover_reason = "触发风控"
                        failover_notice = "当前账号触发风控，正在切换其他账号重试...\n"
                    failed_token_ids.add(token.id)
                    last_failover_error = error_msg
                    failover_summary.append(f"#{token.id} {failover_reason}")
                    perf_trace.setdefault("token_failovers", []).append(
                        {"token_id": token.id, "error": str(e)[:200]}
                    )
                    if (
                        required_token_id is None
                        and token_attempt < MAX_TOKEN_FAILOVER_ATTEMPTS - 1
                        and risk_failures < MAX_RISK_FAILOVER_ATTEMPTS
                    ):
                        debug_logger.log_warning(
                            f"[GENERATION] Token {token.id} {failover_reason}，切换账号重试 "
                            f"({token_attempt + 2}/{MAX_TOKEN_FAILOVER_ATTEMPTS})"
                        )
                        if stream:
                            yield self._create_stream_chunk(failover_notice)
                        continue
                    if len(failover_summary) > 1:
                        error_msg = (
                            f"{error_msg}（已尝试 {len(failed_token_ids)} 个账号均失败: "
                            f"{', '.join(failover_summary)}）"
                        )
                else:
                    is_auth_error_raw = bool(
                        is_fatal_session_auth_error(e)
                        or ("rpc=as29s" in str(e or "").lower() and "401" in str(e or ""))
                        or ("code=401" in str(e or "").lower() and "登录认证失败" in str(e or ""))
                    )
                    is_auth_failover_err = bool(
                        token
                        and is_auth_error_raw
                        and not getattr(e, "submission_uncertain", False)
                        and not getattr(e, "outcome_unknown", False)
                        and token_attempt < MAX_TOKEN_FAILOVER_ATTEMPTS - 1
                    )
                    if is_auth_failover_err:
                        self._notify_pool_alert(
                            event="token_auth_expired",
                            severity="warning",
                            message=f"Token #{token.id} ({getattr(token, 'email', '')}) hit 401 auth failure",
                            dedupe_key=f"auth_expired:{token.id}",
                            details={"token_id": token.id, "error": str(e)[:200]},
                        )
                        quarantined = await self._maybe_quarantine_expired_token(
                            token, e
                        )
                        if not quarantined:
                            await self.token_manager.record_error(token.id)
                        failed_token_ids.add(token.id)
                        failover_reason = "登录态失效(401)"
                        last_failover_error = error_msg
                        failover_summary.append(f"#{token.id} {failover_reason}")
                        perf_trace.setdefault("token_failovers", []).append(
                            {
                                "token_id": token.id,
                                "reason": "auth_expired",
                                "error": str(e)[:200],
                            }
                        )
                        debug_logger.log_warning(
                            f"[GENERATION] Token {token.id} {failover_reason}，切换账号重试 "
                            f"({token_attempt + 2}/{MAX_TOKEN_FAILOVER_ATTEMPTS})"
                        )
                        if stream:
                            yield self._create_stream_chunk(
                                "当前账号登录态异常，正在切换其他账号重试...\n"
                            )
                        continue
                    if (
                        token
                        and (is_proxy_err or is_captcha_queue_err or is_captcha_err)
                        and not getattr(e, "submission_uncertain", False)
                        and not getattr(e, "outcome_unknown", False)
                        and transport_failures < MAX_TRANSPORT_FAILOVER_ATTEMPTS
                        and token_attempt < MAX_TOKEN_FAILOVER_ATTEMPTS - 1
                    ):
                        transport_failures += 1
                        promoted_slot: Optional[str] = None
                        if is_proxy_err:
                            mgr = getattr(self, "egress_failover_manager", None)
                            if mgr is not None:
                                promoted_slot = await mgr.record_proxy_failure(
                                    token.id,
                                    str(e),
                                    failed_proxy_url=getattr(token, "proxy_url", None),
                                )
                            failed_token_ids.add(token.id)
                            if promoted_slot:
                                # Prefer switching to another healthy token first; if none
                                # exists, allow retrying this token on its fresh slot.
                                promoted_proxy_token_ids.add(token.id)
                                failover_reason = f"代理已切换({promoted_slot})"
                                failover_notice = (
                                    f"当前出口代理异常，已自动切换至 {promoted_slot} 重试...\n"
                                )
                            else:
                                failover_reason = "代理连接异常"
                                failover_notice = "当前账号代理连接异常，正在切换其他账号重试...\n"
                        elif is_captcha_queue_err:
                            failover_reason = "打码队列等待超时"
                            failover_notice = "打码队列繁忙，正在稍后重试...\n"
                        else:
                            failover_reason = "打码获取失败"
                            failover_notice = "验证码获取失败，正在重试...\n"
                        last_failover_error = error_msg
                        failover_summary.append(f"#{token.id} {failover_reason}")
                        failover_entry: Dict[str, Any] = {
                            "token_id": token.id,
                            "reason": (
                                "proxy_transport"
                                if is_proxy_err
                                else (
                                    "captcha_queue_timeout"
                                    if is_captcha_queue_err
                                    else "captcha_error"
                                )
                            ),
                            "error": str(e)[:200],
                        }
                        if promoted_slot:
                            failover_entry["promoted_slot"] = promoted_slot
                        perf_trace.setdefault("token_failovers", []).append(
                            failover_entry
                        )
                        debug_logger.log_warning(
                            f"[GENERATION] Token {token.id} {failover_reason}，安全重试 "
                            f"({transport_failures}/{MAX_TRANSPORT_FAILOVER_ATTEMPTS}, "
                            f"attempt {token_attempt + 2}/{MAX_TOKEN_FAILOVER_ATTEMPTS})"
                        )
                        if stream:
                            yield self._create_stream_chunk(failover_notice)
                        if is_captcha_queue_err or is_captcha_err:
                            backoff = self._get_captcha_queue_retry_backoff()
                            if backoff > 0:
                                await asyncio.sleep(backoff)
                        continue
                self._maybe_handle_deprecated_model_key_error(
                    e,
                    model,
                    model_config if "model_config" in locals() else None,
                    images,
                )
                if token:
                    if is_proxy_err:
                        mgr = getattr(self, "egress_failover_manager", None)
                        if mgr is not None:
                            await mgr.record_proxy_failure(
                                token.id,
                                str(e),
                                failed_proxy_url=getattr(token, "proxy_url", None),
                            )
                    if self._should_count_token_error(e):
                        quarantined = await self._maybe_quarantine_expired_token(
                            token, e
                        )
                        if not quarantined:
                            await self.token_manager.record_error(token.id)
                    else:
                        debug_logger.log_info(
                            f"[GENERATION] 跳过 token 错误计数: token_id={token.id}, reason={str(e)[:200]}"
                        )

                # 先将最终失败状态落库，再返回错误响应，避免日志停在 102。
                # 配额/风控/代理瞬断/打码队列超时耗尽后统一返回 503 + Retry-After，避免向上游误报 500；
                # 但提交结果不确定时保留 500，避免上游盲目重试造成重复生成。
                is_submission_uncertain = bool(
                    getattr(e, "submission_uncertain", False)
                    or getattr(e, "outcome_unknown", False)
                )
                is_terminal_auth_error = bool(
                    is_fatal_session_auth_error(e)
                    or ("code=401" in str(e or "").lower() and "登录认证失败" in str(e or ""))
                )
                is_overload_or_transient = (
                    not is_submission_uncertain
                    and (
                        is_quota_error
                        or is_soft_throttle
                        or is_risk_error
                        or is_proxy_err
                        or is_captcha_queue_err
                        or is_captcha_err
                        or is_terminal_auth_error
                    )
                )
                if not is_submission_uncertain and is_quota_error:
                    final_status_code = 429
                    final_retry_after = 30
                elif not is_submission_uncertain and policy_refused:
                    final_status_code = 400
                    final_retry_after = None
                elif not is_submission_uncertain and is_captcha_err:
                    final_status_code = 503
                    final_retry_after = 5
                elif is_overload_or_transient:
                    final_status_code = 503
                    final_retry_after = 30 if is_terminal_auth_error else 10
                else:
                    final_status_code = 500
                    final_retry_after = None
                final_error_code = (
                    "content_policy_violation"
                    if (not is_submission_uncertain and policy_refused)
                    else "generation_failed"
                )
                duration = time.time() - start_time
                record_generation_result(generation_type or "unknown", "failed", duration)
                perf_trace["status"] = "failed"
                perf_trace["total_ms"] = int(duration * 1000)
                perf_trace["error"] = error_msg
                if "captcha_ms" not in perf_trace:
                    captcha_ms = self._extract_total_captcha_ms(perf_trace, exc=e)
                    if captcha_ms is not None:
                        perf_trace["captcha_ms"] = captcha_ms
                fail_cat = self._classify_failure_category(
                    final_status_code, {"error": error_msg}
                )
                print(
                    f"[REQ_FAIL] req={request_id} op={request_operation if generation_type else 'unknown'} "
                    f"model={model} tok={token.id if token else None} "
                    f"slot={perf_trace.get('egress_slot') or '-'} "
                    f"code={final_status_code} cat={fail_cat or 'error'} "
                    f"dur={duration:.1f}s err={str(e)[:180]}",
                    file=sys.stderr,
                    flush=True,
                )
                prompt_for_log = (
                    prompt if len(prompt) <= 2000 else f"{prompt[:2000]}...(truncated)"
                )
                request_log_state["finalized"] = True
                await self._log_request(
                    token.id if token is not None else selected_token_id,
                    request_operation if generation_type else "generate_unknown",
                    request_payload if "request_payload" in locals() else {"model": model},
                    {"error": error_msg, "performance": perf_trace},
                    final_status_code,
                    duration,
                    log_id=request_log_state.get("id"),
                    status_text="failed",
                    progress=request_log_state.get("progress", 0),
                )
                if stream:
                    yield self._create_stream_chunk(f"错误: {error_msg}\n")
                yield self._create_error_response(
                    error_msg,
                    status_code=final_status_code,
                    retry_after=final_retry_after,
                    error_code=final_error_code,
                )
            finally:
                release_token_id = token.id if token is not None else selected_token_id
                if (
                    pending_token_state.get("active")
                    and release_token_id is not None
                    and self.load_balancer
                ):
                    try:
                        await _run_shielded_cleanup(
                            self.load_balancer.release_pending(
                                release_token_id,
                                for_image_generation=(generation_type != "video"),
                                for_video_generation=(generation_type == "video"),
                            )
                        )
                    except Exception:
                        pass
                    finally:
                        pending_token_state["active"] = False

                if (
                    credit_lease.get("lease_id") is not None
                    and self.load_balancer
                    and hasattr(self.load_balancer, "release_credit_reservation")
                ):
                    try:
                        self.load_balancer.release_credit_reservation(
                            credit_lease.pop("lease_id", None)
                        )
                    except Exception:
                        pass

                if (
                    probe_lease.get("lease_token") is not None
                    and release_token_id is not None
                    and self.load_balancer
                ):
                    release_probe_fn = getattr(
                        self.load_balancer, "release_probe_lease", None
                    ) or getattr(self.load_balancer, "release_quota_probe", None)
                    if callable(release_probe_fn):
                        try:
                            release_probe_fn(
                                release_token_id,
                                scope="video" if generation_type == "video" else "image",
                                model=model,
                                lease_token=probe_lease.get("lease_token"),
                                qkeys=probe_lease.get("qkeys"),
                            )
                        except TypeError:
                            release_probe_fn(
                                release_token_id,
                                scope="video" if generation_type == "video" else "image",
                                model=model,
                            )

                cookie_token = token if token is not None else selected_token_ref
                if cookie_token is not None and hasattr(
                    self.token_manager, "persist_rotated_cookies"
                ):
                    try:
                        await _run_shielded_cleanup(
                            self.token_manager.persist_rotated_cookies(cookie_token)
                        )
                    except Exception:
                        pass

            # 本次尝试已成功或以非切换类错误结束
            break

    def _get_no_token_error_message(self, generation_type: str) -> str:
        """获取无可用Token时的详细错误信息"""
        if generation_type != "video":
            return "没有可用的Token进行图片生成。所有Token都处于禁用、冷却、锁定或已过期状态。"
        else:
            return "没有可用的Token进行视频生成。所有Token都处于禁用、冷却、配额耗尽或已过期状态。"

    async def _record_quota_telemetry_success(
        self, token, scope: str, model: str, *, recovered: bool = False
    ) -> None:
        db = getattr(self.token_manager, "db", None)
        if db is None:
            return
        try:
            usage_fn = getattr(db, "record_quota_usage_event", None)
            if callable(usage_fn):
                res = usage_fn(token.id, scope, model)
                if asyncio.iscoroutine(res):
                    await res
            if recovered:
                ev_fn = getattr(db, "record_quota_event", None)
                if callable(ev_fn):
                    res = ev_fn(
                        token.id,
                        scope,
                        model,
                        "recovered",
                        credits=getattr(token, "credits", None),
                        detail="Recovered after cooldown",
                    )
                    if asyncio.iscoroutine(res):
                        counts = await res
                        debug_logger.log_info(
                            f"[QUOTA_TELEMETRY] Token #{token.id} recovered on {model} "
                            f"(rolling_24h={counts.get('rolling_24h')}, kst_day={counts.get('kst_day')})"
                        )
        except Exception as exc:
            debug_logger.log_warning(
                f"[QUOTA_TELEMETRY] failed to record success telemetry: {exc}"
            )

    async def _record_quota_telemetry_event(
        self,
        token,
        scope: str,
        model: str,
        event_type: str,
        *,
        credits: Optional[int] = None,
        detail: str = "",
    ) -> None:
        db = getattr(self.token_manager, "db", None)
        if db is None:
            return
        try:
            ev_fn = getattr(db, "record_quota_event", None)
            if callable(ev_fn):
                res = ev_fn(
                    token.id,
                    scope,
                    model,
                    event_type,
                    credits=credits,
                    detail=detail,
                )
                if asyncio.iscoroutine(res):
                    counts = await res
                    debug_logger.log_warning(
                        f"[QUOTA_TELEMETRY] Token #{token.id} ({getattr(token, 'email', '')}) "
                        f"hit {event_type} on {model}: rolling_24h={counts.get('rolling_24h')}, "
                        f"rolling_1h={counts.get('rolling_1h')}, kst_day={counts.get('kst_day')}, "
                        f"utc_day={counts.get('utc_day')}, credits={credits}"
                    )
        except Exception as exc:
            debug_logger.log_warning(
                f"[QUOTA_TELEMETRY] failed to record quota event: {exc}"
            )

    @staticmethod
    def _is_content_policy_error(error: Any) -> bool:
        """内容安全/政策拒绝错误：属于客户端输入拒绝(400)，不计入 token 错误也不应报 500。"""
        return is_content_policy_error(error)

    @staticmethod
    def _is_credit_exhausted_error(error: Exception) -> bool:
        """账号积分不足：换一个积分充足的账号通常可以成功。"""
        text = str(error or "").lower()
        return any(
            marker in text
            for marker in (
                "public_error_insufficient_credits",
                "insufficient_credits",
                "not_enough_credits",
                "out_of_credits",
                "credits_exhausted",
                "credit_balance_insufficient",
                "error_insufficient_credits",
            )
        )

    @staticmethod
    def _is_quota_exhausted_error(error: Exception) -> bool:
        """账号配额/每日模型限额/积分耗尽：换一个账号通常可以成功。"""
        if GenerationHandler._is_credit_exhausted_error(error):
            return True
        text = str(error or "").lower()
        return any(
            marker in text
            for marker in (
                "public_error_user_quota_reached",
                "public_error_per_model_daily_quota_reached",
                "public_error_per_model_daily_quota_reached_upgradeable",
                "public_error_daily_quota_reached",
            )
        )

    def _schedule_low_credit_refresh(self, token_id: int) -> None:
        """Schedule a throttled background live credit sync after a paid generation on a low-credit token."""
        refresh_fn = getattr(self.token_manager, "refresh_credits", None)
        if not inspect.iscoroutinefunction(refresh_fn):
            return
        cache = getattr(self, "_low_credit_refresh_mono", None)
        if cache is None:
            cache = {}
            self._low_credit_refresh_mono = cache
        now_mono = time.monotonic()
        tid = int(token_id)
        if now_mono - float(cache.get(tid, 0.0) or 0.0) < 60.0:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        cache[tid] = now_mono

        async def _do_refresh() -> None:
            try:
                await asyncio.wait_for(refresh_fn(tid), timeout=15.0)
            except Exception:
                pass

        task = loop.create_task(_do_refresh())
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    @staticmethod
    def _is_soft_throttle_error(error: Exception) -> bool:
        """短期速率软限速：短暂避让并降档 pacing，不计入硬风控或 6h 配额锁。"""
        text = str(error or "").lower()
        if "public_error_unusual_activity" in text:
            return False
        return any(
            marker in text
            for marker in (
                "public_error_user_requests_throttled",
                "public_error_concurrent_limit_reached",
            )
        )

    async def _compute_smart_quota_cooldown_seconds(
        self,
        token_id: int,
        scope: str,
        model: str,
        error: Exception,
        *,
        is_daily_model_quota: bool,
        tier: Optional[str] = None,
        credits: Optional[int] = None,
        credits_reset_at: Optional[Any] = None,
        is_credit_error: bool = False,
    ) -> float:
        """Resolve cooldown TTL: upstream reset -> credits_reset_at (when depleted) -> adaptive 2h->3h->4h ladder."""
        from .load_balancer import (
            QUOTA_COOLDOWN_LADDER_SECONDS,
            QUOTA_COOLDOWN_SECONDS,
            LoadBalancer,
        )

        parsed = parse_upstream_reset_seconds(error)
        if parsed is not None:
            return parsed

        lb = getattr(self, "load_balancer", None)
        if lb is not None and hasattr(lb, "get_adaptive_quota_cooldown_seconds"):
            base_cd = float(
                lb.get_adaptive_quota_cooldown_seconds(
                    token_id,
                    scope,
                    model=model if is_daily_model_quota else None,
                )
            )
        else:
            base_cd = float(QUOTA_COOLDOWN_LADDER_SECONDS[0])
        jitter = random.uniform(60.0, 180.0)

        # When credits are truly depleted below the minimum paid video cost (< 5) and we know
        # credits_reset_at, align cooldown with the reset timestamp instead of blind 2h-4h probes.
        # Early credit top-ups/resets still clear cooldown immediately via credits > exhausted_credits.
        if (
            not is_daily_model_quota
            and scope == "video"
            and credits is not None
            and int(credits) < 5
            and credits_reset_at is not None
        ):
            reset_ts = LoadBalancer._parse_credits_reset_ts(
                SimpleNamespace(credits_reset_at=credits_reset_at)
            )
            if reset_ts is not None:
                rem_to_reset = reset_ts - time.time()
                if rem_to_reset > base_cd:
                    max_reset_cd = 35.0 * 86400.0
                    return min(max_reset_cd, rem_to_reset + 30.0)

        if is_daily_model_quota:
            db = getattr(self.token_manager, "db", None)
            rolling_getter = (
                getattr(db, "get_rolling_quota_predictor_for_token", None)
                if db is not None
                else None
            )
            if callable(rolling_getter):
                try:
                    official_cap = get_official_daily_cap(model, tier)
                    pred = await rolling_getter(
                        token_id, scope, model, ceiling=official_cap
                    )
                    if isinstance(pred, dict) and pred.get("active"):
                        # Only trust headroom ETA when tracked rolling usage >= ceiling;
                        # never fall back to 1-slot oldest_ageout (causes premature 15m hammering).
                        rem = int(pred.get("predicted_recovery_in_seconds") or 0)
                        if rem > 0:
                            return max(
                                base_cd,
                                min(float(QUOTA_COOLDOWN_SECONDS), rem + jitter),
                            )
                except Exception as pred_err:
                    debug_logger.log_warning(
                        f"[QUOTA_WINDOW] failed computing rolling 24h predictor for token {token_id}: {pred_err}"
                    )
        return min(float(QUOTA_COOLDOWN_SECONDS) + 180.0, base_cd + jitter)

    async def probe_token_quota(
        self,
        token_id: int,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run a single lightweight 1K generation probe on one specific token to verify quota recovery."""
        family_defaults = {
            "nano-banana-3": "gemini-3.1-flash-image-thinking-low-square",
            "nano-banana-2.1": "gemini-3.1-flash-image-square",
            "nano-banana-2-lite": "gemini-3.1-flash-lite-image-square",
            "nano-banana-pro": "gemini-3.0-pro-image-square",
        }
        requested = str(model or "nano-banana-3").strip()
        if requested in MODEL_CONFIG:
            model_key = requested
        else:
            norm_fam = normalize_quota_model_family(requested) or requested
            model_key = family_defaults.get(
                norm_fam, "gemini-3.1-flash-image-thinking-low-square"
            )
        model_config = MODEL_CONFIG.get(model_key)
        if not model_config or model_config.get("type") != "image":
            return {
                "success": False,
                "recovered": False,
                "error": f"Unsupported probe model: {requested}",
            }

        db = getattr(self.token_manager, "db", None)
        if db is None:
            return {"success": False, "recovered": False, "error": "Database unavailable"}
        token = await db.get_token(token_id)
        if not token:
            return {"success": False, "recovered": False, "error": f"Token #{token_id} not found"}

        if hasattr(self.flow_client, "clear_request_fingerprint"):
            self.flow_client.clear_request_fingerprint()

        token = await self.token_manager.ensure_valid_token(token)
        if not token:
            return {
                "success": False,
                "recovered": False,
                "token_id": token_id,
                "model": model_key,
                "error": f"Token #{token_id} AT invalid or refresh failed",
            }
        await self._refresh_token_credentials_snapshot(token)
        project_id = await self.token_manager.ensure_project_exists(token.id)
        family = normalize_quota_model_family(model_key) or model_key

        extra_gen_kwargs: Dict[str, Any] = {}
        thinking_level = model_config.get("thinking_level")
        if thinking_level:
            extra_gen_kwargs["thinking_level"] = thinking_level

        started = time.monotonic()
        try:
            result, _, _ = await self.flow_client.generate_image(
                at=token.at,
                project_id=project_id,
                prompt="a minimalist white ceramic sphere on a clean desk, soft studio lighting",
                model_name=model_config["model_name"],
                aspect_ratio=model_config["aspect_ratio"],
                image_inputs=None,
                token_id=token.id,
                token_image_concurrency=token.image_concurrency,
                google_cookies=getattr(token, "google_cookies", None),
                **extra_gen_kwargs,
            )
            if hasattr(self.token_manager, "persist_rotated_cookies"):
                await self.token_manager.persist_rotated_cookies(token)
            if hasattr(self.token_manager, "record_usage"):
                await self.token_manager.record_usage(token.id, is_video=False)
            if hasattr(self.token_manager, "record_success"):
                await self.token_manager.record_success(token.id)
            elapsed_ms = int(round((time.monotonic() - started) * 1000))
            cleared = False
            if self.load_balancer is not None:
                cleared = self.load_balancer.record_generation_success(
                    token.id, scope="image", model=model_key
                )
            media_meta = classify_request_media_type(
                operation="generate_image", model=model_key
            )
            if hasattr(db, "record_quota_usage_event"):
                await db.record_quota_usage_event(
                    token.id,
                    "image",
                    model_key,
                    image_type=media_meta.get("image_type"),
                    resolution=media_meta.get("resolution"),
                )
            if cleared and hasattr(self, "_record_quota_telemetry_event"):
                await self._record_quota_telemetry_event(
                    token,
                    "image",
                    model_key,
                    "recovered",
                    credits=getattr(token, "credits", None),
                    detail="manual quota probe succeeded",
                )
            return {
                "success": True,
                "recovered": True,
                "quota_exhausted": False,
                "token_id": token.id,
                "email": token.email,
                "model": model_key,
                "model_family": family,
                "cooldown_cleared": bool(cleared),
                "elapsed_ms": elapsed_ms,
                "has_result": bool(result),
            }
        except Exception as exc:
            if hasattr(self.token_manager, "persist_rotated_cookies"):
                try:
                    await self.token_manager.persist_rotated_cookies(token)
                except Exception:
                    pass
            try:
                await self._maybe_quarantine_expired_token(token, exc)
            except Exception:
                pass
            elapsed_ms = int(round((time.monotonic() - started) * 1000))
            err_text = str(exc)
            is_quota = self._is_quota_exhausted_error(exc)
            is_risk = self._is_unusual_activity_error(exc)
            is_soft = self._is_soft_throttle_error(exc)
            cooldown_seconds = 0
            if is_quota:
                err_lower = err_text.lower()
                is_per_model_daily = "per_model_daily_quota_reached" in err_lower
                is_daily_model_quota = (
                    is_per_model_daily or "daily_quota_reached" in err_lower
                )
                cooldown_seconds = int(
                    await self._compute_smart_quota_cooldown_seconds(
                        token.id,
                        "image",
                        model_key,
                        exc,
                        is_daily_model_quota=is_daily_model_quota,
                        tier=getattr(token, "user_paygate_tier", None),
                    )
                )
                if self.load_balancer is not None:
                    self.load_balancer.mark_quota_cooldown(
                        token.id,
                        "image",
                        seconds=cooldown_seconds,
                        model=model_key if is_daily_model_quota else None,
                        force_update=True,
                    )
                if hasattr(self, "_record_quota_telemetry_event"):
                    await self._record_quota_telemetry_event(
                        token,
                        "image",
                        model_key,
                        "per_model_daily_quota" if is_per_model_daily else "daily_quota",
                        credits=getattr(token, "credits", None),
                        detail=f"probe: {err_text[:200]}",
                    )
            return {
                "success": True,
                "recovered": False,
                "quota_exhausted": bool(is_quota),
                "risk_hit": bool(is_risk),
                "soft_throttle": bool(is_soft),
                "token_id": token.id,
                "email": token.email,
                "model": model_key,
                "model_family": family,
                "cooldown_seconds": cooldown_seconds,
                "elapsed_ms": elapsed_ms,
                "error": err_text[:300],
            }

    async def _notify_browser_unusual_activity(self, token_id: int, reason: str) -> None:
        """Trigger surgical origin storage & _GRECAPTCHA cleanup on active browser captcha service(s) on WAF hit."""
        for module_path in (".browser_captcha", ".browser_captcha_personal"):
            try:
                if module_path == ".browser_captcha":
                    from .browser_captcha import BrowserCaptchaService as ServiceCls
                else:
                    from .browser_captcha_personal import (
                        BrowserCaptchaService as ServiceCls,
                    )
                inst = getattr(ServiceCls, "_instance", None)
                if inst is not None and hasattr(inst, "handle_unusual_activity_for_token"):
                    await inst.handle_unusual_activity_for_token(token_id, reason=reason)
            except Exception as exc:
                debug_logger.log_warning(
                    f"[WAF_RECOVERY] browser cleanup hook ({module_path}) failed for token {token_id}: {exc}"
                )

    @staticmethod
    def _extract_total_captcha_ms(
        perf_trace: Optional[Dict[str, Any]], exc: Optional[Exception] = None
    ) -> Optional[int]:
        """Sum reCAPTCHA solving durations (ms) across recorded generation attempts."""
        if not isinstance(perf_trace, dict):
            perf_trace = {}
        total = 0
        found = False
        seen_attempt_lists: list[list] = []

        def _scan_attempts(attempts: Any) -> None:
            nonlocal total, found
            if not isinstance(attempts, list):
                return
            for existing in seen_attempt_lists:
                if existing is attempts:
                    return
            seen_attempt_lists.append(attempts)
            for item in attempts:
                if not isinstance(item, dict):
                    continue
                val = item.get("recaptcha_ms")
                if isinstance(val, (int, float)) and val >= 0:
                    total += int(val)
                    found = True

        for sub_key in ("image_generation", "video_generation"):
            sub = perf_trace.get(sub_key)
            if isinstance(sub, dict):
                up = sub.get("upstream_trace")
                if isinstance(up, dict):
                    _scan_attempts(up.get("generation_attempts"))
                _scan_attempts(sub.get("native_2k_attempts"))
                if isinstance(sub.get("captcha_ms"), (int, float)) and not found:
                    total += int(sub["captcha_ms"])
                    found = True

        if exc is not None:
            exc_trace = getattr(exc, "_upstream_trace", None)
            if isinstance(exc_trace, dict):
                _scan_attempts(exc_trace.get("generation_attempts"))

        return total if found else None

    @staticmethod
    def _classify_failure_category(
        status_code: int,
        response_data: Any,
    ) -> str:
        if status_code < 400:
            return ""
        if status_code == 499:
            return "client_cancelled"
        if 400 <= status_code < 500 and status_code != 429:
            return "invalid_request"
        text = ""
        if isinstance(response_data, dict):
            text = str(response_data.get("error") or response_data)
        else:
            text = str(response_data or "")
        lower = text.lower()
        if "generation queue" in lower or "排队超时" in text or "draining" in lower:
            return "queue_timeout"
        if "per_model_daily_quota" in lower or "daily_quota_reached" in lower or "每日模型限额" in text:
            return "quota_daily"
        if (
            "user_quota_reached" in lower
            or "insufficient_credits" in lower
            or "not_enough_credits" in lower
            or "credits_exhausted" in lower
            or "out_of_credits" in lower
            or "配额耗尽" in text
            or "积分不足" in text
        ):
            return "quota_user"
        if (
            "配额/每日限额冷却期" in text
            or "配额冷却期" in text
            or "风控冷却期" in text
            or "剩余积分不足" in text
        ):
            return "pool_exhausted"
        if "user_requests_throttled" in lower or "concurrent_limit" in lower or "软限速" in text:
            return "soft_throttle"
        if "unusual_activity" in lower or "触发风控" in text:
            return "risk_waf"
        if "browser captcha queue" in lower or "queue wait timeout" in lower or "打码队列" in text:
            return "captcha_timeout"
        if "failed to obtain recaptcha" in lower or "recaptcha" in lower or "验证码" in text:
            return "captcha_error"
        if "proxy" in lower or "代理连接" in text or "connect tunnel failed" in lower or "curl: (56)" in lower:
            return "proxy_transport"
        if (
            "identity_recheck" in lower
            or "unauthorized" in lower
            or "code=401" in lower
            or "401" in lower
            or "登录认证失败" in text
            or "google cookie" in lower
            or "at无效" in lower
        ):
            return "auth_expired"
        if status_code == 429:
            return "pool_exhausted"
        if status_code == 503:
            return "pool_unavailable"
        return "upstream_error"

    async def _refresh_token_credentials_snapshot(self, token) -> bool:
        """Reload fresh cookies/AT from token_manager before RPC submission so a
        mid-upload background cookie rotation cannot trigger a stale-cookie 401."""
        token_manager = getattr(self, "token_manager", None)
        getter = getattr(token_manager, "get_token", None) if token_manager is not None else None
        if not callable(getter) or not inspect.iscoroutinefunction(getter):
            return False
        token_id = getattr(token, "id", None)
        if token_id is None:
            return False
        try:
            latest = await getter(token_id)
        except Exception as e:
            debug_logger.log_warning(
                f"[GENERATION] 同步 Token {token_id} 最新凭据快照失败: {str(e)[:200]}"
            )
            return False
        if not latest or not getattr(latest, "is_active", True):
            return False
        updated = False
        latest_cookies = getattr(latest, "google_cookies", None)
        if latest_cookies and latest_cookies != getattr(token, "google_cookies", None):
            token.google_cookies = latest_cookies
            updated = True
        latest_at = getattr(latest, "at", None)
        if latest_at and latest_at != getattr(token, "at", None):
            token.at = latest_at
            updated = True
        latest_exp = getattr(latest, "at_expires", None)
        if latest_exp is not None and latest_exp != getattr(token, "at_expires", None):
            token.at_expires = latest_exp
        if updated:
            debug_logger.log_info(
                f"[GENERATION] 提交前已刷新 Token {token_id} 的最新旋转 Cookie/AT 快照"
            )
        return updated

    async def _refresh_token_credits(self, token) -> Optional[int]:
        """配额耗尽后刷新并落库余额，作为冷却解除的基准；失败时退回已知余额。"""
        try:
            return int(
                await asyncio.wait_for(
                    self.token_manager.refresh_credits(token.id, raise_on_error=True),
                    timeout=15,
                )
            )
        except Exception as e:
            debug_logger.log_warning(
                f"[GENERATION] 刷新 Token {token.id} 余额失败: {str(e)[:200]}"
            )
            credits = getattr(token, "credits", None)
            return credits if isinstance(credits, int) else None

    @staticmethod
    def _is_unusual_activity_error(error: Exception) -> bool:
        """账号/IP 被风控拒绝：提交被拒、未创建任务，换一个账号通常可以成功。"""
        return "public_error_unusual_activity" in str(error or "").lower()

    @staticmethod
    def _is_captcha_queue_timeout_error(error: Any) -> bool:
        """浏览器打码队列等待超时（尚未提交上游请求，可安全重试）。"""
        if error is None:
            return False
        if type(error).__name__ == "BrowserCaptchaQueueTimeout":
            return True
        try:
            from .browser_captcha import BrowserCaptchaQueueTimeout

            if isinstance(error, BrowserCaptchaQueueTimeout):
                return True
        except Exception:
            pass
        text = str(error or "").strip().lower()
        return (
            "browser captcha queue wait timeout" in text
            or "queue wait timeout" in text
        )

    @classmethod
    def _get_captcha_queue_retry_backoff(cls) -> float:
        lo = max(0.0, float(CAPTCHA_QUEUE_RETRY_BACKOFF_MIN_SECONDS))
        hi = max(lo, float(CAPTCHA_QUEUE_RETRY_BACKOFF_MAX_SECONDS))
        if hi <= 0:
            return 0.0
        return random.uniform(lo, hi)

    @staticmethod
    def _find_upload_cache_affinity_token_id(
        image_sha256s: Optional[Iterable[str]],
        exclude_token_ids: Optional[Iterable[int]] = None,
    ) -> Optional[int]:
        """Inspect L1 _UPLOADED_IMAGE_CACHE and active _UPLOADED_IMAGE_INFLIGHT (zero I/O)
        to find the warmest non-excluded token."""
        if not image_sha256s or (
            not _UPLOADED_IMAGE_CACHE and not _UPLOADED_IMAGE_INFLIGHT
        ):
            return None
        ttl_seconds = _get_upload_cache_ttl_seconds()
        if ttl_seconds <= 0:
            return None

        target_hashes = set(image_sha256s)
        if not target_hashes:
            return None

        excluded = set(exclude_token_ids or ())
        now = time.time()
        hits_by_token: Dict[int, set[str]] = {}
        for (token_id, _project_id, img_sha), (_media_id, cached_at) in list(
            _UPLOADED_IMAGE_CACHE.items()
        ):
            if token_id in excluded:
                continue
            if img_sha not in target_hashes:
                continue
            if (now - cached_at) > ttl_seconds:
                continue
            hits_by_token.setdefault(token_id, set()).add(img_sha)

        for (token_id, _project_id, img_sha), inflight_fut in list(
            _UPLOADED_IMAGE_INFLIGHT.items()
        ):
            if token_id in excluded:
                continue
            if img_sha not in target_hashes:
                continue
            if inflight_fut is None or inflight_fut.done():
                continue
            hits_by_token.setdefault(token_id, set()).add(img_sha)

        if not hits_by_token:
            return None

        return max(hits_by_token.items(), key=lambda kv: (len(kv[1]), -kv[0]))[0]

    @staticmethod
    def _find_upload_cache_affinity_project_id(
        token_id: Optional[int],
        image_sha256s: Optional[Iterable[str]],
    ) -> Optional[str]:
        """Inspect L1 _UPLOADED_IMAGE_CACHE and active _UPLOADED_IMAGE_INFLIGHT (zero I/O)
        for the warmest cached/in-flight project_id of the selected token so round-robin
        project rotation does not invalidate upload cache hits or singleflight dedup."""
        if (
            token_id is None
            or not image_sha256s
            or (not _UPLOADED_IMAGE_CACHE and not _UPLOADED_IMAGE_INFLIGHT)
        ):
            return None
        ttl_seconds = _get_upload_cache_ttl_seconds()
        if ttl_seconds <= 0:
            return None

        target_hashes = set(image_sha256s)
        if not target_hashes:
            return None

        now = time.time()
        hits_by_project: Dict[str, Tuple[set[str], float]] = {}
        for (cached_token_id, project_id, img_sha), (_media_id, cached_at) in list(
            _UPLOADED_IMAGE_CACHE.items()
        ):
            if cached_token_id != int(token_id):
                continue
            if not project_id:
                continue
            if img_sha not in target_hashes:
                continue
            if (now - cached_at) > ttl_seconds:
                continue
            entry = hits_by_project.get(project_id)
            if entry is None:
                hits_by_project[project_id] = ({img_sha}, float(cached_at))
            else:
                entry[0].add(img_sha)
                if float(cached_at) > entry[1]:
                    hits_by_project[project_id] = (entry[0], float(cached_at))

        for (inflight_token_id, project_id, img_sha), inflight_fut in list(
            _UPLOADED_IMAGE_INFLIGHT.items()
        ):
            if inflight_token_id != int(token_id):
                continue
            if not project_id:
                continue
            if img_sha not in target_hashes:
                continue
            if inflight_fut is None or inflight_fut.done():
                continue
            entry = hits_by_project.get(project_id)
            if entry is None:
                hits_by_project[project_id] = ({img_sha}, now)
            else:
                entry[0].add(img_sha)
                if now > entry[1]:
                    hits_by_project[project_id] = (entry[0], now)

        if not hits_by_project:
            return None

        return max(
            hits_by_project.items(),
            key=lambda kv: (len(kv[1][0]), kv[1][1]),
        )[0]

    async def preload_uploaded_image_cache(self) -> int:
        """Hydrate L1 _UPLOADED_IMAGE_CACHE from L2 SQLite on startup so upload affinity survives restarts."""
        if not self.db or not hasattr(self.db, "load_recent_uploaded_image_cache"):
            return 0
        ttl_seconds = _get_upload_cache_ttl_seconds()
        if ttl_seconds <= 0:
            return 0
        try:
            entries = await self.db.load_recent_uploaded_image_cache(
                max_age_seconds=ttl_seconds,
                limit=_UPLOADED_IMAGE_CACHE_MAX,
            )
        except Exception as exc:
            debug_logger.log_warning(
                f"[UPLOAD_CACHE] Startup L2->L1 preload failed: {exc}"
            )
            return 0
        loaded = 0
        for tid, pid, sha, mid, ts in entries:
            key = (tid, pid, sha)
            _UPLOADED_IMAGE_CACHE[key] = (mid, ts)
            _UPLOADED_IMAGE_CACHE.move_to_end(key)
            loaded += 1
        while len(_UPLOADED_IMAGE_CACHE) > _UPLOADED_IMAGE_CACHE_MAX:
            _UPLOADED_IMAGE_CACHE.popitem(last=False)
        return loaded

    async def _find_upload_cache_affinity_token_id_async(
        self,
        image_sha256s: Optional[Iterable[str]],
        exclude_token_ids: Optional[Iterable[int]] = None,
    ) -> Optional[int]:
        hit = self._find_upload_cache_affinity_token_id(
            image_sha256s, exclude_token_ids=exclude_token_ids
        )
        if hit is not None:
            return hit
        db_ref = getattr(self, "db", None)
        if (
            not image_sha256s
            or not db_ref
            or not hasattr(db_ref, "find_uploaded_image_cache_affinity")
        ):
            return None
        ttl_seconds = _get_upload_cache_ttl_seconds()
        if ttl_seconds <= 0:
            return None
        try:
            tid, _ = await db_ref.find_uploaded_image_cache_affinity(
                image_sha256s,
                exclude_token_ids=exclude_token_ids,
                max_age_seconds=ttl_seconds,
            )
            return tid
        except Exception:
            return None

    async def _find_upload_cache_affinity_project_id_async(
        self,
        token_id: Optional[int],
        image_sha256s: Optional[Iterable[str]],
    ) -> Optional[str]:
        hit = self._find_upload_cache_affinity_project_id(token_id, image_sha256s)
        if hit is not None:
            return hit
        db_ref = getattr(self, "db", None)
        if (
            token_id is None
            or not image_sha256s
            or not db_ref
            or not hasattr(db_ref, "find_uploaded_image_cache_affinity")
        ):
            return None
        ttl_seconds = _get_upload_cache_ttl_seconds()
        if ttl_seconds <= 0:
            return None
        try:
            _, pid = await db_ref.find_uploaded_image_cache_affinity(
                image_sha256s,
                token_id=int(token_id),
                max_age_seconds=ttl_seconds,
            )
            return pid
        except Exception:
            return None

    async def _maybe_quarantine_expired_token(self, token: Any, error: Any) -> bool:
        """Quarantine a token immediately when a live request hits a fatal session auth error."""
        if not token or not is_fatal_session_auth_error(error):
            return False
        quarantine_fn = getattr(self.token_manager, "quarantine_expired_token", None)
        if not inspect.iscoroutinefunction(quarantine_fn):
            return False
        try:
            try:
                params = inspect.signature(quarantine_fn).parameters
            except (TypeError, ValueError):
                params = {}
            if "expected_cookies" in params:
                return bool(
                    await quarantine_fn(
                        token.id,
                        str(error),
                        expected_cookies=getattr(token, "google_cookies", None),
                    )
                )
            return bool(await quarantine_fn(token.id, str(error)))
        except Exception as exc:
            debug_logger.log_warning(
                f"[SESSION_QUARANTINE] Token {getattr(token, 'id', '?')} 隔离失败（已忽略）: {exc}"
            )
            return False

    def _should_count_token_error(self, error: Any) -> bool:
        """判断失败是否应计入 token 连续错误。

        reCAPTCHA 获取失败、验证码供应商错误、打码资源不足等问题通常不是账号本身异常；
        若将其纳入连续错误，会在回归测试或代理波动时把 token 自动打成 inactive。
        """
        if isinstance(error, (ImageResultError, TimeoutError, asyncio.TimeoutError, ConnectionError)):
            return False
        if self._is_captcha_queue_timeout_error(error):
            return False
        if is_content_policy_error(error):
            return False

        error_text = str(error or "").strip().lower()
        if not error_text:
            cause = (
                getattr(error, "__cause__", None)
                if isinstance(error, BaseException)
                else None
            )
            if isinstance(cause, (ImageResultError, TimeoutError, asyncio.TimeoutError, ConnectionError)):
                return False
            return True

        # Flow 客户端会把部分底层网络异常包装为带错误码的文本。
        if re.search(r"curl: \((?:5|6|7|28|35|52|56|60|97)\)", error_text):
            return False

        if any(marker in error_text for marker in NON_TOKEN_FAULT_MARKERS):
            return False

        return True

    def _assert_token_not_in_quota_cooldown(
        self,
        token,
        scope: str,
        *,
        model: Optional[str] = None,
        is_quota_probe: bool = False,
    ) -> None:
        """参考图/视频上传前快速检查：若该账号已进入配额冷却，跳过昂贵上传并立即触发换号。"""
        if is_quota_probe:
            return
        lb = getattr(self, "load_balancer", None)
        if lb is None or not hasattr(lb, "is_token_quota_exhausted"):
            return
        credits = getattr(token, "credits", None)
        if hasattr(lb, "get_token_quota_exhausted_keys"):
            active_keys = lb.get_token_quota_exhausted_keys(
                token.id,
                scope,
                model=model,
                credits=credits,
            )
            if isinstance(active_keys, (list, tuple, set)):
                if not active_keys:
                    return
                has_model_bucket_key = any(
                    isinstance(key, tuple) and len(key) >= 2 and ":" in str(key[1])
                    for key in active_keys
                )
                if has_model_bucket_key:
                    skip_err = RuntimeError(
                        "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED (pre-upload cooldown skip)"
                    )
                else:
                    skip_err = RuntimeError(
                        "PUBLIC_ERROR_USER_QUOTA_REACHED (pre-upload cooldown skip)"
                    )
                skip_err.pre_upload_skip = True
                raise skip_err
        if (
            lb.is_token_quota_exhausted(
                token.id,
                scope,
                model=model,
                credits=credits,
            )
            is True
        ):
            skip_err = RuntimeError(
                "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED (pre-upload cooldown skip)"
            )
            skip_err.pre_upload_skip = True
            raise skip_err

    @staticmethod
    def _cache_uploaded_image_l1(
        cache_key: Tuple[int, str, str],
        media_id: str,
        *,
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else float(now)
        _UPLOADED_IMAGE_CACHE.pop(cache_key, None)
        _UPLOADED_IMAGE_CACHE[cache_key] = (media_id, ts)
        while len(_UPLOADED_IMAGE_CACHE) > _UPLOADED_IMAGE_CACHE_MAX:
            _UPLOADED_IMAGE_CACHE.popitem(last=False)

    async def _persist_rotated_upload_cookies(
        self,
        *,
        token,
        original_cookies: str,
    ) -> None:
        """Persist rotated cookies from an upload task without parallel CAS races."""
        if not original_cookies or not hasattr(
            self.flow_client, "get_updated_flow_cookies"
        ):
            return
        try:
            updated_cookies = str(
                self.flow_client.get_updated_flow_cookies(original_cookies) or ""
            ).strip()
        except Exception:
            return
        if not updated_cookies or updated_cookies == original_cookies:
            return

        tm = getattr(self, "token_manager", None)
        if tm is None or not hasattr(tm, "persist_rotated_cookies"):
            return

        async def _persist_locked() -> None:
            current_cookies = str(getattr(token, "google_cookies", None) or "").strip()
            if updated_cookies == current_cookies:
                return
            cas_base = current_cookies or original_cookies
            ctx_var = getattr(self.flow_client, "_flow_cookie_storage_ctx", None)
            reanchored = False
            prev_snapshot = None
            if cas_base != original_cookies and ctx_var is not None:
                try:
                    prev_snapshot = ctx_var.get()
                    ctx_var.set((cas_base, updated_cookies))
                    reanchored = True
                except Exception:
                    reanchored = False
            saved = None
            try:
                try:
                    saved = await tm.persist_rotated_cookies(
                        token, original_cookies=cas_base
                    )
                except TypeError:
                    saved = await tm.persist_rotated_cookies(token)
            except Exception:
                saved = None
            finally:
                if reanchored and ctx_var is not None:
                    after_cookies = str(
                        getattr(token, "google_cookies", None) or ""
                    ).strip()
                    if not saved and after_cookies != updated_cookies:
                        try:
                            ctx_var.set(prev_snapshot)
                        except Exception:
                            pass

        token_id = getattr(token, "id", None)
        if token_id is not None:
            lock = _get_upload_cookie_persist_lock(int(token_id))
            async with lock:
                await _persist_locked()
        else:
            await _persist_locked()

    async def _upload_image_cached(
        self,
        *,
        token,
        project_id: str,
        image_bytes: bytes,
        aspect_ratio: str,
        bypass_cache: bool = False,
    ) -> Tuple[str, bool]:
        """Upload one reference image with L1 LRU + L2 SQLite cache + singleflight dedup."""
        ttl_seconds = _get_upload_cache_ttl_seconds()
        token_id = getattr(token, "id", None)
        normalized_project_id = str(project_id or "").strip()
        can_key = token_id is not None and bool(normalized_project_id)
        cache_enabled = can_key and ttl_seconds > 0
        image_sha256 = hashlib.sha256(image_bytes).hexdigest() if can_key else ""
        cache_key: Optional[Tuple[int, str, str]] = (
            (int(token_id), normalized_project_id, image_sha256) if can_key else None
        )
        loop = asyncio.get_running_loop()

        while True:
            if not bypass_cache and cache_key is not None:
                # 1. Check L1 LRU cache
                if cache_enabled:
                    cached = _UPLOADED_IMAGE_CACHE.get(cache_key)
                    if cached is not None:
                        cached_media_id, cached_at = cached
                        if (time.time() - cached_at) <= ttl_seconds:
                            _UPLOADED_IMAGE_CACHE.move_to_end(cache_key)
                            return cached_media_id, True
                        _UPLOADED_IMAGE_CACHE.pop(cache_key, None)

                # Check singleflight before hitting L2
                inflight = _UPLOADED_IMAGE_INFLIGHT.get(cache_key)
                if (
                    inflight is not None
                    and inflight.get_loop() is loop
                    and not inflight.done()
                ):
                    try:
                        media_id = await asyncio.shield(inflight)
                    except asyncio.CancelledError:
                        current_task = asyncio.current_task()
                        if current_task is not None and current_task.cancelling() > 0:
                            raise
                        continue
                    if media_id is _SINGLEFLIGHT_OWNER_CANCELLED:
                        continue
                    return media_id, True

                # 2. Check L2 SQLite cache
                if cache_enabled:
                    db = getattr(self, "db", None)
                    l2_getter = (
                        getattr(db, "get_uploaded_image_media_id", None)
                        or getattr(db, "get_uploaded_image_cache", None)
                        if db is not None
                        else None
                    )
                    if callable(l2_getter):
                        try:
                            l2_media_id = await l2_getter(
                                int(token_id),
                                normalized_project_id,
                                image_sha256,
                                max_age_seconds=ttl_seconds,
                            )
                        except Exception as exc:
                            debug_logger.log_warning(
                                f"[UPLOAD_CACHE] 读取 L2 上传缓存失败，降级直传: {exc}"
                            )
                            l2_media_id = None
                        if l2_media_id:
                            self._cache_uploaded_image_l1(cache_key, l2_media_id)
                            return l2_media_id, True

                # Re-check L1 & singleflight after L2 await to avoid race window
                if cache_enabled:
                    cached = _UPLOADED_IMAGE_CACHE.get(cache_key)
                    if cached is not None:
                        cached_media_id, cached_at = cached
                        if (time.time() - cached_at) <= ttl_seconds:
                            _UPLOADED_IMAGE_CACHE.move_to_end(cache_key)
                            return cached_media_id, True
                        _UPLOADED_IMAGE_CACHE.pop(cache_key, None)

                inflight = _UPLOADED_IMAGE_INFLIGHT.get(cache_key)
                if (
                    inflight is not None
                    and inflight.get_loop() is loop
                    and not inflight.done()
                ):
                    try:
                        media_id = await asyncio.shield(inflight)
                    except asyncio.CancelledError:
                        current_task = asyncio.current_task()
                        if current_task is not None and current_task.cancelling() > 0:
                            raise
                        continue
                    if media_id is _SINGLEFLIGHT_OWNER_CANCELLED:
                        continue
                    return media_id, True

            future: Optional[asyncio.Future] = None
            if not bypass_cache and cache_key is not None:
                future = loop.create_future()
                _UPLOADED_IMAGE_INFLIGHT[cache_key] = future

            original_cookies = str(getattr(token, "google_cookies", None) or "").strip()
            try:
                media_id = await self.flow_client.upload_image(
                    token.at,
                    image_bytes,
                    aspect_ratio,
                    project_id=project_id,
                    token_id=token_id,
                    google_cookies=original_cookies or None,
                )
                if cache_enabled and cache_key is not None and media_id:
                    self._cache_uploaded_image_l1(cache_key, media_id)
                    db = getattr(self, "db", None)
                    l2_upserter = (
                        getattr(db, "upsert_uploaded_image_media_id", None)
                        or getattr(db, "upsert_uploaded_image_cache", None)
                        if db is not None
                        else None
                    )
                    if callable(l2_upserter):
                        try:
                            await l2_upserter(
                                int(token_id),
                                normalized_project_id,
                                image_sha256,
                                media_id,
                            )
                        except Exception as exc:
                            debug_logger.log_warning(
                                f"[UPLOAD_CACHE] 写入 L2 上传缓存失败（已忽略）: {exc}"
                            )
                if (
                    future is not None
                    and cache_key is not None
                    and _UPLOADED_IMAGE_INFLIGHT.get(cache_key) is future
                ):
                    _UPLOADED_IMAGE_INFLIGHT.pop(cache_key, None)
                if future is not None and not future.done():
                    future.set_result(media_id)
                return media_id, False
            except BaseException as exc:
                if (
                    future is not None
                    and cache_key is not None
                    and _UPLOADED_IMAGE_INFLIGHT.get(cache_key) is future
                ):
                    _UPLOADED_IMAGE_INFLIGHT.pop(cache_key, None)
                if future is not None and not future.done():
                    if isinstance(exc, asyncio.CancelledError):
                        future.set_result(_SINGLEFLIGHT_OWNER_CANCELLED)
                    else:
                        future.set_exception(exc)
                        future.exception()
                raise
            finally:
                # Always pop inflight entry synchronously BEFORE any await so cancellation
                # or errors during cookie persistence can never leak a singleflight key.
                if (
                    future is not None
                    and cache_key is not None
                    and _UPLOADED_IMAGE_INFLIGHT.get(cache_key) is future
                ):
                    _UPLOADED_IMAGE_INFLIGHT.pop(cache_key, None)
                if future is not None and not future.done():
                    future.set_result(_SINGLEFLIGHT_OWNER_CANCELLED)
                await self._persist_rotated_upload_cookies(
                    token=token,
                    original_cookies=original_cookies,
                )

    async def _upload_images_parallel(
        self,
        *,
        token,
        project_id: str,
        images: List[bytes],
        aspect_ratio: str,
        bypass_cache: bool = False,
        concurrency_override: Optional[int] = None,
        stats: Optional[Dict[str, int]] = None,
    ) -> Tuple[List[str], int, int]:
        """Upload images concurrently with bounded semaphore & in-request sha256 dedup
        while strictly preserving index order."""
        if not images:
            if stats is not None:
                stats["cache_hits"] = 0
                stats["cache_misses"] = 0
                stats["in_request_dedup_hits"] = 0
            return [], 0, 0

        concurrency = (
            max(1, int(concurrency_override))
            if concurrency_override is not None
            else _get_upload_concurrency()
        )
        semaphore = asyncio.Semaphore(concurrency)

        # Deduplicate identical images within the same request so repeated reference
        # frames only trigger a single upload + reCAPTCHA solve.
        unique_tasks: Dict[str, asyncio.Task] = {}
        rotated_cookie_snapshots: List[Tuple[str, str]] = []
        parent_original_cookies = str(
            getattr(token, "google_cookies", None) or ""
        ).strip()

        async def _upload_unique(image_bytes: bytes) -> Tuple[str, bool]:
            async with semaphore:
                task_orig_cookies = str(
                    getattr(token, "google_cookies", None) or ""
                ).strip()
                try:
                    return await self._upload_image_cached(
                        token=token,
                        project_id=project_id,
                        image_bytes=image_bytes,
                        aspect_ratio=aspect_ratio,
                        bypass_cache=bypass_cache,
                    )
                finally:
                    if task_orig_cookies and hasattr(
                        self.flow_client, "get_updated_flow_cookies"
                    ):
                        try:
                            task_updated = str(
                                self.flow_client.get_updated_flow_cookies(
                                    task_orig_cookies
                                )
                                or ""
                            ).strip()
                        except Exception:
                            task_updated = ""
                        if task_updated and task_updated != task_orig_cookies:
                            rotated_cookie_snapshots.append(
                                (task_orig_cookies, task_updated)
                            )

        ordered_hashes: List[str] = []
        is_duplicate_slot: List[bool] = []
        for image_bytes in images:
            digest = hashlib.sha256(image_bytes).hexdigest()
            ordered_hashes.append(digest)
            if digest in unique_tasks:
                is_duplicate_slot.append(True)
            else:
                is_duplicate_slot.append(False)
                unique_tasks[digest] = asyncio.create_task(_upload_unique(image_bytes))

        tasks = list(unique_tasks.values())
        try:
            try:
                unique_results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        finally:
            if rotated_cookie_snapshots:
                try:
                    ctx_var = getattr(self.flow_client, "_flow_cookie_storage_ctx", None)
                    if ctx_var is not None:
                        current_token_cookies = str(
                            getattr(token, "google_cookies", None) or ""
                        ).strip()
                        matching_snapshots = [
                            (snap_orig, snap_updated)
                            for snap_orig, snap_updated in rotated_cookie_snapshots
                            if snap_updated
                            and snap_orig
                            and snap_orig != snap_updated
                            and (
                                (
                                    current_token_cookies
                                    and snap_orig == current_token_cookies
                                    and snap_updated != current_token_cookies
                                )
                                or (
                                    not current_token_cookies
                                    and not parent_original_cookies
                                )
                            )
                        ]
                        if matching_snapshots:
                            from .browser_cookie_utils import (
                                merge_same_session_google_cookies,
                            )

                            base_orig = (
                                current_token_cookies or matching_snapshots[0][0]
                            )
                            merged_cookies = base_orig
                            for _, snap_updated in matching_snapshots:
                                try:
                                    candidate = merge_same_session_google_cookies(
                                        merged_cookies, snap_updated
                                    )
                                    if candidate:
                                        merged_cookies = candidate
                                except Exception:
                                    merged_cookies = snap_updated
                            if merged_cookies and merged_cookies != base_orig:
                                ctx_var.set((base_orig, merged_cookies))
                except Exception:
                    pass

        hash_to_result = dict(zip(unique_tasks.keys(), unique_results))

        ordered_media_ids: List[str] = []
        cache_hits = 0
        cache_misses = 0
        in_request_dedup_hits = 0
        for digest, is_dup in zip(ordered_hashes, is_duplicate_slot):
            media_id, cache_hit = hash_to_result[digest]
            ordered_media_ids.append(media_id)
            if is_dup:
                in_request_dedup_hits += 1
            elif cache_hit:
                cache_hits += 1
            else:
                cache_misses += 1
        if stats is not None:
            stats["cache_hits"] = cache_hits
            stats["cache_misses"] = cache_misses
            stats["in_request_dedup_hits"] = in_request_dedup_hits
        return ordered_media_ids, cache_hits, cache_misses

    async def _invalidate_uploaded_images(
        self,
        token_id: Optional[int],
        project_id: str,
        images: List[bytes],
    ) -> None:
        """Evict cached L1 and L2 entries for the given images on (token_id, project_id)."""
        if token_id is None or not project_id or not images:
            return
        normalized_token_id = int(token_id)
        normalized_project_id = str(project_id).strip()
        if not normalized_project_id:
            return

        image_sha256s = list(
            dict.fromkeys(hashlib.sha256(img).hexdigest() for img in images)
        )
        for image_sha256 in image_sha256s:
            _UPLOADED_IMAGE_CACHE.pop(
                (normalized_token_id, normalized_project_id, image_sha256), None
            )

        db = getattr(self, "db", None)
        if db is not None and hasattr(db, "delete_uploaded_image_media_ids"):
            try:
                await db.delete_uploaded_image_media_ids(
                    normalized_token_id,
                    normalized_project_id,
                    image_sha256s,
                )
            except Exception as exc:
                debug_logger.log_warning(
                    f"[UPLOAD_CACHE] 清理 L2 上传缓存失败（已忽略）: {exc}"
                )

    async def _handle_image_generation(
        self,
        token,
        project_id: str,
        model_config: dict,
        prompt: str,
        images: Optional[List[bytes]],
        stream: bool,
        perf_trace: Optional[Dict[str, Any]] = None,
        generation_result: Optional[Dict[str, Any]] = None,
        response_state: Optional[Dict[str, Any]] = None,
        request_log_state: Optional[Dict[str, Any]] = None,
        pending_token_state: Optional[Dict[str, bool]] = None,
        thinking_level: Optional[str] = None,
        segment_edits: Optional[List[Any]] = None,
        aspect_ratio_override: Optional[str] = None,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        image_count: Optional[int] = None,
        is_quota_probe: bool = False,
    ) -> AsyncGenerator:
        """处理图片生成 (同步返回，支持 1..4 批量原生 ogiZ0b)"""

        if response_state is None:
            response_state = self._create_response_state()

        effective_aspect_ratio = (
            str(aspect_ratio_override or "").strip() or model_config["aspect_ratio"]
        )
        try:
            batch_count = max(1, min(4, int(image_count or 1)))
        except (TypeError, ValueError):
            batch_count = 1

        image_trace: Optional[Dict[str, Any]] = None
        if isinstance(perf_trace, dict):
            image_trace = perf_trace.setdefault("image_generation", {})
            image_trace["input_image_count"] = len(images) if images else 0

        # 不在本地等待图片硬并发槽位；请求一到就直接向上游提交。
        normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)

        if image_trace is not None:
            image_trace["slot_wait_ms"] = 0

        if images and len(images) > 0:
            await self._update_request_log_progress(
                request_log_state,
                token_id=token.id,
                status_text="uploading_images",
                progress=28,
            )
        else:
            await self._update_request_log_progress(
                request_log_state,
                token_id=token.id,
                status_text="submitting_image",
                progress=28,
            )

        try:
            def _build_image_inputs(media_ids: List[str]) -> List[Dict[str, str]]:
                return [
                    {
                        "name": media_id,
                        "imageInputType": (
                            "IMAGE_INPUT_TYPE_SOURCE"
                            if (segment_edits and idx == 0)
                            else "IMAGE_INPUT_TYPE_REFERENCE"
                        ),
                    }
                    for idx, media_id in enumerate(media_ids)
                ]

            # 上传图片 (如果有)
            upload_started_at = time.time()
            image_inputs: List[Dict[str, str]] = []
            upload_cache_hits = 0
            upload_cache_misses = 0
            upload_in_request_dedup_hits = 0
            upload_concurrency = _get_upload_concurrency()
            if (
                isinstance(perf_trace, dict)
                and perf_trace.get("eligible_tokens") == 1
                and upload_concurrency > 2
            ):
                upload_concurrency = 2
            if images and len(images) > 0:
                # Pre-upload quota guard: if another concurrent request just marked this
                # token quota-exhausted while we initialized, skip the expensive upload
                # immediately so the outer failover loop switches to a healthy token.
                pre_upload_model = (
                    (perf_trace.get("model") if isinstance(perf_trace, dict) else None)
                    or model_config.get("model_name")
                )
                self._assert_token_not_in_quota_cooldown(
                    token,
                    "image",
                    model=pre_upload_model,
                    is_quota_probe=is_quota_probe,
                )
                if stream:
                    yield self._create_stream_chunk(
                        f"上传 {len(images)} 张参考图片...\n"
                    )

                upload_stats: Dict[str, int] = {}
                media_ids, upload_cache_hits, upload_cache_misses = (
                    await self._upload_images_parallel(
                        token=token,
                        project_id=project_id,
                        images=images,
                        aspect_ratio=effective_aspect_ratio,
                        concurrency_override=upload_concurrency,
                        stats=upload_stats,
                    )
                )
                upload_in_request_dedup_hits = int(
                    upload_stats.get("in_request_dedup_hits") or 0
                )
                record_upload_cache(
                    hits=upload_cache_hits,
                    misses=upload_cache_misses,
                    duration_seconds=(time.time() - upload_started_at)
                    if upload_cache_misses > 0
                    else None,
                )
                image_inputs = _build_image_inputs(media_ids)
                if stream:
                    yield self._create_stream_chunk(
                        f"已完成 {len(images)} 张参考图片准备 (缓存命中 {upload_cache_hits}/{len(images)})\n"
                    )
            if image_trace is not None:
                image_trace["upload_images_ms"] = int(
                    (time.time() - upload_started_at) * 1000
                )
                image_trace["upload_cache_hits"] = upload_cache_hits
                image_trace["upload_cache_misses"] = upload_cache_misses
                image_trace["upload_in_request_dedup_hits"] = (
                    upload_in_request_dedup_hits
                )
                image_trace["upload_concurrency"] = upload_concurrency

            # 调用生成API
            if stream:
                if images and len(images) > 0:
                    yield self._create_stream_chunk(
                        "参考图片上传完成，正在进行打码验证...\n"
                    )
                else:
                    yield self._create_stream_chunk(
                        "正在进行打码验证并提交图片生成请求...\n"
                    )

            async def _image_progress_callback(status_text: str, progress: int):
                await self._update_request_log_progress(
                    request_log_state,
                    token_id=token.id,
                    status_text=status_text,
                    progress=progress,
                )

            upsample_resolution = model_config.get("upsample")
            use_native_2k = (
                upsample_resolution == "UPSAMPLE_IMAGE_RESOLUTION_2K"
                and bool(model_config.get("native_2k"))
                and get_paygate_tier_rank(normalized_tier)
                >= get_paygate_tier_rank(PAYGATE_TIER_ONE)
                and not segment_edits
            )
            extra_gen_kwargs: Dict[str, Any] = {}
            effective_thinking_level = (
                thinking_level
                if thinking_level is not None
                else model_config.get("thinking_level")
            )
            if effective_thinking_level is not None:
                extra_gen_kwargs["thinking_level"] = effective_thinking_level
            if segment_edits is not None:
                extra_gen_kwargs["segment_edits"] = segment_edits
            if batch_count > 1:
                extra_gen_kwargs["image_count"] = batch_count
            if seed is not None:
                extra_gen_kwargs["seed"] = seed
            resolved_img_character_ids, _ = extract_character_and_audio_refs(
                character_ids=character_ids
            )
            if resolved_img_character_ids:
                extra_gen_kwargs["character_ids"] = resolved_img_character_ids

            native_2k_used = False

            async def _invoke_generate_image(
                current_image_inputs: List[Dict[str, str]],
                *,
                allow_stale_fast_fail: bool = False,
            ):
                nonlocal native_2k_used, upsample_resolution
                await self._refresh_token_credentials_snapshot(token)
                lb = getattr(self, "load_balancer", None)
                if lb is not None and hasattr(lb, "pace_account_start"):
                    _elig_for_pace = (
                        perf_trace.get("eligible_tokens")
                        if isinstance(perf_trace, dict)
                        else None
                    )
                    try:
                        pace_ms = await lb.pace_account_start(
                            token.id, eligible_tokens=_elig_for_pace
                        )
                    except TypeError:
                        pace_ms = await lb.pace_account_start(token.id)
                    if image_trace is not None and pace_ms:
                        image_trace["account_pace_ms"] = (
                            int(image_trace.get("account_pace_ms") or 0) + pace_ms
                        )
                warmup_ctx = (
                    lb.warmup_gate(token.id)
                    if (lb is not None and hasattr(lb, "warmup_gate"))
                    else None
                )

                async def _do_call():
                    nonlocal native_2k_used, upsample_resolution
                    if use_native_2k:
                        native_started_at = time.time()
                        try:
                            res, sess_id, trace_data = await self.flow_client.generate_image(
                                at=token.at,
                                project_id=project_id,
                                prompt=prompt,
                                model_name=model_config["model_name"],
                                aspect_ratio=effective_aspect_ratio,
                                image_inputs=current_image_inputs,
                                token_id=token.id,
                                token_image_concurrency=token.image_concurrency,
                                progress_callback=_image_progress_callback,
                                google_cookies=getattr(token, "google_cookies", None),
                                image_resolution="2k",
                                **extra_gen_kwargs,
                            )
                            native_2k_used = True
                            upsample_resolution = None
                            return res, sess_id, trace_data
                        except Exception as native_err:
                            native_elapsed_ms = int(
                                (time.time() - native_started_at) * 1000
                            )
                            native_trace = getattr(native_err, "_upstream_trace", None)
                            if image_trace is not None and isinstance(native_trace, dict):
                                image_trace["native_2k_attempts"] = list(
                                    native_trace.get("generation_attempts") or []
                                )
                            if allow_stale_fast_fail and _is_stale_uploaded_media_error(
                                native_err
                            ):
                                raise
                            if not _should_fallback_from_native_2k(native_err):
                                raise
                            if image_trace is not None:
                                image_trace["native_2k_fallback"] = True
                                image_trace["native_2k_fallback_ms"] = native_elapsed_ms
                                image_trace["native_2k_error"] = str(native_err)[:200]
                            warn_msg = (
                                f"[GENERATION] 原生 2K 生图失败，回退默认生图 + SPrCad 2K 放大: {native_err}"
                            )
                            debug_logger.log_warning(warn_msg)
                            print(warn_msg, file=sys.stderr, flush=True)
                            return await self.flow_client.generate_image(
                                at=token.at,
                                project_id=project_id,
                                prompt=prompt,
                                model_name=model_config["model_name"],
                                aspect_ratio=effective_aspect_ratio,
                                image_inputs=current_image_inputs,
                                token_id=token.id,
                                token_image_concurrency=token.image_concurrency,
                                progress_callback=_image_progress_callback,
                                google_cookies=getattr(token, "google_cookies", None),
                                **extra_gen_kwargs,
                            )
                    return await self.flow_client.generate_image(
                        at=token.at,
                        project_id=project_id,
                        prompt=prompt,
                        model_name=model_config["model_name"],
                        aspect_ratio=effective_aspect_ratio,
                        image_inputs=current_image_inputs,
                        token_id=token.id,
                        token_image_concurrency=token.image_concurrency,
                        progress_callback=_image_progress_callback,
                        google_cookies=getattr(token, "google_cookies", None),
                        **extra_gen_kwargs,
                    )

                if warmup_ctx is not None:
                    async with warmup_ctx:
                        return await _do_call()
                return await _do_call()

            generate_started_at = time.time()
            try:
                (
                    result,
                    generation_session_id,
                    upstream_trace,
                ) = await _invoke_generate_image(
                    image_inputs,
                    allow_stale_fast_fail=bool(images and upload_cache_hits > 0),
                )
            except Exception as gen_err:
                if (
                    images
                    and upload_cache_hits > 0
                    and _is_stale_uploaded_media_error(gen_err)
                ):
                    debug_logger.log_warning(
                        f"[UPLOAD_CACHE] 生图返回疑似过期参考图错误，清理缓存并重新上传一次: {gen_err}"
                    )
                    await self._invalidate_uploaded_images(
                        token.id, project_id, images
                    )
                    reupload_started_at = time.time()
                    fresh_media_ids, _, fresh_misses = (
                        await self._upload_images_parallel(
                            token=token,
                            project_id=project_id,
                            images=images,
                            aspect_ratio=effective_aspect_ratio,
                            bypass_cache=True,
                        )
                    )
                    image_inputs = _build_image_inputs(fresh_media_ids)
                    if image_trace is not None:
                        image_trace["upload_images_ms"] = int(
                            image_trace.get("upload_images_ms") or 0
                        ) + int((time.time() - reupload_started_at) * 1000)
                        image_trace["upload_cache_stale_retries"] = 1
                        image_trace["upload_cache_misses"] = (
                            int(image_trace.get("upload_cache_misses") or 0)
                            + fresh_misses
                        )
                    (
                        result,
                        generation_session_id,
                        upstream_trace,
                    ) = await _invoke_generate_image(
                        image_inputs,
                        allow_stale_fast_fail=False,
                    )
                else:
                    raise
            if image_trace is not None:
                image_trace["generate_api_ms"] = int(
                    (time.time() - generate_started_at) * 1000
                )
                image_trace["upstream_trace"] = upstream_trace
                attempts = (
                    upstream_trace.get("generation_attempts")
                    if isinstance(upstream_trace, dict)
                    else None
                )
                if isinstance(attempts, list) and attempts:
                    first_attempt = attempts[0] if isinstance(attempts[0], dict) else {}
                    image_trace["launch_queue_wait_ms"] = int(
                        first_attempt.get("launch_queue_ms") or 0
                    )
                    image_trace["launch_stagger_wait_ms"] = int(
                        first_attempt.get("launch_stagger_ms") or 0
                    )
            await self._update_request_log_progress(
                request_log_state,
                token_id=token.id,
                status_text="image_generated",
                progress=72,
            )

            # 提取URL和mediaId (支持 1..4 张多图变体)
            media = result.get("media", [])
            image_entries: List[tuple[Optional[str], str]] = []
            for item in media if isinstance(media, list) else []:
                if not isinstance(item, dict):
                    continue
                item_url = (
                    ((item.get("image") or {}).get("generatedImage") or {}).get(
                        "fifeUrl"
                    )
                    or ""
                )
                if item_url:
                    image_entries.append((item.get("name"), str(item_url)))
            if not image_entries:
                yield self._generation_error_response(
                    generation_result, "生成结果为空", 502
                )
                return

            target_entries = (
                image_entries[:batch_count] if batch_count > 1 else image_entries[:1]
            )
            final_urls: List[str] = []
            origin_urls: List[str] = []
            upsample_total_ms = 0
            cache_total_ms = 0
            any_upscaled_info: Optional[Dict[str, Any]] = None
            upsample_fallback_indices: List[int] = []
            upsample_resolution_name: Optional[str] = None

            for item_idx, (item_media_id, item_image_url) in enumerate(target_entries):
                origin_urls.append(item_image_url)
                if item_media_id and hasattr(self, "_record_video_media_origin"):
                    try:
                        await self._record_video_media_origin(
                            str(item_media_id), token.id, project_id
                        )
                    except Exception:
                        pass
                item_final_url: Optional[str] = None

                # 检查是否需要 upsample (原生 2K 成功时跳过 SPrCad)
                if upsample_resolution and item_media_id:
                    upsample_started_at = time.time()
                    upper_res = str(upsample_resolution).upper()
                    if "8K" in upper_res or upper_res.endswith("_E"):
                        resolution_name = "8K"
                    elif "4K" in upper_res:
                        resolution_name = "4K"
                    else:
                        resolution_name = "2K"
                    upsample_resolution_name = resolution_name
                    if item_idx == 0:
                        await self._update_request_log_progress(
                            request_log_state,
                            token_id=token.id,
                            status_text=f"upsampling_{resolution_name.lower()}",
                            progress=82,
                        )
                        if stream:
                            yield self._create_stream_chunk(
                                f"正在放大 {len(target_entries)} 张图片到 {resolution_name}...\n"
                                if len(target_entries) > 1
                                else f"正在放大图片到 {resolution_name}...\n"
                            )

                    max_retries = max(1, int(getattr(config, "flow_max_retries", 1) or 1))
                    last_upsample_error: Optional[str] = None
                    saw_upsample_waf = False
                    for retry_attempt in range(max_retries):
                        try:
                            lb = getattr(self, "load_balancer", None)
                            if lb is not None and hasattr(lb, "pace_account_start"):
                                await lb.pace_account_start(
                                    token.id,
                                    is_upscale_2k=(resolution_name == "2K"),
                                )
                            encoded_image = await self.flow_client.upsample_image(
                                at=token.at,
                                project_id=project_id,
                                media_id=item_media_id,
                                target_resolution=upsample_resolution,
                                user_paygate_tier=normalized_tier,
                                session_id=generation_session_id,
                                token_id=token.id,
                                google_cookies=getattr(token, "google_cookies", None),
                            )

                            if encoded_image:
                                if saw_upsample_waf:
                                    try:
                                        from ..core.monitoring import record_waf_retry

                                        record_waf_retry("image", recovered=True)
                                    except Exception:
                                        pass
                                debug_logger.log_info(
                                    f"[UPSAMPLE] 图片已放大到 {resolution_name}"
                                )
                                if stream and item_idx == 0:
                                    yield self._create_stream_chunk(
                                        f"✅ 图片已放大到 {resolution_name}\n"
                                    )
                                if str(encoded_image).startswith("https://"):
                                    item_final_url = str(encoded_image)
                                    any_upscaled_info = {
                                        "resolution": resolution_name,
                                        "url": item_final_url,
                                        "delivery_mode": "frontend_url",
                                    }
                                    break
                                try:
                                    if item_idx == 0:
                                        await self._update_request_log_progress(
                                            request_log_state,
                                            token_id=token.id,
                                            status_text="caching_image",
                                            progress=90,
                                        )
                                        if stream:
                                            yield self._create_stream_chunk(
                                                f"缓存 {resolution_name} 图片中...\n"
                                            )
                                    cached_filename = (
                                        await self.file_cache.cache_base64_image(
                                            encoded_image, resolution_name
                                        )
                                    )
                                    cached_url = f"{self._get_base_url(response_state)}/tmp/{cached_filename}"
                                    item_final_url = cached_url
                                    any_upscaled_info = {
                                        "resolution": resolution_name,
                                        "local_url": cached_url,
                                        "url": cached_url,
                                    }
                                    if stream and item_idx == 0:
                                        yield self._create_stream_chunk(
                                            f"✅ {resolution_name} 图片缓存成功\n"
                                        )
                                    break
                                except Exception as e:
                                    debug_logger.log_error(
                                        f"Failed to cache {resolution_name} image: {str(e)}"
                                    )
                                    base64_url = f"data:image/jpeg;base64,{encoded_image}"
                                    item_final_url = base64_url
                                    any_upscaled_info = {
                                        "resolution": resolution_name,
                                        "local_url": None,
                                        "url": item_image_url,
                                        "delivery_mode": "inline_base64_fallback",
                                    }
                                    if stream and item_idx == 0:
                                        cache_error = self._normalize_error_message(
                                            e, max_length=120
                                        )
                                        yield self._create_stream_chunk(
                                            f"⚠️ 缓存失败: {cache_error}，返回内联图片...\n"
                                        )
                                    break
                            else:
                                last_upsample_error = "empty upsample result"
                                debug_logger.log_warning("[UPSAMPLE] 返回结果为空")
                                if stream and item_idx == 0:
                                    yield self._create_stream_chunk(
                                        f"⚠️ 放大失败，返回原图...\n"
                                    )
                                break

                        except Exception as e:
                            error_str = str(e)
                            last_upsample_error = error_str
                            if "unusual_activity" in error_str.lower():
                                saw_upsample_waf = True
                            debug_logger.log_error(
                                f"[UPSAMPLE] 放大失败 (尝试 {retry_attempt + 1}/{max_retries}): {error_str}"
                            )
                            get_retry_reason = getattr(
                                self.flow_client, "_get_retry_reason", None
                            )
                            retry_reason = (
                                get_retry_reason(error_str)
                                if callable(get_retry_reason)
                                else None
                            )
                            if retry_reason and retry_attempt < max_retries - 1:
                                get_retry_delay = getattr(
                                    self.flow_client, "_get_retry_delay_seconds", None
                                )
                                retry_delay = max(
                                    1.0,
                                    float(
                                        get_retry_delay(error_str, retry_attempt)
                                        if callable(get_retry_delay)
                                        else 1.0
                                    ),
                                )
                                if stream and item_idx == 0:
                                    yield self._create_stream_chunk(
                                        f"⚠️ 放大遇到{retry_reason}，正在重试 ({retry_attempt + 2}/{max_retries})...\n"
                                    )
                                await asyncio.sleep(retry_delay)
                                continue
                            else:
                                if saw_upsample_waf:
                                    try:
                                        from ..core.monitoring import record_waf_retry

                                        record_waf_retry("image", recovered=False)
                                    except Exception:
                                        pass
                                if stream and item_idx == 0:
                                    yield self._create_stream_chunk(
                                        f"⚠️ 放大失败: {error_str}，返回原图...\n"
                                    )
                                break
                    upsample_total_ms += int((time.time() - upsample_started_at) * 1000)
                    if item_final_url is None:
                        upsample_fallback_indices.append(item_idx)
                        if len(target_entries) > 1 and stream:
                            yield self._create_stream_chunk(
                                f"第 {item_idx + 1} 张图片放大失败，已返回原图。\n"
                            )
                        if any_upscaled_info is None:
                            any_upscaled_info = {
                                "requested_resolution": resolution_name,
                                "failed": True,
                                "delivery_mode": "origin_fallback",
                                **(
                                    {"error": last_upsample_error[:240]}
                                    if last_upsample_error
                                    else {}
                                ),
                            }
                elif upsample_resolution:
                    upsample_fallback_indices.append(item_idx)

                if item_final_url is None:
                    item_local_url = item_image_url
                    cache_started_at = time.time()
                    if config.cache_enabled:
                        if item_idx == 0:
                            await self._update_request_log_progress(
                                request_log_state,
                                token_id=token.id,
                                status_text="caching_image",
                                progress=90,
                            )
                            if stream:
                                yield self._create_stream_chunk(
                                    f"正在缓存 {len(target_entries)} 张图片文件...\n"
                                    if len(target_entries) > 1
                                    else "正在缓存 1K 图片文件...\n"
                                )
                        try:
                            cached_filename = await self.file_cache.download_and_cache(
                                item_image_url, "image"
                            )
                            item_local_url = (
                                f"{self._get_base_url(response_state)}/tmp/{cached_filename}"
                            )
                            if stream and item_idx == 0:
                                yield self._create_stream_chunk(
                                    "✅ 图片缓存成功,准备返回缓存地址...\n"
                                    if len(target_entries) > 1
                                    else "✅ 1K 图片缓存成功,准备返回缓存地址...\n"
                                )
                        except Exception as e:
                            debug_logger.log_error(f"Failed to cache 1K image: {str(e)}")
                            item_local_url = item_image_url
                            if stream and item_idx == 0:
                                cache_error = self._normalize_error_message(
                                    e, max_length=120
                                )
                                yield self._create_stream_chunk(
                                    f"⚠️ 缓存失败: {cache_error}\n正在返回源链接...\n"
                                )
                    elif stream and item_idx == 0:
                        yield self._create_stream_chunk("缓存已关闭,正在返回官方图片链接...\n")
                    cache_total_ms += int((time.time() - cache_started_at) * 1000)
                    item_final_url = item_local_url

                final_urls.append(item_final_url)

            if upsample_resolution and len(target_entries) > 1:
                if upsample_resolution_name is None:
                    upper_res = str(upsample_resolution).upper()
                    if "8K" in upper_res or upper_res.endswith("_E"):
                        upsample_resolution_name = "8K"
                    elif "4K" in upper_res:
                        upsample_resolution_name = "4K"
                    else:
                        upsample_resolution_name = "2K"
                if upsample_fallback_indices:
                    any_upscaled_info = {
                        "requested_resolution": upsample_resolution_name,
                        "failed": True,
                        "delivery_mode": (
                            "origin_fallback"
                            if len(upsample_fallback_indices) == len(final_urls)
                            else "partial_fallback"
                        ),
                        "fallback_indices": upsample_fallback_indices,
                    }
                else:
                    any_upscaled_info = {
                        "resolution": upsample_resolution_name,
                        "urls": list(final_urls),
                    }

            if image_trace is not None:
                if upsample_total_ms:
                    image_trace["upsample_ms"] = upsample_total_ms
                if cache_total_ms:
                    image_trace["cache_image_ms"] = cache_total_ms
                image_trace["output_image_count"] = len(final_urls)

            primary_url = final_urls[0]
            response_state["url"] = primary_url
            if len(final_urls) > 1:
                response_state["urls"] = list(final_urls)
            item_media_ids: List[Optional[str]] = [
                (str(mid).strip() if mid else None) for mid, _ in target_entries
            ]
            if any(item_media_ids):
                response_state["media_ids"] = list(item_media_ids)
            final_assets: Dict[str, Any] = {
                "type": "image",
                "origin_image_url": origin_urls[0],
                "final_image_url": primary_url,
            }
            if len(final_urls) > 1:
                final_assets["origin_image_urls"] = list(origin_urls)
                final_assets["final_image_urls"] = list(final_urls)
            if native_2k_used:
                final_assets["native_2k"] = True
            if any_upscaled_info:
                final_assets["upscaled_image"] = any_upscaled_info
            response_state["generated_assets"] = final_assets
            self._mark_generation_succeeded(generation_result)

            if stream:
                markdown_body = "\n\n".join(
                    f"![Generated Image]({u})" for u in final_urls
                )
                yield self._create_stream_chunk(markdown_body, finish_reason="stop")
            else:
                yield self._create_completion_response(
                    final_urls if len(final_urls) > 1 else primary_url,
                    media_type="image",
                    media_ids=item_media_ids if any(item_media_ids) else None,
                )

        finally:
            pass

    async def _handle_svg_generation(
        self,
        token,
        project_id: str,
        prompt: str,
        images: Optional[List[bytes]],
        stream: bool,
        *,
        aspect_ratio: Optional[str] = None,
        generation_result: Optional[Dict[str, Any]] = None,
        response_state: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator:
        if response_state is None:
            response_state = self._create_response_state()

        source_media_id: Optional[str] = None
        reference_media_ids: List[str] = []
        aspect_for_upload = aspect_ratio or "IMAGE_ASPECT_RATIO_LANDSCAPE"
        for idx, image_bytes in enumerate(images or []):
            media_id = await self.flow_client.upload_image(
                token.at,
                image_bytes,
                aspect_for_upload,
                project_id=project_id,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
            if idx == 0:
                source_media_id = media_id
            else:
                reference_media_ids.append(media_id)

        svg_result = await self.flow_client.generate_svg_layers(
            token.at,
            project_id,
            prompt,
            aspect_ratio=aspect_ratio,
            source_media_id=source_media_id,
            reference_media_ids=reference_media_ids or None,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
        svg_markup = svg_result.get("svg") or ""
        if svg_markup:
            svg_b64 = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
            payload_uri = f"data:image/svg+xml;base64,{svg_b64}"
            media_type = "image"
            formatted_stream = f"![Generated Image]({payload_uri})"
        else:
            payload_uri = json.dumps(svg_result, ensure_ascii=False)
            media_type = "text"
            formatted_stream = payload_uri

        response_state["generated_assets"] = {
            "type": "svg",
            "media_id": svg_result.get("mediaId"),
            "layers": svg_result.get("layers") or [],
        }
        self._mark_generation_succeeded(generation_result)
        if stream:
            yield self._create_stream_chunk(formatted_stream, finish_reason="stop")
        else:
            yield self._create_completion_response(payload_uri, media_type=media_type)

    async def _handle_layers_generation(
        self,
        token,
        project_id: str,
        prompt: str,
        images: Optional[List[bytes]],
        stream: bool,
        *,
        generation_result: Optional[Dict[str, Any]] = None,
        response_state: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator:
        if response_state is None:
            response_state = self._create_response_state()

        if not images:
            yield self._generation_error_response(
                generation_result, "图像拆图层需要至少提供 1 张输入图片", 400
            )
            return

        media_id = await self.flow_client.upload_image(
            token.at,
            images[0],
            "IMAGE_ASPECT_RATIO_LANDSCAPE",
            project_id=project_id,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
        layers_result = await self.flow_client.decompose_image_layers(
            token.at,
            project_id,
            media_id,
            prompt=prompt or None,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
        output_text = json.dumps(layers_result, ensure_ascii=False)
        response_state["generated_assets"] = {"type": "layers", **layers_result}
        self._mark_generation_succeeded(generation_result)
        if stream:
            yield self._create_stream_chunk(output_text, finish_reason="stop")
        else:
            yield self._create_completion_response(output_text, media_type="text")

    async def _handle_segments_generation(
        self,
        token,
        project_id: str,
        images: Optional[List[bytes]],
        stream: bool,
        *,
        generation_result: Optional[Dict[str, Any]] = None,
        response_state: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator:
        if response_state is None:
            response_state = self._create_response_state()

        if not images:
            yield self._generation_error_response(
                generation_result, "对象分割需要至少提供 1 张输入图片", 400
            )
            return

        media_id = await self.flow_client.upload_image(
            token.at,
            images[0],
            "IMAGE_ASPECT_RATIO_LANDSCAPE",
            project_id=project_id,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
        segments_result = await self.flow_client.segment_image(
            token.at,
            project_id,
            media_id,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
        output_text = json.dumps(segments_result, ensure_ascii=False)
        response_state["generated_assets"] = {"type": "segments", **segments_result}
        self._mark_generation_succeeded(generation_result)
        if stream:
            yield self._create_stream_chunk(output_text, finish_reason="stop")
        else:
            yield self._create_completion_response(output_text, media_type="text")

    async def _handle_video_generation(
        self,
        token,
        project_id: str,
        model_config: dict,
        prompt: str,
        images: Optional[List[bytes]],
        stream: bool,
        perf_trace: Optional[Dict[str, Any]] = None,
        generation_result: Optional[Dict[str, Any]] = None,
        response_state: Optional[Dict[str, Any]] = None,
        request_log_state: Optional[Dict[str, Any]] = None,
        pending_token_state: Optional[Dict[str, bool]] = None,
        video_media_id: Optional[str] = None,
        video_bytes: Optional[bytes] = None,
        video_mime_type: Optional[str] = None,
        video_duration_seconds: Optional[float] = None,
        aspect_ratio_override: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_id: Optional[str] = None,
        reference_audio_ids: Optional[List[str]] = None,
        source_videos: Optional[List[bytes]] = None,
        is_quota_probe: bool = False,
    ) -> AsyncGenerator:
        """处理视频生成 (异步轮询)"""

        if response_state is None:
            response_state = self._create_response_state()

        video_trace: Optional[Dict[str, Any]] = None
        if isinstance(perf_trace, dict):
            video_trace = perf_trace.setdefault("video_generation", {})
            video_trace["input_image_count"] = len(images) if images else 0

        # 不在本地等待视频硬并发槽位；请求一到就直接向上游提交。
        normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)

        if video_trace is not None:
            video_trace["slot_wait_ms"] = 0

        await self._update_request_log_progress(
            request_log_state,
            token_id=token.id,
            status_text="preparing_video",
            progress=24,
        )

        try:
            # 获取模型类型和配置
            video_type = model_config.get("video_type")
            supports_images = model_config.get("supports_images", False)
            min_images = model_config.get("min_images", 0)
            max_images = model_config.get("max_images", 0)
            use_v2_model_config = bool(model_config.get("use_v2_model_config", False))

            # 根据账号tier自动调整模型 key
            user_tier = normalized_tier

            original_model_key = model_config["model_key"]
            model_key, tier_message = self._resolve_video_model_key_for_tier(
                model_config, user_tier
            )
            if tier_message:
                if stream:
                    yield self._create_stream_chunk(f"{tier_message}\n")
                debug_logger.log_info(
                    f"[VIDEO] 账号层级模型调整: {original_model_key} -> {model_key}"
                )
            elif user_tier == "PAYGATE_TIER_TWO" and original_model_key == model_key:
                debug_logger.log_info(
                    f"[VIDEO] TIER_TWO 账号，未找到有效 ultra 变体，保持模型: {model_key}"
                )

            # 更新 model_config 中的 model_key 与可选纵横比覆盖
            model_config = dict(model_config)  # 创建副本避免修改原配置
            model_config["model_key"] = model_key
            model_config["aspect_ratio"] = _normalize_video_aspect_ratio_override(
                aspect_ratio_override, model_config["aspect_ratio"]
            )
            extra_video_kwargs: Dict[str, Any] = {}
            try:
                requested_video_count = max(1, min(int(count or 1), 4))
            except (TypeError, ValueError):
                requested_video_count = 1
            if requested_video_count > 1:
                extra_video_kwargs["count"] = requested_video_count
            if seed is not None:
                try:
                    extra_video_kwargs["seed"] = int(seed)
                except (TypeError, ValueError):
                    pass

            # 图片数量
            image_count = len(images) if images else 0

            # 源视频 (Omni video edit) 校验
            source_video_count = len(source_videos) if source_videos else 0
            if video_trace is not None:
                video_trace["input_video_count"] = source_video_count
            source_video_error = source_video_validation_error(model_config, source_video_count)
            if source_video_error:
                if stream:
                    yield self._create_stream_chunk(f"{source_video_error}\n")
                yield self._generation_error_response(
                    generation_result, source_video_error, 400
                )
                return

            # ========== 验证和处理图片 ==========

            # T2V: 文生视频 - 不支持图片
            if video_type == "t2v":
                if image_count > 0:
                    if stream:
                        yield self._create_stream_chunk(
                            "⚠️ 文生视频模型不支持上传图片,将忽略图片仅使用文本提示词生成\n"
                        )
                    debug_logger.log_warning(
                        f"[T2V] 模型 {model_config['model_key']} 不支持图片,已忽略 {image_count} 张图片"
                    )
                images = None  # 清空图片
                image_count = 0

            # Omni: 无图走 T2V，有图走当前上游 Reference Images 直连链路
            elif video_type == "omni":
                if max_images is not None and image_count > max_images:
                    error_msg = f"Omni 模型最多支持 {max_images} 张参考图，当前提供了 {image_count} 张"
                    if stream:
                        yield self._create_stream_chunk(f"{error_msg}\n")
                    yield self._generation_error_response(generation_result, error_msg, 400)
                    return

            # I2V: 首尾帧模型 - 需要1-2张图片
            elif video_type == "i2v":
                if image_count < min_images or image_count > max_images:
                    error_msg = f"首尾帧模型需要 {min_images}-{max_images} 张图片，当前提供了 {image_count} 张"
                    if stream:
                        yield self._create_stream_chunk(f"{error_msg}\n")
                    yield self._generation_error_response(generation_result, error_msg, 400)
                    return

            # R2V: 多图生成 - 当前上游协议最多 3 张参考图
            elif video_type == "r2v":
                if max_images is not None and image_count > max_images:
                    error_msg = f"多图视频模型最多支持 {max_images} 张参考图，当前提供了 {image_count} 张"
                    if stream:
                        yield self._create_stream_chunk(f"{error_msg}\n")
                    yield self._generation_error_response(generation_result, error_msg, 400)
                    return

            # Edit (V2V): 需要源视频 mediaId 或内联视频 bytes，支持 0-5 张可选参考图
            elif video_type == "edit":
                if not video_media_id and video_bytes:
                    if stream:
                        yield self._create_stream_chunk("上传源视频到 Flow...\n")
                    await self._refresh_token_credentials_snapshot(token)
                    uploaded_edit_video = await self.flow_client.upload_video(
                        token.at,
                        video_bytes,
                        project_id=project_id,
                        mime_type=video_mime_type or "video/mp4",
                        token_id=token.id,
                        google_cookies=getattr(token, "google_cookies", None),
                    )
                    if isinstance(uploaded_edit_video, dict):
                        video_media_id = str(uploaded_edit_video.get("mediaId") or "").strip()
                        if (
                            video_duration_seconds is None
                            and uploaded_edit_video.get("durationSeconds") is not None
                        ):
                            video_duration_seconds = uploaded_edit_video.get("durationSeconds")
                    else:
                        video_media_id = uploaded_edit_video
                if not video_media_id:
                    error_msg = (
                        "视频编辑需要提供源视频的 mediaGenerationId，"
                        "请在 image_url 中传入 edit://VIDEO_MEDIA_ID（或 extend://VIDEO_MEDIA_ID）"
                        "或调用 POST /v1/flow/videos/edit"
                    )
                    if stream:
                        yield self._create_stream_chunk(f"{error_msg}\n")
                    yield self._generation_error_response(generation_result, error_msg, 400)
                    return
                if max_images is not None and image_count > max_images:
                    error_msg = f"视频编辑模型最多支持 {max_images} 张参考图，当前提供了 {image_count} 张"
                    if stream:
                        yield self._create_stream_chunk(f"{error_msg}\n")
                    yield self._generation_error_response(generation_result, error_msg, 400)
                    return

            # ========== 上传图片 ==========
            start_media_id = None
            end_media_id = None
            reference_images: List[Dict[str, str]] = []
            video_upload_cache_hits = 0
            uploaded_video_images: List[bytes] = []

            # Omni video edit: 先上传源视频，参考图随后按 Omni 参考图流程上传
            source_video: Optional[Dict[str, Any]] = None
            if video_type == "omni" and source_videos:
                pre_upload_model = (
                    (perf_trace.get("model") if isinstance(perf_trace, dict) else None)
                    or model_config.get("model_key")
                )
                self._assert_token_not_in_quota_cooldown(
                    token,
                    "video",
                    model=pre_upload_model,
                    is_quota_probe=is_quota_probe,
                )
                if stream:
                    yield self._create_stream_chunk("上传 Omni 源视频...\n")
                await self._refresh_token_credentials_snapshot(token)
                uploaded_source = await self.flow_client.upload_video(
                    token.at,
                    source_videos[0],
                    project_id=project_id,
                    token_id=token.id,
                    google_cookies=getattr(token, "google_cookies", None),
                )
                if isinstance(uploaded_source, dict):
                    source_video = uploaded_source
                else:
                    source_video = {
                        "mediaId": str(uploaded_source),
                        "durationSeconds": float(video_duration_seconds or 8.0),
                    }
                debug_logger.log_info(
                    f"[VIDEO OMNI-EDIT] 源视频已上传: {source_video['mediaId']} "
                    f"({float(source_video.get('durationSeconds') or 0):.2f}s)"
                )

            async def _prepare_video_uploads(*, bypass_cache: bool = False) -> int:
                nonlocal start_media_id, end_media_id, reference_images, uploaded_video_images
                start_media_id = None
                end_media_id = None
                reference_images = []
                uploaded_video_images = []
                hits = 0
                misses = 0
                if images:
                    pre_upload_model = (
                        (perf_trace.get("model") if isinstance(perf_trace, dict) else None)
                        or model_config.get("model_key")
                    )
                    self._assert_token_not_in_quota_cooldown(
                        token,
                        "video",
                        model=pre_upload_model,
                        is_quota_probe=is_quota_probe,
                    )
                vid_upload_started_at = time.time()

                # I2V: 首尾帧处理
                if video_type == "i2v" and images:
                    if image_count == 1:
                        uploaded_video_images = [images[0]]
                        media_ids, hits, misses = await self._upload_images_parallel(
                            token=token,
                            project_id=project_id,
                            images=uploaded_video_images,
                            aspect_ratio=model_config["aspect_ratio"],
                            bypass_cache=bypass_cache,
                        )
                        start_media_id = media_ids[0]
                        debug_logger.log_info(f"[I2V] 仅上传首帧: {start_media_id}")
                    elif image_count == 2:
                        uploaded_video_images = list(images[:2])
                        media_ids, hits, misses = await self._upload_images_parallel(
                            token=token,
                            project_id=project_id,
                            images=uploaded_video_images,
                            aspect_ratio=model_config["aspect_ratio"],
                            bypass_cache=bypass_cache,
                        )
                        start_media_id, end_media_id = media_ids[0], media_ids[1]
                        debug_logger.log_info(
                            f"[I2V] 上传首尾帧: {start_media_id}, {end_media_id}"
                        )

                # R2V: 多图处理
                elif video_type == "r2v" and images:
                    uploaded_video_images = list(images)
                    media_ids, hits, misses = await self._upload_images_parallel(
                        token=token,
                        project_id=project_id,
                        images=uploaded_video_images,
                        aspect_ratio=model_config["aspect_ratio"],
                        bypass_cache=bypass_cache,
                    )
                    reference_images = [
                        {
                            "imageUsageType": "IMAGE_USAGE_TYPE_ASSET",
                            "mediaId": media_id,
                        }
                        for media_id in media_ids
                    ]
                    debug_logger.log_info(
                        f"[R2V] 上传了 {len(reference_images)} 张参考图片"
                    )

                # Omni R2V / Edit: 参考图上传到 project，随后走当前参考图/编辑视频 RPC
                elif video_type in {"omni", "edit"} and images:
                    uploaded_video_images = list(images)
                    media_ids, hits, misses = await self._upload_images_parallel(
                        token=token,
                        project_id=project_id,
                        images=uploaded_video_images,
                        aspect_ratio=model_config["aspect_ratio"],
                        bypass_cache=bypass_cache,
                    )
                    reference_images = [
                        {
                            "imageUsageType": "IMAGE_USAGE_TYPE_ASSET",
                            "mediaId": media_id,
                        }
                        for media_id in media_ids
                    ]
                    debug_logger.log_info(
                        f"[VIDEO {video_type.upper()}] 上传了 {len(reference_images)} 张参考图片"
                    )
                if hits or misses:
                    record_upload_cache(
                        hits=hits,
                        misses=misses,
                        duration_seconds=(time.time() - vid_upload_started_at)
                        if misses > 0
                        else None,
                    )
                return hits

            if video_type == "i2v" and images and stream:
                if image_count == 1:
                    yield self._create_stream_chunk("上传首帧图片...\n")
                elif image_count == 2:
                    yield self._create_stream_chunk("上传首帧和尾帧图片...\n")
            elif video_type == "r2v" and images and stream:
                yield self._create_stream_chunk(
                    f"上传 {image_count} 张参考图片...\n"
                )
            elif video_type == "omni" and images and stream:
                yield self._create_stream_chunk(
                    f"上传 {image_count} 张 Omni 参考图片...\n"
                )
            elif video_type == "edit" and images and stream:
                yield self._create_stream_chunk(
                    f"上传 {image_count} 张视频编辑参考图片...\n"
                )

            video_upload_cache_hits = await _prepare_video_uploads(bypass_cache=False)

            # ========== 调用生成API ==========
            if stream:
                yield self._create_stream_chunk("提交视频生成任务...\n")
            submit_started_at = time.time()

            video_resolution = model_config.get("resolution")
            resolved_character_ids, resolved_audio_ids = extract_character_and_audio_refs(
                character_ids=character_ids,
                reference_audio_id=reference_audio_id,
                reference_audio_ids=reference_audio_ids,
            )
            ref_entity_kwargs: Dict[str, Any] = {}
            if resolved_character_ids:
                ref_entity_kwargs["character_ids"] = resolved_character_ids
            if resolved_audio_ids:
                ref_entity_kwargs["reference_audio_ids"] = resolved_audio_ids

            async def _submit_video_with_images():
                await self._refresh_token_credentials_snapshot(token)
                if video_type == "i2v" and start_media_id:
                    if end_media_id:
                        return await self.flow_client.generate_video_start_end(
                            at=token.at,
                            project_id=project_id,
                            prompt=prompt,
                            model_key=model_config["model_key"],
                            aspect_ratio=model_config["aspect_ratio"],
                            start_media_id=start_media_id,
                            end_media_id=end_media_id,
                            use_v2_model_config=use_v2_model_config,
                            user_paygate_tier=normalized_tier,
                            token_id=token.id,
                            token_video_concurrency=token.video_concurrency,
                            google_cookies=getattr(token, "google_cookies", None),
                            resolution=video_resolution,
                            **extra_video_kwargs,
                        )
                    explicit_start_key = str(
                        model_config.get("start_model_key") or ""
                    ).strip()
                    if explicit_start_key:
                        actual_model_key = explicit_start_key
                    else:
                        actual_model_key = model_config["model_key"].replace("_fl_", "_")
                        if actual_model_key.endswith("_fl"):
                            actual_model_key = actual_model_key[:-3]
                    debug_logger.log_info(
                        f"[I2V] 单帧模式，model_key: {model_config['model_key']} -> {actual_model_key}"
                    )
                    return await self.flow_client.generate_video_start_image(
                        at=token.at,
                        project_id=project_id,
                        prompt=prompt,
                        model_key=actual_model_key,
                        aspect_ratio=model_config["aspect_ratio"],
                        start_media_id=start_media_id,
                        use_v2_model_config=use_v2_model_config,
                        user_paygate_tier=normalized_tier,
                        token_id=token.id,
                        token_video_concurrency=token.video_concurrency,
                        google_cookies=getattr(token, "google_cookies", None),
                        resolution=video_resolution,
                        **extra_video_kwargs,
                    )
                if video_type == "r2v" and (reference_images or ref_entity_kwargs):
                    return await self.flow_client.generate_video_reference_images(
                        at=token.at,
                        project_id=project_id,
                        prompt=prompt,
                        model_key=model_config["model_key"],
                        aspect_ratio=model_config["aspect_ratio"],
                        reference_images=reference_images,
                        user_paygate_tier=normalized_tier,
                        token_id=token.id,
                        token_video_concurrency=token.video_concurrency,
                        google_cookies=getattr(token, "google_cookies", None),
                        resolution=video_resolution,
                        **extra_video_kwargs,
                        **ref_entity_kwargs,
                    )
                if video_type == "omni" and source_video:
                    return await self.flow_client.generate_video_edit(
                        at=token.at,
                        project_id=project_id,
                        prompt=prompt,
                        model_key=model_config.get(
                            "edit_model_key", "macaron_cookie_edit"
                        ),
                        aspect_ratio=model_config["aspect_ratio"],
                        video_media_id=source_video["mediaId"],
                        video_duration_seconds=source_video["durationSeconds"],
                        reference_media_ids=[ref["mediaId"] for ref in reference_images],
                        user_paygate_tier=normalized_tier,
                        token_id=token.id,
                        token_video_concurrency=token.video_concurrency,
                        google_cookies=getattr(token, "google_cookies", None),
                        resolution=video_resolution,
                        **extra_video_kwargs,
                        **ref_entity_kwargs,
                    )
                if video_type == "omni" and (reference_images or ref_entity_kwargs):
                    return await self.flow_client.generate_video_reference_images(
                        at=token.at,
                        project_id=project_id,
                        prompt=prompt,
                        model_key=model_config.get(
                            "reference_model_key", "macaron_cookie_r2v_8s"
                        ),
                        aspect_ratio=model_config["aspect_ratio"],
                        reference_images=reference_images,
                        user_paygate_tier=normalized_tier,
                        token_id=token.id,
                        token_video_concurrency=token.video_concurrency,
                        google_cookies=getattr(token, "google_cookies", None),
                        resolution=video_resolution,
                        **extra_video_kwargs,
                        **ref_entity_kwargs,
                    )
                if video_type == "edit":
                    return await self.flow_client.generate_video_edit(
                        at=token.at,
                        project_id=project_id,
                        prompt=prompt,
                        model_key=model_config["model_key"],
                        aspect_ratio=model_config["aspect_ratio"],
                        video_media_id=video_media_id,
                        reference_media_ids=(
                            [item["mediaId"] for item in reference_images]
                            if reference_images
                            else None
                        ),
                        resolution=video_resolution,
                        video_duration_seconds=video_duration_seconds,
                        token_id=token.id,
                        token_video_concurrency=token.video_concurrency,
                        google_cookies=getattr(token, "google_cookies", None),
                        **extra_video_kwargs,
                        **ref_entity_kwargs,
                    )
                return None

            # I2V / R2V / Omni (with source video, images, characters, or audio refs) / Edit (V2V)
            if (
                (video_type == "i2v" and start_media_id)
                or (video_type == "r2v" and (reference_images or ref_entity_kwargs))
                or (video_type == "omni" and (source_video or reference_images or ref_entity_kwargs))
                or video_type == "edit"
            ):
                if video_type == "omni" and source_video and stream:
                    yield self._create_stream_chunk("提交 Omni 视频编辑任务...\n")
                elif video_type == "omni" and (reference_images or ref_entity_kwargs) and stream:
                    yield self._create_stream_chunk("提交 Omni 参考图视频任务...\n")
                elif video_type == "edit" and stream:
                    yield self._create_stream_chunk(
                        f"视频编辑任务提交中，源视频: {video_media_id[:8]}...\n"
                    )
                try:
                    result = await _submit_video_with_images()
                except Exception as video_err:
                    if (
                        uploaded_video_images
                        and video_upload_cache_hits > 0
                        and _is_stale_uploaded_media_error(video_err)
                    ):
                        debug_logger.log_warning(
                            f"[UPLOAD_CACHE] 视频提交返回疑似过期参考图错误，清理缓存并重新上传一次: {video_err}"
                        )
                        await self._invalidate_uploaded_images(
                            token.id, project_id, uploaded_video_images
                        )
                        await _prepare_video_uploads(bypass_cache=True)
                        result = await _submit_video_with_images()
                    else:
                        raise

            # Extend: 视频续写
            elif video_type == "extend":
                if not video_media_id and video_bytes:
                    if stream:
                        yield self._create_stream_chunk("上传源视频到 Flow...\n")
                    await self._refresh_token_credentials_snapshot(token)
                    uploaded_ext_video = await self.flow_client.upload_video(
                        token.at,
                        video_bytes,
                        project_id=project_id,
                        mime_type=video_mime_type or "video/mp4",
                        token_id=token.id,
                        google_cookies=getattr(token, "google_cookies", None),
                    )
                    if isinstance(uploaded_ext_video, dict):
                        video_media_id = str(uploaded_ext_video.get("mediaId") or "").strip()
                    else:
                        video_media_id = uploaded_ext_video
                if not video_media_id:
                    error_msg = "视频续写需要提供源视频的 mediaGenerationId，请在 image_url 中传入 extend://VIDEO_MEDIA_ID"
                    if stream:
                        yield self._create_stream_chunk(f"{error_msg}\n")
                    yield self._generation_error_response(generation_result, error_msg, 400)
                    return

                debug_logger.log_info(f"[EXTEND] 续写视频: {video_media_id}")
                if stream:
                    yield self._create_stream_chunk(
                        f"视频续写任务提交中，源视频: {video_media_id[:8]}...\n"
                    )
                await self._refresh_token_credentials_snapshot(token)
                result = await self.flow_client.generate_video_extend(
                    at=token.at,
                    project_id=project_id,
                    prompt=prompt,
                    video_media_id=video_media_id,
                    model_key=model_config["model_key"],
                    aspect_ratio=model_config["aspect_ratio"],
                    user_paygate_tier=normalized_tier,
                    token_id=token.id,
                    token_video_concurrency=token.video_concurrency,
                    google_cookies=getattr(token, "google_cookies", None),
                    resolution=video_resolution,
                    **extra_video_kwargs,
                    **ref_entity_kwargs,
                )

            # T2V 或 R2V无图: 纯文本生成
            else:
                await self._refresh_token_credentials_snapshot(token)
                result = await self.flow_client.generate_video_text(
                    at=token.at,
                    project_id=project_id,
                    prompt=prompt,
                    model_key=model_config["model_key"],
                    aspect_ratio=model_config["aspect_ratio"],
                    use_v2_model_config=use_v2_model_config,
                    user_paygate_tier=normalized_tier,
                    token_id=token.id,
                    token_video_concurrency=token.video_concurrency,
                    google_cookies=getattr(token, "google_cookies", None),
                    resolution=video_resolution,
                    **extra_video_kwargs,
                    **ref_entity_kwargs,
                )
            if video_trace is not None:
                video_trace["submit_generation_ms"] = int(
                    (time.time() - submit_started_at) * 1000
                )

            direct_video_url = str(result.get("video_url") or "").strip()
            if result.get("direct_media") and direct_video_url:
                direct_media_id = (
                    str(result.get("media_id") or "").strip()
                    or str(result.get("mediaGenerationId") or "").strip()
                    or self._extract_video_media_id_from_url(direct_video_url)
                )
                if direct_media_id:
                    await self._record_video_media_origin(
                        direct_media_id,
                        getattr(token, "id", None),
                        project_id,
                    )
                if self.proxy_manager and hasattr(
                    self.proxy_manager,
                    "record_attempt_success",
                ):
                    fingerprint = self.flow_client.get_request_fingerprint() or {}
                    await self.proxy_manager.record_attempt_success(
                        token.id,
                        str(fingerprint.get("proxy_url") or "").strip(),
                    )

                response_state["url"] = direct_video_url
                response_state["generated_assets"] = {
                    "type": "video",
                    "final_video_url": direct_video_url,
                    "delivery_mode": "frontend_direct_media",
                }
                await self._update_request_log_progress(
                    request_log_state,
                    token_id=token.id,
                    status_text="completed",
                    progress=100,
                )
                self._mark_generation_succeeded(generation_result)
                if stream:
                    yield self._create_stream_chunk(
                        f"<video src='{direct_video_url}' controls style='max-width:100%'></video>",
                        finish_reason="stop",
                    )
                else:
                    yield self._create_completion_response(
                        direct_video_url,
                        media_type="video",
                    )
                return

            # 获取task_id和operations
            operations = result.get("operations", [])
            if not operations:
                yield self._generation_error_response(
                    generation_result, "生成任务创建失败", 502
                )
                return

            operation = operations[0]
            task_id = operation["operation"]["name"]
            scene_id = operation.get("sceneId")
            operation_ids = [
                str((op.get("operation") or {}).get("name") or "").strip()
                for op in operations
                if isinstance(op, dict)
            ]
            operation_ids = [oid for oid in operation_ids if oid]

            # 保存Task到数据库
            task = Task(
                task_id=task_id,
                token_id=token.id,
                model=model_config["model_key"],
                prompt=prompt,
                status="processing",
                progress=25,
                scene_id=scene_id,
            )
            await self.db.create_task(task)
            await self._update_request_log_progress(
                request_log_state,
                token_id=token.id,
                status_text="video_submitted",
                progress=25,
                response_extra={"task_id": task_id, "scene_id": scene_id},
            )
            job_callbacks = _ACTIVE_VIDEO_JOB_CALLBACKS.get()
            if isinstance(job_callbacks, dict):
                on_submitted = job_callbacks.get("on_submitted")
                if callable(on_submitted):
                    try:
                        res = on_submitted(
                            operation_ids, getattr(token, "id", None), project_id
                        )
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        pass
                on_progress = job_callbacks.get("on_progress")
                if callable(on_progress):
                    try:
                        res = on_progress(25)
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        pass

            # 轮询结果
            if stream:
                yield self._create_stream_chunk(f"视频生成中...\n")

            # 检查是否需要放大
            upsample_config = model_config.get("upsample")

            # 如果是 extend，传入源视频 media_id 用于后续拼接
            extend_source_id = video_media_id if video_type == "extend" else None
            async with contextlib.aclosing(
                self._poll_video_result(
                    token,
                    project_id,
                    operations,
                    stream,
                    upsample_config,
                    generation_result,
                    response_state,
                    request_log_state,
                    extend_source_media_id=extend_source_id,
                )
            ) as poll_gen:
                async for chunk in poll_gen:
                    yield chunk

        finally:
            pass

    async def _poll_video_result(
        self,
        token,
        project_id: str,
        operations: List[Dict],
        stream: bool,
        upsample_config: Optional[Dict] = None,
        generation_result: Optional[Dict[str, Any]] = None,
        response_state: Optional[Dict[str, Any]] = None,
        request_log_state: Optional[Dict[str, Any]] = None,
        extend_source_media_id: Optional[str] = None,
    ) -> AsyncGenerator:
        """轮询视频生成结果
        
        Args:
            upsample_config: 放大配置 {"resolution": "VIDEO_RESOLUTION_4K", "model_key": "veo_3_1_upsampler_4k"}
        """

        if response_state is None:
            response_state = self._create_response_state()

        normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)
        poll_interval = max(0.1, float(config.poll_interval))
        max_attempts = _video_poll_attempt_budget(
            config.video_timeout,
            poll_interval,
            upsample=bool(upsample_config),
        )
        poll_budget_seconds = max_attempts * poll_interval
        poll_deadline = time.monotonic() + poll_budget_seconds

        consecutive_poll_errors = 0
        last_poll_error: Optional[Exception] = None
        max_consecutive_poll_errors = 3
        last_emitted_progress = 25
        primary_task_id = ""
        if operations and isinstance(operations[0], dict):
            primary_task_id = str(
                (operations[0].get("operation") or {}).get("name") or ""
            ).strip()

        def _extract_upstream_progress(ops: List[Dict[str, Any]]) -> int:
            best = 0
            for item in ops:
                if not isinstance(item, dict):
                    continue
                op_meta = (item.get("operation") or {}).get("metadata")
                candidates = [
                    item.get("progress"),
                    item.get("progressPercent"),
                    op_meta.get("progress") if isinstance(op_meta, dict) else None,
                    op_meta.get("progressPercent") if isinstance(op_meta, dict) else None,
                ]
                for raw_val in candidates:
                    if isinstance(raw_val, (int, float)) and raw_val > 0:
                        val = int(round(raw_val * 100)) if 0 < raw_val <= 1.0 else int(round(raw_val))
                        if val > best:
                            best = val
            return min(best, 95)

        async def _notify_video_progress(
            progress_value: int,
            *,
            status_text: str = "video_polling",
            upstream_status: Optional[str] = None,
        ) -> int:
            nonlocal last_emitted_progress
            clamped = max(last_emitted_progress, min(int(progress_value), 99))
            if clamped <= last_emitted_progress:
                return last_emitted_progress
            last_emitted_progress = clamped
            if primary_task_id and self.db is not None:
                try:
                    await self.db.update_task(primary_task_id, progress=clamped)
                except Exception:
                    pass
            await self._update_request_log_progress(
                request_log_state,
                token_id=token.id,
                status_text=status_text,
                progress=clamped,
                response_extra=(
                    {"upstream_status": upstream_status} if upstream_status else None
                ),
            )
            callbacks = _ACTIVE_VIDEO_JOB_CALLBACKS.get()
            if isinstance(callbacks, dict):
                cb = callbacks.get("on_progress")
                if callable(cb):
                    try:
                        res = cb(clamped)
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        pass
            return clamped

        batch_mode = len(operations) > 1
        batch_op_order: List[str] = []
        batch_pending_ops: Dict[str, Dict[str, Any]] = {}
        batch_resolved: Dict[str, Dict[str, Any]] = {}
        batch_errors: Dict[str, str] = {}
        if batch_mode:
            for idx, op_item in enumerate(operations):
                op_key = (
                    str((op_item.get("operation") or {}).get("name") or "").strip()
                    if isinstance(op_item, dict)
                    else ""
                ) or f"op_{idx}"
                batch_op_order.append(op_key)
                batch_pending_ops[op_key] = op_item

        for attempt in range(max_attempts):
            remaining = poll_deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(poll_interval, remaining))
            remaining = poll_deadline - time.monotonic()
            if remaining <= 0:
                break

            try:
                ops_to_check = (
                    [
                        batch_pending_ops[k]
                        for k in batch_op_order
                        if k in batch_pending_ops
                    ]
                    if batch_mode
                    else operations
                )
                # Include the status RPC itself in the wall-time budget. The outer
                # deadline prevents slow retries from extending video_timeout.
                result = await asyncio.wait_for(
                    self.flow_client.check_video_status(
                        token.at,
                        ops_to_check,
                        token_id=token.id,
                        google_cookies=getattr(token, "google_cookies", None),
                    ),
                    timeout=remaining,
                )
                checked_operations = result.get("operations", [])
                consecutive_poll_errors = 0
                last_poll_error = None

                if not checked_operations:
                    continue

                operation = checked_operations[0]
                status = str(operation.get("status") or "")

                # Incremental monotonic progress update on every poll attempt
                curve_progress = min(
                    90, 25 + int(65 * (1.0 - math.exp(-(attempt + 1) / 8.0)))
                )
                upstream_progress = _extract_upstream_progress(checked_operations)
                candidate_progress = max(curve_progress, upstream_progress)
                if batch_mode and batch_op_order:
                    done_count = len(batch_resolved) + len(batch_errors)
                    batch_progress = 25 + int(65 * (done_count / len(batch_op_order)))
                    candidate_progress = max(candidate_progress, batch_progress)
                reported_progress = await _notify_video_progress(
                    candidate_progress,
                    status_text="video_polling",
                    upstream_status=status,
                )

                # 状态更新 - 每20秒报告一次流式进度 (poll_interval=3秒, 20秒约7次轮询)
                progress_update_interval = 7  # 每7次轮询 = 21秒
                if stream and attempt % progress_update_interval == 0:
                    yield self._create_stream_chunk(f"生成进度: {reported_progress}%\n")

                if batch_mode:
                    for idx, checked_op in enumerate(checked_operations):
                        if not isinstance(checked_op, dict):
                            continue
                        op_key = str(
                            (checked_op.get("operation") or {}).get("name") or ""
                        ).strip()
                        if not op_key or op_key not in batch_pending_ops:
                            pending_keys = [
                                k for k in batch_op_order if k in batch_pending_ops
                            ]
                            if idx < len(pending_keys):
                                op_key = pending_keys[idx]
                            else:
                                continue
                        op_status = str(checked_op.get("status") or "")
                        if op_status == "MEDIA_GENERATION_STATUS_SUCCESSFUL":
                            try:
                                resolved_item = await self._resolve_video_asset(
                                    token, checked_op
                                )
                                v_url = resolved_item.get("video_url") or ""
                                v_media_id = resolved_item.get("video_media_id") or ""
                                if v_media_id:
                                    await self._record_video_media_origin(
                                        v_media_id,
                                        getattr(token, "id", None),
                                        project_id,
                                    )
                                if not v_url:
                                    media_name_for_fetch = (
                                        checked_op.get("mediaName")
                                        or (checked_op.get("operation") or {}).get(
                                            "name", ""
                                        )
                                    )
                                    if media_name_for_fetch:
                                        media_result = await self.flow_client.get_media(
                                            token.at,
                                            media_name_for_fetch,
                                            token_id=token.id,
                                            google_cookies=getattr(
                                                token, "google_cookies", None
                                            ),
                                            project_id=project_id,
                                        )
                                        encoded_video = media_result.get(
                                            "video", {}
                                        ).get("encodedVideo", "")
                                        if encoded_video:
                                            cached_filename = await self.file_cache.cache_base64_video(
                                                encoded_video
                                            )
                                            v_url = f"{self._get_base_url(response_state)}/tmp/{cached_filename}"
                                            resolved_item["video_url"] = v_url
                                if v_url:
                                    batch_resolved[op_key] = resolved_item
                                else:
                                    batch_errors[op_key] = "视频生成成功但未获取到媒体地址"
                            except Exception as item_err:
                                batch_errors[op_key] = self._normalize_error_message(
                                    item_err
                                )
                            batch_pending_ops.pop(op_key, None)
                        elif op_status == "MEDIA_GENERATION_STATUS_FAILED":
                            error_info = (checked_op.get("operation") or {}).get(
                                "error", {}
                            )
                            error_code = error_info.get("code", "unknown")
                            error_message = error_info.get("message", "未知错误")
                            batch_errors[op_key] = f"{error_message} (code: {error_code})"
                            batch_pending_ops.pop(op_key, None)
                        elif op_status.startswith("MEDIA_GENERATION_STATUS_ERROR"):
                            batch_errors[op_key] = f"视频生成失败: {op_status}"
                            batch_pending_ops.pop(op_key, None)

                    if batch_pending_ops:
                        done_count = len(batch_resolved) + len(batch_errors)
                        if done_count > 0:
                            await _notify_video_progress(
                                25 + int(65 * (done_count / len(batch_op_order))),
                                status_text="video_polling",
                            )
                        continue

                    ordered_resolved = [
                        batch_resolved[k]
                        for k in batch_op_order
                        if k in batch_resolved
                    ]
                    if not ordered_resolved:
                        first_err = next(iter(batch_errors.values()), "视频生成失败")
                        await self._fail_video_task(operations, first_err)
                        is_content_policy = self._is_content_policy_error(first_err)
                        if is_content_policy:
                            friendly_error = f"视频生成失败: {first_err}"
                            response_status = 400
                            response_error_code = "content_policy_violation"
                        else:
                            friendly_error = f"视频生成失败: {first_err}，请重试"
                            response_status = 502
                            response_error_code = None
                        if stream:
                            yield self._create_stream_chunk(f"错误: {friendly_error}\n")
                        yield self._generation_error_response(
                            generation_result,
                            friendly_error,
                            response_status,
                            error_code=response_error_code,
                        )
                        return

                    local_urls: List[str] = []
                    media_ids: List[str] = []
                    if config.cache_enabled:
                        await _notify_video_progress(92, status_text="caching_video")
                    for item in ordered_resolved:
                        item_url = item["video_url"]
                        if item.get("video_media_id"):
                            media_ids.append(item["video_media_id"])
                        if config.cache_enabled:
                            try:
                                cached_filename = (
                                    await self.file_cache.download_and_cache(
                                        item_url, "video"
                                    )
                                )
                                item_url = f"{self._get_base_url(response_state)}/tmp/{cached_filename}"
                            except Exception as cache_err:
                                debug_logger.log_error(
                                    f"Failed to cache batch video: {cache_err}"
                                )
                        local_urls.append(item_url)

                    if primary_task_id and self.db is not None:
                        await self.db.update_task(
                            primary_task_id,
                            status="completed",
                            progress=100,
                            result_urls=local_urls,
                            completed_at=time.time(),
                        )
                    response_state["url"] = local_urls[0]
                    response_state["urls"] = list(local_urls)
                    first_resolved = ordered_resolved[0]
                    response_state["generated_assets"] = {
                        "type": "video",
                        "final_video_url": local_urls[0],
                        "final_video_urls": list(local_urls),
                        "mediaGenerationId": first_resolved.get("video_media_id"),
                        "mediaGenerationIds": media_ids,
                        "mediaName": first_resolved.get("media_name"),
                        "aspectRatio": first_resolved.get("aspect_ratio"),
                        "model": first_resolved.get("model"),
                        "duration": first_resolved.get("duration"),
                    }
                    self._mark_generation_succeeded(generation_result)
                    if stream:
                        video_tags = "\n".join(
                            f"<video src='{u}' controls style='max-width:100%'></video>"
                            for u in local_urls
                        )
                        yield self._create_stream_chunk(
                            video_tags, finish_reason="stop"
                        )
                    else:
                        yield self._create_completion_response(
                            local_urls[0],
                            media_type="video",
                            urls=local_urls,
                        )
                    return

                # 检查状态 (单任务模式)
                if status == "MEDIA_GENERATION_STATUS_SUCCESSFUL":
                    try:
                        resolved_video = await self._resolve_video_asset(
                            token, operation
                        )
                    except Exception as redirect_error:
                        media_name = (
                            operation.get("mediaName")
                            or operation.get("name")
                            or operation["operation"].get("name")
                        )
                        error_msg = f"视频生成成功但获取媒体地址失败: {self._normalize_error_message(redirect_error)}"
                        debug_logger.log_warning(
                            f"[VIDEO POLL] 获取视频URL失败: media={media_name}, error={redirect_error}"
                        )
                        await self._fail_video_task(checked_operations, error_msg)
                        yield self._generation_error_response(
                            generation_result, error_msg, 502, cause=redirect_error
                        )
                        return

                    video_url = resolved_video["video_url"]
                    video_media_id = resolved_video["video_media_id"]
                    aspect_ratio = resolved_video["aspect_ratio"]
                    media_name = resolved_video["media_name"]
                    metadata = resolved_video["metadata"]
                    video_info = resolved_video["video_info"]

                    if video_media_id:
                        await self._record_video_media_origin(
                            video_media_id,
                            getattr(token, "id", None),
                            project_id,
                        )

                    media_fetch_error: Optional[Exception] = None
                    if not video_url:
                        media_name_for_fetch = operation.get("mediaName") or operation[
                            "operation"
                        ].get("name", "")
                        if media_name_for_fetch:
                            if stream:
                                yield self._create_stream_chunk(
                                    "视频生成完成，正在下载视频文件...\n"
                                )
                            try:
                                media_result = await self.flow_client.get_media(
                                    token.at,
                                    media_name_for_fetch,
                                    token_id=token.id,
                                    google_cookies=getattr(
                                        token, "google_cookies", None
                                    ),
                                    project_id=project_id,
                                )
                                encoded_video = media_result.get("video", {}).get(
                                    "encodedVideo", ""
                                )
                                if encoded_video:
                                    cached_filename = (
                                        await self.file_cache.cache_base64_video(
                                        encoded_video
                                    )
                                    )
                                    video_url = f"{self._get_base_url(response_state)}/tmp/{cached_filename}"
                                    video_info["fifeUrl"] = video_url
                                    debug_logger.log_info(
                                        f"[VIDEO] Video fetched via get_media and cached: {cached_filename}"
                                    )
                                else:
                                    debug_logger.log_error(
                                        "[VIDEO] get_media returned empty encodedVideo"
                                    )
                            except Exception as fetch_err:
                                media_fetch_error = fetch_err
                                debug_logger.log_error(
                                    f"[VIDEO] Failed to fetch video via get_media: {fetch_err}"
                                )

                    if not video_url:
                        error_msg = "视频生成成功但未获取到媒体地址"
                        await self._fail_video_task(checked_operations, error_msg)
                        yield self._generation_error_response(
                            generation_result, error_msg, 502, cause=media_fetch_error
                        )
                        return

                    video_info["url"] = video_url
                    video_info["mediaName"] = media_name
                    video_info["mediaGenerationId"] = video_media_id
                    metadata.setdefault("video", video_info)
                    operation["operation"]["metadata"] = metadata

                    # ========== 视频放大处理 ==========
                    if upsample_config and video_media_id:
                        res_upper = str(upsample_config.get("resolution") or "").upper()
                        if "4K" in res_upper:
                            resolution_name = "4K"
                            upsample_status_text = "upsampling_4k"
                        elif "720P" in res_upper:
                            resolution_name = "720P"
                            upsample_status_text = "upsampling_720p"
                        else:
                            resolution_name = "1080P"
                            upsample_status_text = "upsampling_1080p"

                        await _notify_video_progress(
                            82, status_text=upsample_status_text
                        )
                        if stream:
                            yield self._create_stream_chunk(
                                f"\n视频生成完成，开始 {resolution_name} 放大处理...（可能需要 30 分钟）\n"
                            )

                        try:
                            # 提交放大任务
                            upsample_result = await self.flow_client.upsample_video(
                                at=token.at,
                                project_id=project_id,
                                video_media_id=video_media_id,
                                aspect_ratio=aspect_ratio,
                                resolution=upsample_config["resolution"],
                                model_key=upsample_config["model_key"],
                                user_paygate_tier=normalized_tier,
                                token_id=token.id,
                                token_video_concurrency=token.video_concurrency,
                                google_cookies=getattr(token, "google_cookies", None),
                            )

                            upsample_operations = upsample_result.get("operations", [])
                            direct_media = upsample_result.get("direct_media")
                            if upsample_operations:
                                # Mark the parent base-video task completed before handing off
                                # to recursive upsample polling so it doesn't stay stuck in processing.
                                orig_task_id = operation["operation"].get("name")
                                if orig_task_id and self.db is not None:
                                    try:
                                        await self.db.update_task(
                                            orig_task_id,
                                            status="completed",
                                            progress=100,
                                            result_urls=[video_url],
                                            completed_at=time.time(),
                                        )
                                    except Exception as parent_upd_err:
                                        debug_logger.log_warning(
                                            f"[VIDEO] Failed to mark parent task {orig_task_id} completed: {parent_upd_err}"
                                        )
                                if stream:
                                    yield self._create_stream_chunk(
                                        "放大任务已提交，继续轮询...\n"
                                    )

                                # 递归轮询放大结果（不再放大）
                                async with contextlib.aclosing(
                                    self._poll_video_result(
                                        token,
                                        project_id,
                                        upsample_operations,
                                        stream,
                                        None,
                                        generation_result,
                                        response_state,
                                        request_log_state,
                                    )
                                ) as upsample_poll_gen:
                                    async for chunk in upsample_poll_gen:
                                        yield chunk
                                return
                            elif isinstance(direct_media, dict) and (
                                direct_media.get("videoUrl")
                                or direct_media.get("fifeUrl")
                                or direct_media.get("url")
                            ):
                                direct_url = (
                                    direct_media.get("videoUrl")
                                    or direct_media.get("fifeUrl")
                                    or direct_media.get("url")
                                )
                                video_url = direct_url
                                video_info["url"] = video_url
                                if direct_media.get("mediaName"):
                                    media_name = direct_media["mediaName"]
                                    video_info["mediaName"] = media_name
                                if stream:
                                    yield self._create_stream_chunk(
                                        f"✅ {resolution_name} 放大直出完成\n"
                                    )
                            else:
                                if stream:
                                    yield self._create_stream_chunk(
                                        "⚠️ 放大任务创建失败，返回原始视频\n"
                                    )
                        except Exception as e:
                            debug_logger.log_error(f"Video upsample failed: {str(e)}")
                            if stream:
                                yield self._create_stream_chunk(
                                    f"⚠️ 放大失败: {str(e)}，返回原始视频\n"
                                )
                            
                    # Current Flow returns the generated extend media as its own
                    # asset. There is no current frontend RPC that concatenates
                    # two media IDs, so never label this single segment as a
                    # completed 16-second composite.
                    if extend_source_media_id and video_media_id and stream:
                        yield self._create_stream_chunk(
                            "续写片段已生成；当前 Flow 前端未提供媒体拼接 RPC，返回续写片段。\n"
                        )

                    # 缓存视频 (如果启用)
                    local_url = video_url
                    if config.cache_enabled:
                        await _notify_video_progress(
                            92, status_text="caching_video"
                        )
                        try:
                            if stream:
                                yield self._create_stream_chunk("正在缓存视频文件...\n")
                            cached_filename = await self.file_cache.download_and_cache(
                                video_url, "video"
                            )
                            local_url = f"{self._get_base_url(response_state)}/tmp/{cached_filename}"
                            if stream:
                                yield self._create_stream_chunk(
                                    "✅ 视频缓存成功,准备返回缓存地址...\n"
                                )
                        except Exception as e:
                            debug_logger.log_error(f"Failed to cache video: {str(e)}")
                            # 缓存失败不影响结果返回,使用原始URL
                            local_url = video_url
                            if stream:
                                cache_error = self._normalize_error_message(
                                    e, max_length=120
                                )
                                yield self._create_stream_chunk(
                                    f"⚠️ 缓存失败: {cache_error}\n正在返回源链接...\n"
                                )
                    else:
                        if stream:
                            yield self._create_stream_chunk(
                                "缓存已关闭,正在返回源链接...\n"
                            )

                    # 更新数据库
                    task_id = operation["operation"]["name"]
                    await self.db.update_task(
                        task_id,
                        status="completed",
                        progress=100,
                        result_urls=[local_url],
                        completed_at=time.time(),
                    )

                    # 存储URL用于日志记录
                    response_state["url"] = local_url
                    response_state["generated_assets"] = {
                        "type": "video",
                        "final_video_url": local_url,
                        "mediaGenerationId": video_media_id,
                        "mediaName": media_name,
                        "aspectRatio": aspect_ratio,
                        "model": resolved_video.get("model"),
                        "duration": resolved_video.get("duration"),
                    }

                    # 返回结果
                    self._mark_generation_succeeded(generation_result)

                    if stream:
                        yield self._create_stream_chunk(
                            f"<video src='{local_url}' data-media-id='{video_media_id}' controls style='max-width:100%'></video>",
                            finish_reason="stop",
                        )

                    else:
                        yield self._create_completion_response(
                            local_url,  # 直接传URL,让方法内部格式化
                            media_type="video",
                        )
                    return

                elif status == "MEDIA_GENERATION_STATUS_FAILED":
                    # 生成失败 - 提取错误信息
                    error_info = (operation.get("operation") or {}).get("error") or {}
                    error_code = error_info.get("code", "unknown")
                    error_message = error_info.get("message", "未知错误")
                    
                    # 更新数据库任务状态
                    await self._fail_video_task(
                        checked_operations, f"{error_message} (code: {error_code})"
                    )
                    
                    is_content_policy = (
                        is_content_policy_error(error_code)
                        or is_content_policy_error(error_message)
                    )
                    if is_content_policy:
                        friendly_error = f"视频生成失败: {error_message}"
                        response_status = 400
                        response_error_code = "content_policy_violation"
                    else:
                        # 返回友好的错误消息，提示用户重试
                        friendly_error = f"视频生成失败: {error_message}，请重试"
                        response_status = 502
                        response_error_code = None
                    if stream:
                        yield self._create_stream_chunk(f"错误: {friendly_error}\n")
                    yield self._generation_error_response(
                        generation_result,
                        friendly_error,
                        response_status,
                        error_code=response_error_code,
                    )
                    return

                elif status.startswith("MEDIA_GENERATION_STATUS_ERROR"):
                    # ??????
                    error_msg = f"视频生成失败: {status}"
                    await self._fail_video_task(checked_operations, error_msg)
                    yield self._generation_error_response(generation_result, error_msg, 502)
                    return
                    
            except Exception as e:
                last_poll_error = e
                consecutive_poll_errors += 1
                debug_logger.log_error(f"Poll error: {str(e)}")
                if consecutive_poll_errors >= max_consecutive_poll_errors:
                    error_msg = f"视频状态查询失败: {self._normalize_error_message(e)}"
                    await self._fail_video_task(operations, error_msg)
                    if stream:
                        yield self._create_stream_chunk(f"错误: {error_msg}\n")
                    yield self._generation_error_response(
                        generation_result, error_msg, 502, cause=e
                    )
                    return
                continue

        # 超时
        if last_poll_error is not None:
            error_msg = f"视频状态查询持续失败: {self._normalize_error_message(last_poll_error)}"
        else:
            error_msg = f"视频生成超时 (超过 {int(poll_budget_seconds)} 秒仍未完成)"
        await self._fail_video_task(operations, error_msg)
        yield self._generation_error_response(
            generation_result, error_msg, 504, cause=last_poll_error
        )

    # ========== 响应格式化 ==========

    def _create_stream_chunk(
        self, content: str, role: str = None, finish_reason: str = None
    ) -> str:
        """创建流式响应chunk"""
        import json
        import time

        chunk = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": _ACTIVE_RESPONSE_MODEL.get() or "flow2api",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }

        if role:
            chunk["choices"][0]["delta"]["role"] = role

        if finish_reason:
            chunk["choices"][0]["delta"]["content"] = content
        else:
            chunk["choices"][0]["delta"]["reasoning_content"] = content

        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    def _create_completion_response(
        self,
        content: Any,
        media_type: str = "image",
        is_availability_check: bool = False,
        urls: Optional[List[str]] = None,
        media_ids: Optional[List[Optional[str]]] = None,
    ) -> str:
        """创建非流式响应

        Args:
            content: 媒体URL(字符串或URL列表)或纯文本消息
            media_type: 媒体类型 ("image" 或 "video")
            is_availability_check: 是否为可用性检查响应 (纯文本消息)
            urls: 批量图片生成时的全部URL列表

        Returns:
            JSON格式的响应
        """
        import json
        import time

        extra_urls: Optional[List[str]] = None
        # 可用性检查或纯文本/JSON工具响应: 返回纯文本消息
        if is_availability_check or media_type == "text":
            choices = [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": str(content)},
                    "finish_reason": "stop",
                }
            ]
        elif isinstance(content, list):
            extra_urls = [str(u) for u in content if u]
            if media_type == "video":
                formatted_content = "\n\n".join(
                    f"```html\n<video src='{u}' controls></video>\n```"
                    for u in extra_urls
                )
            else:
                formatted_content = "\n\n".join(
                    f"![Generated Image]({u})" for u in extra_urls
                )
            choices = [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": formatted_content},
                    "finish_reason": "stop",
                }
            ]
        elif media_type == "video" and urls and len(urls) > 1:
            extra_urls = [str(u) for u in urls if u]
            choices = [
                {
                    "index": idx,
                    "message": {
                        "role": "assistant",
                        "content": f"```html\n<video src='{u}' controls></video>\n```",
                    },
                    "finish_reason": "stop",
                }
                for idx, u in enumerate(extra_urls)
            ]
        else:
            # 媒体生成: 根据媒体类型格式化内容为Markdown
            if media_type == "video":
                formatted_content = (
                    f"```html\n<video src='{content}' controls></video>\n```"
                )
            else:  # image
                formatted_content = f"![Generated Image]({content})"
            choices = [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": formatted_content},
                    "finish_reason": "stop",
                }
            ]

        prompt_tokens = int(_ACTIVE_PROMPT_TOKENS.get() or 0)
        completion_tokens = max(
            1,
            sum(
                (len(str(c.get("message", {}).get("content", ""))) + 3) // 4
                for c in choices
            ),
        )
        response: Dict[str, Any] = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": _ACTIVE_RESPONSE_MODEL.get() or "flow2api",
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        if extra_urls:
            response["urls"] = extra_urls
        if media_ids and any(media_ids):
            response["media_ids"] = list(media_ids)

        return json.dumps(response, ensure_ascii=False)

    def _create_error_response(
        self,
        error_message: str,
        status_code: int = 500,
        retry_after: Optional[int] = None,
        next_recovery_at: Optional[str] = None,
        next_recovery_seconds: Optional[int] = None,
        error_code: Optional[str] = None,
    ) -> str:
        """创建错误响应"""
        import json

        error_payload: Dict[str, Any] = {
            "message": error_message,
            "type": "server_error"
            if status_code >= 500
            else "invalid_request_error",
            "code": str(error_code or "generation_failed"),
            "status_code": status_code,
        }
        if retry_after is not None and int(retry_after) > 0:
            error_payload["retry_after"] = int(retry_after)
        if next_recovery_at:
            error_payload["next_recovery_at"] = str(next_recovery_at)
        if next_recovery_seconds is not None and int(next_recovery_seconds) > 0:
            error_payload["next_recovery_seconds"] = int(next_recovery_seconds)

        error = {"error": error_payload}

        return json.dumps(error, ensure_ascii=False)

    def _get_base_url(self, response_state: Optional[Dict[str, Any]] = None) -> str:
        """获取基础URL用于缓存文件访问"""
        # 已配置缓存访问域名时，始终优先使用它，避免被请求 Host/IP 覆盖。
        if config.cache_base_url:
            return config.cache_base_url.rstrip("/")

        request_base_url = ""
        if isinstance(response_state, dict):
            request_base_url = (
                (response_state.get("base_url") or "").strip().rstrip("/")
            )
        if request_base_url:
            return request_base_url

        # 回退到服务地址，避免把监听地址 0.0.0.0 / :: 直接返回给客户端
        server_host = (config.server_host or "").strip()
        if server_host in {"", "0.0.0.0", "::", "[::]"}:
            server_host = "127.0.0.1"

        return f"http://{server_host}:{config.server_port}"

    async def _update_request_log_progress(
        self,
        request_log_state: Optional[Dict[str, Any]],
        *,
        token_id: Optional[int] = None,
        status_text: str,
        progress: int,
        response_extra: Optional[Dict[str, Any]] = None,
    ):
        """?????????????"""
        if not isinstance(request_log_state, dict):
            return
        log_id = request_log_state.get("id")
        if not log_id:
            return

        safe_progress = max(0, min(100, int(progress)))
        now = time.time()
        last_status_text = str(request_log_state.get("last_status_text") or "").strip()
        last_progress = int(request_log_state.get("last_progress") or 0)
        last_updated_at = float(request_log_state.get("last_progress_update_at") or 0)

        request_log_state["progress"] = safe_progress
        request_log_state["last_status_text"] = status_text
        request_log_state["last_progress"] = safe_progress
        payload = {
            "status": "processing",
            "status_text": status_text,
            "progress": safe_progress,
        }
        if isinstance(response_extra, dict):
            payload.update(response_extra)

        should_write = (
            safe_progress in (0, 100)
            or status_text != last_status_text
            or safe_progress >= last_progress + 5
            or (now - last_updated_at) >= 1.0
        )
        if not should_write:
            return

        request_log_state["last_progress_update_at"] = now

        try:
            await self.db.update_request_log(
                log_id,
                token_id=token_id,
                response_body=json.dumps(payload, ensure_ascii=False),
                status_code=102,
                duration=0,
                status_text=status_text,
                progress=safe_progress,
            )
        except Exception as e:
            debug_logger.log_error(f"Failed to update request log progress: {e}")

    @staticmethod
    def _image_log_value(value: Any) -> Any:
        """Omit inline image bytes without mutating client data or shifting variant indices."""
        if isinstance(value, str) and value.startswith("data:image/"):
            return None
        if isinstance(value, list):
            return [GenerationHandler._image_log_value(item) for item in value]
        if isinstance(value, dict):
            return {key: GenerationHandler._image_log_value(item) for key, item in value.items()}
        return value

    async def _log_request(
        self,
        token_id: Optional[int],
        operation: str,
        request_data: Dict[str, Any],
        response_data: Dict[str, Any],
        status_code: int,
        duration: float,
        log_id: Optional[int] = None,
        status_text: Optional[str] = None,
        progress: Optional[int] = None,
        request_id: Optional[str] = None,
    ):
        """???????????? log_id ????????"""
        try:
            effective_status_text = status_text or (
                "completed"
                if status_code == 200
                else "failed"
                if status_code >= 400
                else "processing"
            )
            effective_progress = progress
            if effective_progress is None:
                effective_progress = (
                    100 if status_code == 200 else 0 if status_code >= 400 else 0
                )
            effective_progress = max(0, min(100, int(effective_progress)))

            effective_request_id = str(request_id or "").strip()
            if not effective_request_id and isinstance(response_data, dict):
                raw_rid = response_data.get("request_id")
                if not raw_rid and isinstance(response_data.get("performance"), dict):
                    raw_rid = response_data["performance"].get("request_id")
                if isinstance(raw_rid, str):
                    effective_request_id = raw_rid.strip()
            if not effective_request_id and isinstance(request_data, dict):
                raw_rid = request_data.get("request_id")
                if isinstance(raw_rid, str):
                    effective_request_id = raw_rid.strip()

            request_body = json.dumps(request_data, ensure_ascii=False)
            if operation == "generate_image":
                response_data = response_data.copy()
                for key in ("url", "generated_assets"):
                    if key in response_data:
                        response_data[key] = self._image_log_value(response_data[key])
            response_body = json.dumps(response_data, ensure_ascii=False)
            media_meta = classify_request_media_type(
                operation,
                request_data.get("model") if isinstance(request_data, dict) else None,
                request_body=request_data,
            )
            failure_category = self._classify_failure_category(
                status_code, response_data
            )

            if log_id:
                update_kwargs: Dict[str, Any] = {
                    "token_id": token_id,
                    "operation": operation,
                    "model_name": media_meta["model_name"],
                    "image_type": media_meta["image_type"],
                    "quota_scope": media_meta["quota_scope"],
                    "failure_category": failure_category,
                    "request_body": request_body,
                    "response_body": response_body,
                    "status_code": status_code,
                    "duration": duration,
                    "status_text": effective_status_text,
                    "progress": effective_progress,
                }
                if effective_request_id:
                    update_kwargs["request_id"] = effective_request_id
                await self.db.update_request_log(log_id, **update_kwargs)
                return log_id

            log = RequestLog(
                token_id=token_id,
                operation=operation,
                request_id=effective_request_id or None,
                model_name=media_meta["model_name"],
                image_type=media_meta["image_type"],
                quota_scope=media_meta["quota_scope"],
                failure_category=failure_category,
                request_body=request_body,
                response_body=response_body,
                status_code=status_code,
                duration=duration,
                status_text=effective_status_text,
                progress=effective_progress,
            )
            return await self.db.add_request_log(log)
        except Exception as e:
            debug_logger.log_error(f"Failed to log request: {e}")
            return None
