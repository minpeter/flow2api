"""API routes for OpenAI-compatible and Gemini generateContent endpoints."""

from collections import OrderedDict
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, nullcontext
import contextvars
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import io
import math
import os
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
import asyncio
import base64
import binascii
import hashlib
import ipaddress
import json
import mimetypes
import re
import shutil
import socket
import time
from urllib.parse import urljoin, urlparse
import uuid

try:
    import anyio
except ImportError:  # pragma: no cover - optional fallback outside Starlette runtime
    anyio = None

try:
    from curl_cffi import CurlOpt as _CurlOpt
except Exception:  # pragma: no cover - defensive fallback
    _CurlOpt = None
from curl_cffi.requests import AsyncSession
_REAL_ASYNC_SESSION_CLS = AsyncSession
from pydantic import BaseModel
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..core.auth import AuthManager, verify_api_key_flexible
from ..core.logger import debug_logger
from ..core.memory_trim import (
    LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES,
    maybe_trim_process_memory,
)
from ..core.monitoring import get_runtime_perf_summary
from ..core.model_resolver import (
    ASPECT_RATIO_MAP,
    extract_generation_extras,
    get_base_model_aliases,
    resolve_model_name,
)
from ..core.models import (
    ChatCompletionRequest,
    ChatMessage,
    GeminiContent,
    GeminiGenerateContentRequest,
    Task,
)
from ..services.egress_failover import is_proxy_transport_error
from ..services.flow_entities import extract_character_and_audio_refs
from ..services.generation_handler import (
    _ACTIVE_VIDEO_JOB_CALLBACKS,
    MAX_TOKEN_FAILOVER_ATTEMPTS,
    MODEL_CONFIG,
    GenerationHandler,
    source_video_validation_error,
)
from ..services.generation_queue import GenerationDrainingError
from ..services.token_manager import is_fatal_session_auth_error
from ..services.browser_captcha_extension import ExtensionCaptchaService

router = APIRouter()

MARKDOWN_IMAGE_RE = re.compile(r"!\[.*?\]\((.*?)\)")
HTML_VIDEO_RE = re.compile(r"<video[^>]+src=['\"](.*?)['\"]", re.IGNORECASE)
DATA_URL_RE = re.compile(r"^data:(?P<mime>[^;]+);base64,(?P<data>.+)$", re.DOTALL)
MEDIA_PROMPT_TOOL_BLOCK_RE = re.compile(
    r"<tools>.*?</tools>", re.IGNORECASE | re.DOTALL
)
MEDIA_SYSTEM_INSTRUCTION_MARKERS = (
    "<tools>",
    "</tools>",
    "function calling ai model",
    "function signatures",
    '"$schema"',
    '"additionalproperties"',
)
MEDIA_PROMPT_PREAMBLE_PATTERNS = (
    re.compile(r"^you are a function calling ai model\.?$", re.IGNORECASE),
    re.compile(
        r"^you are provided with function signatures within .* xml tags\.?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^you may call one or more functions to assist with the user query\.?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^don't make assumptions about what values to plug into functions\.?$",
        re.IGNORECASE,
    ),
    re.compile(r"^here are the available tools:.*$", re.IGNORECASE),
)
GEMINI_STATUS_MAP = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    409: "ABORTED",
    410: "FAILED_PRECONDITION",
    429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL",
    502: "UNAVAILABLE",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}

# Dependency injection will be set up in main.py
generation_handler: GenerationHandler = None
_MODEL_CATALOG_CACHE: Dict[str, Any] = {"signature": None}
_SHARED_MEDIA_SESSION: Optional[AsyncSession] = None

def _parse_positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


def _parse_positive_float_env_chain(names: Tuple[str, ...], default: float) -> float:
    for name in names:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            continue
        try:
            value = float(raw.strip())
        except ValueError:
            continue
        if math.isfinite(value) and value > 0:
            return value
    return default


# SSE keepalive heartbeat interval (seconds)
_DEFAULT_SSE_KEEPALIVE_INTERVAL_SECONDS = _parse_positive_float_env(
    "FLOW2API_SSE_KEEPALIVE_SECONDS", 15.0
)
SSE_KEEPALIVE_INTERVAL_SECONDS = _DEFAULT_SSE_KEEPALIVE_INTERVAL_SECONDS

# Client disconnect poll interval (seconds), shared by streaming and non-streaming routes
_DISCONNECT_CHECK_ENV_NAMES = (
    "FLOW2API_DISCONNECT_CHECK_SECONDS",
    "FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS",
)
_DEFAULT_DISCONNECT_CHECK_INTERVAL_SECONDS = _parse_positive_float_env_chain(
    _DISCONNECT_CHECK_ENV_NAMES, 1.0
)
DISCONNECT_CHECK_INTERVAL_SECONDS = _DEFAULT_DISCONNECT_CHECK_INTERVAL_SECONDS
NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS = (
    _DEFAULT_DISCONNECT_CHECK_INTERVAL_SECONDS
)

_CLEANUP_SHIELD_TIMEOUT_SECONDS = 5.0
_STREAM_CLOSE_SHIELD_TIMEOUT_SECONDS = _CLEANUP_SHIELD_TIMEOUT_SECONDS


def _shield_cancel_scope():
    if anyio is not None:
        return anyio.CancelScope(shield=True)
    return nullcontext()


async def _run_shielded_cleanup(
    coro,
    timeout: Optional[float] = _CLEANUP_SHIELD_TIMEOUT_SECONDS,
):
    """Run async cleanup shielded from an active cancelled anyio.CancelScope."""
    with _shield_cancel_scope():
        if timeout is None:
            return await coro
        return await asyncio.wait_for(coro, timeout=timeout)


def _ignore_unretrieved_task_exception(fut: asyncio.Future) -> None:
    if not fut.cancelled():
        try:
            fut.exception()
        except Exception:
            pass


async def _cancel_and_await_task(
    task: Optional[asyncio.Task],
    timeout: float = _CLEANUP_SHIELD_TIMEOUT_SECONDS,
) -> None:
    """Cancel a task and await its cleanup under a bounded cancel shield without swallowing caller cancellation."""
    if task is None:
        return
    if not task.done():
        task.cancel()
    current = asyncio.current_task()
    cancelling_before = current.cancelling() if current is not None else 0
    with _shield_cancel_scope():
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except asyncio.CancelledError:
            cancelling_now = current.cancelling() if current is not None else 0
            if task.cancelled() and cancelling_now <= cancelling_before:
                return
            raise
        except asyncio.TimeoutError:
            if not task.done():
                task.add_done_callback(_ignore_unretrieved_task_exception)
            return
        except (StopAsyncIteration, Exception):
            return


def _get_sse_keepalive_interval() -> float:
    if SSE_KEEPALIVE_INTERVAL_SECONDS != _DEFAULT_SSE_KEEPALIVE_INTERVAL_SECONDS:
        value = float(SSE_KEEPALIVE_INTERVAL_SECONDS)
        return value if math.isfinite(value) and value > 0 else 15.0
    return _parse_positive_float_env(
        "FLOW2API_SSE_KEEPALIVE_SECONDS", _DEFAULT_SSE_KEEPALIVE_INTERVAL_SECONDS
    )


def _get_disconnect_check_interval() -> float:
    if DISCONNECT_CHECK_INTERVAL_SECONDS != _DEFAULT_DISCONNECT_CHECK_INTERVAL_SECONDS:
        value = float(DISCONNECT_CHECK_INTERVAL_SECONDS)
        return value if math.isfinite(value) and value > 0 else 1.0
    if (
        NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS
        != _DEFAULT_DISCONNECT_CHECK_INTERVAL_SECONDS
    ):
        value = float(NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS)
        return value if math.isfinite(value) and value > 0 else 1.0
    return _parse_positive_float_env_chain(
        _DISCONNECT_CHECK_ENV_NAMES,
        _DEFAULT_DISCONNECT_CHECK_INTERVAL_SECONDS,
    )


def _get_non_stream_disconnect_check_interval() -> float:
    return _get_disconnect_check_interval()

# Idempotency-Key deduplication & recent generation recovery caches
_IDEMPOTENCY_TTL_SECONDS = 3600.0
_IDEMPOTENCY_MAX_ENTRIES = 500
_IDEMPOTENCY_CACHE: "OrderedDict[str, tuple[float, int, Dict[str, Any], str]]" = OrderedDict()
_IDEMPOTENCY_INFLIGHT: Dict[str, tuple[str, asyncio.Future]] = {}
_GENERATION_RESULTS_CACHE: "OrderedDict[str, tuple[float, Dict[str, Any]]]" = OrderedDict()

# Active background tasks & upstream metadata for OpenAI /v1/videos async job API
_ACTIVE_VIDEO_JOBS: Dict[str, asyncio.Task] = {}
_ACTIVE_VIDEO_JOB_META: Dict[str, Dict[str, Any]] = {}
_SHARED_MEDIA_SESSION_LOOP: Optional[asyncio.AbstractEventLoop] = None


def get_active_video_job_count() -> int:
    """Return the number of currently running (not-yet-done) async /v1/videos jobs."""
    return sum(
        1
        for task in _ACTIVE_VIDEO_JOBS.values()
        if task is not None and not task.done()
    )


async def shutdown_active_video_jobs(timeout: float = 10.0) -> int:
    """Cancel and await all active /v1/videos background tasks during shutdown."""
    active_items = list(_ACTIVE_VIDEO_JOBS.items())
    if not active_items:
        return 0
    tasks_to_await: List[asyncio.Task] = []
    for video_id, task in active_items:
        if task is None:
            _ACTIVE_VIDEO_JOBS.pop(video_id, None)
            _ACTIVE_VIDEO_JOB_META.pop(video_id, None)
            continue
        if not task.done():
            task.cancel()
        tasks_to_await.append(task)
    if tasks_to_await:
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks_to_await, return_exceptions=True),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            debug_logger.log_warning(
                f"[VIDEO SHUTDOWN] Timed out waiting for {len(tasks_to_await)} active video job(s) to cancel"
            )
    for video_id, task in active_items:
        if _ACTIVE_VIDEO_JOBS.get(video_id) is task:
            _ACTIVE_VIDEO_JOBS.pop(video_id, None)
        _ACTIVE_VIDEO_JOB_META.pop(video_id, None)
    return len(tasks_to_await)


def _media_session_curl_options() -> Dict[Any, int]:
    """Prevent libcurl from pooling idle HTTP/2 sockets dropped by flow-content.google."""
    if _CurlOpt is not None and hasattr(_CurlOpt, "FORBID_REUSE"):
        return {_CurlOpt.FORBID_REUSE: 1}
    return {}


def _create_media_session() -> AsyncSession:
    curl_options = _media_session_curl_options()
    if curl_options:
        return AsyncSession(curl_options=curl_options)
    return AsyncSession()


def _get_shared_media_session() -> AsyncSession:
    global _SHARED_MEDIA_SESSION, _SHARED_MEDIA_SESSION_LOOP
    loop = asyncio.get_running_loop()
    if _SHARED_MEDIA_SESSION is None or _SHARED_MEDIA_SESSION_LOOP is not loop:
        _SHARED_MEDIA_SESSION = _create_media_session()
        _SHARED_MEDIA_SESSION_LOOP = loop
    return _SHARED_MEDIA_SESSION


async def close_http_sessions() -> None:
    global _SHARED_MEDIA_SESSION, _SHARED_MEDIA_SESSION_LOOP
    session = _SHARED_MEDIA_SESSION
    loop = _SHARED_MEDIA_SESSION_LOOP
    _SHARED_MEDIA_SESSION = None
    _SHARED_MEDIA_SESSION_LOOP = None
    if session is None:
        return
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None
    if current_loop is not None and loop is current_loop:
        try:
            await session.close()
        except Exception:
            pass


def _ensure_model_catalog_cache() -> Dict[str, Any]:
    signature = (
        len(MODEL_CONFIG),
        sum(
            1
            for cfg in MODEL_CONFIG.values()
            if cfg.get("listed", True) and not cfg.get("deprecated", False)
        ),
        sum(1 for cfg in MODEL_CONFIG.values() if cfg.get("deprecated", False)),
    )
    if _MODEL_CATALOG_CACHE.get("signature") == signature:
        return _MODEL_CATALOG_CACHE

    openai_catalog: List[Dict[str, Any]] = []
    gemini_catalog: Dict[str, str] = {}
    for model_id, model_config in MODEL_CONFIG.items():
        if not model_config.get("listed", True) or model_config.get("deprecated", False):
            continue
        description = _build_model_description(model_config)
        entry: Dict[str, Any] = {"id": model_id, "description": description}
        if model_config.get("sunset_date"):
            entry["sunset_date"] = model_config["sunset_date"]
            if model_config.get("replacement"):
                entry["replacement"] = model_config["replacement"]
        openai_catalog.append(entry)
        if model_config.get("type") != "audio":
            gemini_catalog.setdefault(model_id, description)

    openai_payload = {
        "object": "list",
        "data": [
            {
                "id": item["id"],
                "object": "model",
                "owned_by": "flow2api",
                "description": item["description"],
                **(
                    {"sunset_date": item["sunset_date"]}
                    if item.get("sunset_date")
                    else {}
                ),
                **(
                    {"replacement": item["replacement"]}
                    if item.get("replacement")
                    else {}
                ),
                **(
                    {"capabilities": {"max_image_variants": 4}}
                    if (MODEL_CONFIG.get(item["id"]) or {}).get("type") == "image"
                    else {}
                ),
            }
            for item in openai_catalog
        ],
    }
    gemini_payload = {
        "models": [
            _build_gemini_model_resource(model_id, description)
            for model_id, description in gemini_catalog.items()
        ]
    }
    aliases_payload = {
        "object": "list",
        "data": [
            {
                "id": alias_id,
                "object": "model",
                "owned_by": "flow2api",
                "description": description,
                "is_alias": True,
            }
            for alias_id, description in get_base_model_aliases().items()
        ],
    }
    _MODEL_CATALOG_CACHE.clear()
    _MODEL_CATALOG_CACHE.update(
        {
            "signature": signature,
            "openai_catalog": openai_catalog,
            "gemini_catalog": gemini_catalog,
            "openai_bytes": json.dumps(
                openai_payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
            "gemini_bytes": json.dumps(
                gemini_payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
            "aliases_bytes": json.dumps(
                aliases_payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
        }
    )
    return _MODEL_CATALOG_CACHE


@dataclass
class NormalizedGenerationRequest:
    """Internal request shape shared by OpenAI and Gemini entrypoints."""

    model: str
    prompt: str
    images: List[bytes]
    messages: Optional[List[ChatMessage]] = None
    video_media_id: Optional[str] = None
    thinking_level: Optional[str] = None
    segment_edits: Optional[List[Any]] = None
    aspect_ratio_override: Optional[str] = None
    count: int = 1
    image_count: Optional[int] = None
    separate_image_choices: bool = False
    seed: Optional[int] = None
    video_bytes: Optional[bytes] = None
    video_mime_type: Optional[str] = None
    video_duration_seconds: Optional[float] = None
    source_videos: Optional[List[bytes]] = None
    requested_model: Optional[str] = None
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    character_ids: Optional[List[str]] = None
    reference_audio_ids: Optional[List[str]] = None


def set_generation_handler(handler: GenerationHandler):
    """Set generation handler instance."""
    global generation_handler
    generation_handler = handler


def _ensure_generation_handler() -> GenerationHandler:
    if generation_handler is None:
        raise HTTPException(
            status_code=500, detail="Generation handler not initialized"
        )
    return generation_handler


def _build_model_description(model_config: Dict[str, Any]) -> str:
    """Build a human-readable description for model listing endpoints."""
    display_name = str(model_config.get("display_name") or "").strip()
    if display_name:
        return display_name
    description = f"{model_config['type'].capitalize()} generation"
    if model_config["type"] == "image":
        description += f" - {model_config['model_name']}"
    elif model_config.get("model_key"):
        description += f" - {model_config['model_key']}"
    elif model_config.get("model_name"):
        description += f" - {model_config['model_name']}"
    return description


def _get_openai_model_catalog() -> List[Dict[str, str]]:
    """Collect OpenAI-compatible model list entries."""
    return list(_ensure_model_catalog_cache()["openai_catalog"])


def _get_gemini_model_catalog() -> Dict[str, str]:
    """Collect Gemini-compatible model metadata for /models endpoints."""
    return dict(_ensure_model_catalog_cache()["gemini_catalog"])


def _build_gemini_model_resource(model_id: str, description: str) -> Dict[str, Any]:
    """Build a Gemini-compatible model resource payload."""
    resource: Dict[str, Any] = {
        "name": f"models/{model_id}",
        "displayName": model_id,
        "description": description,
        "version": "flow2api",
        "inputTokenLimit": 0,
        "outputTokenLimit": 0,
        "supportedGenerationMethods": [
            "generateContent",
            "streamGenerateContent",
        ],
    }
    if (MODEL_CONFIG.get(model_id) or {}).get("type") == "image":
        resource["maxCandidateCount"] = 4
    return resource


MAX_IMAGE_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_VIDEO_UPLOAD_BYTES = 100 * 1024 * 1024


def _get_audio_model_error(model_name: Optional[str]) -> Optional[str]:
    cleaned = str(model_name or "").strip()
    if not cleaned:
        return None
    cfg = MODEL_CONFIG.get(cleaned)
    if isinstance(cfg, dict) and cfg.get("type") == "audio":
        return (
            f"Model '{cleaned}' is an audio/TTS model. "
            "Use POST /v1/audio/speech instead."
        )
    return None


def _decode_base64_payload(
    raw_b64: str,
    *,
    max_bytes: Optional[int] = None,
    label: str = "payload",
) -> bytes:
    compact = re.sub(r"\s+", "", str(raw_b64 or ""))
    if not compact:
        raise HTTPException(status_code=400, detail=f"Empty base64 {label}")
    if max_bytes is not None and len(compact) > ((max_bytes * 4) // 3) + 16:
        raise HTTPException(
            status_code=413,
            detail=f"{label.capitalize()} exceeds maximum allowed size of {max_bytes} bytes",
        )
    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid base64 {label}: {exc}"
        ) from exc
    if not decoded:
        raise HTTPException(status_code=400, detail=f"Decoded {label} is empty")
    if max_bytes is not None and len(decoded) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"{label.capitalize()} exceeds maximum allowed size of {max_bytes} bytes",
        )
    return decoded


def _decode_data_url(
    data_url: str,
    *,
    max_bytes: Optional[int] = None,
) -> tuple[str, bytes]:
    match = DATA_URL_RE.match(data_url)
    if not match:
        raise HTTPException(status_code=400, detail="Invalid data URL")
    return match.group("mime"), _decode_base64_payload(
        match.group("data"),
        max_bytes=max_bytes,
        label="data URL",
    )


def _is_disallowed_remote_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        (not ip.is_global)
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def _validate_remote_media_url(url: str) -> List[str]:
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="Media URL must use http:// or https:// with a valid hostname",
        )
    host = parsed.hostname.strip().lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
        raise HTTPException(
            status_code=400,
            detail="Refusing to fetch media from local/private host",
        )
    try:
        ip = ipaddress.ip_address(host)
        if _is_disallowed_remote_ip(host):
            raise HTTPException(
                status_code=400,
                detail="Refusing to fetch media from private or loopback IP",
            )
        return [str(ip)]
    except ValueError:
        pass

    try:
        addrinfos = await asyncio.to_thread(
            socket.getaddrinfo,
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to resolve media host '{host}': {exc}",
        ) from exc
    if not addrinfos:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to resolve media host '{host}'",
        )
    resolved_ips: List[str] = []
    seen_ips: set[str] = set()
    for info in addrinfos:
        resolved_ip = info[4][0]
        if _is_disallowed_remote_ip(resolved_ip):
            raise HTTPException(
                status_code=400,
                detail="Refusing to fetch media from private or loopback network",
            )
        if resolved_ip not in seen_ips:
            seen_ips.add(resolved_ip)
            resolved_ips.append(resolved_ip)
    return resolved_ips


def _build_curl_resolve_entries(
    url: str, pinned_ips: Optional[List[str]]
) -> List[str]:
    """Build libcurl CURLOPT_RESOLVE host:port:ip entries to prevent DNS rebinding."""
    if not pinned_ips:
        return []
    parsed = urlparse(str(url or "").strip())
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return []
    try:
        ipaddress.ip_address(host)
        return []
    except ValueError:
        pass
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    formatted_ips = ",".join(
        f"[{ip}]" if ":" in str(ip) else str(ip) for ip in pinned_ips if ip
    )
    if not formatted_ips:
        return []
    return [f"{host}:{port}:{formatted_ips}"]


def _resolve_local_tmp_cache_path(url: str) -> Optional[Path]:
    file_cache = getattr(generation_handler, "file_cache", None)
    if not file_cache or "/tmp/" not in str(url or ""):
        return None
    path = urlparse(url).path
    if "/tmp/" not in path:
        return None
    rel = path.split("/tmp/", 1)[-1]
    if (
        not rel
        or "/" in rel
        or "\\" in rel
        or rel in {".", ".."}
        or Path(rel).name != rel
    ):
        raise HTTPException(status_code=400, detail="Invalid cached media path")

    cache_root = Path(file_cache.cache_dir).resolve()
    candidate = cache_root / rel
    if candidate.is_symlink():
        raise HTTPException(status_code=400, detail="Invalid cached media path")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(cache_root):
        raise HTTPException(status_code=400, detail="Invalid cached media path")
    if not resolved.exists() or not resolved.is_file():
        return None
    return resolved


async def _read_local_tmp_cache_bytes(
    url: str,
    *,
    max_bytes: Optional[int] = None,
) -> Optional[bytes]:
    resolved = _resolve_local_tmp_cache_path(url)
    if resolved is None:
        return None
    if max_bytes is not None and resolved.stat().st_size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Cached media exceeds maximum allowed size of {max_bytes} bytes",
        )
    data = await asyncio.to_thread(resolved.read_bytes)
    return data or None


def _detect_image_mime_type(image_bytes: bytes, fallback: str = "image/png") -> str:
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
        return "image/gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return fallback


def _guess_mime_type(uri: str, fallback: str) -> str:
    guessed, _ = mimetypes.guess_type(urlparse(uri).path)
    return guessed or fallback


_MAX_REMOTE_MEDIA_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})


def _get_header_case_insensitive(headers: Any, name: str) -> Optional[str]:
    if not headers:
        return None
    target = name.lower()
    val = None
    if hasattr(headers, "get"):
        val = headers.get(name) or headers.get(target) or headers.get(name.title())
    if val is None and hasattr(headers, "items"):
        for hk, hv in headers.items():
            if str(hk or "").strip().lower() == target:
                val = hv
                break
    if val is None:
        return None
    cleaned = str(val).strip()
    return cleaned or None


async def _close_http_response_quietly(resp: Any) -> None:
    aclose = getattr(resp, "aclose", None)
    if callable(aclose):
        try:
            res = aclose()
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass
    else:
        close = getattr(resp, "close", None)
        if callable(close):
            try:
                res = close()
                if inspect.isawaitable(res):
                    await res
            except Exception:
                pass
    owned_session = getattr(resp, "_flow2api_owned_session", None)
    if owned_session is not None:
        try:
            setattr(resp, "_flow2api_owned_session", None)
        except Exception:
            pass
        try:
            res = owned_session.close()
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass


def _parse_total_size_from_content_range(header_value: Optional[str]) -> Optional[int]:
    """Extract total byte size from an HTTP Content-Range header (e.g. 'bytes 0-0/12345')."""
    if not header_value:
        return None
    text = str(header_value).strip()
    if "/" not in text:
        return None
    total_part = text.rsplit("/", 1)[-1].strip()
    if not total_part or total_part == "*":
        return None
    try:
        total = int(total_part)
        return total if total >= 0 else None
    except ValueError:
        return None


async def _request_validated_remote_media(
    session: Any,
    url: str,
    *,
    method: str = "GET",
    max_redirects: int = _MAX_REMOTE_MEDIA_REDIRECTS,
    **request_kwargs: Any,
) -> Any:
    """Fetch a remote media URL with redirects disabled, SSRF validation, and DNS pinning on every hop."""
    current_url = str(url or "").strip()
    req_kwargs = dict(request_kwargs)
    req_kwargs["allow_redirects"] = False
    req_method = str(method or "GET").upper()
    hop_limit = max(0, int(max_redirects))
    is_streaming = bool(req_kwargs.get("stream"))
    has_proxy = bool(req_kwargs.get("proxy") or req_kwargs.get("proxies"))

    for hop in range(hop_limit + 1):
        pinned_ips = await _validate_remote_media_url(current_url)
        pinned_session: Optional[AsyncSession] = None
        active_session = session
        if (
            _CurlOpt is not None
            and isinstance(session, _REAL_ASYNC_SESSION_CLS)
            and isinstance(AsyncSession, type)
            and isinstance(pinned_ips, (list, tuple))
            and pinned_ips
            and not has_proxy
        ):
            resolve_entries = _build_curl_resolve_entries(
                current_url, list(pinned_ips)
            )
            if resolve_entries:
                pinned_session = _REAL_ASYNC_SESSION_CLS(
                    curl_options={_CurlOpt.RESOLVE: resolve_entries}
                )
                active_session = pinned_session

        try:
            if req_method == "HEAD":
                head_fn = getattr(active_session, "head", None)
                if callable(head_fn):
                    resp = await head_fn(current_url, **req_kwargs)
                else:
                    resp = await active_session.request(
                        "HEAD", current_url, **req_kwargs
                    )
            elif req_method == "GET":
                resp = await active_session.get(current_url, **req_kwargs)
            else:
                resp = await active_session.request(
                    req_method, current_url, **req_kwargs
                )
        except Exception:
            if pinned_session is not None:
                try:
                    await pinned_session.close()
                except Exception:
                    pass
            raise

        status_code = int(getattr(resp, "status_code", 0) or 0)
        if status_code not in _REDIRECT_STATUS_CODES:
            if pinned_session is not None:
                if is_streaming:
                    try:
                        setattr(resp, "_flow2api_owned_session", pinned_session)
                    except Exception:
                        await pinned_session.close()
                else:
                    try:
                        await pinned_session.close()
                    except Exception:
                        pass
            return resp

        location = _get_header_case_insensitive(
            getattr(resp, "headers", None), "location"
        )
        await _close_http_response_quietly(resp)
        if pinned_session is not None:
            try:
                await pinned_session.close()
            except Exception:
                pass
        if not location:
            raise HTTPException(
                status_code=502,
                detail=f"Remote media redirect (HTTP {status_code}) missing Location header",
            )
        if hop >= hop_limit:
            raise HTTPException(
                status_code=502,
                detail="Too many redirects while fetching remote media",
            )
        current_url = urljoin(current_url, location)

    raise HTTPException(
        status_code=502,
        detail="Too many redirects while fetching remote media",
    )


async def retrieve_image_data(
    url: str,
    *,
    max_bytes: Optional[int] = None,
) -> Optional[bytes]:
    """Read media bytes from local ref:// store, /tmp cache, or a validated remote URL."""
    cleaned = str(url or "").strip()
    if cleaned.lower().startswith("ref://"):
        ref_bytes = _resolve_ref_upload_bytes(cleaned)
        if ref_bytes is None:
            return None
        if max_bytes is not None and len(ref_bytes) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Media reference exceeds maximum allowed size ({max_bytes} bytes)",
            )
        return ref_bytes
    if "/tmp/" in cleaned:
        cached = await _read_local_tmp_cache_bytes(cleaned, max_bytes=max_bytes)
        if cached is not None:
            return cached
        if not cleaned.startswith(("http://", "https://")):
            return None

    await _validate_remote_media_url(cleaned)

    file_cache = getattr(generation_handler, "file_cache", None)
    proxy_url = None
    try:
        if file_cache and hasattr(file_cache, "_resolve_download_proxy"):
            proxy_url = await file_cache._resolve_download_proxy("image")
    except Exception as exc:
        debug_logger.log_warning(f"[CONTEXT] 图片下载代理解析失败: {str(exc)}")

    first_exc: Optional[Exception] = None
    for attempt in range(2):
        fresh_session: Optional[AsyncSession] = None
        try:
            if attempt == 0:
                session = _get_shared_media_session()
            else:
                fresh_session = _create_media_session()
                session = fresh_session
            response = await _request_validated_remote_media(
                session,
                cleaned,
                method="GET",
                timeout=60,
                proxies={"http": proxy_url, "https": proxy_url} if proxy_url else None,
                headers={
                    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
                    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                    "Accept-Encoding": "gzip, deflate, br",
                    "Referer": "https://flow.google.com/",
                },
                impersonate="chrome120",
                verify=True,
                stream=True if max_bytes is not None else False,
            )
            if response.status_code != 200:
                await _close_http_response_quietly(response)
                debug_logger.log_warning(
                    f"[CONTEXT] 图片下载失败，状态码: {response.status_code}"
                )
                return None
            if max_bytes is not None:
                content_length_raw = (getattr(response, "headers", None) or {}).get(
                    "content-length"
                )
                if content_length_raw is not None:
                    try:
                        if int(content_length_raw) > max_bytes:
                            await _close_http_response_quietly(response)
                            raise HTTPException(
                                status_code=413,
                                detail=f"Remote media exceeds maximum allowed size of {max_bytes} bytes",
                            )
                    except ValueError:
                        pass
                if hasattr(response, "aiter_content"):
                    chunks: List[bytes] = []
                    total = 0
                    try:
                        async for chunk in response.aiter_content():
                            if not chunk:
                                continue
                            total += len(chunk)
                            if total > max_bytes:
                                raise HTTPException(
                                    status_code=413,
                                    detail=f"Remote media exceeds maximum allowed size of {max_bytes} bytes",
                                )
                            chunks.append(bytes(chunk))
                    finally:
                        await _close_http_response_quietly(response)
                    data = b"".join(chunks)
                    if attempt > 0 and data:
                        safe_host = urlparse(cleaned).netloc or "unknown"
                        debug_logger.log_ops(
                            f"[MEDIA_FETCH] retrieve_image_data recovered on retry "
                            f"(host={safe_host}, first_error={type(first_exc).__name__ if first_exc else 'unknown'})",
                            level="info",
                        )
                    return data or None
            data = bytes(getattr(response, "content", b"") or b"")
            if max_bytes is not None and len(data) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Remote media exceeds maximum allowed size of {max_bytes} bytes",
                )
            if attempt > 0 and data:
                safe_host = urlparse(cleaned).netloc or "unknown"
                debug_logger.log_ops(
                    f"[MEDIA_FETCH] retrieve_image_data recovered on retry "
                    f"(host={safe_host}, first_error={type(first_exc).__name__ if first_exc else 'unknown'})",
                    level="info",
                )
            return data or None
        except HTTPException:
            raise
        except Exception as exc:
            if attempt == 0:
                first_exc = exc
                await close_http_sessions()
                continue
            debug_logger.log_error(f"[CONTEXT] 图片下载异常: {str(exc)}")
        finally:
            if fresh_session is not None:
                try:
                    await fresh_session.close()
                except Exception:
                    pass

    return None


_DEFAULT_RETRIEVE_IMAGE_DATA = retrieve_image_data

def _redact_uri_fallback(cleaned: str) -> str:
    """Conservatively redact userinfo, query, and fragment when urlparse fails."""
    scheme, rest = cleaned.split("://", 1)
    no_fragment = rest.split("#", 1)[0]
    has_query = "?" in no_fragment
    before_query = no_fragment.split("?", 1)[0]
    if "/" in before_query:
        authority, path = before_query.split("/", 1)
        path = f"/{path}"
    else:
        authority, path = before_query, ""
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]
    rebuilt = f"{scheme}://{authority}{path}"
    if has_query:
        rebuilt = f"{rebuilt}?<redacted>"
    return rebuilt


def _format_untrusted_uri_for_error(uri: str, max_len: int = 160) -> str:
    """Sanitize and bound untrusted URI strings before echoing them in HTTP 400 details."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(uri)).strip()
    lowered = cleaned.lower()
    if "://" in cleaned and not lowered.startswith("data:"):
        try:
            parsed = urlparse(cleaned)
            host = parsed.hostname or ""
        except ValueError:
            cleaned = _redact_uri_fallback(cleaned)
        else:
            if parsed.scheme:
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                try:
                    port = parsed.port
                except ValueError:
                    port = None
                netloc = f"{host}:{port}" if port is not None else host
                rebuilt = f"{parsed.scheme}://{netloc}{parsed.path}"
                if parsed.query:
                    rebuilt = f"{rebuilt}?<redacted>"
                cleaned = rebuilt
            else:
                cleaned = _redact_uri_fallback(cleaned)

    if len(cleaned) > max_len:
        return f"{cleaned[:max_len]}... (truncated, {len(uri)} chars total)"
    return cleaned


async def _load_image_bytes_from_uri(uri: str) -> bytes:
    cleaned = str(uri or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Image URI cannot be empty")

    if cleaned.lower().startswith("ref://"):
        ref_bytes = _resolve_ref_upload_bytes(cleaned)
        if ref_bytes is None:
            raise HTTPException(
                status_code=404, detail=f"Media reference not found: {cleaned}"
            )
        if len(ref_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Media reference exceeds maximum allowed size ({MAX_IMAGE_UPLOAD_BYTES} bytes)",
            )
        return ref_bytes

    if cleaned.startswith("data:image"):
        _, image_bytes = _decode_data_url(cleaned, max_bytes=MAX_IMAGE_UPLOAD_BYTES)
        return image_bytes

    if cleaned.startswith("http://") or cleaned.startswith("https://") or "/tmp/" in cleaned:
        if retrieve_image_data is _DEFAULT_RETRIEVE_IMAGE_DATA:
            image_bytes = await retrieve_image_data(cleaned, max_bytes=MAX_IMAGE_UPLOAD_BYTES)
        else:
            image_bytes = await retrieve_image_data(cleaned)
        if image_bytes:
            if len(image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image exceeds maximum allowed size ({MAX_IMAGE_UPLOAD_BYTES} bytes)",
                )
            return image_bytes
        safe_uri = _format_untrusted_uri_for_error(uri)
        raise HTTPException(status_code=400, detail=f"Failed to load image from {safe_uri}")

    safe_uri = _format_untrusted_uri_for_error(uri)
    raise HTTPException(status_code=400, detail=f"Unsupported image URI: {safe_uri}")


def _coerce_gemini_contents(raw_contents: Optional[List[Any]]) -> List[GeminiContent]:
    contents: List[GeminiContent] = []
    for item in raw_contents or []:
        if isinstance(item, GeminiContent):
            contents.append(item)
        else:
            contents.append(GeminiContent.model_validate(item))
    return contents


def _extract_text_from_gemini_content(content: Optional[GeminiContent]) -> str:
    if content is None:
        return ""
    text_parts = [part.text.strip() for part in content.parts if part.text]
    return "\n".join(part for part in text_parts if part).strip()


def _should_ignore_media_system_instruction(system_instruction: str) -> bool:
    """Drop agent/tool scaffolding before sending media prompts upstream."""
    if not system_instruction:
        return False

    normalized = system_instruction.lower()
    if len(system_instruction) > 1200:
        return True

    return any(marker in normalized for marker in MEDIA_SYSTEM_INSTRUCTION_MARKERS)


def _sanitize_media_prompt(prompt: str) -> str:
    """Strip agent/tool scaffolding that image/video models cannot use."""
    if not prompt:
        return ""

    sanitized = MEDIA_PROMPT_TOOL_BLOCK_RE.sub(" ", prompt.strip())
    cleaned_lines: List[str] = []
    for raw_line in sanitized.splitlines():
        line = raw_line.strip()
        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if any(pattern.fullmatch(line) for pattern in MEDIA_PROMPT_PREAMBLE_PATTERNS):
            continue
        cleaned_lines.append(line)

    sanitized = "\n".join(cleaned_lines).strip()
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)
    return sanitized.strip()


async def _extract_prompt_and_images_from_openai_messages(
    messages: List[ChatMessage],
) -> tuple[str, List[bytes], Optional[str]]:
    """Extract prompt, images, and optional video_media_id from messages.

    Returns:
        (prompt, images, video_media_id)
        video_media_id is set when an image_url starts with "extend://"
    """
    last_message = messages[-1]
    content = last_message.content
    prompt_parts: List[str] = []
    images: List[bytes] = []
    video_media_id: Optional[str] = None

    if isinstance(content, str):
        prompt_parts.append(content)
    elif isinstance(content, list):
        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                text = item.get("text", "").strip()
                if text:
                    prompt_parts.append(text)
            elif item_type == "image_url":
                image_url = item.get("image_url", {}).get("url", "")
                # extend:// or edit:// MEDIA_ID 用于视频续写/编辑
                if image_url.startswith("extend://"):
                    video_media_id = image_url[len("extend://"):]
                elif image_url.startswith("edit://"):
                    video_media_id = image_url[len("edit://"):]
                else:
                    images.append(await _load_image_bytes_from_uri(image_url))
            elif item_type == "video_url":
                video_obj = item.get("video_url")
                video_url = (
                    video_obj.get("url", "")
                    if isinstance(video_obj, dict)
                    else str(video_obj or "")
                )
                if video_url.startswith("extend://"):
                    video_media_id = video_url[len("extend://"):]
                elif video_url.startswith("edit://"):
                    video_media_id = video_url[len("edit://"):]

    prompt = "\n".join(part for part in prompt_parts if part).strip()
    return prompt, images, video_media_id


async def _extract_video_bytes_from_openai_messages(
    messages: List[ChatMessage],
    fallback_video: Optional[str] = None,
) -> tuple[Optional[bytes], Optional[str]]:
    """Extract inline/remote video bytes from OpenAI video_url blocks or request.video."""
    candidates: List[str] = []
    if messages:
        content = messages[-1].content
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "video_url":
                    video_obj = item.get("video_url")
                    url = (
                        video_obj.get("url", "")
                        if isinstance(video_obj, dict)
                        else str(video_obj or "")
                    )
                    if url and not url.startswith(("extend://", "edit://")):
                        candidates.append(url)
    if fallback_video and not str(fallback_video).startswith(("extend://", "edit://")):
        candidates.append(str(fallback_video))

    for candidate in candidates:
        video_bytes, video_mime, _ = await _load_flow_tool_video_bytes(candidate)
        if video_bytes:
            return video_bytes, video_mime
    return None, None


def _extract_project_targeting(request: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract optional project_id / project_name targeting from request or extra_body."""
    sources: List[Dict[str, Any]] = []
    for attr in ("model_extra",):
        extra = getattr(request, attr, None)
        if isinstance(extra, dict):
            sources.append(extra)
            eb = extra.get("extra_body")
            if isinstance(eb, dict):
                sources.append(eb)
    gen_cfg = getattr(request, "generationConfig", None)
    if gen_cfg is not None:
        if isinstance(gen_cfg, dict):
            sources.append(gen_cfg)
        elif hasattr(gen_cfg, "model_extra") and isinstance(gen_cfg.model_extra, dict):
            sources.append(gen_cfg.model_extra)

    project_id = getattr(request, "project_id", None) or getattr(
        request, "projectId", None
    )
    project_name = getattr(request, "project_name", None) or getattr(
        request, "projectName", None
    )
    for src in sources:
        if not project_id:
            project_id = src.get("project_id") or src.get("projectId")
        if not project_name:
            project_name = src.get("project_name") or src.get("projectName")

    clean_pid = str(project_id).strip() if project_id else None
    clean_pname = str(project_name).strip() if project_name else None
    return clean_pid or None, clean_pname or None


def _extract_character_and_audio_refs_from_request(
    request: Any,
) -> tuple[Optional[List[str]], Optional[List[str]]]:
    """Extract optional character_ids and reference_audio_id(s) from request or extra_body."""
    sources: List[Dict[str, Any]] = []
    for attr in ("model_extra", "__pydantic_extra__"):
        extra = getattr(request, attr, None)
        if isinstance(extra, dict) and extra not in sources:
            sources.append(extra)
            for nested_key in ("extra_body", "extraBody"):
                nested = extra.get(nested_key)
                if isinstance(nested, dict) and nested not in sources:
                    sources.append(nested)
    gen_cfg = getattr(request, "generationConfig", None)
    if gen_cfg is not None:
        if isinstance(gen_cfg, dict):
            sources.append(gen_cfg)
        else:
            for attr in ("model_extra", "__pydantic_extra__"):
                extra_gc = getattr(gen_cfg, attr, None)
                if isinstance(extra_gc, dict) and extra_gc not in sources:
                    sources.append(extra_gc)

    all_chars: List[str] = []
    all_audios: List[str] = []
    direct_chars, direct_audios = extract_character_and_audio_refs(
        character_ids=getattr(request, "character_ids", None),
        reference_audio_id=getattr(request, "reference_audio_id", None),
        reference_audio_ids=getattr(request, "reference_audio_ids", None),
    )
    all_chars.extend(direct_chars)
    all_audios.extend(direct_audios)
    for src in sources:
        src_chars, src_audios = extract_character_and_audio_refs(extra_fields=src)
        all_chars.extend(src_chars)
        all_audios.extend(src_audios)

    final_chars, final_audios = extract_character_and_audio_refs(
        character_ids=all_chars,
        reference_audio_ids=all_audios,
    )
    return (final_chars or None), (final_audios or None)


def _parse_json_string_list_field(raw: Any, *, field_name: str) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        cleaned = raw.strip()
        return [cleaned] if cleaned else []
    if isinstance(raw, list):
        out: List[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise HTTPException(
                    status_code=400,
                    detail=f"Parameter '{field_name}' items must be strings",
                )
            cleaned = item.strip()
            if cleaned:
                out.append(cleaned)
        return out
    raise HTTPException(
        status_code=400,
        detail=f"Parameter '{field_name}' must be a string or list of strings",
    )


def _parse_form_string_list_field(
    form: Any,
    keys: tuple[str, ...],
    *,
    field_name: str,
) -> List[str]:
    values: List[str] = []
    for key in keys:
        entries = form.getlist(key) if hasattr(form, "getlist") else []
        for entry in entries:
            if entry is None or not isinstance(entry, str):
                continue
            text = entry.strip()
            if not text:
                continue
            if text.startswith("["):
                try:
                    parsed = json.loads(text)
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid JSON in '{field_name}': {exc}",
                    ) from exc
                if not isinstance(parsed, list):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Parameter '{field_name}' must be a JSON array",
                    )
                values.extend(
                    _parse_json_string_list_field(parsed, field_name=field_name)
                )
            elif "," in text:
                values.extend(part.strip() for part in text.split(",") if part.strip())
            else:
                values.append(text)
    return values


async def _append_openai_reference_images(
    model: str,
    messages: List[ChatMessage],
    images: List[bytes],
) -> List[bytes]:
    model_config = MODEL_CONFIG.get(model)
    if not model_config or model_config["type"] != "image" or len(messages) <= 1:
        return images

    debug_logger.log_info(f"[CONTEXT] 开始查找历史参考图，消息数量: {len(messages)}")

    for msg in reversed(messages[:-1]):
        if msg.role == "assistant" and isinstance(msg.content, str):
            matches = MARKDOWN_IMAGE_RE.findall(msg.content)
            if not matches:
                continue

            for image_url in reversed(matches):
                if (
                    not image_url.startswith("http")
                    and not image_url.lower().startswith("ref://")
                    and "/tmp/" not in image_url
                ):
                    continue
                try:
                    downloaded_bytes = await retrieve_image_data(image_url)
                    if downloaded_bytes:
                        images.insert(0, downloaded_bytes)
                        debug_logger.log_info(
                            f"[CONTEXT] ✅ 添加历史参考图: {image_url}"
                        )
                        return images
                    debug_logger.log_warning(
                        f"[CONTEXT] 图片下载失败或为空，尝试下一个: {image_url}"
                    )
                except Exception as exc:
                    debug_logger.log_error(f"[CONTEXT] 处理参考图时出错: {str(exc)}")
    return images


async def _extract_prompt_and_images_from_gemini_contents(
    contents: List[GeminiContent],
) -> tuple[str, List[bytes]]:
    if not contents:
        raise HTTPException(status_code=400, detail="contents cannot be empty")

    target_content = next(
        (
            content
            for content in reversed(contents)
            if (content.role or "user") == "user"
        ),
        contents[-1],
    )

    prompt_parts: List[str] = []
    images: List[bytes] = []

    for part in target_content.parts:
        if part.text:
            text = part.text.strip()
            if text:
                prompt_parts.append(text)
        elif part.inlineData is not None:
            mime_type = part.inlineData.mimeType.lower()
            if mime_type.startswith("video/"):
                continue  # collected by _extract_source_videos_from_gemini_contents
            if mime_type.startswith("image/"):
                raw_data = str(part.inlineData.data or "").strip()
                if raw_data.startswith("data:"):
                    _, decoded_img = _decode_data_url(
                        raw_data, max_bytes=MAX_IMAGE_UPLOAD_BYTES
                    )
                else:
                    decoded_img = _decode_base64_payload(
                        raw_data,
                        max_bytes=MAX_IMAGE_UPLOAD_BYTES,
                        label="inlineData image",
                    )
                images.append(decoded_img)
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported inlineData mime type: {part.inlineData.mimeType}",
                )
        elif part.fileData is not None:
            file_uri = (part.fileData.fileUri or "").strip()
            if file_uri.startswith("extend://") or file_uri.startswith("edit://"):
                continue
            mime_type = (part.fileData.mimeType or "").lower()
            if mime_type and not mime_type.startswith("image/"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported fileData mime type: {part.fileData.mimeType}",
                )
            images.append(await _load_image_bytes_from_uri(part.fileData.fileUri))

    prompt = "\n".join(part for part in prompt_parts if part).strip()
    return prompt, images


def _extract_source_videos_from_gemini_contents(
    contents: List[GeminiContent],
) -> List[bytes]:
    """Inline video parts of the last user turn: the source clip of an Omni video edit."""
    if not contents:
        return []
    target_content = next(
        (
            content
            for content in reversed(contents)
            if (content.role or "user") == "user"
        ),
        contents[-1],
    )
    videos = []
    for part in target_content.parts:
        data = part.inlineData
        if not data or not data.mimeType.lower().startswith("video/"):
            continue
        raw_data = str(data.data or "").strip()
        if not raw_data:
            raise HTTPException(status_code=400, detail="源视频不能为空。")
        try:
            video = _decode_base64_payload(
                raw_data,
                max_bytes=MAX_VIDEO_UPLOAD_BYTES,
                label="source video",
            )
        except HTTPException as exc:
            if exc.status_code == 413:
                raise
            raise HTTPException(
                status_code=400, detail="源视频的 Base64 编码无效。"
            ) from exc
        if not video:
            raise HTTPException(status_code=400, detail="源视频不能为空。")
        videos.append(video)
    return videos


def _validate_source_videos(model: str, source_videos: List[bytes]) -> None:
    error = source_video_validation_error(MODEL_CONFIG.get(model) or {}, len(source_videos))
    if error:
        raise HTTPException(status_code=400, detail=error)


def _extract_gemini_video_media_id(
    request: GeminiGenerateContentRequest,
    contents: List[GeminiContent],
) -> Optional[str]:
    """Extract optional source video media ID for extend requests in Gemini format."""
    for content in reversed(contents or []):
        for part in getattr(content, "parts", None) or []:
            file_data = getattr(part, "fileData", None)
            file_uri = str(getattr(file_data, "fileUri", "") or "").strip()
            if file_uri.startswith("extend://"):
                return file_uri[len("extend://"):].strip() or None
            if file_uri.startswith("edit://"):
                return file_uri[len("edit://"):].strip() or None

    def _read_media_id(container: Any) -> Optional[str]:
        if container is None:
            return None
        if isinstance(container, dict):
            video_cfg = container.get("videoConfig") or container.get("video_config")
            sources = (video_cfg, container)
        else:
            video_cfg = getattr(container, "videoConfig", None) or getattr(
                container, "video_config", None
            )
            extra_c = getattr(container, "__pydantic_extra__", None) or {}
            if video_cfg is None and isinstance(extra_c, dict):
                video_cfg = extra_c.get("videoConfig") or extra_c.get("video_config")
            sources = (video_cfg, container, extra_c)

        for src in sources:
            if not src:
                continue
            for key in ("videoMediaId", "video_media_id", "mediaGenerationId"):
                val = (
                    src.get(key)
                    if isinstance(src, dict)
                    else getattr(src, key, None)
                )
                if val:
                    return str(val).strip() or None
        return None

    gen_cfg = getattr(request, "generationConfig", None)
    found = _read_media_id(gen_cfg)
    if found:
        return found

    extra = getattr(request, "__pydantic_extra__", None) or {}
    if isinstance(extra, dict):
        gen_raw = extra.get("generationConfig")
        if not isinstance(gen_raw, dict):
            extra_body = extra.get("extra_body") or extra.get("extraBody")
            if isinstance(extra_body, dict):
                gen_raw = extra_body.get("generationConfig")
        found = _read_media_id(gen_raw) or _read_media_id(extra)
        if found:
            return found
    return None


def _resolve_request_model(
    model: str, request: Any, images: Optional[List[bytes]] = None
) -> str:
    resolved_model = resolve_model_name(
        model=model, request=request, model_config=MODEL_CONFIG, images=images
    )
    if resolved_model != model:
        debug_logger.log_info(f"[ROUTE] 模型名已转换: {model} → {resolved_model}")
    return resolved_model


def _get_request_base_url(request: Request) -> Optional[str]:
    """根据实际请求头推导对外可访问的基础地址。"""
    forwarded_proto = (
        (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip()
    )
    forwarded_host = (
        (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    )
    host = (forwarded_host or request.headers.get("host") or "").strip()

    if not host:
        return None

    proto = forwarded_proto or request.url.scheme or "http"
    return f"{proto}://{host}"


def _request_generation_extras(request: Any) -> Dict[str, Any]:
    try:
        return extract_generation_extras(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _extract_request_count_and_seed(request: Any) -> tuple[int, Optional[int]]:
    """Extract optional batch count (`n` / `candidateCount` / `numberOfImages`) and `seed` from OpenAI/Gemini requests."""
    raw_count: Any = None
    raw_seed: Any = None
    extra = getattr(request, "__pydantic_extra__", None) or {}
    if isinstance(extra, dict):
        for key in (
            "n",
            "candidateCount",
            "candidate_count",
            "numberOfImages",
            "number_of_images",
            "imageCount",
            "image_count",
            "count",
        ):
            if extra.get(key) is not None:
                raw_count = extra.get(key)
                break
        raw_seed = extra.get("seed")
    if raw_count is None:
        raw_count = getattr(request, "n", None)
    if raw_seed is None:
        raw_seed = getattr(request, "seed", None)

    gen_cfg = getattr(request, "generationConfig", None)
    if gen_cfg is None and isinstance(extra, dict):
        gen_cfg = extra.get("generationConfig")
    if gen_cfg is not None:
        if isinstance(gen_cfg, dict):
            image_cfg = gen_cfg.get("imageConfig") or gen_cfg.get("image_config")
            if raw_count is None:
                raw_count = gen_cfg.get("candidateCount") or gen_cfg.get("candidate_count")
            if raw_count is None and isinstance(image_cfg, dict):
                for key in (
                    "numberOfImages",
                    "number_of_images",
                    "imageCount",
                    "image_count",
                    "count",
                ):
                    if image_cfg.get(key) is not None:
                        raw_count = image_cfg.get(key)
                        break
            if raw_seed is None:
                raw_seed = gen_cfg.get("seed")
        else:
            gen_extra = getattr(gen_cfg, "__pydantic_extra__", None) or {}
            if raw_count is None:
                raw_count = (
                    getattr(gen_cfg, "candidateCount", None)
                    or gen_extra.get("candidateCount")
                    or gen_extra.get("candidate_count")
                )
            image_cfg = getattr(gen_cfg, "imageConfig", None) or gen_extra.get("imageConfig")
            if raw_count is None and image_cfg is not None:
                if isinstance(image_cfg, dict):
                    for key in (
                        "numberOfImages",
                        "number_of_images",
                        "imageCount",
                        "image_count",
                        "count",
                    ):
                        if image_cfg.get(key) is not None:
                            raw_count = image_cfg.get(key)
                            break
                else:
                    img_extra = getattr(image_cfg, "__pydantic_extra__", None) or {}
                    for key in (
                        "numberOfImages",
                        "number_of_images",
                        "imageCount",
                        "image_count",
                        "count",
                    ):
                        val = getattr(image_cfg, key, None)
                        if val is None and isinstance(img_extra, dict):
                            val = img_extra.get(key)
                        if val is not None:
                            raw_count = val
                            break
            if raw_seed is None:
                raw_seed = getattr(gen_cfg, "seed", None) or gen_extra.get("seed")

    count = 1
    if raw_count is not None and not isinstance(raw_count, bool):
        try:
            count = max(1, min(4, int(raw_count)))
        except (TypeError, ValueError):
            count = 1

    seed: Optional[int] = None
    if raw_seed is not None and not isinstance(raw_seed, bool):
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError):
            seed = None
    return count, seed


async def _normalize_openai_request(
    request: ChatCompletionRequest,
) -> NormalizedGenerationRequest:
    extras = _request_generation_extras(request)
    count, seed = _extract_request_count_and_seed(request)
    project_id, project_name = _extract_project_targeting(request)
    project_id = extras.get("project_id") or project_id
    project_name = extras.get("project_name") or project_name
    character_ids, reference_audio_ids = _extract_character_and_audio_refs_from_request(
        request
    )
    if request.messages:
        (
            prompt,
            images,
            video_media_id,
        ) = await _extract_prompt_and_images_from_openai_messages(request.messages)
        video_bytes, video_mime_type = (
            await _extract_video_bytes_from_openai_messages(
                request.messages,
                fallback_video=request.video,
            )
        )
        if request.video and not video_media_id:
            if request.video.startswith("extend://"):
                video_media_id = request.video[len("extend://") :]
            elif request.video.startswith("edit://"):
                video_media_id = request.video[len("edit://") :]
        if request.image and not images:
            images.append(await _load_image_bytes_from_uri(request.image))
        model = _resolve_request_model(request.model, request, images=images)
        initial_image_count = len(images)
        images = await _append_openai_reference_images(model, request.messages, images)
        if len(images) != initial_image_count:
            model = _resolve_request_model(request.model, request, images=images)
        return NormalizedGenerationRequest(
            model=model,
            prompt=prompt,
            images=images,
            messages=request.messages,
            video_media_id=video_media_id,
            thinking_level=extras.get("thinking_level"),
            segment_edits=extras.get("segment_edits"),
            aspect_ratio_override=extras.get("aspect_ratio"),
            count=count,
            image_count=extras.get("image_count"),
            separate_image_choices=extras["separate_image_choices"],
            seed=seed,
            video_bytes=video_bytes,
            video_mime_type=video_mime_type,
            requested_model=request.model,
            project_id=project_id,
            project_name=project_name,
            character_ids=character_ids,
            reference_audio_ids=reference_audio_ids,
        )

    if request.contents:
        gemini_request = GeminiGenerateContentRequest(
            contents=_coerce_gemini_contents(request.contents),
            generationConfig=request.generationConfig,
        )
        normalized = await _normalize_gemini_request(request.model, gemini_request)
        normalized.messages = request.messages
        normalized.requested_model = request.model
        if extras.get("image_count") is not None:
            normalized.image_count = extras["image_count"]
            normalized.separate_image_choices = extras["separate_image_choices"]
        if not normalized.project_id:
            normalized.project_id = project_id
        if not normalized.project_name:
            normalized.project_name = project_name
        if not normalized.character_ids:
            normalized.character_ids = character_ids
        if not normalized.reference_audio_ids:
            normalized.reference_audio_ids = reference_audio_ids
        return normalized

    raise HTTPException(status_code=400, detail="Messages or contents cannot be empty")


async def _normalize_gemini_request(
    model: str,
    request: GeminiGenerateContentRequest,
) -> NormalizedGenerationRequest:
    extras = _request_generation_extras(request)
    prompt, images = await _extract_prompt_and_images_from_gemini_contents(
        request.contents
    )
    video_media_id = _extract_gemini_video_media_id(request, request.contents)
    source_videos = _extract_source_videos_from_gemini_contents(request.contents)
    video_bytes = source_videos[0] if source_videos else None
    video_mime_type: Optional[str] = None
    if video_bytes is not None:
        target_content = next(
            (c for c in reversed(request.contents) if (c.role or "user") == "user"),
            request.contents[-1],
        )
        for part in target_content.parts:
            if part.inlineData is not None and part.inlineData.mimeType.lower().startswith("video/"):
                video_mime_type = part.inlineData.mimeType.lower()
                break
    resolved_model = _resolve_request_model(model, request, images=images)
    _validate_source_videos(resolved_model, source_videos)
    count, seed = _extract_request_count_and_seed(request)
    project_id, project_name = _extract_project_targeting(request)
    project_id = extras.get("project_id") or project_id
    project_name = extras.get("project_name") or project_name
    character_ids, reference_audio_ids = _extract_character_and_audio_refs_from_request(
        request
    )
    system_instruction = _extract_text_from_gemini_content(request.systemInstruction)
    model_config = MODEL_CONFIG.get(resolved_model)
    media_model = bool(
        model_config and model_config.get("type") in {"image", "video", "svg"}
    )

    if media_model:
        prompt = _sanitize_media_prompt(prompt)

    if system_instruction:
        if media_model and _should_ignore_media_system_instruction(system_instruction):
            debug_logger.log_warning(
                f"[GEMINI] 忽略媒体模型的 systemInstruction: model={resolved_model}, len={len(system_instruction)}"
            )
        else:
            if media_model:
                system_instruction = _sanitize_media_prompt(system_instruction)
            prompt = f"{system_instruction}\n\n{prompt}".strip()

    return NormalizedGenerationRequest(
        model=resolved_model,
        prompt=prompt,
        images=images,
        video_media_id=video_media_id,
        thinking_level=extras.get("thinking_level"),
        segment_edits=extras.get("segment_edits"),
        aspect_ratio_override=extras.get("aspect_ratio"),
        count=count,
        image_count=extras.get("image_count"),
        separate_image_choices=extras["separate_image_choices"],
        seed=seed,
        video_bytes=video_bytes,
        video_mime_type=video_mime_type,
        source_videos=source_videos or None,
        requested_model=model,
        project_id=project_id,
        project_name=project_name,
        character_ids=character_ids,
        reference_audio_ids=reference_audio_ids,
    )


def _allow_empty_prompt(normalized: NormalizedGenerationRequest) -> bool:
    if normalized.model in {"gemini-flow-segments", "gemini-flow-layers"}:
        return True
    if normalized.segment_edits and normalized.images:
        return True
    return False


async def _is_request_disconnected(raw_request: Optional[Request]) -> bool:
    """Safely check if an ASGI client disconnected without tripping on test mocks."""
    if raw_request is None:
        return False
    checker = getattr(raw_request, "is_disconnected", None)
    if not callable(checker):
        return False
    try:
        res = checker()
        if inspect.isawaitable(res):
            res = await res
        return res is True
    except Exception:
        return False


async def _collect_non_stream_result(
    model: str,
    prompt: str,
    images: List[bytes],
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
    raw_request: Optional[Request] = None,
) -> str:
    handler = _ensure_generation_handler()
    result = None
    extra_kwargs: Dict[str, Any] = {}
    if source_videos:
        extra_kwargs["source_videos"] = source_videos
    if thinking_level is not None:
        extra_kwargs["thinking_level"] = thinking_level
    if segment_edits is not None:
        extra_kwargs["segment_edits"] = segment_edits
    if aspect_ratio_override is not None:
        extra_kwargs["aspect_ratio_override"] = aspect_ratio_override
    if image_count is not None:
        extra_kwargs["image_count"] = image_count
    if count and int(count) > 1:
        extra_kwargs["count"] = int(count)
    if seed is not None:
        extra_kwargs["seed"] = seed
    if video_bytes is not None:
        extra_kwargs["video_bytes"] = video_bytes
    if video_mime_type is not None:
        extra_kwargs["video_mime_type"] = video_mime_type
    if video_duration_seconds is not None:
        extra_kwargs["video_duration_seconds"] = video_duration_seconds
    if requested_model is not None:
        extra_kwargs["requested_model"] = requested_model
    if project_id_override is not None:
        extra_kwargs["project_id_override"] = project_id_override
    if project_name_override is not None:
        extra_kwargs["project_name_override"] = project_name_override
    if character_ids:
        extra_kwargs["character_ids"] = character_ids
    if reference_audio_id:
        extra_kwargs["reference_audio_id"] = reference_audio_id
    if reference_audio_ids:
        extra_kwargs["reference_audio_ids"] = reference_audio_ids

    watch_disconnect = raw_request is not None and not _get_idempotency_key(raw_request)
    if watch_disconnect and await _is_request_disconnected(raw_request):
        raise HTTPException(status_code=499, detail="Client disconnected")

    gen = handler.handle_generation(
        model=model,
        prompt=prompt,
        images=images if images else None,
        stream=False,
        base_url_override=base_url_override,
        video_media_id=video_media_id,
        **extra_kwargs,
    )

    if not watch_disconnect:
        if hasattr(gen, "aclose"):
            async with aclosing(gen):
                async for chunk in gen:
                    result = chunk
        else:
            async for chunk in gen:
                result = chunk
    else:
        poll_interval = _get_disconnect_check_interval()

        async def _consume() -> Optional[str]:
            last_chunk: Optional[str] = None
            try:
                async for chunk in gen:
                    last_chunk = chunk
            finally:
                aclose = getattr(gen, "aclose", None)
                if callable(aclose):
                    try:
                        await _run_shielded_cleanup(aclose())
                    except Exception:
                        pass
            return last_chunk

        consumer: asyncio.Task = asyncio.create_task(_consume())
        consumer_cancelled = False
        try:
            while not consumer.done():
                done, _ = await asyncio.wait({consumer}, timeout=poll_interval)
                if done:
                    break
                if await _is_request_disconnected(raw_request):
                    consumer_cancelled = True
                    await _cancel_and_await_task(consumer)
                    raise HTTPException(
                        status_code=499, detail="Client disconnected"
                    )
            result = consumer.result()
        finally:
            if not consumer.done():
                if not consumer_cancelled:
                    consumer_cancelled = True
                    await _cancel_and_await_task(consumer)
                else:
                    consumer.add_done_callback(_ignore_unretrieved_task_exception)

    if result is None:
        raise HTTPException(status_code=500, detail="Generation failed: No response")

    return result


def _parse_handler_result(result: str) -> Dict[str, Any]:
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return {"result": result}


def _get_error_status_code(payload: Dict[str, Any]) -> int:
    error = payload.get("error")
    if isinstance(error, dict):
        status_code = error.get("status_code")
        if isinstance(status_code, int):
            return status_code
        if isinstance(status_code, str) and status_code.isdigit():
            return int(status_code)
        return 400
    return 200


def _get_error_retry_after(payload: Dict[str, Any]) -> Optional[int]:
    error = payload.get("error")
    if isinstance(error, dict):
        retry_after = error.get("retry_after")
        if isinstance(retry_after, int) and retry_after > 0:
            return retry_after
        if isinstance(retry_after, str) and retry_after.isdigit() and int(retry_after) > 0:
            return int(retry_after)
    return None


def _get_error_headers(payload: Dict[str, Any]) -> Optional[Dict[str, str]]:
    headers: Dict[str, str] = {}
    retry_after = _get_error_retry_after(payload)
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    error = payload.get("error")
    if isinstance(error, dict):
        next_rec_at = error.get("next_recovery_at")
        if isinstance(next_rec_at, str) and next_rec_at.strip():
            headers["X-Flow-Next-Recovery-At"] = next_rec_at.strip()
        next_rec_sec = error.get("next_recovery_seconds")
        if isinstance(next_rec_sec, int) and next_rec_sec > 0:
            headers["X-Flow-Next-Recovery-Seconds"] = str(next_rec_sec)
    return headers or None


def _build_openai_json_response(payload: Dict[str, Any]) -> JSONResponse:
    return JSONResponse(
        content=payload,
        status_code=_get_error_status_code(payload),
        headers=_get_error_headers(payload),
    )


def _build_gemini_error_payload(status_code: int, message: str) -> Dict[str, Any]:
    return {
        "error": {
            "code": status_code,
            "message": message,
            "status": GEMINI_STATUS_MAP.get(status_code, "UNKNOWN"),
        }
    }


def _get_deprecated_model_error(model: str) -> Optional[str]:
    cfg = MODEL_CONFIG.get(model)
    if cfg and cfg.get("deprecated"):
        replacement = cfg.get("replacement") or "omni-1.2-flash"
        return (
            f"Model '{model}' has been deprecated by Google Flow "
            f"(DEPRECATED_MODEL_KEY). Use '{replacement}' instead."
        )
    return None


def _deprecated_model_response(model: str, *, gemini: bool) -> Optional[JSONResponse]:
    message = _get_deprecated_model_error(model)
    if not message:
        return None
    content = _build_gemini_error_payload(410, message) if gemini else {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "code": "model_deprecated",
        }
    }
    return JSONResponse(status_code=410, content=content)



def _build_gemini_error_response_from_handler(payload: Dict[str, Any]) -> JSONResponse:
    error = payload.get("error", {})
    status_code = _get_error_status_code(payload)
    message = error.get("message", "Generation failed")
    return JSONResponse(
        status_code=status_code,
        content=_build_gemini_error_payload(status_code, message),
        headers=_get_error_headers(payload),
    )


def _extract_openai_message_content(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices", [])
    if not choices:
        return payload.get("result", "")

    message = choices[0].get("message", {})
    content = message.get("content", "")
    return content if isinstance(content, str) else ""


def _extract_urls_from_openai_payload(payload: Dict[str, Any]) -> List[str]:
    direct_urls = payload.get("urls")
    if isinstance(direct_urls, list):
        cleaned = [str(u).strip() for u in direct_urls if isinstance(u, str) and u.strip()]
        if cleaned:
            return cleaned

    urls: List[str] = []
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message") or {}
        content = msg.get("content") if isinstance(msg, dict) else ""
        if not isinstance(content, str) or not content.strip():
            continue
        found_imgs = MARKDOWN_IMAGE_RE.findall(content)
        if found_imgs:
            urls.extend(u.strip() for u in found_imgs if u.strip())
            continue
        found_vids = HTML_VIDEO_RE.findall(content)
        if found_vids:
            urls.extend(u.strip() for u in found_vids if u.strip())
    if urls:
        return urls

    single = _extract_url_from_openai_payload(payload)
    return [single] if single else []


def _extract_url_from_openai_payload(payload: Dict[str, Any]) -> Optional[str]:
    direct_url = payload.get("url")
    if isinstance(direct_url, str) and direct_url.strip():
        return direct_url.strip()

    content = _extract_openai_message_content(payload).strip()
    if not content:
        return None

    image_match = MARKDOWN_IMAGE_RE.search(content)
    if image_match:
        return image_match.group(1).strip()

    video_match = HTML_VIDEO_RE.search(content)
    if video_match:
        return video_match.group(1).strip()

    return None


def _enrich_payload_with_direct_url(payload: Dict[str, Any]) -> Dict[str, Any]:
    extracted_url = _extract_url_from_openai_payload(payload)
    if extracted_url and not payload.get("url"):
        payload["url"] = extracted_url
    return payload


async def _build_image_parts_from_uri(uri: str) -> List[Dict[str, Any]]:
    if uri.startswith("data:image"):
        mime_type, _ = _decode_data_url(uri)
        match = DATA_URL_RE.match(uri)
        if match:
            return [
                {"inlineData": {"mimeType": mime_type, "data": match.group("data")}}
            ]

    image_bytes = await retrieve_image_data(uri)
    if image_bytes:
        mime_type = _detect_image_mime_type(
            image_bytes,
            fallback=_guess_mime_type(uri, "image/png"),
        )
        return [
            {
                "inlineData": {
                    "mimeType": mime_type,
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                }
            }
        ]

    return [
        {
            "fileData": {
                "mimeType": _guess_mime_type(uri, "image/png"),
                "fileUri": uri,
            }
        },
        {"text": uri},
    ]


def _build_video_parts_from_uri(uri: str) -> List[Dict[str, Any]]:
    return [
        {
            "fileData": {
                "mimeType": _guess_mime_type(uri, "video/mp4"),
                "fileUri": uri,
            }
        }
    ]


async def _build_gemini_parts_from_output(output: str) -> List[Dict[str, Any]]:
    if not output:
        return []

    image_matches = MARKDOWN_IMAGE_RE.findall(output)
    if image_matches:
        parts: List[Dict[str, Any]] = []
        for uri in image_matches:
            parts.extend(await _build_image_parts_from_uri(uri))
        return parts

    video_matches = HTML_VIDEO_RE.findall(output)
    if video_matches:
        parts: List[Dict[str, Any]] = []
        for uri in video_matches:
            parts.extend(_build_video_parts_from_uri(uri))
        return parts

    return [{"text": output}]


def _expand_image_choices(
    payload: Dict[str, Any], normalized: NormalizedGenerationRequest
) -> None:
    """Keep native multi-image parts grouped unless independent candidates were requested."""
    if not normalized.separate_image_choices or (
        MODEL_CONFIG.get(normalized.model, {}).get("type") != "image"
    ):
        return
    choices = payload.get("choices", [])
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        return
    choice = choices[0]
    key = "delta" if "delta" in choice else "message"
    message = choice[key]
    images = message["content"].split("\n\n")
    if len(images) > 1 and all(MARKDOWN_IMAGE_RE.fullmatch(image) for image in images):
        payload["choices"] = [
            {**choice, "index": index, key: {"role": "assistant", "content": image}}
            for index, image in enumerate(images)
        ]


async def _build_gemini_success_payload(
    payload: Dict[str, Any],
    response_model: str,
) -> Dict[str, Any]:
    raw_usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
    completion_tokens = int(raw_usage.get("completion_tokens") or 0)
    total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    usage_metadata = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": completion_tokens,
        "totalTokenCount": total_tokens,
    }
    choices = payload.get("choices") or [
        {"message": {"content": payload.get("result", "")}}
    ]
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": await _build_gemini_parts_from_output(
                        choice["message"]["content"]
                    ),
                },
                "finishReason": "STOP",
                "index": choice.get("index", index),
            }
            for index, choice in enumerate(choices)
        ],
        "modelVersion": response_model,
        "usageMetadata": usage_metadata,
    }


def _normalize_finish_reason(reason: Optional[str]) -> Optional[str]:
    if reason is None:
        return None
    mapping = {
        "stop": "STOP",
        "length": "MAX_TOKENS",
        "content_filter": "SAFETY",
    }
    return mapping.get(reason, "STOP")


async def _convert_openai_stream_chunk_to_gemini_event(
    payload: Dict[str, Any],
    response_model: str,
) -> Optional[str]:
    candidates = []
    for index, choice in enumerate(payload.get("choices", [])):
        delta = choice.get("delta", {})
        text = delta.get("reasoning_content") or delta.get("content") or ""
        finish_reason = _normalize_finish_reason(choice.get("finish_reason"))
        candidate: Dict[str, Any] = {"index": choice.get("index", index)}
        if text:
            candidate["content"] = {
                "role": "model",
                "parts": await _build_gemini_parts_from_output(text),
            }
        if finish_reason:
            candidate["finishReason"] = finish_reason
        if text or finish_reason:
            candidates.append(candidate)

    if not candidates:
        return None
    chunk = {"candidates": candidates, "modelVersion": response_model}
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


async def _iter_with_keepalive(
    gen,
    raw_request: Optional[Request] = None,
    keepalive_interval: Optional[float] = None,
    disconnect_check_interval: Optional[float] = None,
    disconnect_state: Optional[Dict[str, bool]] = None,
):
    """Iterate an async generator while emitting SSE keepalives and cancelling on client disconnect."""
    interval = (
        float(keepalive_interval)
        if keepalive_interval is not None
        else _get_sse_keepalive_interval()
    )
    if not math.isfinite(interval) or interval <= 0:
        interval = 15.0

    check_interval = (
        float(disconnect_check_interval)
        if disconnect_check_interval is not None
        else _get_disconnect_check_interval()
    )
    if not math.isfinite(check_interval) or check_interval <= 0:
        check_interval = 1.0

    watch_disconnect = raw_request is not None
    gen_ctx = contextvars.copy_context()

    def _create_ctx_task(coro) -> asyncio.Task:
        try:
            return asyncio.create_task(coro, context=gen_ctx)
        except TypeError:
            return asyncio.create_task(coro)

    async def _cancel_pending(task: Optional[asyncio.Task]) -> None:
        await _cancel_and_await_task(task)

    loop = asyncio.get_running_loop()
    pending: Optional[asyncio.Task] = None
    try:
        while True:
            if watch_disconnect and await _is_request_disconnected(raw_request):
                if disconnect_state is not None:
                    disconnect_state["disconnected"] = True
                return
            pending = _create_ctx_task(gen.__anext__())
            next_keepalive_at = loop.time() + interval
            while not pending.done():
                now = loop.time()
                remaining_keepalive = next_keepalive_at - now
                if remaining_keepalive <= 0:
                    if watch_disconnect and await _is_request_disconnected(raw_request):
                        if disconnect_state is not None:
                            disconnect_state["disconnected"] = True
                        return
                    if pending.done():
                        break
                    yield (True, ": keepalive\n\n")
                    next_keepalive_at = loop.time() + interval
                    continue
                wait_timeout = (
                    min(remaining_keepalive, check_interval)
                    if watch_disconnect
                    else remaining_keepalive
                )
                done, _ = await asyncio.wait({pending}, timeout=wait_timeout)
                if done:
                    break
                if watch_disconnect and await _is_request_disconnected(raw_request):
                    if disconnect_state is not None:
                        disconnect_state["disconnected"] = True
                    return
                if pending.done():
                    break
                if loop.time() >= next_keepalive_at:
                    yield (True, ": keepalive\n\n")
                    next_keepalive_at = loop.time() + interval
            try:
                item = pending.result()
            except StopAsyncIteration:
                pending = None
                return
            pending = None
            if watch_disconnect and await _is_request_disconnected(raw_request):
                if disconnect_state is not None:
                    disconnect_state["disconnected"] = True
                return
            yield (False, item)
    finally:
        pending_task = pending
        pending = None
        if pending_task is not None:
            await _cancel_pending(pending_task)
        if pending_task is None or pending_task.done():
            aclose = getattr(gen, "aclose", None)
            if callable(aclose):
                aclose_task = _create_ctx_task(aclose())
                current = asyncio.current_task()
                cancelling_before = current.cancelling() if current is not None else 0
                with _shield_cancel_scope():
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(aclose_task),
                            timeout=_CLEANUP_SHIELD_TIMEOUT_SECONDS,
                        )
                    except asyncio.CancelledError:
                        cancelling_now = (
                            current.cancelling() if current is not None else 0
                        )
                        if (
                            aclose_task.cancelled()
                            and cancelling_now <= cancelling_before
                        ):
                            pass
                        else:
                            raise
                    except asyncio.TimeoutError:
                        if not aclose_task.done():
                            aclose_task.cancel()
                            aclose_task.add_done_callback(
                                _ignore_unretrieved_task_exception
                            )
                    except Exception:
                        pass


def _build_stream_extra_kwargs(normalized: NormalizedGenerationRequest) -> Dict[str, Any]:
    extra_kwargs: Dict[str, Any] = {}
    if normalized.source_videos:
        extra_kwargs["source_videos"] = normalized.source_videos
    if normalized.thinking_level is not None:
        extra_kwargs["thinking_level"] = normalized.thinking_level
    if normalized.segment_edits is not None:
        extra_kwargs["segment_edits"] = normalized.segment_edits
    if normalized.aspect_ratio_override is not None:
        extra_kwargs["aspect_ratio_override"] = normalized.aspect_ratio_override
    if normalized.image_count is not None:
        extra_kwargs["image_count"] = normalized.image_count
    if normalized.count and normalized.count > 1:
        extra_kwargs["count"] = normalized.count
    if normalized.seed is not None:
        extra_kwargs["seed"] = normalized.seed
    if normalized.video_bytes is not None:
        extra_kwargs["video_bytes"] = normalized.video_bytes
    if normalized.video_mime_type is not None:
        extra_kwargs["video_mime_type"] = normalized.video_mime_type
    if normalized.video_duration_seconds is not None:
        extra_kwargs["video_duration_seconds"] = normalized.video_duration_seconds
    if normalized.requested_model is not None:
        extra_kwargs["requested_model"] = normalized.requested_model
    if normalized.project_id is not None:
        extra_kwargs["project_id_override"] = normalized.project_id
    if normalized.project_name is not None:
        extra_kwargs["project_name_override"] = normalized.project_name
    if normalized.character_ids:
        extra_kwargs["character_ids"] = normalized.character_ids
    if normalized.reference_audio_ids:
        extra_kwargs["reference_audio_ids"] = normalized.reference_audio_ids
    return extra_kwargs


def _parse_stream_payload(chunk: str, normalized: NormalizedGenerationRequest):
    payload = _parse_handler_result(chunk.removeprefix("data: ").strip())
    _expand_image_choices(payload, normalized)
    return payload


async def _iterate_openai_stream(
    normalized: NormalizedGenerationRequest,
    base_url_override: Optional[str] = None,
    raw_request: Optional[Request] = None,
):
    handler = _ensure_generation_handler()
    extra_kwargs = _build_stream_extra_kwargs(normalized)
    gen = handler.handle_generation(
        model=normalized.model,
        prompt=normalized.prompt,
        images=normalized.images if normalized.images else None,
        stream=True,
        base_url_override=base_url_override,
        video_media_id=normalized.video_media_id,
        **extra_kwargs,
    )

    disconnect_state: Dict[str, bool] = {"disconnected": False}
    async with aclosing(
        _iter_with_keepalive(
            gen, raw_request=raw_request, disconnect_state=disconnect_state
        )
    ) as keepalive_stream:
        async for is_keepalive, chunk in keepalive_stream:
            if is_keepalive:
                yield chunk
                continue
            if chunk.startswith("data: ") and not normalized.separate_image_choices:
                yield chunk
                continue
            if chunk.strip() == "data: [DONE]":
                yield chunk
                continue
            payload = _parse_stream_payload(chunk, normalized)
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    if not disconnect_state["disconnected"] and not await _is_request_disconnected(
        raw_request
    ):
        yield "data: [DONE]\n\n"


async def _iterate_gemini_stream(
    normalized: NormalizedGenerationRequest,
    response_model: str,
    base_url_override: Optional[str] = None,
    raw_request: Optional[Request] = None,
):
    handler = _ensure_generation_handler()
    extra_kwargs = _build_stream_extra_kwargs(normalized)
    gen = handler.handle_generation(
        model=normalized.model,
        prompt=normalized.prompt,
        images=normalized.images if normalized.images else None,
        stream=True,
        base_url_override=base_url_override,
        video_media_id=normalized.video_media_id,
        **extra_kwargs,
    )

    async with aclosing(_iter_with_keepalive(gen, raw_request=raw_request)) as keepalive_stream:
        async for is_keepalive, chunk in keepalive_stream:
            if is_keepalive:
                yield chunk
                continue
            if chunk.startswith("data: "):
                payload_text = chunk[6:].strip()
                if payload_text == "[DONE]":
                    continue
                payload = _parse_stream_payload(chunk, normalized)
                if "error" in payload:
                    yield (
                        f"data: {json.dumps(_build_gemini_error_payload(_get_error_status_code(payload), payload['error'].get('message', 'Generation failed')), ensure_ascii=False)}\n\n"
                    )
                    return

                event = await _convert_openai_stream_chunk_to_gemini_event(
                    payload,
                    response_model,
                )
                if event:
                    yield event
                continue

            payload = _parse_stream_payload(chunk, normalized)
            if "error" in payload:
                yield (
                    f"data: {json.dumps(_build_gemini_error_payload(_get_error_status_code(payload), payload['error'].get('message', 'Generation failed')), ensure_ascii=False)}\n\n"
                )
                return

            event = await _convert_openai_stream_chunk_to_gemini_event(
                payload,
                response_model,
            )
            if event:
                yield event


@router.get("/v1/models")
async def list_models(api_key: str = Depends(verify_api_key_flexible)):
    """List available models."""
    return Response(
        content=_ensure_model_catalog_cache()["openai_bytes"],
        media_type="application/json",
    )


@router.get("/v1/models/aliases")
async def list_model_aliases(api_key: str = Depends(verify_api_key_flexible)):
    """List simplified model aliases for generationConfig-based resolution."""
    return Response(
        content=_ensure_model_catalog_cache()["aliases_bytes"],
        media_type="application/json",
    )


@router.get("/v1beta/models")
@router.get("/models")
async def list_gemini_models(api_key: str = Depends(verify_api_key_flexible)):
    """List available models using Gemini-compatible response shape."""
    return Response(
        content=_ensure_model_catalog_cache()["gemini_bytes"],
        media_type="application/json",
    )


@router.get("/v1beta/models/{model}")
@router.get("/models/{model}")
async def get_gemini_model(model: str, api_key: str = Depends(verify_api_key_flexible)):
    """Return a single model using Gemini-compatible response shape."""
    catalog = _get_gemini_model_catalog()
    description = catalog.get(model)
    if not description:
        deprecated_msg = _get_deprecated_model_error(model)
        if deprecated_msg:
            return JSONResponse(
                status_code=410,
                content=_build_gemini_error_payload(410, deprecated_msg),
            )
        legacy_cfg = MODEL_CONFIG.get(model)
        if legacy_cfg:
            description = _build_model_description(legacy_cfg)
        else:
            return JSONResponse(
                status_code=404,
                content=_build_gemini_error_payload(404, f"Model not found: {model}"),
            )

    return _build_gemini_model_resource(model, description)


def _get_generation_queue():
    if generation_handler is None:
        return None
    return getattr(generation_handler, "generation_queue", None)


def _check_generation_drain() -> Optional[GenerationDrainingError]:
    """Return a GenerationDrainingError if the server is currently draining."""
    queue = _get_generation_queue()
    if queue is None or not hasattr(queue, "ensure_not_draining"):
        return None
    try:
        queue.ensure_not_draining()
    except GenerationDrainingError as exc:
        return exc
    return None


def _build_openai_drain_response(exc: GenerationDrainingError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": str(exc),
                "type": "service_unavailable",
                "code": "server_draining",
            }
        },
        headers={"Retry-After": str(exc.retry_after_seconds)},
    )


def _build_gemini_drain_response(exc: GenerationDrainingError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content=_build_gemini_error_payload(503, str(exc)),
        headers={"Retry-After": str(exc.retry_after_seconds)},
    )


class _TrackedStreamIterator:
    """Keep drain in-flight tracking active for the entire lifetime of an SSE stream."""

    def __init__(self, inner: AsyncIterator[str], stack: AsyncExitStack):
        self._inner = inner
        self._stack = stack
        self._inner_closed = False
        self._stack_closed = False
        self._pending: Optional[asyncio.Task] = None
        self._ctx = contextvars.copy_context()

    def _create_ctx_task(self, coro) -> asyncio.Task:
        try:
            return asyncio.create_task(coro, context=self._ctx)
        except TypeError:
            return asyncio.create_task(coro)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if self._inner_closed or self._stack_closed:
            raise StopAsyncIteration
        pending = self._create_ctx_task(self._inner.__anext__())
        self._pending = pending
        try:
            item = await asyncio.shield(pending)
            self._pending = None
            return item
        except StopAsyncIteration:
            self._pending = None
            await self.aclose()
            raise
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        try:
            if not self._inner_closed:
                pending = self._pending
                self._pending = None
                if pending is not None:
                    await _cancel_and_await_task(
                        pending, timeout=_STREAM_CLOSE_SHIELD_TIMEOUT_SECONDS
                    )
                if pending is None or pending.done():
                    aclose_inner = getattr(self._inner, "aclose", None)
                    if callable(aclose_inner):
                        aclose_task = self._create_ctx_task(aclose_inner())
                        current = asyncio.current_task()
                        cancelling_before = (
                            current.cancelling() if current is not None else 0
                        )
                        with _shield_cancel_scope():
                            try:
                                await asyncio.wait_for(
                                    asyncio.shield(aclose_task),
                                    timeout=_STREAM_CLOSE_SHIELD_TIMEOUT_SECONDS,
                                )
                            except asyncio.CancelledError:
                                cancelling_now = (
                                    current.cancelling() if current is not None else 0
                                )
                                if (
                                    aclose_task.cancelled()
                                    and cancelling_now <= cancelling_before
                                ):
                                    pass
                                else:
                                    raise
                            except asyncio.TimeoutError:
                                if not aclose_task.done():
                                    aclose_task.cancel()
                                    aclose_task.add_done_callback(
                                        _ignore_unretrieved_task_exception
                                    )
                self._inner_closed = True
        finally:
            if not self._stack_closed:
                await _run_shielded_cleanup(self._stack.aclose(), timeout=None)
                self._stack_closed = True


class _TrackedStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees drain tracking & iterator cleanup on completion or disconnect."""

    def __init__(
        self,
        content: AsyncIterator[str],
        stack: AsyncExitStack,
        **kwargs: Any,
    ):
        tracked = _TrackedStreamIterator(content, stack)
        super().__init__(tracked, **kwargs)
        self._tracked_iterator = tracked

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._tracked_iterator.aclose()


async def _build_tracked_sse_response(
    stream_iter: AsyncIterator[str],
    *,
    label: str,
    gemini: bool = False,
) -> Response:
    """Wrap an SSE generator in _TrackedStreamingResponse while holding a drain slot."""
    stack = AsyncExitStack()
    handed_off = False
    queue = _get_generation_queue()
    try:
        if queue is not None and hasattr(queue, "track_direct_request"):
            try:
                await stack.enter_async_context(queue.track_direct_request(label))
            except GenerationDrainingError as exc:
                aclose_iter = getattr(stream_iter, "aclose", None)
                if callable(aclose_iter):
                    try:
                        await _run_shielded_cleanup(aclose_iter())
                    except Exception:
                        pass
                return (
                    _build_gemini_drain_response(exc)
                    if gemini
                    else _build_openai_drain_response(exc)
                )
        response = _TrackedStreamingResponse(
            stream_iter,
            stack,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        handed_off = True
        return response
    finally:
        if not handed_off:
            await _run_shielded_cleanup(stack.aclose(), timeout=None)


@asynccontextmanager
async def _track_direct_generation_request(label: str):
    """Gate and track non-queued direct media-tool endpoints during graceful drain."""
    queue = _get_generation_queue()
    if queue is None or not hasattr(queue, "track_direct_request"):
        yield
        return
    try:
        async with queue.track_direct_request(label):
            yield
    except GenerationDrainingError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc


def _get_idempotency_key(raw_request: Optional[Request]) -> Optional[str]:
    if raw_request is None:
        return None
    headers = getattr(raw_request, "headers", None)
    if not headers:
        return None
    val = (
        headers.get("idempotency-key")
        or headers.get("Idempotency-Key")
        or headers.get("x-flow-request-id")
        or headers.get("X-Flow-Request-ID")
        or headers.get("X-Flow-Request-Id")
    )
    if not val and hasattr(headers, "items"):
        for hk, hv in headers.items():
            lower_hk = str(hk or "").strip().lower()
            if lower_hk in {"idempotency-key", "x-flow-request-id"} and str(hv or "").strip():
                val = hv
                break
    cleaned = str(val or "").strip()
    return cleaned[:128] if cleaned else None


def _get_idempotency_db():
    handler = generation_handler
    if handler is None:
        return None
    db = getattr(handler, "db", None)
    if db is None:
        tm = getattr(handler, "token_manager", None)
        db = getattr(tm, "db", None) if tm is not None else None
    if db is None:
        return None
    # Guard against MagicMock DBs in isolated unit tests that don't implement real async coroutines
    getter = getattr(db, "get_idempotency_record", None)
    if getter is None or not inspect.iscoroutinefunction(getter):
        return None
    return db


async def _compute_idempotency_request_hash(
    scope: str,
    request_payload: Any,
    raw_request: Optional[Request],
) -> str:
    if request_payload is not None:
        try:
            canonical = json.dumps(
                request_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                default=str,
            )
            return hashlib.sha256(f"{scope}:{canonical}".encode("utf-8")).hexdigest()
        except Exception:
            return hashlib.sha256(
                f"{scope}:{repr(request_payload)}".encode("utf-8", errors="ignore")
            ).hexdigest()

    if raw_request is not None:
        body_fn = getattr(raw_request, "body", None)
        if callable(body_fn):
            try:
                raw_body = body_fn()
                if inspect.isawaitable(raw_body):
                    raw_body = await raw_body
                if isinstance(raw_body, (bytes, bytearray)) and raw_body:
                    try:
                        parsed = json.loads(raw_body.decode("utf-8"))
                        canonical = json.dumps(
                            parsed,
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                            default=str,
                        )
                        return hashlib.sha256(
                            f"{scope}:{canonical}".encode("utf-8")
                        ).hexdigest()
                    except Exception:
                        return hashlib.sha256(
                            f"{scope}:".encode("utf-8") + bytes(raw_body)
                        ).hexdigest()
            except Exception:
                pass
    return ""


def _build_idempotency_conflict_response(idem_key: str) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={
            "error": {
                "message": (
                    f"Idempotency key '{idem_key}' has already been used with a "
                    "different request payload"
                ),
                "type": "invalid_request_error",
                "code": "idempotency_conflict",
            }
        },
    )


def _is_idempotency_entry_expired(entry: tuple, ts: float) -> bool:
    if len(entry) >= 5 and entry[4] is not None:
        return ts >= float(entry[4])
    return ts - float(entry[0]) > _IDEMPOTENCY_TTL_SECONDS


def _extract_idempotency_propagated_headers(resp: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    raw_headers = getattr(resp, "headers", None)
    if raw_headers is not None and hasattr(raw_headers, "items"):
        for hk, hv in raw_headers.items():
            lower_hk = str(hk or "").strip().lower()
            if lower_hk in {"content-length", "content-type"}:
                continue
            out[str(hk)] = str(hv)
    return out


def _prune_idempotency_caches(now: Optional[float] = None) -> None:
    ts = now if now is not None else time.monotonic()
    expired_idem = [
        k for k, entry in _IDEMPOTENCY_CACHE.items()
        if _is_idempotency_entry_expired(entry, ts)
    ]
    for k in expired_idem:
        _IDEMPOTENCY_CACHE.pop(k, None)
    while len(_IDEMPOTENCY_CACHE) > _IDEMPOTENCY_MAX_ENTRIES:
        _IDEMPOTENCY_CACHE.popitem(last=False)

    expired_gen = [
        k for k, (saved_at, _) in _GENERATION_RESULTS_CACHE.items()
        if ts - saved_at > _IDEMPOTENCY_TTL_SECONDS
    ]
    for k in expired_gen:
        _GENERATION_RESULTS_CACHE.pop(k, None)
    while len(_GENERATION_RESULTS_CACHE) > _IDEMPOTENCY_MAX_ENTRIES:
        _GENERATION_RESULTS_CACHE.popitem(last=False)


def _record_generation_result_cache(
    request_id: Optional[str],
    payload: Dict[str, Any],
) -> None:
    key = str(request_id or "").strip()
    if not key or not isinstance(payload, dict):
        return
    now = time.monotonic()
    _prune_idempotency_caches(now)
    _GENERATION_RESULTS_CACHE.pop(key, None)
    _GENERATION_RESULTS_CACHE[key] = (now, payload)


_LARGE_PAYLOAD_RELEASE_THRESHOLD_BYTES = 65536


def _release_raw_request_body(
    raw_request: Optional[Request],
    *,
    min_bytes: int = _LARGE_PAYLOAD_RELEASE_THRESHOLD_BYTES,
) -> int:
    """Release Starlette's cached raw HTTP body once parsed & hashed.

    Starlette's Request.is_disconnected() only reads self._receive() and never
    touches self._body, so clearing oversized bodies prevents multi-hundred-MB
    JSON payloads from staying pinned across 120-205s generation + queue waits.
    """
    if raw_request is None:
        return 0
    try:
        body = getattr(raw_request, "_body", None)
        if isinstance(body, (bytes, bytearray)) and len(body) >= min_bytes:
            released = len(body)
            setattr(raw_request, "_body", b"")
            return released
    except Exception:
        pass
    return 0


def _release_large_gemini_request_media(
    request: Optional[GeminiGenerateContentRequest],
    *,
    min_chars: int = _LARGE_PAYLOAD_RELEASE_THRESHOLD_BYTES,
) -> int:
    """Clear oversized inlineData base64 strings after decoding into bytes."""
    if request is None:
        return 0
    released = 0
    blocks: List[Any] = []
    contents = getattr(request, "contents", None)
    if isinstance(contents, list):
        blocks.extend(contents)
    sys_inst = getattr(request, "systemInstruction", None)
    if sys_inst is not None:
        blocks.append(sys_inst)
    for block in blocks:
        parts = getattr(block, "parts", None)
        if not isinstance(parts, list):
            continue
        for part in parts:
            inline = getattr(part, "inlineData", None)
            if inline is None:
                continue
            data = getattr(inline, "data", None)
            if isinstance(data, str) and len(data) >= min_chars:
                released += len(data)
                try:
                    inline.data = ""
                except Exception:
                    pass
    return released


def _release_large_openai_request_media(
    request: Optional[ChatCompletionRequest],
    *,
    min_chars: int = _LARGE_PAYLOAD_RELEASE_THRESHOLD_BYTES,
) -> int:
    """Clear oversized inline base64 strings from ChatCompletionRequest after decoding."""
    if request is None:
        return 0
    released = 0
    for attr in ("image", "video"):
        val = getattr(request, attr, None)
        if isinstance(val, str) and len(val) >= min_chars:
            released += len(val)
            try:
                setattr(request, attr, "")
            except Exception:
                pass
    messages = getattr(request, "messages", None)
    if isinstance(messages, list):
        for msg in messages:
            content = getattr(msg, "content", None)
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                img_url = item.get("image_url")
                if isinstance(img_url, dict):
                    url_val = img_url.get("url")
                    if isinstance(url_val, str) and len(url_val) >= min_chars:
                        released += len(url_val)
                        img_url["url"] = ""
                elif isinstance(img_url, str) and len(img_url) >= min_chars:
                    released += len(img_url)
                    item["image_url"] = ""
                for key in ("url", "data", "b64_json", "base64", "image", "video"):
                    v = item.get(key)
                    if isinstance(v, str) and len(v) >= min_chars:
                        released += len(v)
                        item[key] = ""
                for inline_key in ("inline_data", "inlineData"):
                    inline_obj = item.get(inline_key)
                    if isinstance(inline_obj, dict):
                        d = inline_obj.get("data")
                        if isinstance(d, str) and len(d) >= min_chars:
                            released += len(d)
                            inline_obj["data"] = ""
    raw_contents = getattr(request, "contents", None)
    if isinstance(raw_contents, list):
        for block in raw_contents:
            parts = (
                block.get("parts")
                if isinstance(block, dict)
                else getattr(block, "parts", None)
            )
            if not isinstance(parts, list):
                continue
            for part in parts:
                if isinstance(part, dict):
                    for inline_key in ("inlineData", "inline_data"):
                        inline_obj = part.get(inline_key)
                        if isinstance(inline_obj, dict):
                            d = inline_obj.get("data")
                            if isinstance(d, str) and len(d) >= min_chars:
                                released += len(d)
                                inline_obj["data"] = ""
                else:
                    inline = getattr(part, "inlineData", None)
                    d = getattr(inline, "data", None) if inline is not None else None
                    if isinstance(d, str) and len(d) >= min_chars:
                        released += len(d)
                        try:
                            inline.data = ""
                        except Exception:
                            pass
    return released


def _release_normalized_binary_inputs(
    normalized: Optional[NormalizedGenerationRequest],
) -> None:
    """Drop decoded input bytes once generation finishes (before output encoding)."""
    if normalized is None:
        return
    binary_bytes = (
        sum(len(b) for b in normalized.images if isinstance(b, (bytes, bytearray)))
        if normalized.images
        else 0
    ) + (
        sum(
            len(b)
            for b in normalized.source_videos
            if isinstance(b, (bytes, bytearray))
        )
        if normalized.source_videos
        else 0
    ) + (
        len(normalized.video_bytes)
        if isinstance(normalized.video_bytes, (bytes, bytearray))
        else 0
    )
    normalized.images = None
    normalized.source_videos = None
    normalized.video_bytes = None
    if binary_bytes >= LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES:
        maybe_trim_process_memory()


async def _run_with_idempotency(
    scope: str,
    raw_request: Optional[Request],
    executor,
    *,
    request_payload: Any = None,
    request_payload_factory: Any = None,
    on_payload_hashed: Any = None,
) -> JSONResponse:
    """Execute a JSON endpoint with SQLite-backed Idempotency-Key / X-Flow-Request-ID deduplication,
    payload-hash conflict detection (409 Conflict), and in-flight coalescing."""
    idem_key = _get_idempotency_key(raw_request)
    if not idem_key:
        request_payload = None
        request_payload_factory = None
        if callable(on_payload_hashed):
            try:
                on_payload_hashed()
            except Exception:
                pass
        on_payload_hashed = None
        resp = await executor()
        return resp

    cache_key = f"{scope}:{idem_key}"
    payload_for_hash = (
        request_payload_factory()
        if (request_payload is None and callable(request_payload_factory))
        else request_payload
    )
    request_hash = await _compute_idempotency_request_hash(
        scope, payload_for_hash, raw_request
    )
    payload_for_hash = None
    request_payload = None
    request_payload_factory = None
    if callable(on_payload_hashed):
        try:
            on_payload_hashed()
        except Exception:
            pass
    on_payload_hashed = None
    now = time.monotonic()
    _prune_idempotency_caches(now)

    # L1 in-memory cache check
    cached = _IDEMPOTENCY_CACHE.get(cache_key)
    if cached is not None:
        status_code = int(cached[1])
        body = cached[2]
        stored_hash = str(cached[3] or "") if len(cached) >= 4 else ""
        if stored_hash and request_hash and stored_hash != request_hash:
            return _build_idempotency_conflict_response(idem_key)
        replay_headers = (
            {"X-Idempotent-Replay": "true"} if 200 <= status_code < 300 else None
        )
        return JSONResponse(
            status_code=status_code,
            content=body,
            headers=replay_headers,
        )

    # In-flight coalescing check BEFORE awaiting L2 SQLite so concurrent requests
    # with the same Idempotency-Key cannot race past the DB lookup and double-execute.
    inflight_entry = _IDEMPOTENCY_INFLIGHT.get(cache_key)
    if inflight_entry is not None:
        inflight_hash, inflight_fut = inflight_entry
        if inflight_hash and request_hash and inflight_hash != request_hash:
            return _build_idempotency_conflict_response(idem_key)
        resolved = await asyncio.shield(inflight_fut)
        if len(resolved) >= 4:
            status_code, body, resp_headers, mark_replay = (
                resolved[0],
                resolved[1],
                resolved[2],
                bool(resolved[3]),
            )
        elif len(resolved) >= 3:
            status_code, body, resp_headers = resolved[0], resolved[1], resolved[2]
            mark_replay = 200 <= int(status_code) < 300
        else:
            status_code, body, resp_headers = resolved[0], resolved[1], {}
            mark_replay = 200 <= int(status_code) < 300
        waiter_headers = dict(resp_headers or {})
        if mark_replay and 200 <= int(status_code) < 300:
            waiter_headers["X-Idempotent-Replay"] = "true"
        return JSONResponse(
            status_code=status_code,
            content=body,
            headers=waiter_headers or None,
        )

    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()
    _IDEMPOTENCY_INFLIGHT[cache_key] = (request_hash, fut)
    try:
        # L2 SQLite persistence check (survives restarts), protected by in-flight coalescing
        db = _get_idempotency_db()
        if db is not None:
            try:
                persisted = await db.get_idempotency_record(cache_key)
            except Exception as exc:
                debug_logger.log_warning(f"[IDEMPOTENCY] DB lookup failed: {exc}")
                persisted = None
            if isinstance(persisted, dict):
                stored_hash = str(persisted.get("request_hash") or "")
                if stored_hash and request_hash and stored_hash != request_hash:
                    conflict_resp = _build_idempotency_conflict_response(idem_key)
                    try:
                        conflict_body = json.loads(conflict_resp.body.decode("utf-8"))
                    except Exception:
                        conflict_body = {}
                    if not fut.done():
                        fut.set_result((409, conflict_body, {}))
                    return conflict_resp

                expires_at_wall = persisted.get("expires_at")
                remaining_ttl: float = _IDEMPOTENCY_TTL_SECONDS
                l2_expired = False
                if expires_at_wall is not None:
                    try:
                        remaining_ttl = float(expires_at_wall) - time.time()
                        if remaining_ttl <= 0:
                            l2_expired = True
                    except (TypeError, ValueError):
                        remaining_ttl = _IDEMPOTENCY_TTL_SECONDS

                if not l2_expired:
                    status_code = int(persisted.get("status_code") or 200)
                    body = persisted.get("response_body") or {}
                    now_mono = time.monotonic()
                    expires_at_mono = now_mono + min(_IDEMPOTENCY_TTL_SECONDS, remaining_ttl)
                    _IDEMPOTENCY_CACHE[cache_key] = (
                        now_mono,
                        status_code,
                        body,
                        stored_hash,
                        expires_at_mono,
                    )
                    _record_generation_result_cache(idem_key, body)
                    if isinstance(body, dict) and body.get("id"):
                        _record_generation_result_cache(str(body["id"]), body)
                    is_replayable = 200 <= status_code < 300
                    if not fut.done():
                        fut.set_result((status_code, body, {}, is_replayable))
                    replay_headers = (
                        {"X-Idempotent-Replay": "true"} if is_replayable else None
                    )
                    return JSONResponse(
                        status_code=status_code,
                        content=body,
                        headers=replay_headers,
                    )

        resp = await executor()
        if isinstance(resp, JSONResponse):
            try:
                body = json.loads(resp.body.decode("utf-8"))
            except Exception:
                body = {}
            status_code = resp.status_code
            propagated_headers = _extract_idempotency_propagated_headers(resp)
            skip_cache = bool(getattr(resp, "_skip_idempotency_cache", False))
        elif isinstance(resp, dict):
            body = resp
            status_code = 200
            propagated_headers = {}
            skip_cache = False
            resp = JSONResponse(status_code=200, content=body)
        else:
            if not fut.done():
                fut.set_result(
                    (
                        int(getattr(resp, "status_code", 200) or 200),
                        {},
                        _extract_idempotency_propagated_headers(resp),
                    )
                )
            return resp

        should_cache = (200 <= status_code < 300) and not skip_cache
        if should_cache:
            now_mono = time.monotonic()
            _IDEMPOTENCY_CACHE[cache_key] = (
                now_mono,
                status_code,
                body,
                request_hash,
                now_mono + _IDEMPOTENCY_TTL_SECONDS,
            )
            _record_generation_result_cache(idem_key, body)
            if isinstance(body, dict) and body.get("id"):
                _record_generation_result_cache(str(body["id"]), body)
            if db is not None:
                try:
                    await db.upsert_idempotency_record(
                        cache_key=cache_key,
                        scope=scope,
                        idem_key=idem_key,
                        request_hash=request_hash,
                        status_code=status_code,
                        response_body=body,
                        ttl_seconds=_IDEMPOTENCY_TTL_SECONDS,
                    )
                except Exception as exc:
                    debug_logger.log_warning(f"[IDEMPOTENCY] DB persist failed: {exc}")
        if not fut.done():
            fut.set_result((status_code, body, propagated_headers, should_cache))
        return resp
    except BaseException as exc:
        if not fut.done():
            fut.set_exception(exc)
            try:
                fut.exception()
            except BaseException:
                pass
        raise
    finally:
        if not fut.done():
            fut.set_exception(
                RuntimeError("Idempotency leader exited without resolving future")
            )
            try:
                fut.exception()
            except BaseException:
                pass
        current = _IDEMPOTENCY_INFLIGHT.get(cache_key)
        if current is not None and current[1] is fut:
            _IDEMPOTENCY_INFLIGHT.pop(cache_key, None)


def _convert_image_output_format(
    image_bytes: bytes,
    output_format: Optional[str],
) -> tuple[bytes, str]:
    """Convert image bytes to png/jpeg/webp when requested and Pillow is available."""
    fmt = str(output_format or "").strip().lower()
    if fmt == "jpg":
        fmt = "jpeg"
    if not fmt:
        return image_bytes, _detect_image_mime_type(image_bytes)
    if fmt not in {"png", "jpeg", "webp"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported output_format: {output_format}. Allowed: png, jpeg, webp",
        )
    target_mime = f"image/{fmt}"
    current_mime = _detect_image_mime_type(image_bytes)
    if current_mime == target_mime:
        return image_bytes, target_mime
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(image_bytes)) as img:
            out_buf = io.BytesIO()
            if fmt == "jpeg":
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                img.save(out_buf, format="JPEG", quality=92)
            elif fmt == "webp":
                img.save(out_buf, format="WEBP", quality=92)
            else:
                img.save(out_buf, format="PNG")
            return out_buf.getvalue(), target_mime
    except ImportError:
        debug_logger.log_warning(
            f"[IMAGE_FORMAT] Pillow not installed; returning original {current_mime} instead of {target_mime}"
        )
        return image_bytes, current_mime
    except Exception as exc:
        debug_logger.log_warning(
            f"[IMAGE_FORMAT] Failed to convert image to {fmt}: {exc}"
        )
        return image_bytes, current_mime


@router.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """OpenAI-compatible unified generation endpoint."""
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_openai_drain_response(drain_err)
    try:
        deprecated = _deprecated_model_response(request.model, gemini=False)
        if deprecated:
            return deprecated
        normalized = await _normalize_openai_request(request)
        if normalized.model != request.model:
            deprecated = _deprecated_model_response(normalized.model, gemini=False)
            if deprecated:
                return deprecated
        audio_msg = (
            _get_audio_model_error(normalized.model)
            or _get_audio_model_error(request.model)
        )
        if audio_msg:
            raise HTTPException(status_code=400, detail=audio_msg)
        if not normalized.prompt and not _allow_empty_prompt(normalized):
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")

        request_base_url = _get_request_base_url(raw_request)

        def _release_chat_inputs() -> None:
            _release_large_openai_request_media(request)
            _release_raw_request_body(raw_request)

        if request.stream:
            _release_chat_inputs()
            return await _build_tracked_sse_response(
                _iterate_openai_stream(
                    normalized, request_base_url, raw_request=raw_request
                ),
                label="openai_sse_stream",
                gemini=False,
            )

        async def _execute_non_stream() -> JSONResponse:
            try:
                raw_result = await _collect_non_stream_result(
                    normalized.model,
                    normalized.prompt,
                    normalized.images,
                    base_url_override=request_base_url,
                    video_media_id=normalized.video_media_id,
                    source_videos=normalized.source_videos,
                    thinking_level=normalized.thinking_level,
                    segment_edits=normalized.segment_edits,
                    aspect_ratio_override=normalized.aspect_ratio_override,
                    count=normalized.count,
                    image_count=normalized.image_count,
                    seed=normalized.seed,
                    video_bytes=normalized.video_bytes,
                    video_mime_type=normalized.video_mime_type,
                    video_duration_seconds=normalized.video_duration_seconds,
                    requested_model=normalized.requested_model,
                    project_id_override=normalized.project_id,
                    project_name_override=normalized.project_name,
                    character_ids=normalized.character_ids,
                    reference_audio_ids=normalized.reference_audio_ids,
                    raw_request=raw_request,
                )
            finally:
                _release_normalized_binary_inputs(normalized)
            payload = _parse_handler_result(raw_result)
            _expand_image_choices(payload, normalized)
            if isinstance(payload, dict) and "error" not in payload and payload.get("id"):
                _record_generation_result_cache(str(payload["id"]), payload)
            return _build_openai_json_response(payload)

        return await _run_with_idempotency(
            "chat",
            raw_request,
            _execute_non_stream,
            request_payload_factory=lambda: request.model_dump(exclude_none=True),
            on_payload_hashed=_release_chat_inputs,
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))




@router.post("/v1beta/models/{model}:generateContent")
@router.post("/models/{model}:generateContent")
async def generate_content(
    model: str,
    request: GeminiGenerateContentRequest,
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Gemini official generateContent endpoint."""
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_gemini_drain_response(drain_err)
    try:
        deprecated = _deprecated_model_response(model, gemini=True)
        if deprecated:
            return deprecated
        normalized = await _normalize_gemini_request(model, request)
        if normalized.model != model:
            deprecated = _deprecated_model_response(normalized.model, gemini=True)
            if deprecated:
                return deprecated
        audio_msg = (
            _get_audio_model_error(normalized.model)
            or _get_audio_model_error(model)
        )
        if audio_msg:
            raise HTTPException(status_code=400, detail=audio_msg)
        if not normalized.prompt and not _allow_empty_prompt(normalized):
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")

        request_base_url = _get_request_base_url(raw_request)

        def _release_gemini_inputs() -> None:
            _release_large_gemini_request_media(request)
            _release_raw_request_body(raw_request)

        async def _execute_gemini() -> JSONResponse:
            try:
                raw_result = await _collect_non_stream_result(
                    normalized.model,
                    normalized.prompt,
                    normalized.images,
                    base_url_override=request_base_url,
                    video_media_id=normalized.video_media_id,
                    source_videos=normalized.source_videos,
                    thinking_level=normalized.thinking_level,
                    segment_edits=normalized.segment_edits,
                    aspect_ratio_override=normalized.aspect_ratio_override,
                    count=normalized.count,
                    image_count=normalized.image_count,
                    seed=normalized.seed,
                    video_bytes=normalized.video_bytes,
                    video_mime_type=normalized.video_mime_type,
                    video_duration_seconds=normalized.video_duration_seconds,
                    requested_model=normalized.requested_model,
                    project_id_override=normalized.project_id,
                    project_name_override=normalized.project_name,
                    character_ids=normalized.character_ids,
                    reference_audio_ids=normalized.reference_audio_ids,
                    raw_request=raw_request,
                )
            finally:
                _release_normalized_binary_inputs(normalized)
            payload = _enrich_payload_with_direct_url(
                _parse_handler_result(raw_result)
            )
            if "error" in payload:
                return _build_gemini_error_response_from_handler(payload)

            _expand_image_choices(payload, normalized)
            return JSONResponse(
                content=await _build_gemini_success_payload(payload, normalized.model)
            )

        return await _run_with_idempotency(
            "gemini_gen",
            raw_request,
            _execute_gemini,
            request_payload_factory=lambda: {
                "model": model,
                **request.model_dump(exclude_none=True),
            },
            on_payload_hashed=_release_gemini_inputs,
        )

    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_gemini_error_payload(exc.status_code, str(exc.detail)),
        )
    except Exception as exc:
        debug_logger.log_ops(
            f"[GEMINI] generate_content unhandled error (model={model}): {type(exc).__name__}: {exc}",
            level="error",
        )
        return JSONResponse(
            status_code=500,
            content=_build_gemini_error_payload(500, str(exc)),
        )


@router.post("/v1beta/models/{model}:streamGenerateContent")
@router.post("/models/{model}:streamGenerateContent")
async def stream_generate_content(
    model: str,
    request: GeminiGenerateContentRequest,
    raw_request: Request,
    alt: Optional[str] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """Gemini official streamGenerateContent endpoint."""
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_gemini_drain_response(drain_err)
    try:
        deprecated = _deprecated_model_response(model, gemini=True)
        if deprecated:
            return deprecated
        normalized = await _normalize_gemini_request(model, request)
        if normalized.model != model:
            deprecated = _deprecated_model_response(normalized.model, gemini=True)
            if deprecated:
                return deprecated
        audio_msg = (
            _get_audio_model_error(normalized.model)
            or _get_audio_model_error(model)
        )
        if audio_msg:
            raise HTTPException(status_code=400, detail=audio_msg)
        if not normalized.prompt and not _allow_empty_prompt(normalized):
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")

        request_base_url = _get_request_base_url(raw_request)
        _release_large_gemini_request_media(request)
        _release_raw_request_body(raw_request)

        return await _build_tracked_sse_response(
            _iterate_gemini_stream(
                normalized,
                normalized.model,
                request_base_url,
                raw_request=raw_request,
            ),
            label="gemini_sse_stream",
            gemini=True,
        )
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_gemini_error_payload(exc.status_code, str(exc.detail)),
        )
    except Exception as exc:
        debug_logger.log_ops(
            f"[GEMINI] stream_generate_content unhandled error (model={model}): {type(exc).__name__}: {exc}",
            level="error",
        )
        return JSONResponse(
            status_code=500,
            content=_build_gemini_error_payload(500, str(exc)),
        )



class FlowProjectCreateRequest(BaseModel):
    name: str
    token_id: Optional[int] = None
    reuse_if_exists: bool = True



@router.get("/v1/flow/projects")
async def list_flow_projects(
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """List Flow projects available for generation."""
    handler = _ensure_generation_handler()
    projects = await handler.token_manager.list_token_projects(token_id=token_id)
    return {"count": len(projects), "projects": projects}



@router.post("/v1/flow/projects")
async def create_flow_project(
    request: FlowProjectCreateRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Create a named Flow project (or reuse an existing one with the same name)."""
    name = str(request.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Project name cannot be empty")
    handler = _ensure_generation_handler()
    token_id = request.token_id
    if token_id is None:
        existing = None
        if request.reuse_if_exists:
            try:
                existing = await handler.token_manager.find_generation_project(None, name)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        token = await handler.load_balancer.select_token(
            for_image_generation=True,
            required_token_id=existing.token_id if existing else None,
        )
        if not token:
            raise HTTPException(status_code=503, detail="No active Flow tokens available")
        token_id = token.id
    else:
        token = await handler.token_manager.get_token(token_id)
        if token is None:
            raise HTTPException(status_code=404, detail="Flow account not found")
        if not token.is_active:
            raise HTTPException(status_code=409, detail="Flow account is inactive")
    project_id, project_name, created = await handler.token_manager.resolve_or_create_project(
        token_id,
        project_name=name,
        reuse_if_exists=request.reuse_if_exists,
    )
    return {
        "project_id": project_id,
        "project_name": project_name,
        "token_id": token_id,
        "created": created,
    }



@router.websocket("/captcha_ws")
async def captcha_websocket_endpoint(websocket: WebSocket):
    from ..core.logger import debug_logger

    api_key = (
        websocket.query_params.get("key")
        or websocket.query_params.get("api_key")
        or websocket.headers.get("x-goog-api-key")
        or ""
    ).strip()
    authorization = (websocket.headers.get("authorization") or "").strip()
    if authorization.lower().startswith("bearer "):
        api_key = authorization[7:].strip()

    if not api_key or not AuthManager.verify_api_key(api_key):
        await websocket.close(code=1008)
        return

    service = await ExtensionCaptchaService.get_instance()
    await service.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            await service.handle_message(websocket, data)
    except WebSocketDisconnect:
        service.disconnect(websocket)
    except Exception as e:
        debug_logger.log_error(f"WebSocket error: {e}")
        service.disconnect(websocket)


# ========== Mount & Re-Export Modularized Homelab Route Suites ==========

from .homelab_images_routes import (
    OpenAIImageGenerationRequest,
    _ASPECT_NAME_TO_IMAGE_ENUM,
    _OPENAI_IMAGE_MODEL_ALIASES,
    _OPENAI_IMAGE_SIZE_TO_RATIO,
    _execute_openai_images_request,
    _normalize_image_aspect_ratio_enum,
    _read_upload_image_bytes,
    _resolve_openai_images_model_and_ratio,
    create_image_edit,
    create_image_generation,
    router as _homelab_images_routes_router,
)

from .homelab_flow_tools_routes import (
    AUDIO_TRANSCODE_FORMATS,
    AudioSpeechRequest,
    FLOW_RPC_INVALID_ARGUMENT_CODE_RE,
    FLOW_RPC_NOT_FOUND_CODE_RE,
    FLOW_RPC_PERMISSION_DENIED_CODE_RE,
    FlowCropRequest,
    FlowMediaDeleteRequest,
    FlowMediaToolRequest,
    FlowProjectRenameRequest,
    FlowSvgGenerateRequest,
    FlowUpsampleRequest,
    FlowVideoEditRequest,
    FlowVideoUpsampleRequest,
    TTS_MODEL_KEY_MAP,
    _compute_segment_pixel_box,
    _download_tool_image_bytes,
    _execute_flow_image_tool_with_retry,
    _finalize_direct_flow_call,
    _get_media_uploads_dir,
    _is_retryable_flow_tool_error,
    _load_flow_tool_image_bytes,
    _load_flow_tool_video_bytes,
    _maybe_transcode_audio_bytes,
    _normalize_flow_video_aspect_ratio,
    _normalize_flow_video_media_id,
    _normalize_tool_aspect_ratio,
    _prepare_flow_image_tool_context,
    _raise_flow_image_tool_error,
    _record_flow_tool_request_log,
    _resolve_ref_upload_bytes,
    _resolve_tool_base_url,
    _select_flow_control_context,
    _select_flow_video_tool_context,
    _sniff_image_dimensions,
    _sniff_image_mime,
    _translate_flow_image_tool_error,
    create_audio_speech,
    flow_archive_media_batch,
    flow_crop_image,
    flow_decompose_image_layers,
    flow_delete_media_batch,
    flow_delete_project,
    flow_delete_single_media,
    flow_edit_video,
    flow_generate_svg,
    flow_get_media,
    flow_get_svg,
    flow_list_project_media,
    flow_rename_project,
    flow_restore_media_batch,
    flow_segment_image,
    flow_upsample_image,
    flow_upsample_video,
    head_media_ref,
    _store_media_ref_bytes,
    upload_media_ref,
    router as _homelab_flow_tools_routes_router,
)

from .homelab_media_routes import (
    OpenAIVideoRemixRequest,
    _OPENAI_VIDEO_STATUS_MAP,
    _extract_openai_video_aspect_ratio_override,
    _parse_http_byte_range,
    _resolve_openai_video_job_model,
    _run_openai_video_job,
    _serialize_openai_video_job,
    create_openai_video,
    delete_openai_video,
    get_generation_result,
    get_openai_video,
    get_openai_video_content,
    get_usage_summary,
    list_openai_videos,
    predict_imagen,
    remix_openai_video,
    router as _homelab_media_routes_router,
)

from .homelab_mcp_routes import (
    _MCP_PROTOCOL_VERSION,
    _MCP_TOOLS,
    _build_flow_capabilities_snapshot,
    _dispatch_mcp_tool,
    _mcp_jsonrpc_error,
    _mcp_jsonrpc_result,
    _mcp_tool_content,
    _mcp_tool_error,
    _validate_mcp_tool_arguments,
    get_flow_capabilities,
    mcp_streamable_http_endpoint,
    router as _homelab_mcp_routes_router,
)

router.include_router(_homelab_images_routes_router)
router.include_router(_homelab_flow_tools_routes_router)
router.include_router(_homelab_media_routes_router)
router.include_router(_homelab_mcp_routes_router)
