"""API routes for OpenAI-compatible and Gemini generateContent endpoints."""

from collections import OrderedDict
from contextlib import aclosing, asynccontextmanager
import contextvars
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import io
from pathlib import Path
from typing import Any, Dict, List, Optional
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

from curl_cffi.requests import AsyncSession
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

# SSE keepalive heartbeat interval (seconds)
SSE_KEEPALIVE_INTERVAL_SECONDS = 15.0

# Non-streaming client disconnect poll interval (seconds)
NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS = 1.0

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


def _get_shared_media_session() -> AsyncSession:
    global _SHARED_MEDIA_SESSION, _SHARED_MEDIA_SESSION_LOOP
    loop = asyncio.get_running_loop()
    if _SHARED_MEDIA_SESSION is None or _SHARED_MEDIA_SESSION_LOOP is not loop:
        _SHARED_MEDIA_SESSION = AsyncSession()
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
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def _validate_remote_media_url(url: str) -> None:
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
        if _is_disallowed_remote_ip(host):
            raise HTTPException(
                status_code=400,
                detail="Refusing to fetch media from private or loopback IP",
            )
        return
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
    for info in addrinfos:
        resolved_ip = info[4][0]
        if _is_disallowed_remote_ip(resolved_ip):
            raise HTTPException(
                status_code=400,
                detail="Refusing to fetch media from private or loopback network",
            )


async def _read_local_tmp_cache_bytes(
    url: str,
    *,
    max_bytes: Optional[int] = None,
) -> Optional[bytes]:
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
        return
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            res = close()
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
    """Fetch a remote media URL with redirects disabled and SSRF validation on every hop."""
    current_url = str(url or "").strip()
    req_kwargs = dict(request_kwargs)
    req_kwargs["allow_redirects"] = False
    req_method = str(method or "GET").upper()
    hop_limit = max(0, int(max_redirects))

    for hop in range(hop_limit + 1):
        await _validate_remote_media_url(current_url)
        if req_method == "HEAD":
            head_fn = getattr(session, "head", None)
            if callable(head_fn):
                resp = await head_fn(current_url, **req_kwargs)
            else:
                resp = await session.request("HEAD", current_url, **req_kwargs)
        elif req_method == "GET":
            resp = await session.get(current_url, **req_kwargs)
        else:
            resp = await session.request(req_method, current_url, **req_kwargs)

        status_code = int(getattr(resp, "status_code", 0) or 0)
        if status_code not in _REDIRECT_STATUS_CODES:
            return resp

        location = _get_header_case_insensitive(
            getattr(resp, "headers", None), "location"
        )
        await _close_http_response_quietly(resp)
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
    """Read media bytes from local /tmp cache or a validated remote URL."""
    cleaned = str(url or "").strip()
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

    try:
        session = _get_shared_media_session()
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
                "Connection": "keep-alive",
                "Referer": "https://flow.google.com/",
            },
            impersonate="chrome120",
            verify=True,
            stream=True if max_bytes is not None else False,
        )
        if response.status_code != 200:
            if hasattr(response, "aclose"):
                await response.aclose()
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
                        if hasattr(response, "aclose"):
                            await response.aclose()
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
                    if hasattr(response, "aclose"):
                        await response.aclose()
                data = b"".join(chunks)
                return data or None
        data = bytes(getattr(response, "content", b"") or b"")
        if max_bytes is not None and len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Remote media exceeds maximum allowed size of {max_bytes} bytes",
            )
        return data or None
    except HTTPException:
        raise
    except Exception as exc:
        debug_logger.log_error(f"[CONTEXT] 图片下载异常: {str(exc)}")

    return None


async def _load_image_bytes_from_uri(uri: str) -> bytes:
    if not uri:
        raise HTTPException(status_code=400, detail="Image URI cannot be empty")

    if uri.startswith("data:image"):
        _, image_bytes = _decode_data_url(uri, max_bytes=MAX_IMAGE_UPLOAD_BYTES)
        return image_bytes

    if uri.startswith("http://") or uri.startswith("https://") or "/tmp/" in uri:
        image_bytes = await retrieve_image_data(uri, max_bytes=MAX_IMAGE_UPLOAD_BYTES)
        if image_bytes:
            return image_bytes
        raise HTTPException(status_code=400, detail=f"Failed to load image from {uri}")

    raise HTTPException(status_code=400, detail=f"Unsupported image URI: {uri}")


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
                if not image_url.startswith("http") and "/tmp/" not in image_url:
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
                images.append(base64.b64decode(part.inlineData.data))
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
        try:
            video = base64.b64decode(data.data, validate=True)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="源视频的 Base64 编码无效。") from exc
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
            count=extras["image_count"] if extras.get("image_count") is not None else count,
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
            normalized.count = extras["image_count"]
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
        count=extras["image_count"] if extras.get("image_count") is not None else count,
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
        poll_interval = float(NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS)
        if poll_interval <= 0:
            poll_interval = 1.0

        async def _consume() -> Optional[str]:
            last_chunk: Optional[str] = None
            try:
                async for chunk in gen:
                    last_chunk = chunk
            finally:
                aclose = getattr(gen, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except Exception:
                        pass
            return last_chunk

        consumer: asyncio.Task = asyncio.create_task(_consume())
        try:
            while not consumer.done():
                done, _ = await asyncio.wait({consumer}, timeout=poll_interval)
                if done:
                    break
                if await _is_request_disconnected(raw_request):
                    consumer.cancel()
                    try:
                        await consumer
                    except (asyncio.CancelledError, Exception):
                        pass
                    raise HTTPException(
                        status_code=499, detail="Client disconnected"
                    )
            result = consumer.result()
        finally:
            if not consumer.done():
                consumer.cancel()
                try:
                    await consumer
                except (asyncio.CancelledError, Exception):
                    pass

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
):
    """Iterate an async generator while emitting SSE keepalives and respecting client disconnects."""
    interval = (
        float(keepalive_interval)
        if keepalive_interval is not None
        else float(SSE_KEEPALIVE_INTERVAL_SECONDS)
    )
    if interval <= 0:
        interval = 15.0

    gen_ctx = contextvars.copy_context()

    def _create_ctx_task(coro) -> asyncio.Task:
        try:
            return asyncio.create_task(coro, context=gen_ctx)
        except TypeError:
            return asyncio.create_task(coro)

    pending: Optional[asyncio.Task] = None
    try:
        while True:
            if raw_request is not None:
                try:
                    if await raw_request.is_disconnected():
                        return
                except Exception:
                    pass
            pending = _create_ctx_task(gen.__anext__())
            while not pending.done():
                done, _ = await asyncio.wait({pending}, timeout=interval)
                if done:
                    break
                if raw_request is not None:
                    try:
                        if await raw_request.is_disconnected():
                            pending.cancel()
                            try:
                                await pending
                            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                                pass
                            pending = None
                            return
                    except Exception:
                        pass
                yield (True, ": keepalive\n\n")
            try:
                item = pending.result()
            except StopAsyncIteration:
                pending = None
                return
            pending = None
            yield (False, item)
    finally:
        if pending is not None:
            if not pending.done():
                pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass
        aclose = getattr(gen, "aclose", None)
        if callable(aclose):
            try:
                await _create_ctx_task(aclose())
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

    disconnected = False
    async with aclosing(_iter_with_keepalive(gen, raw_request=raw_request)) as keepalive_stream:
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
        else:
            if raw_request is not None:
                try:
                    disconnected = bool(await raw_request.is_disconnected())
                except Exception:
                    disconnected = False

    if not disconnected:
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


async def _run_with_idempotency(
    scope: str,
    raw_request: Optional[Request],
    executor,
    *,
    request_payload: Any = None,
) -> JSONResponse:
    """Execute a JSON endpoint with SQLite-backed Idempotency-Key / X-Flow-Request-ID deduplication,
    payload-hash conflict detection (409 Conflict), and in-flight coalescing."""
    idem_key = _get_idempotency_key(raw_request)
    if not idem_key:
        resp = await executor()
        return resp

    cache_key = f"{scope}:{idem_key}"
    request_hash = await _compute_idempotency_request_hash(
        scope, request_payload, raw_request
    )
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

        if request.stream:
            return StreamingResponse(
                _iterate_openai_stream(
                    normalized, request_base_url, raw_request=raw_request
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        async def _execute_non_stream() -> JSONResponse:
            payload = _parse_handler_result(
                await _collect_non_stream_result(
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
            )
            _expand_image_choices(payload, normalized)
            if isinstance(payload, dict) and "error" not in payload and payload.get("id"):
                _record_generation_result_cache(str(payload["id"]), payload)
            return _build_openai_json_response(payload)

        return await _run_with_idempotency(
            "chat",
            raw_request,
            _execute_non_stream,
            request_payload=request.model_dump(exclude_none=True),
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class OpenAIImageGenerationRequest(BaseModel):
    prompt: str
    model: str = "nano-banana-3"
    n: int = 1
    size: Optional[str] = None
    quality: Optional[str] = None
    response_format: Optional[str] = "url"
    output_format: Optional[str] = None
    thinking_level: Optional[str] = None
    aspect_ratio: Optional[str] = None
    seed: Optional[int] = None
    project_id: Optional[str] = None
    project_name: Optional[str] = None


_OPENAI_IMAGE_MODEL_ALIASES: Dict[str, str] = {
    "dall-e-2": "nano-banana-3",
    "dall-e-3": "nano-banana-3",
    "gpt-image-1": "nano-banana-3",
    "gpt-image-1.5": "nano-banana-3",
    "imagen-3.0-generate-002": "nano-banana-3",
    "imagen-4.0-generate-001": "nano-banana-3",
}

_ASPECT_NAME_TO_IMAGE_ENUM: Dict[str, str] = {
    "square": "IMAGE_ASPECT_RATIO_SQUARE",
    "portrait": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "landscape": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    "three-four": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
    "four-three": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
    "two-three": "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE",
    "three-two": "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO",
    "four-five": "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE",
    "five-four": "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR",
    "ultrawide": "IMAGE_ASPECT_RATIO_ULTRAWIDE",
    "one-four": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_FOUR",
    "four-one": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_ONE",
    "one-eight": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_EIGHT",
    "eight-one": "IMAGE_ASPECT_RATIO_LANDSCAPE_EIGHT_ONE",
}

_OPENAI_IMAGE_SIZE_TO_RATIO: Dict[str, str] = {
    "1024x1024": "IMAGE_ASPECT_RATIO_SQUARE",
    "512x512": "IMAGE_ASPECT_RATIO_SQUARE",
    "256x256": "IMAGE_ASPECT_RATIO_SQUARE",
    "2048x2048": "IMAGE_ASPECT_RATIO_SQUARE",
    "4096x4096": "IMAGE_ASPECT_RATIO_SQUARE",
    "1:1": "IMAGE_ASPECT_RATIO_SQUARE",
    "square": "IMAGE_ASPECT_RATIO_SQUARE",
    "1792x1024": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    "1536x1024": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    "1920x1080": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    "16:9": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    "landscape": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    "1024x1792": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "1024x1536": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "1080x1920": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "9:16": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "portrait": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "1024x768": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
    "4:3": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
    "four-three": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
    "768x1024": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
    "3:4": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
    "three-four": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
    "832x1248": "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE",
    "2:3": "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE",
    "two-three": "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE",
    "1248x832": "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO",
    "3:2": "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO",
    "three-two": "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO",
    "896x1152": "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE",
    "4:5": "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE",
    "four-five": "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE",
    "1152x896": "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR",
    "5:4": "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR",
    "five-four": "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR",
    "2560x1080": "IMAGE_ASPECT_RATIO_ULTRAWIDE",
    "21:9": "IMAGE_ASPECT_RATIO_ULTRAWIDE",
    "ultrawide": "IMAGE_ASPECT_RATIO_ULTRAWIDE",
    "1:4": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_FOUR",
    "one-four": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_FOUR",
    "4:1": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_ONE",
    "four-one": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_ONE",
    "1:8": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_EIGHT",
    "one-eight": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_EIGHT",
    "8:1": "IMAGE_ASPECT_RATIO_LANDSCAPE_EIGHT_ONE",
    "eight-one": "IMAGE_ASPECT_RATIO_LANDSCAPE_EIGHT_ONE",
}


def _normalize_image_aspect_ratio_enum(raw: Optional[str]) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    upper = text.upper()
    if upper.startswith("IMAGE_ASPECT_RATIO_"):
        return upper
    lower = text.lower()
    if lower in _OPENAI_IMAGE_SIZE_TO_RATIO:
        return _OPENAI_IMAGE_SIZE_TO_RATIO[lower]
    mapped = ASPECT_RATIO_MAP.get(text) or ASPECT_RATIO_MAP.get(lower)
    if mapped and mapped in _ASPECT_NAME_TO_IMAGE_ENUM:
        return _ASPECT_NAME_TO_IMAGE_ENUM[mapped]
    return None


def _resolve_openai_images_model_and_ratio(
    request: OpenAIImageGenerationRequest,
) -> tuple[str, Optional[str]]:
    raw_model = str(request.model or "nano-banana-3").strip()
    aliased_model = _OPENAI_IMAGE_MODEL_ALIASES.get(raw_model.lower(), raw_model)
    resolved = resolve_model_name(aliased_model, model_config=MODEL_CONFIG)
    if resolved not in MODEL_CONFIG:
        # Try common image suffixes when caller sends a family base name like "nano-banana-3"
        for candidate in (
            f"{resolved}-square",
            f"{resolved}-landscape",
        ):
            if candidate in MODEL_CONFIG:
                resolved = candidate
                break

    if resolved not in MODEL_CONFIG or MODEL_CONFIG[resolved].get("type") != "image":
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image model: {raw_model}",
        )

    size_key = str(request.size or "").strip().lower()
    quality_key = str(request.quality or "").strip().lower()
    aspect_ratio_override = (
        _normalize_image_aspect_ratio_enum(request.aspect_ratio)
        or _normalize_image_aspect_ratio_enum(size_key)
    )

    # Upgrade to -2k / -4k / -8k model variant if explicitly requested via quality or size
    want_suffix = None
    if (
        quality_key in {"8k", "8k_ultra", "max"}
        or "8192" in size_key
        or "7680" in size_key
        or size_key == "8k"
    ):
        want_suffix = "-8k"
    elif quality_key in {"4k", "ultra"} or "4096" in size_key or size_key == "4k":
        want_suffix = "-4k"
    elif quality_key in {"hd", "high", "2k"} or "2048" in size_key or size_key == "2k":
        want_suffix = "-2k"
    if want_suffix and not resolved.endswith(("-2k", "-4k", "-8k")):
        upgraded = f"{resolved}{want_suffix}"
        if upgraded in MODEL_CONFIG:
            resolved = upgraded

    return resolved, aspect_ratio_override


async def _execute_openai_images_request(
    *,
    raw_model: str,
    prompt: str,
    images: List[bytes],
    n: int,
    size: Optional[str],
    quality: Optional[str],
    response_format: Optional[str],
    thinking_level: Optional[str],
    aspect_ratio_explicit: Optional[str],
    raw_request: Request,
    seed: Optional[int] = None,
    output_format: Optional[str] = None,
    project_id: Optional[str] = None,
    project_name: Optional[str] = None,
    segment_edits: Optional[List[Any]] = None,
):
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_openai_drain_response(drain_err)

    cleaned_prompt = str(prompt or "").strip()
    if not cleaned_prompt and not (segment_edits and images):
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    if output_format is not None and str(output_format).strip():
        norm_out = str(output_format).strip().lower()
        if norm_out == "jpg":
            norm_out = "jpeg"
        if norm_out not in {"png", "jpeg", "webp"}:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported output_format: {output_format}",
            )
        output_format = norm_out
    else:
        output_format = None

    proxy_req = OpenAIImageGenerationRequest(
        model=raw_model or "nano-banana-3",
        prompt=cleaned_prompt,
        n=n,
        size=size,
        quality=quality,
        response_format=response_format,
        output_format=output_format,
        thinking_level=thinking_level,
        aspect_ratio=aspect_ratio_explicit,
        seed=seed,
        project_id=project_id,
        project_name=project_name,
    )
    model, aspect_ratio_override = _resolve_openai_images_model_and_ratio(proxy_req)
    if aspect_ratio_explicit:
        norm_enum = _normalize_image_aspect_ratio_enum(aspect_ratio_explicit)
        if norm_enum:
            aspect_ratio_override = norm_enum

    deprecated_msg = _get_deprecated_model_error(model) or _get_deprecated_model_error(
        proxy_req.model
    )
    if deprecated_msg:
        return JSONResponse(
            status_code=410,
            content={
                "error": {
                    "message": deprecated_msg,
                    "type": "invalid_request_error",
                    "code": "model_deprecated",
                }
            },
        )
    model_cfg = MODEL_CONFIG.get(model)
    if not model_cfg or model_cfg.get("type") != "image":
        raise HTTPException(
            status_code=400,
            detail=f"Model '{proxy_req.model}' is not a supported image generation model",
        )

    resp_fmt = str(response_format or "url").strip().lower()
    if resp_fmt not in {"url", "b64_json"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format: {response_format}",
        )

    total_count = max(1, min(int(n or 1), 10))
    request_base_url = _get_request_base_url(raw_request)
    items: List[Dict[str, Any]] = []
    remaining = total_count
    batch_offset = 0

    while remaining > 0:
        batch_size = min(remaining, 4)
        batch_seed = (seed + batch_offset) if seed is not None else None
        collect_kwargs: Dict[str, Any] = {
            "base_url_override": request_base_url,
            "thinking_level": thinking_level,
            "aspect_ratio_override": aspect_ratio_override,
            "count": batch_size,
            "seed": batch_seed,
        }
        if segment_edits is not None:
            collect_kwargs["segment_edits"] = segment_edits
        if raw_model:
            collect_kwargs["requested_model"] = raw_model
        if project_id:
            collect_kwargs["project_id_override"] = project_id
        if project_name:
            collect_kwargs["project_name_override"] = project_name
        if raw_request is not None:
            collect_kwargs["raw_request"] = raw_request
        payload = _parse_handler_result(
            await _collect_non_stream_result(
                model,
                cleaned_prompt,
                images,
                **collect_kwargs,
            )
        )
        if "error" in payload:
            if items:
                break
            return _build_openai_json_response(payload)

        batch_urls = _extract_urls_from_openai_payload(payload)
        if not batch_urls:
            if items:
                break
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Image generation succeeded without an output URL",
                        "type": "server_error",
                    }
                },
            )

        for image_url in batch_urls[:remaining]:
            if resp_fmt == "b64_json":
                if image_url.startswith("data:image"):
                    match = DATA_URL_RE.match(image_url)
                    raw_b64 = match.group("data") if match else ""
                    if output_format and raw_b64:
                        decoded = _decode_base64_payload(
                            raw_b64, max_bytes=MAX_IMAGE_UPLOAD_BYTES, label="image"
                        )
                        converted, _ = _convert_image_output_format(
                            decoded, output_format
                        )
                        b64_str = base64.b64encode(converted).decode("ascii")
                    else:
                        b64_str = raw_b64
                else:
                    img_bytes = (
                        await _read_local_tmp_cache_bytes(image_url)
                        if "/tmp/" in image_url
                        else None
                    )
                    if not img_bytes:
                        img_bytes = await retrieve_image_data(image_url)
                    if not img_bytes:
                        return JSONResponse(
                            status_code=502,
                            content={
                                "error": {
                                    "message": "Failed to fetch generated image bytes for b64_json",
                                    "type": "server_error",
                                }
                            },
                        )
                    if output_format:
                        img_bytes, _ = _convert_image_output_format(
                            img_bytes, output_format
                        )
                    b64_str = base64.b64encode(img_bytes).decode("ascii")
                item_obj: Dict[str, Any] = {
                    "b64_json": b64_str,
                    "revised_prompt": cleaned_prompt,
                }
                if output_format:
                    item_obj["output_format"] = output_format
                items.append(item_obj)
            else:
                items.append({"url": image_url, "revised_prompt": cleaned_prompt})

        got_count = min(len(batch_urls), remaining)
        remaining -= got_count
        batch_offset += got_count
        if got_count == 0:
            break

    body: Dict[str, Any] = {
        "created": int(time.time()),
        "data": items,
    }
    if output_format:
        body["output_format"] = output_format
    resp = JSONResponse(content=body)
    if len(items) < total_count:
        setattr(resp, "_skip_idempotency_cache", True)
    return resp


@router.post("/v1/images/generations")
async def create_image_generation(
    request: OpenAIImageGenerationRequest,
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Standard OpenAI Images API (/v1/images/generations) backed by Flow2API image pipeline."""
    async def _exec() -> JSONResponse:
        return await _execute_openai_images_request(
            raw_model=request.model,
            prompt=request.prompt,
            images=[],
            n=request.n,
            size=request.size,
            quality=request.quality,
            response_format=request.response_format,
            thinking_level=request.thinking_level,
            aspect_ratio_explicit=request.aspect_ratio,
            raw_request=raw_request,
            seed=request.seed,
            output_format=request.output_format,
            project_id=request.project_id,
            project_name=request.project_name,
        )

    return await _run_with_idempotency(
        "images_gen",
        raw_request,
        _exec,
        request_payload=request.model_dump(exclude_none=True),
    )


async def _read_upload_image_bytes(upload_obj: Any, *, field_name: str) -> bytes:
    if isinstance(upload_obj, str):
        return await _load_flow_tool_image_bytes(upload_obj)
    read_fn = getattr(upload_obj, "read", None)
    if callable(read_fn):
        data = await read_fn(MAX_IMAGE_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(
                status_code=400, detail=f"{field_name} file cannot be empty"
            )
        if len(data) > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{field_name} exceeds maximum allowed size of {MAX_IMAGE_UPLOAD_BYTES} bytes",
            )
        return bytes(data)
    raise HTTPException(
        status_code=400, detail=f"Unsupported {field_name} payload format"
    )


@router.post("/v1/images/edits")
async def create_image_edit(
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Standard OpenAI Images Edit API (/v1/images/edits) supporting multipart/form-data and JSON."""
    content_type = str(raw_request.headers.get("content-type") or "").lower()
    raw_images: List[bytes] = []
    mask_bytes: Optional[bytes] = None
    prompt = ""
    raw_model = "nano-banana-3"
    n = 1
    size: Optional[str] = None
    quality: Optional[str] = None
    response_format: Optional[str] = "url"
    output_format: Optional[str] = None
    thinking_level: Optional[str] = None
    aspect_ratio_explicit: Optional[str] = None
    seed: Optional[int] = None
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    segment_edits: Optional[List[Any]] = None

    if "application/json" in content_type:
        try:
            body = await raw_request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        prompt = str(body.get("prompt") or "").strip()
        raw_model = str(body.get("model") or "nano-banana-3").strip()
        try:
            n = int(body.get("n") or 1)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid parameter 'n'")
        size = body.get("size")
        quality = body.get("quality")
        response_format = body.get("response_format") or "url"
        output_format = body.get("output_format")
        thinking_level = body.get("thinking_level")
        aspect_ratio_explicit = body.get("aspect_ratio") or body.get("aspectRatio")
        if body.get("seed") is not None:
            try:
                seed = int(body["seed"])
            except Exception:
                seed = None
        project_id = body.get("project_id") or body.get("projectId")
        project_name = body.get("project_name") or body.get("projectName")
        raw_segment_edits = (
            body.get("segment_edits")
            if body.get("segment_edits") is not None
            else body.get("segmentEdits")
        )
        if raw_segment_edits is not None:
            if not isinstance(raw_segment_edits, list):
                raise HTTPException(
                    status_code=400,
                    detail="Parameter 'segment_edits' must be a list",
                )
            segment_edits = raw_segment_edits

        img_items: List[Any] = []
        if body.get("images") is not None:
            if isinstance(body["images"], list):
                img_items.extend(body["images"])
            else:
                img_items.append(body["images"])
        if body.get("image") is not None:
            if isinstance(body["image"], list):
                img_items.extend(body["image"])
            else:
                img_items.append(body["image"])
        for item in img_items:
            raw_images.append(await _read_upload_image_bytes(item, field_name="image"))
        if body.get("mask"):
            mask_bytes = await _read_upload_image_bytes(body["mask"], field_name="mask")
    else:
        try:
            form = await raw_request.form()
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Failed to parse multipart form: {exc}"
            ) from exc
        prompt = str(form.get("prompt") or "").strip()
        raw_model = str(form.get("model") or "nano-banana-3").strip()
        raw_n = form.get("n")
        if raw_n is not None and str(raw_n).strip() != "":
            try:
                n = int(str(raw_n).strip())
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid parameter 'n'")
        size = str(form.get("size")).strip() if form.get("size") else None
        quality = str(form.get("quality")).strip() if form.get("quality") else None
        response_format = (
            str(form.get("response_format")).strip()
            if form.get("response_format")
            else "url"
        )
        output_format = (
            str(form.get("output_format")).strip()
            if form.get("output_format")
            else None
        )
        thinking_level = (
            str(form.get("thinking_level")).strip()
            if form.get("thinking_level")
            else None
        )
        aspect_ratio_explicit = (
            str(form.get("aspect_ratio") or form.get("aspectRatio") or "").strip()
            or None
        )
        raw_seed = form.get("seed")
        if raw_seed is not None and str(raw_seed).strip() != "":
            try:
                seed = int(str(raw_seed).strip())
            except Exception:
                seed = None
        project_id = (
            str(form.get("project_id") or form.get("projectId") or "").strip() or None
        )
        project_name = (
            str(form.get("project_name") or form.get("projectName") or "").strip()
            or None
        )
        raw_segment_edits_form = form.get("segment_edits") or form.get("segmentEdits")
        if raw_segment_edits_form is not None and str(raw_segment_edits_form).strip() != "":
            try:
                parsed_seg = json.loads(str(raw_segment_edits_form))
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid JSON in 'segment_edits': {exc}",
                ) from exc
            if not isinstance(parsed_seg, list):
                raise HTTPException(
                    status_code=400,
                    detail="Parameter 'segment_edits' must be a JSON array",
                )
            segment_edits = parsed_seg

        img_entries = list(form.getlist("image")) + list(form.getlist("image[]"))
        for entry in img_entries:
            raw_images.append(await _read_upload_image_bytes(entry, field_name="image"))
        mask_entry = form.get("mask")
        if mask_entry is not None and mask_entry != "":
            mask_bytes = await _read_upload_image_bytes(mask_entry, field_name="mask")

    if not raw_images:
        raise HTTPException(
            status_code=400, detail="At least one source image must be provided"
        )
    if not prompt and not segment_edits:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    if mask_bytes is not None:
        raw_images.append(mask_bytes)
        prompt = (
            f"{prompt}\n\n"
            "[Edit Mask Guidance: Apply the requested edit strictly to the masked/transparent "
            "region indicated by the final reference mask image while preserving all other areas.]"
        )

    idem_payload = {
        "model": raw_model,
        "prompt": prompt,
        "n": n,
        "size": size,
        "quality": quality,
        "response_format": response_format,
        "output_format": output_format,
        "thinking_level": thinking_level,
        "aspect_ratio": aspect_ratio_explicit,
        "seed": seed,
        "project_id": project_id,
        "project_name": project_name,
        "segment_edits": segment_edits,
        "image_hashes": [hashlib.sha256(b).hexdigest() for b in raw_images],
    }

    async def _exec_edit() -> JSONResponse:
        return await _execute_openai_images_request(
            raw_model=raw_model,
            prompt=prompt,
            images=raw_images,
            n=n,
            size=size,
            quality=quality,
            response_format=response_format,
            thinking_level=thinking_level,
            aspect_ratio_explicit=aspect_ratio_explicit,
            raw_request=raw_request,
            seed=seed,
            output_format=output_format,
            project_id=project_id,
            project_name=project_name,
            segment_edits=segment_edits,
        )

    return await _run_with_idempotency(
        "images_edit", raw_request, _exec_edit, request_payload=idem_payload
    )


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

        async def _execute_gemini() -> JSONResponse:
            payload = _enrich_payload_with_direct_url(
                _parse_handler_result(
                    await _collect_non_stream_result(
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
                )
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
            request_payload={
                "model": model,
                **request.model_dump(exclude_none=True),
            },
        )

    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_gemini_error_payload(exc.status_code, str(exc.detail)),
        )
    except Exception as exc:
        debug_logger.log_error(
            f"[GEMINI] generate_content unhandled error (model={model}): {type(exc).__name__}: {exc}"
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

        return StreamingResponse(
            _iterate_gemini_stream(
                normalized,
                normalized.model,
                request_base_url,
                raw_request=raw_request,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_gemini_error_payload(exc.status_code, str(exc.detail)),
        )
    except Exception as exc:
        debug_logger.log_error(
            f"[GEMINI] stream_generate_content unhandled error (model={model}): {type(exc).__name__}: {exc}"
        )
        return JSONResponse(
            status_code=500,
            content=_build_gemini_error_payload(500, str(exc)),
        )


class FlowMediaToolRequest(BaseModel):
    mediaId: Optional[str] = None
    image: Optional[str] = None
    prompt: Optional[str] = None
    aspectRatio: Optional[str] = None


class FlowSvgGenerateRequest(BaseModel):
    prompt: str
    aspectRatio: Optional[str] = None
    mediaId: Optional[str] = None
    image: Optional[str] = None
    referenceMediaIds: Optional[List[str]] = None


class FlowUpsampleRequest(BaseModel):
    mediaId: Optional[str] = None
    image: Optional[str] = None
    resolution: str = "2k"
    aspectRatio: Optional[str] = None


class FlowVideoUpsampleRequest(BaseModel):
    mediaId: str
    resolution: str = "720p"
    aspectRatio: Optional[str] = "16:9"
    modelKey: Optional[str] = None


class AudioSpeechRequest(BaseModel):
    model: str = "gemini-tts"
    input: str
    voice: str = "Kore"
    response_format: str = "wav"
    instructions: Optional[str] = None
    speed: Optional[float] = None


class FlowVideoEditRequest(BaseModel):
    prompt: str
    mediaId: Optional[str] = None
    video: Optional[str] = None
    images: Optional[List[str]] = None
    referenceMediaIds: Optional[List[str]] = None
    aspectRatio: str = "16:9"
    resolution: str = "720p"
    mode: Optional[str] = None
    modelKey: Optional[str] = None
    trimStartSeconds: Optional[float] = None
    trimEndSeconds: Optional[float] = None
    durationSeconds: Optional[float] = None


class FlowMediaDeleteRequest(BaseModel):
    mediaIds: List[str]
    projectId: Optional[str] = None
    tokenId: Optional[int] = None


class FlowProjectCreateRequest(BaseModel):
    name: Optional[str] = None
    title: Optional[str] = None
    token_id: Optional[int] = None
    tokenId: Optional[int] = None
    reuse_if_exists: bool = True


class FlowProjectRenameRequest(BaseModel):
    title: str
    tokenId: Optional[int] = None


TTS_MODEL_KEY_MAP = {
    "gemini-tts": "gemini_v4s_tts_flow",
    "gemini_v4s_tts_flow": "gemini_v4s_tts_flow",
    "tts-1": "gemini_v4s_tts_flow",
    "tts-1-hd": "gemini_v4s_tts_flow",
    "gpt-4o-mini-tts": "gemini_v4s_tts_flow",
}

AUDIO_TRANSCODE_FORMATS = {
    "wav": (["-f", "wav"], "audio/wav"),
    "mp3": (["-f", "mp3"], "audio/mpeg"),
    "opus": (["-c:a", "libopus", "-f", "ogg"], "audio/ogg"),
    "ogg": (["-f", "ogg"], "audio/ogg"),
    "aac": (["-c:a", "aac", "-f", "adts"], "audio/aac"),
    "flac": (["-f", "flac"], "audio/flac"),
    "pcm": (["-f", "s16le", "-acodec", "pcm_s16le"], "audio/pcm"),
}


def _normalize_flow_video_media_id(raw_media_id: Optional[str]) -> str:
    cleaned = str(raw_media_id or "").strip()
    if not cleaned:
        return ""
    for prefix in ("extend://", "edit://"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    extracted = GenerationHandler._extract_video_media_id_from_url(cleaned)
    if extracted:
        return extracted
    if "/" in cleaned:
        cleaned = cleaned.rstrip("/").rsplit("/", 1)[-1]
    return cleaned


def _normalize_flow_video_aspect_ratio(aspect_ratio: Optional[str]) -> str:
    raw = str(aspect_ratio or "16:9").strip().upper()
    if raw in {"9:16", "PORTRAIT", "VIDEO_ASPECT_RATIO_PORTRAIT"} or "PORTRAIT" in raw:
        return "VIDEO_ASPECT_RATIO_PORTRAIT"
    if raw in {"1:1", "SQUARE", "VIDEO_ASPECT_RATIO_SQUARE"} or "SQUARE" in raw:
        return "VIDEO_ASPECT_RATIO_SQUARE"
    return "VIDEO_ASPECT_RATIO_LANDSCAPE"


async def _load_flow_tool_video_bytes(video_str: str) -> tuple[bytes, str, str]:
    cleaned = str(video_str or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="video cannot be empty")
    if cleaned.startswith("data:"):
        mime_type, video_bytes = _decode_data_url(
            cleaned, max_bytes=MAX_VIDEO_UPLOAD_BYTES
        )
        ext = mimetypes.guess_extension(mime_type or "video/mp4") or ".mp4"
        return video_bytes, mime_type or "video/mp4", f"input{ext}"
    if (
        cleaned.startswith("http://")
        or cleaned.startswith("https://")
        or "/tmp/" in cleaned
    ):
        video_bytes = await retrieve_image_data(
            cleaned, max_bytes=MAX_VIDEO_UPLOAD_BYTES
        )
        if not video_bytes:
            raise HTTPException(
                status_code=400, detail=f"Failed to load video from {cleaned}"
            )
        mime_type = _guess_mime_type(cleaned, "video/mp4")
        path_name = urlparse(cleaned).path.rstrip("/").rsplit("/", 1)[-1] or "input.mp4"
        if "." not in path_name:
            ext = mimetypes.guess_extension(mime_type) or ".mp4"
            path_name = f"{path_name}{ext}"
        return video_bytes, mime_type, path_name
    video_bytes = _decode_base64_payload(
        cleaned, max_bytes=MAX_VIDEO_UPLOAD_BYTES, label="video payload"
    )
    return video_bytes, "video/mp4", "input.mp4"


async def _maybe_transcode_audio_bytes(
    audio_bytes: bytes,
    native_format: str,
    native_content_type: str,
    requested_format: str,
) -> tuple[bytes, str]:
    target = str(requested_format or native_format or "wav").strip().lower()
    if not target or target == native_format or target not in AUDIO_TRANSCODE_FORMATS:
        return audio_bytes, native_content_type
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return audio_bytes, native_content_type
    ffmpeg_args, target_mime = AUDIO_TRANSCODE_FORMATS[target]
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            *ffmpeg_args,
            "pipe:1",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(proc.communicate(audio_bytes), timeout=30)
        if proc.returncode == 0 and out:
            return out, target_mime
        debug_logger.log_warning(
            f"[TTS] ffmpeg transcode {native_format}->{target} failed "
            f"(rc={proc.returncode}): {(err or b'').decode('utf-8', 'ignore')[:200]}"
        )
    except Exception as exc:
        debug_logger.log_warning(
            f"[TTS] ffmpeg transcode {native_format}->{target} error: {exc}"
        )
    finally:
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await proc.wait()
            except Exception:
                pass
    return audio_bytes, native_content_type


async def _finalize_direct_flow_call(
    handler: GenerationHandler,
    token: Any,
    *,
    is_video: bool = False,
    model: Optional[str] = None,
    exc: Optional[Exception] = None,
    record_usage: bool = True,
) -> None:
    """Persist rotated cookies, record usage/success, and apply cooldown/quarantine on direct Flow calls."""
    if token is None:
        return
    token_id = getattr(token, "id", None)
    scope = "video" if is_video else "image"
    if hasattr(handler.token_manager, "persist_rotated_cookies"):
        try:
            await handler.token_manager.persist_rotated_cookies(token)
        except Exception as persist_exc:
            debug_logger.log_warning(
                f"[DIRECT_FLOW] persist_rotated_cookies failed for token {token_id}: {persist_exc}"
            )
    if exc is None:
        if record_usage and token_id is not None:
            if hasattr(handler.token_manager, "record_usage"):
                try:
                    await handler.token_manager.record_usage(
                        token_id, is_video=is_video
                    )
                except Exception as usage_exc:
                    debug_logger.log_warning(
                        f"[DIRECT_FLOW] record_usage failed for token {token_id}: {usage_exc}"
                    )
            if hasattr(handler.token_manager, "record_success"):
                try:
                    await handler.token_manager.record_success(token_id)
                except Exception as success_exc:
                    debug_logger.log_warning(
                        f"[DIRECT_FLOW] record_success failed for token {token_id}: {success_exc}"
                    )
            if handler.load_balancer is not None and hasattr(
                handler.load_balancer, "record_generation_success"
            ):
                try:
                    handler.load_balancer.record_generation_success(
                        token_id,
                        scope=scope,
                        model=model,
                    )
                except Exception as lb_exc:
                    debug_logger.log_warning(
                        f"[DIRECT_FLOW] record_generation_success failed for token {token_id}: {lb_exc}"
                    )
        return

    if is_fatal_session_auth_error(exc) and hasattr(
        handler, "_maybe_quarantine_expired_token"
    ):
        try:
            await handler._maybe_quarantine_expired_token(token, exc)
        except Exception as quarantine_exc:
            debug_logger.log_warning(
                f"[DIRECT_FLOW] _maybe_quarantine_expired_token failed for token {token_id}: {quarantine_exc}"
            )
    if token_id is not None and handler.load_balancer is not None:
        try:
            if GenerationHandler._is_quota_exhausted_error(exc):
                handler.load_balancer.mark_quota_cooldown(
                    token_id,
                    scope,
                    model=model,
                )
            elif GenerationHandler._is_unusual_activity_error(exc):
                handler.load_balancer.mark_risk_cooldown(token_id, scope)
        except Exception as cd_exc:
            debug_logger.log_warning(
                f"[DIRECT_FLOW] cooldown update failed for token {token_id}: {cd_exc}"
            )


async def _select_flow_video_tool_context(
    *,
    source_media_id: Optional[str] = None,
    model: Optional[str] = None,
    exclude_token_ids: Optional[set[int]] = None,
):
    handler = _ensure_generation_handler()
    if hasattr(handler.flow_client, "clear_request_fingerprint"):
        handler.flow_client.clear_request_fingerprint()
    origin = (
        await handler._get_video_media_origin(source_media_id)
        if source_media_id and hasattr(handler, "_get_video_media_origin")
        else None
    )
    preferred_token_id = origin[0] if origin else None
    select_kwargs: Dict[str, Any] = {
        "for_video_generation": True,
        "preferred_token_id": preferred_token_id,
        "reserve": False,
        "enforce_concurrency_filter": False,
        "track_pending": False,
    }
    if model:
        select_kwargs["model"] = model
    if exclude_token_ids:
        select_kwargs["exclude_token_ids"] = exclude_token_ids
    token = await handler.load_balancer.select_token(**select_kwargs)
    if not token:
        reason = None
        if hasattr(handler.load_balancer, "get_unavailable_reason"):
            reason_kwargs: Dict[str, Any] = {"for_video_generation": True}
            if model:
                reason_kwargs["model"] = model
            reason = await handler.load_balancer.get_unavailable_reason(**reason_kwargs)
        raise HTTPException(
            status_code=503,
            detail=reason or "No available video-enabled Flow token",
        )

    token = await handler.token_manager.ensure_valid_token(token)
    if not token:
        raise HTTPException(status_code=503, detail="Failed to validate Flow token")

    if (
        origin
        and origin[1]
        and (origin[0] is None or origin[0] == token.id)
    ):
        project_id = origin[1]
    else:
        project_id = await handler.token_manager.ensure_project_exists(token.id)

    return handler, token, project_id


async def _load_flow_tool_image_bytes(image_str: str) -> bytes:
    cleaned = str(image_str or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="image cannot be empty")
    if (
        cleaned.startswith("data:")
        or cleaned.startswith("http://")
        or cleaned.startswith("https://")
        or "/tmp/" in cleaned
    ):
        return await _load_image_bytes_from_uri(cleaned)
    return _decode_base64_payload(
        cleaned, max_bytes=MAX_IMAGE_UPLOAD_BYTES, label="image payload"
    )


def _normalize_tool_aspect_ratio(aspect_ratio: Optional[str]) -> Optional[str]:
    if not aspect_ratio:
        return None
    raw = str(aspect_ratio).strip()
    return ASPECT_RATIO_MAP.get(raw) or ASPECT_RATIO_MAP.get(raw.lower()) or raw


async def _prepare_flow_image_tool_context(
    *,
    model_for_tier: Optional[str] = None,
    media_id: Optional[str] = None,
    image: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    require_media: bool = False,
):
    handler = _ensure_generation_handler()
    if hasattr(handler.flow_client, "clear_request_fingerprint"):
        handler.flow_client.clear_request_fingerprint()

    resolved_media_id = (media_id or "").strip() or None
    token = None
    project_id = None

    # When an existing Flow mediaId is supplied (e.g. SPrCad upsample, segments,
    # decompose-layers), resolve its true owner token and projectId so multi-token
    # pools never send another account's mediaId (which Google rejects with code=[3]).
    if resolved_media_id:
        origin = (
            await handler._get_video_media_origin(resolved_media_id)
            if hasattr(handler, "_get_video_media_origin")
            else None
        )
        if origin and origin[0] is not None and hasattr(handler.token_manager, "get_token"):
            try:
                cand = await handler.token_manager.get_token(int(origin[0]))
                if cand and getattr(cand, "is_active", True):
                    cand = await handler.token_manager.ensure_valid_token(cand)
                    if cand:
                        token = cand
                        project_id = origin[1] or None
            except Exception:
                token = None

        if token is None and hasattr(handler.flow_client, "get_media"):
            db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
            if db is not None and hasattr(db, "get_active_tokens"):
                try:
                    candidates = await db.get_active_tokens()
                except Exception:
                    candidates = []
                for cand in candidates or []:
                    if not cand or not getattr(cand, "image_enabled", True):
                        continue
                    try:
                        cand = await handler.token_manager.ensure_valid_token(cand)
                        if not cand:
                            continue
                        if hasattr(handler, "_refresh_token_credentials_snapshot"):
                            await handler._refresh_token_credentials_snapshot(cand)
                        media_res = await handler.flow_client.get_media(
                            cand.at,
                            resolved_media_id,
                            google_cookies=getattr(cand, "google_cookies", None),
                            token_id=cand.id,
                            project_id=getattr(cand, "current_project_id", None),
                        )
                        if isinstance(media_res, dict) and (
                            media_res.get("projectId")
                            or media_res.get("imageUrl")
                            or media_res.get("videoUrl")
                        ):
                            token = cand
                            project_id = str(media_res.get("projectId") or "").strip() or None
                            if project_id and hasattr(handler, "_record_video_media_origin"):
                                try:
                                    await handler._record_video_media_origin(
                                        resolved_media_id, token.id, project_id
                                    )
                                except Exception:
                                    pass
                            break
                    except Exception:
                        continue

    if token is None:
        token = await handler.load_balancer.select_token(
            for_image_generation=True,
            model=model_for_tier,
            reserve=False,
            enforce_concurrency_filter=False,
            track_pending=False,
        )
        if not token:
            reason = None
            if hasattr(handler.load_balancer, "get_unavailable_reason"):
                reason = await handler.load_balancer.get_unavailable_reason(
                    for_image_generation=True,
                    model=model_for_tier,
                )
            raise HTTPException(status_code=503, detail=reason or "No available Flow token")

        token = await handler.token_manager.ensure_valid_token(token)
        if not token:
            raise HTTPException(status_code=503, detail="Failed to validate Flow token")
    if hasattr(handler, "_refresh_token_credentials_snapshot"):
        await handler._refresh_token_credentials_snapshot(token)

    if not project_id:
        project_id = await handler.token_manager.ensure_project_exists(token.id)
    if not resolved_media_id and image:
        image_bytes = await _load_flow_tool_image_bytes(image)
        upload_aspect = _normalize_tool_aspect_ratio(aspect_ratio) or "IMAGE_ASPECT_RATIO_LANDSCAPE"
        try:
            resolved_media_id = await handler.flow_client.upload_image(
                token.at,
                image_bytes,
                upload_aspect,
                project_id=project_id,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
        except HTTPException:
            raise
        except Exception as exc:
            _raise_flow_image_tool_error(exc)
    if require_media and not resolved_media_id:
        raise HTTPException(
            status_code=400, detail="Either mediaId or image must be provided"
        )
    return handler, token, project_id, resolved_media_id


FLOW_RPC_INVALID_ARGUMENT_CODE_RE = re.compile(
    r"\bcode=(?:\[\s*3(?=\s*(?:[,\]\)]|$))|3\b(?!\.\d))",
    re.IGNORECASE,
)
FLOW_RPC_NOT_FOUND_CODE_RE = re.compile(
    r"\bcode=(?:\[\s*5(?=\s*(?:[,\]\)]|$))|5\b(?!\.\d))",
    re.IGNORECASE,
)
FLOW_RPC_PERMISSION_DENIED_CODE_RE = re.compile(
    r"\bcode=(?:\[\s*7(?=\s*(?:[,\]\)]|$))|7\b(?!\.\d))",
    re.IGNORECASE,
)


def _raise_flow_image_tool_error(exc: Exception) -> None:
    """Translate structured Google Flow RPC rejections into clean HTTP responses."""
    msg = str(exc) or exc.__class__.__name__
    upper = msg.upper()
    if "FLOW_SDK_REQUIRED" in upper:
        raise HTTPException(
            status_code=422,
            detail=(
                "Google Flow rejected this RPC with FLOW_SDK_REQUIRED "
                "(account/project is not entitled to the Flow SVG SDK endpoint)."
            ),
        ) from exc
    if "MODEL_REQUIREMENT_MISMATCH" in upper:
        raise HTTPException(
            status_code=422,
            detail=(
                "Google Flow rejected this upsample request with MODEL_REQUIREMENT_MISMATCH "
                "(SPrCad upsampling requires a Flow-generated mediaId compatible with the requested resolution)."
            ),
        ) from exc
    if any(
        marker in upper
        for marker in (
            "PUBLIC_ERROR_UNSAFE_GENERATION",
            "PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED",
        )
    ):
        raise HTTPException(status_code=422, detail=msg) from exc
    if "INVALID_ARGUMENT" in upper or FLOW_RPC_INVALID_ARGUMENT_CODE_RE.search(msg):
        raise HTTPException(status_code=400, detail=msg) from exc
    if "NOT_FOUND" in upper or FLOW_RPC_NOT_FOUND_CODE_RE.search(msg):
        raise HTTPException(status_code=404, detail=msg) from exc
    if "UNAUTHENTICATED" in upper or "HTTP 401" in upper:
        raise HTTPException(status_code=401, detail=msg) from exc
    if (
        "PERMISSION_DENIED" in upper
        or "MODEL_ACCESS_DENIED" in upper
        or "HTTP 403" in upper
        or FLOW_RPC_PERMISSION_DENIED_CODE_RE.search(msg)
    ):
        raise HTTPException(status_code=403, detail=msg) from exc
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or any(
        marker in upper
        for marker in (
            "PUBLIC_ERROR_USER_QUOTA_REACHED",
            "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
            "PUBLIC_ERROR_DAILY_QUOTA_REACHED",
            "PUBLIC_ERROR_UNUSUAL_ACTIVITY",
            "RESOURCE_EXHAUSTED",
            "ERROR_NO_SLOT_AVAILABLE",
            "TOO MUCH TRAFFIC",
            "TOO_MUCH_TRAFFIC",
        )
    ):
        raise HTTPException(status_code=503, detail=msg) from exc
    raise HTTPException(status_code=502, detail=msg) from exc


@router.post("/v1/flow/images/segments")
async def flow_segment_image(
    request: FlowMediaToolRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow CsdYNb object segmentation on an uploaded or existing mediaId."""
    async with _track_direct_generation_request("image_segments"):
        handler, token, project_id, resolved_media_id = await _prepare_flow_image_tool_context(
            model_for_tier="gemini-flow-segments",
            media_id=request.mediaId,
            image=request.image,
            aspect_ratio=request.aspectRatio,
            require_media=True,
        )
        call_exc: Optional[Exception] = None
        try:
            result = await handler.flow_client.segment_image(
                token.at,
                project_id,
                resolved_media_id,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
        except HTTPException:
            raise
        except Exception as exc:
            call_exc = exc
            _raise_flow_image_tool_error(exc)
        finally:
            await _finalize_direct_flow_call(
                handler,
                token,
                is_video=False,
                model="gemini-flow-segments",
                exc=call_exc,
            )
        return {"mediaId": resolved_media_id, **result}


@router.post("/v1/flow/images/decompose-layers")
async def flow_decompose_image_layers(
    request: FlowMediaToolRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow b7qELb decompose-image-layers on an uploaded or existing mediaId."""
    async with _track_direct_generation_request("image_decompose_layers"):
        handler, token, project_id, resolved_media_id = await _prepare_flow_image_tool_context(
            model_for_tier="gemini-flow-layers",
            media_id=request.mediaId,
            image=request.image,
            aspect_ratio=request.aspectRatio,
            require_media=True,
        )
        call_exc: Optional[Exception] = None
        try:
            result = await handler.flow_client.decompose_image_layers(
                token.at,
                project_id,
                resolved_media_id,
                prompt=request.prompt,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
        except HTTPException:
            raise
        except Exception as exc:
            call_exc = exc
            _raise_flow_image_tool_error(exc)
        finally:
            await _finalize_direct_flow_call(
                handler,
                token,
                is_video=False,
                model="gemini-flow-layers",
                exc=call_exc,
            )
        return {"mediaId": resolved_media_id, **result}


@router.post("/v1/flow/images/svg")
async def flow_generate_svg(
    request: FlowSvgGenerateRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow NY6MHc layered SVG generation."""
    async with _track_direct_generation_request("image_svg"):
        if not str(request.prompt or "").strip():
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        handler, token, project_id, source_media_id = await _prepare_flow_image_tool_context(
            model_for_tier="gemini-flow-svg",
            media_id=request.mediaId,
            image=request.image,
            aspect_ratio=request.aspectRatio,
            require_media=False,
        )
        call_exc: Optional[Exception] = None
        try:
            return await handler.flow_client.generate_svg_layers(
                token.at,
                project_id,
                request.prompt,
                aspect_ratio=_normalize_tool_aspect_ratio(request.aspectRatio),
                source_media_id=source_media_id,
                reference_media_ids=request.referenceMediaIds,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
        except HTTPException:
            raise
        except Exception as exc:
            call_exc = exc
            _raise_flow_image_tool_error(exc)
        finally:
            await _finalize_direct_flow_call(
                handler,
                token,
                is_video=False,
                model="gemini-flow-svg",
                exc=call_exc,
            )


@router.get("/v1/flow/images/svg/{media_id}")
async def flow_get_svg(
    media_id: str,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Retrieve a Flow layered SVG via IeYTke."""
    handler, token, project_id, _ = await _prepare_flow_image_tool_context(
        model_for_tier="gemini-flow-svg",
        media_id=media_id,
        require_media=True,
    )
    call_exc: Optional[Exception] = None
    try:
        return await handler.flow_client.get_svg_layers(
            token.at,
            project_id,
            media_id,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
    except HTTPException:
        raise
    except Exception as exc:
        call_exc = exc
        _raise_flow_image_tool_error(exc)
    finally:
        await _finalize_direct_flow_call(
            handler,
            token,
            is_video=False,
            model="gemini-flow-svg",
            exc=call_exc,
            record_usage=False,
        )


@router.post("/v1/flow/images/upsample")
async def flow_upsample_image(
    request: FlowUpsampleRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Upsample a Flow image to 2K (SPrCad), 4K (SPrCad), or 8K (LcEY2c)."""
    async with _track_direct_generation_request("image_upsample"):
        res_lower = str(request.resolution or "2k").strip().lower()
        if "8k" in res_lower or res_lower == "e":
            target_res = "UPSAMPLE_IMAGE_RESOLUTION_E"
            tier_model = "gemini-3.1-flash-image-landscape-8k"
        elif "4k" in res_lower:
            target_res = "UPSAMPLE_IMAGE_RESOLUTION_4K"
            tier_model = "gemini-3.1-flash-image-landscape-4k"
        else:
            target_res = "UPSAMPLE_IMAGE_RESOLUTION_2K"
            tier_model = "gemini-3.1-flash-image-landscape-2k"

        handler, token, project_id, resolved_media_id = await _prepare_flow_image_tool_context(
            model_for_tier=tier_model,
            media_id=request.mediaId,
            image=request.image,
            aspect_ratio=request.aspectRatio,
            require_media=True,
        )
        call_exc: Optional[Exception] = None
        try:
            upscaled = await handler.flow_client.upsample_image(
                token.at,
                project_id,
                resolved_media_id,
                target_resolution=target_res,
                user_paygate_tier=getattr(token, "user_paygate_tier", None) or "PAYGATE_TIER_NOT_PAID",
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
        except HTTPException:
            raise
        except Exception as exc:
            call_exc = exc
            _raise_flow_image_tool_error(exc)
        finally:
            await _finalize_direct_flow_call(
                handler,
                token,
                is_video=False,
                model=tier_model,
                exc=call_exc,
            )
        return {
            "mediaId": resolved_media_id,
            "resolution": target_res,
            "result": upscaled,
        }


@router.post("/v1/flow/videos/upsample")
async def flow_upsample_video(
    request: FlowVideoUpsampleRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Upsample a Flow video via p0UkFb (omni_upsampler_360p / 1080p / 4k)."""
    async with _track_direct_generation_request("video_upsample"):
        source_media_id = _normalize_flow_video_media_id(request.mediaId)
        if not source_media_id:
            raise HTTPException(status_code=400, detail="mediaId cannot be empty")

        res_key = str(request.resolution or "720p").strip().lower()
        if res_key in {
            "720p",
            "720",
            "hd",
            "omni",
            "omni_upsampler_360p",
            "video_resolution_720p",
        }:
            target_resolution = "VIDEO_RESOLUTION_720P"
            default_model_key = "omni_upsampler_360p"
        elif res_key in {
            "1080p",
            "1080",
            "fhd",
            "veo_3_1_upsampler_1080p",
            "video_resolution_1080p",
        }:
            target_resolution = "VIDEO_RESOLUTION_1080P"
            default_model_key = "veo_3_1_upsampler_1080p"
        elif res_key in {
            "4k",
            "2160p",
            "2160",
            "uhd",
            "veo_3_1_upsampler_4k",
            "video_resolution_4k",
        }:
            target_resolution = "VIDEO_RESOLUTION_4K"
            default_model_key = "veo_3_1_upsampler_4k"
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video upsample resolution: {request.resolution}",
            )

        model_key = str(request.modelKey or "").strip() or default_model_key
        aspect_ratio = _normalize_flow_video_aspect_ratio(request.aspectRatio)

        handler, token, project_id = await _select_flow_video_tool_context(
            source_media_id=source_media_id,
            model=model_key,
        )
        if hasattr(handler.flow_client, "clear_request_fingerprint"):
            handler.flow_client.clear_request_fingerprint()
        try:
            if hasattr(handler, "_refresh_token_credentials_snapshot"):
                await handler._refresh_token_credentials_snapshot(token)
            submission = await handler.flow_client.upsample_video(
                token.at,
                project_id,
                source_media_id,
                aspect_ratio,
                target_resolution,
                model_key,
                user_paygate_tier=getattr(token, "user_paygate_tier", None)
                or "PAYGATE_TIER_ONE",
                token_id=token.id,
                token_video_concurrency=getattr(token, "video_concurrency", None),
                google_cookies=getattr(token, "google_cookies", None),
            )
            completed = await handler.poll_video_operation_result(
                token,
                project_id,
                submission,
                upsample=True,
            )
            egress_mgr = getattr(handler, "egress_failover_manager", None)
            if egress_mgr is not None and hasattr(egress_mgr, "record_generation_success"):
                token_proxy_url = getattr(token, "proxy_url", None)
                if token_proxy_url:
                    egress_mgr.record_generation_success(
                        token.id, proxy_url=token_proxy_url
                    )
                else:
                    egress_mgr.record_generation_success(token.id)
        except HTTPException:
            raise
        except Exception as exc:
            if GenerationHandler._is_unusual_activity_error(exc):
                if hasattr(handler.load_balancer, "mark_risk_cooldown"):
                    handler.load_balancer.mark_risk_cooldown(token.id, "video")
                egress_mgr = getattr(handler, "egress_failover_manager", None)
                if egress_mgr is not None and hasattr(egress_mgr, "record_risk_rejection"):
                    try:
                        await egress_mgr.record_risk_rejection(
                            token.id,
                            str(exc),
                            failed_proxy_url=getattr(token, "proxy_url", None),
                        )
                    except Exception:
                        pass
            _raise_flow_image_tool_error(exc)
        finally:
            if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
                try:
                    await handler.token_manager.persist_rotated_cookies(token)
                except Exception:
                    pass

        return {
            "mediaId": completed["media_id"],
            "sourceMediaId": source_media_id,
            "resolution": target_resolution,
            "modelKey": model_key,
            "aspectRatio": aspect_ratio,
            "url": completed["video_url"],
            "frontendRpc": "p0UkFb",
        }


@router.post("/v1/flow/videos/edit")
async def flow_edit_video(
    request: FlowVideoEditRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Edit an existing or uploaded video via Flow jIps6 (Omni 1.2 Flash V2V)."""
    async with _track_direct_generation_request("video_edit"):
        prompt = str(request.prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        source_media_id = _normalize_flow_video_media_id(request.mediaId)
        if not source_media_id and not str(request.video or "").strip():
            raise HTTPException(
                status_code=400,
                detail="Either mediaId or video must be provided",
            )

        res_key = str(request.resolution or "720p").strip().lower()
        edit_mode = str(request.mode or "").strip().lower()
        use_entry_key = edit_mode in {"entry", "edit_entry", "macaron_cookie_edit_entry"}
        if res_key in {"360p", "360", "video_resolution_360p"}:
            target_resolution = "VIDEO_RESOLUTION_360P"
            default_edit_key = (
                "macaron_cookie_edit_entry_360p"
                if use_entry_key
                else "macaron_cookie_edit_360p"
            )
        elif res_key in {"720p", "720", "hd", "video_resolution_720p"}:
            target_resolution = "VIDEO_RESOLUTION_720P"
            default_edit_key = (
                "macaron_cookie_edit_entry"
                if use_entry_key
                else "macaron_cookie_edit"
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video edit resolution: {request.resolution}",
            )
        model_key = str(request.modelKey or "").strip() or default_edit_key

        trim_start_ms: Optional[int] = None
        trim_end_ms: Optional[int] = None
        if request.trimStartSeconds is not None:
            if request.trimStartSeconds < 0:
                raise HTTPException(
                    status_code=400, detail="trimStartSeconds must be non-negative"
                )
            trim_start_ms = int(round(request.trimStartSeconds * 1000))
        if request.trimEndSeconds is not None:
            if request.trimEndSeconds < 0:
                raise HTTPException(
                    status_code=400, detail="trimEndSeconds must be non-negative"
                )
            trim_end_ms = int(round(request.trimEndSeconds * 1000))
        if (
            trim_start_ms is not None
            and trim_end_ms is not None
            and trim_end_ms <= trim_start_ms
        ):
            raise HTTPException(
                status_code=400,
                detail="trimEndSeconds must be greater than trimStartSeconds",
            )

        raw_ref_ids = [
            str(ref_id or "").strip()
            for ref_id in (request.referenceMediaIds or [])
            if str(ref_id or "").strip()
        ]
        raw_images = [
            img for img in (request.images or []) if str(img or "").strip()
        ]
        if len(raw_ref_ids) + len(raw_images) > 5:
            raise HTTPException(
                status_code=400,
                detail="Video edit supports at most 5 reference images",
            )

        aspect_ratio = _normalize_flow_video_aspect_ratio(request.aspectRatio)

        # Validate & decode media inputs up front before touching Flow tokens.
        video_upload_payload: Optional[tuple[bytes, str, str]] = None
        if not source_media_id and request.video:
            video_upload_payload = await _load_flow_tool_video_bytes(request.video)
        image_upload_payloads: List[bytes] = []
        for image_item in raw_images:
            image_upload_payloads.append(await _load_flow_tool_image_bytes(image_item))

        can_failover_tokens = video_upload_payload is not None and not raw_ref_ids
        max_attempts = MAX_TOKEN_FAILOVER_ATTEMPTS if can_failover_tokens else 1
        failed_token_ids: set[int] = set()
        last_error: Optional[Exception] = None
        completed: Optional[Dict[str, Any]] = None
        effective_source_media_id = source_media_id

        for _ in range(max_attempts):
            try:
                handler, token, project_id = await _select_flow_video_tool_context(
                    source_media_id=source_media_id or None,
                    model=model_key,
                    exclude_token_ids=failed_token_ids or None,
                )
            except HTTPException:
                if last_error is not None:
                    _raise_flow_image_tool_error(last_error)
                raise

            if hasattr(handler.flow_client, "clear_request_fingerprint"):
                handler.flow_client.clear_request_fingerprint()
            attempt_source_media_id = source_media_id
            try:
                if video_upload_payload is not None:
                    video_bytes, mime_type, filename = video_upload_payload
                    if hasattr(handler, "_refresh_token_credentials_snapshot"):
                        await handler._refresh_token_credentials_snapshot(token)
                    uploaded_video = await handler.flow_client.upload_video(
                        token.at,
                        video_bytes,
                        project_id=project_id,
                        filename=filename,
                        mime_type=mime_type,
                        trim_start_ms=trim_start_ms,
                        trim_end_ms=trim_end_ms,
                        token_id=token.id,
                        google_cookies=getattr(token, "google_cookies", None),
                    )
                    attempt_source_media_id = (
                        uploaded_video.get("mediaId")
                        if isinstance(uploaded_video, dict)
                        else uploaded_video
                    )
                    if hasattr(handler, "_record_video_media_origin"):
                        await handler._record_video_media_origin(
                            attempt_source_media_id,
                            getattr(token, "id", None),
                            project_id,
                        )

                reference_media_ids = list(raw_ref_ids)
                if image_upload_payloads:
                    upload_aspect = (
                        "IMAGE_ASPECT_RATIO_PORTRAIT"
                        if aspect_ratio == "VIDEO_ASPECT_RATIO_PORTRAIT"
                        else "IMAGE_ASPECT_RATIO_LANDSCAPE"
                    )
                    for image_bytes in image_upload_payloads:
                        uploaded_ref_id = await handler.flow_client.upload_image(
                            token.at,
                            image_bytes,
                            upload_aspect,
                            project_id=project_id,
                            token_id=token.id,
                            google_cookies=getattr(token, "google_cookies", None),
                        )
                        reference_media_ids.append(uploaded_ref_id)

                if hasattr(handler, "_refresh_token_credentials_snapshot"):
                    await handler._refresh_token_credentials_snapshot(token)

                submission = await handler.flow_client.generate_video_edit(
                    token.at,
                    project_id,
                    prompt,
                    model_key,
                    aspect_ratio,
                    attempt_source_media_id,
                    reference_media_ids=reference_media_ids or None,
                    resolution=(
                        target_resolution
                        if target_resolution == "VIDEO_RESOLUTION_360P"
                        else None
                    ),
                    video_duration_seconds=request.durationSeconds,
                    token_id=token.id,
                    token_video_concurrency=getattr(token, "video_concurrency", None),
                    google_cookies=getattr(token, "google_cookies", None),
                )
                completed = await handler.poll_video_operation_result(
                    token,
                    project_id,
                    submission,
                    upsample=False,
                )
                effective_source_media_id = attempt_source_media_id
                egress_mgr = getattr(handler, "egress_failover_manager", None)
                if egress_mgr is not None and hasattr(egress_mgr, "record_generation_success"):
                    token_proxy_url = getattr(token, "proxy_url", None)
                    if token_proxy_url:
                        egress_mgr.record_generation_success(
                            token.id, proxy_url=token_proxy_url
                        )
                    else:
                        egress_mgr.record_generation_success(token.id)
                break
            except HTTPException:
                raise
            except Exception as exc:
                last_error = exc
                if GenerationHandler._is_unusual_activity_error(exc):
                    if hasattr(handler.load_balancer, "mark_risk_cooldown"):
                        handler.load_balancer.mark_risk_cooldown(token.id, "video")
                    egress_mgr = getattr(handler, "egress_failover_manager", None)
                    if egress_mgr is not None and hasattr(egress_mgr, "record_risk_rejection"):
                        try:
                            await egress_mgr.record_risk_rejection(
                                token.id,
                                str(exc),
                                failed_proxy_url=getattr(token, "proxy_url", None),
                            )
                        except Exception:
                            pass
                if can_failover_tokens and token.id is not None:
                    if is_fatal_session_auth_error(exc):
                        if hasattr(handler, "_maybe_quarantine_expired_token"):
                            await handler._maybe_quarantine_expired_token(token, exc)
                        failed_token_ids.add(token.id)
                        continue
                    is_failover = (
                        GenerationHandler._is_quota_exhausted_error(exc)
                        or GenerationHandler._is_unusual_activity_error(exc)
                        or GenerationHandler._is_captcha_queue_timeout_error(exc)
                        or is_proxy_transport_error(exc)
                    )
                    if is_failover:
                        failed_token_ids.add(token.id)
                        continue
                _raise_flow_image_tool_error(exc)
            finally:
                if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
                    try:
                        await handler.token_manager.persist_rotated_cookies(token)
                    except Exception:
                        pass

        if completed is None:
            if last_error is not None:
                _raise_flow_image_tool_error(last_error)
            raise HTTPException(status_code=503, detail="Failed to edit video")

        return {
            "mediaId": completed["media_id"],
            "sourceMediaId": effective_source_media_id,
            "modelKey": model_key,
            "aspectRatio": aspect_ratio,
            "resolution": target_resolution,
            "url": completed["video_url"],
            "frontendRpc": "jIps6",
        }


async def _select_flow_control_context(
    *,
    media_id: Optional[str] = None,
    token_id: Optional[int] = None,
    project_id: Optional[str] = None,
):
    handler = _ensure_generation_handler()
    if hasattr(handler.flow_client, "clear_request_fingerprint"):
        handler.flow_client.clear_request_fingerprint()
    origin = (
        await handler._get_video_media_origin(media_id)
        if media_id and hasattr(handler, "_get_video_media_origin")
        else None
    )
    preferred_token_id = token_id if token_id is not None else (origin[0] if origin else None)

    if preferred_token_id is None and project_id:
        db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
        cleaned_pid = str(project_id).strip()
        if cleaned_pid.startswith("projects/"):
            cleaned_pid = cleaned_pid[len("projects/"):].strip()
        if db is not None and cleaned_pid and hasattr(db, "get_project_by_id"):
            try:
                proj = await db.get_project_by_id(cleaned_pid)
                if proj is not None and getattr(proj, "token_id", None) is not None:
                    preferred_token_id = int(proj.token_id)
            except Exception:
                pass

    token = None
    if preferred_token_id is not None and hasattr(handler.token_manager, "get_token"):
        try:
            candidate = await handler.token_manager.get_token(int(preferred_token_id))
            if candidate and getattr(candidate, "is_active", True):
                token = candidate
        except Exception:
            token = None

    if token is None:
        token = await handler.load_balancer.select_token(
            preferred_token_id=preferred_token_id,
            reserve=False,
            enforce_concurrency_filter=False,
            track_pending=False,
        )
    if not token:
        raise HTTPException(status_code=503, detail="No available Flow token")

    token = await handler.token_manager.ensure_valid_token(token)
    if not token:
        raise HTTPException(status_code=503, detail="Failed to validate Flow token")

    resolved_project_id = str(project_id or "").strip() or None
    if (
        not resolved_project_id
        and origin
        and origin[1]
        and (origin[0] is None or origin[0] == token.id)
    ):
        resolved_project_id = origin[1]
    if not resolved_project_id:
        resolved_project_id = getattr(token, "current_project_id", None) or None

    return handler, token, resolved_project_id


@router.get("/v1/flow/media/{media_id}")
async def flow_get_media(
    media_id: str,
    project_id: Optional[str] = Query(None),
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """Fetch Flow media metadata & URLs via as29s."""
    normalized_id = _normalize_flow_video_media_id(media_id)
    if not normalized_id:
        raise HTTPException(status_code=400, detail="media_id cannot be empty")
    handler, token, resolved_project_id = await _select_flow_control_context(
        media_id=normalized_id,
        token_id=token_id,
        project_id=project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        result = await handler.flow_client.get_media(
            token.at,
            normalized_id,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
            project_id=resolved_project_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        err_msg = str(exc) or ""
        is_not_found = (
            "NOT_FOUND" in err_msg.upper()
            or bool(FLOW_RPC_NOT_FOUND_CODE_RE.search(err_msg))
        )
        recovered = False
        if token_id is None and is_not_found:
            db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
            if db is not None and hasattr(db, "get_active_tokens"):
                try:
                    candidates = await db.get_active_tokens()
                except Exception:
                    candidates = []
                for cand in candidates or []:
                    if not cand or getattr(cand, "id", None) == getattr(token, "id", None):
                        continue
                    try:
                        cand = await handler.token_manager.ensure_valid_token(cand)
                        if not cand:
                            continue
                        if hasattr(handler, "_refresh_token_credentials_snapshot"):
                            await handler._refresh_token_credentials_snapshot(cand)
                        result = await handler.flow_client.get_media(
                            cand.at,
                            normalized_id,
                            google_cookies=getattr(cand, "google_cookies", None),
                            token_id=cand.id,
                            project_id=project_id or getattr(cand, "current_project_id", None),
                        )
                        token = cand
                        resolved_project_id = (
                            result.get("projectId")
                            or project_id
                            or getattr(cand, "current_project_id", None)
                        )
                        recovered = True
                        break
                    except Exception:
                        continue
        if not recovered:
            _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass
    return {
        "mediaId": result.get("name") or normalized_id,
        "projectId": result.get("projectId") or resolved_project_id or "",
        "tokenId": token.id,
        "videoUrl": ((result.get("video") or {}).get("fifeUrl") or ""),
        "imageUrl": (((result.get("image") or {}).get("generatedImage") or {}).get("fifeUrl") or ""),
        "audioUrl": ((result.get("audio") or {}).get("fifeUrl") or ""),
        "frontendRpc": result.get("frontendRpc") or "as29s",
    }


@router.delete("/v1/flow/media/{media_id}")
async def flow_delete_single_media(
    media_id: str,
    project_id: Optional[str] = Query(None),
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """Delete a Flow media item via cz8Z4b."""
    normalized_id = _normalize_flow_video_media_id(media_id)
    if not normalized_id:
        raise HTTPException(status_code=400, detail="media_id cannot be empty")
    handler, token, resolved_project_id = await _select_flow_control_context(
        media_id=normalized_id,
        token_id=token_id,
        project_id=project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        await handler.flow_client.delete_media(
            getattr(token, "st", "") or "",
            [normalized_id],
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
            project_id=resolved_project_id,
        )
        evict_fn = getattr(handler, "evict_video_media_origins", None)
        if callable(evict_fn):
            evict_res = evict_fn([normalized_id])
            if inspect.isawaitable(evict_res):
                await evict_res
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    return {
        "deleted": [normalized_id],
        "projectId": resolved_project_id or "",
        "tokenId": token.id,
        "frontendRpc": "cz8Z4b",
    }


@router.post("/v1/flow/media/delete")
async def flow_delete_media_batch(
    request: FlowMediaDeleteRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Batch delete Flow media items via cz8Z4b."""
    normalized_ids = [
        _normalize_flow_video_media_id(item)
        for item in (request.mediaIds or [])
        if _normalize_flow_video_media_id(item)
    ]
    if not normalized_ids:
        raise HTTPException(status_code=400, detail="mediaIds cannot be empty")
    handler, token, resolved_project_id = await _select_flow_control_context(
        media_id=normalized_ids[0],
        token_id=request.tokenId,
        project_id=request.projectId,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        await handler.flow_client.delete_media(
            getattr(token, "st", "") or "",
            normalized_ids,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
            project_id=resolved_project_id,
        )
        evict_fn = getattr(handler, "evict_video_media_origins", None)
        if callable(evict_fn):
            evict_res = evict_fn(normalized_ids)
            if inspect.isawaitable(evict_res):
                await evict_res
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    return {
        "deleted": normalized_ids,
        "projectId": resolved_project_id or "",
        "tokenId": token.id,
        "frontendRpc": "cz8Z4b",
    }


@router.post("/v1/flow/media/archive")
async def flow_archive_media_batch(
    request: FlowMediaDeleteRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Archive Flow media items via pGCYOe."""
    normalized_ids = [
        _normalize_flow_video_media_id(item)
        for item in (request.mediaIds or [])
        if _normalize_flow_video_media_id(item)
    ]
    if not normalized_ids:
        raise HTTPException(status_code=400, detail="mediaIds cannot be empty")
    handler, token, resolved_project_id = await _select_flow_control_context(
        media_id=normalized_ids[0],
        token_id=request.tokenId,
        project_id=request.projectId,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        result = await handler.flow_client.archive_media(
            getattr(token, "st", "") or "",
            normalized_ids,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
            project_id=resolved_project_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    return {
        "archived": result.get("archived", normalized_ids),
        "projectId": resolved_project_id or "",
        "tokenId": token.id,
        "frontendRpc": "pGCYOe",
    }


@router.post("/v1/flow/media/restore")
async def flow_restore_media_batch(
    request: FlowMediaDeleteRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Restore archived Flow media items via pGCYOe."""
    normalized_ids = [
        _normalize_flow_video_media_id(item)
        for item in (request.mediaIds or [])
        if _normalize_flow_video_media_id(item)
    ]
    if not normalized_ids:
        raise HTTPException(status_code=400, detail="mediaIds cannot be empty")
    handler, token, resolved_project_id = await _select_flow_control_context(
        media_id=normalized_ids[0],
        token_id=request.tokenId,
        project_id=request.projectId,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        result = await handler.flow_client.restore_media(
            getattr(token, "st", "") or "",
            normalized_ids,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
            project_id=resolved_project_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    return {
        "restored": result.get("restored", normalized_ids),
        "projectId": resolved_project_id or "",
        "tokenId": token.id,
        "frontendRpc": "pGCYOe",
    }


@router.get("/v1/flow/projects")
async def list_flow_projects(
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """List known active Flow projects across active tokens."""
    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    projects: List[Dict[str, Any]] = []
    items: List[Dict[str, Any]] = []

    if inspect.iscoroutinefunction(
        getattr(handler.token_manager, "list_token_projects", None)
    ):
        maybe_projects = await handler.token_manager.list_token_projects(token_id=token_id)
        if isinstance(maybe_projects, list):
            projects = maybe_projects
            for entry in projects:
                items.append(
                    {
                        "projectId": entry.get("project_id"),
                        "projectName": entry.get("project_name"),
                        "tokenId": entry.get("token_id"),
                        "toolName": entry.get("tool_name", "PINHOLE"),
                        "isActive": True,
                        "isCurrent": bool(entry.get("is_current", False)),
                        "createdAt": entry.get("created_at"),
                    }
                )
            return {
                "object": "list",
                "data": items,
                "projects": projects,
                "count": len(projects),
            }

    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    if token_id is not None:
        token_ids = [int(token_id)]
    else:
        tokens = await db.get_active_tokens() if hasattr(db, "get_active_tokens") else []
        token_ids = [int(t.id) for t in tokens if getattr(t, "id", None) is not None]

    for tid in token_ids:
        db_projects = await db.get_projects_by_token(tid)
        for proj in db_projects:
            if not getattr(proj, "is_active", True):
                continue
            created_at = (
                proj.created_at.isoformat()
                if getattr(proj, "created_at", None) is not None
                else None
            )
            items.append(
                {
                    "projectId": proj.project_id,
                    "projectName": proj.project_name,
                    "tokenId": proj.token_id,
                    "toolName": getattr(proj, "tool_name", "PINHOLE"),
                    "isActive": bool(getattr(proj, "is_active", True)),
                    "createdAt": created_at,
                }
            )
            projects.append(
                {
                    "project_id": proj.project_id,
                    "project_name": proj.project_name,
                    "token_id": proj.token_id,
                    "is_current": False,
                }
            )
    return {"object": "list", "data": items, "projects": projects, "count": len(items)}


flow_list_projects = list_flow_projects


@router.post("/v1/flow/projects")
async def create_flow_project(
    request: FlowProjectCreateRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Create a named Flow project (or reuse an existing one with the same name)."""
    handler = _ensure_generation_handler()
    if request.name is not None:
        name = str(request.name or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="Project name cannot be empty")
        token_id = request.token_id if request.token_id is not None else request.tokenId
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
            "projectId": project_id,
            "title": project_name,
            "tokenId": token_id,
            "frontendRpc": "jHPbke",
        }

    title = str(request.title or "").strip() or f"Flow2API Project {int(time.time())}"
    explicit_tid = request.tokenId if request.tokenId is not None else request.token_id
    handler, token, _ = await _select_flow_control_context(token_id=explicit_tid)
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        created_project_id = await handler.flow_client.create_project(
            getattr(token, "st", "") or "",
            title,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    return {
        "projectId": created_project_id,
        "title": title,
        "tokenId": token.id,
        "frontendRpc": "jHPbke",
        "project_id": created_project_id,
        "project_name": title,
        "token_id": token.id,
        "created": True,
    }


flow_create_project = create_flow_project


@router.delete("/v1/flow/projects/{project_id}")
async def flow_delete_project(
    project_id: str,
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """Delete a Flow project via QI2zvc."""
    cleaned_project_id = str(project_id or "").strip()
    if not cleaned_project_id:
        raise HTTPException(status_code=400, detail="project_id cannot be empty")
    handler, token, _ = await _select_flow_control_context(
        token_id=token_id,
        project_id=cleaned_project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        await handler.flow_client.delete_project(
            getattr(token, "st", "") or "",
            cleaned_project_id,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    return {
        "deleted": True,
        "projectId": cleaned_project_id,
        "tokenId": token.id,
        "frontendRpc": "QI2zvc",
    }


@router.get("/v1/flow/projects/{project_id}/media")
async def flow_list_project_media(
    project_id: str,
    page_size: int = Query(50, ge=1, le=200),
    pageSize: Optional[int] = Query(None, ge=1, le=200),
    page_token: Optional[str] = Query(None),
    pageToken: Optional[str] = Query(None),
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """List media items inside a Flow project via Zzl0ze."""
    cleaned_project_id = str(project_id or "").strip()
    if not cleaned_project_id:
        raise HTTPException(status_code=400, detail="project_id cannot be empty")
    effective_page_size = pageSize if pageSize is not None else page_size
    effective_page_token = pageToken if pageToken is not None else page_token
    handler, token, _ = await _select_flow_control_context(
        token_id=token_id,
        project_id=cleaned_project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        result = await handler.flow_client.list_project_media(
            getattr(token, "st", "") or "",
            cleaned_project_id,
            page_size=effective_page_size,
            page_token=effective_page_token,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    items = result.get("items") or []
    resp: Dict[str, Any] = {
        "projectId": cleaned_project_id,
        "items": items,
        "count": int(result.get("count") if result.get("count") is not None else len(items)),
        "tokenId": token.id,
        "frontendRpc": "Zzl0ze",
    }
    if result.get("totalCount") is not None:
        resp["totalCount"] = int(result["totalCount"])
    if result.get("nextPageToken") is not None:
        resp["nextPageToken"] = result["nextPageToken"]
    return resp


@router.patch("/v1/flow/projects/{project_id}")
async def flow_rename_project(
    project_id: str,
    request: FlowProjectRenameRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Rename a Flow project via o8DA4."""
    cleaned_project_id = str(project_id or "").strip()
    cleaned_title = str(request.title or "").strip()
    if not cleaned_project_id:
        raise HTTPException(status_code=400, detail="project_id cannot be empty")
    if not cleaned_title:
        raise HTTPException(status_code=400, detail="title cannot be empty")
    handler, token, _ = await _select_flow_control_context(
        token_id=request.tokenId,
        project_id=cleaned_project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        await handler.flow_client.rename_project(
            getattr(token, "st", "") or "",
            cleaned_project_id,
            cleaned_title,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
        )
        db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
        if db is not None and hasattr(db, "update_project_name"):
            try:
                await db.update_project_name(cleaned_project_id, cleaned_title)
            except Exception:
                pass
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
            try:
                await handler.token_manager.persist_rotated_cookies(token)
            except Exception:
                pass

    return {
        "projectId": cleaned_project_id,
        "title": cleaned_title,
        "tokenId": token.id,
        "frontendRpc": "o8DA4",
    }


@router.post("/v1/audio/speech")
async def create_audio_speech(
    request: AudioSpeechRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """OpenAI-compatible TTS endpoint backed by Google Flow Gemini TTS (no0P6)."""
    async with _track_direct_generation_request("audio_speech"):
        text = str(request.input or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="Input text cannot be empty")

        requested_model = str(request.model or "gemini-tts").strip().lower()
        model_key = TTS_MODEL_KEY_MAP.get(requested_model)
        if not model_key:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported TTS model: {request.model}",
            )

        requested_format = str(request.response_format or "wav").strip().lower()
        if requested_format not in AUDIO_TRANSCODE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported audio response_format: {request.response_format}",
            )

        handler = _ensure_generation_handler()
        failed_token_ids: set[int] = set()
        last_error: Optional[Exception] = None
        result: Optional[Dict[str, Any]] = None

        for _ in range(MAX_TOKEN_FAILOVER_ATTEMPTS):
            if hasattr(handler.flow_client, "clear_request_fingerprint"):
                handler.flow_client.clear_request_fingerprint()
            select_kwargs: Dict[str, Any] = {
                "for_image_generation": True,
                "reserve": False,
                "enforce_concurrency_filter": False,
                "track_pending": False,
            }
            if failed_token_ids:
                select_kwargs["exclude_token_ids"] = failed_token_ids
            token = await handler.load_balancer.select_token(**select_kwargs)
            if not token:
                if last_error is not None:
                    _raise_flow_image_tool_error(last_error)
                reason = None
                if hasattr(handler.load_balancer, "get_unavailable_reason"):
                    reason = await handler.load_balancer.get_unavailable_reason(
                        for_image_generation=True,
                    )
                raise HTTPException(
                    status_code=503,
                    detail=reason or "No available Flow token for TTS",
                )

            token_id = getattr(token, "id", None)
            token = await handler.token_manager.ensure_valid_token(token)
            if not token:
                if token_id is not None:
                    failed_token_ids.add(token_id)
                last_error = RuntimeError("Failed to validate Flow token")
                continue

            try:
                project_id = await handler.token_manager.ensure_project_exists(token.id)
                if hasattr(handler, "_refresh_token_credentials_snapshot"):
                    await handler._refresh_token_credentials_snapshot(token)
                result = await handler.flow_client.generate_audio(
                    token.at,
                    project_id,
                    text,
                    voice=request.voice,
                    style_prompt=str(request.instructions or ""),
                    model_key=model_key,
                    token_id=token.id,
                    google_cookies=getattr(token, "google_cookies", None),
                )
                await _finalize_direct_flow_call(
                    handler,
                    token,
                    is_video=False,
                    model=requested_model,
                    exc=None,
                )
                break
            except HTTPException:
                raise
            except Exception as exc:
                last_error = exc
                await _finalize_direct_flow_call(
                    handler,
                    token,
                    is_video=False,
                    model=requested_model,
                    exc=exc,
                )
                if is_fatal_session_auth_error(exc):
                    if token.id is not None:
                        failed_token_ids.add(token.id)
                    continue
                is_failover = (
                    GenerationHandler._is_quota_exhausted_error(exc)
                    or GenerationHandler._is_unusual_activity_error(exc)
                    or GenerationHandler._is_captcha_queue_timeout_error(exc)
                    or is_proxy_transport_error(exc)
                )
                if is_failover and token.id is not None:
                    failed_token_ids.add(token.id)
                    continue
                _raise_flow_image_tool_error(exc)

        if result is None:
            if last_error is not None:
                _raise_flow_image_tool_error(last_error)
            raise HTTPException(status_code=503, detail="Failed to synthesize speech")

        native_format = str(result.get("format") or "wav").strip().lower()
        native_ct = str(result.get("content_type") or "audio/wav").strip()
        audio_bytes, media_type = await _maybe_transcode_audio_bytes(
            result["audio_bytes"],
            native_format,
            native_ct,
            requested_format,
        )
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={
                "X-Flow-Media-Id": str(result.get("media_id") or ""),
                "X-Flow-Voice": str(result.get("voice") or ""),
                "X-Flow-Native-Format": native_format,
            },
        )


# ========== Generation Recovery, OpenAI /v1/videos & Gemini :predict ==========


@router.get("/v1/generations/{request_id}")
async def get_generation_result(
    request_id: str,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Recover a recent generation result by request ID, chatcmpl ID, Idempotency-Key, or task ID."""
    cleaned_id = str(request_id or "").strip()
    if not cleaned_id:
        raise HTTPException(status_code=400, detail="request_id cannot be empty")

    _prune_idempotency_caches()
    cached = _GENERATION_RESULTS_CACHE.get(cleaned_id)
    if cached is not None:
        return JSONResponse(
            content={
                "id": cleaned_id,
                "status": "completed",
                "source": "memory_cache",
                "result": cached[1],
            }
        )

    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is not None:
        if hasattr(db, "get_idempotency_record_by_key") and inspect.iscoroutinefunction(
            getattr(db, "get_idempotency_record_by_key", None)
        ):
            idem_row = await db.get_idempotency_record_by_key(cleaned_id)
            if isinstance(idem_row, dict):
                return JSONResponse(
                    content={
                        "id": cleaned_id,
                        "status": "completed",
                        "status_code": idem_row.get("status_code", 200),
                        "source": "idempotency_store",
                        "result": idem_row.get("response_body") or {},
                    }
                )
        if hasattr(db, "get_task"):
            task = await db.get_task(cleaned_id)
            if task is not None:
                return JSONResponse(content=_serialize_openai_video_job(task))
        if hasattr(db, "get_request_log_by_request_id"):
            log_row = await db.get_request_log_by_request_id(cleaned_id)
            if log_row is not None:
                resp_body = log_row.get("response_body")
                try:
                    parsed_resp = json.loads(resp_body) if resp_body else {}
                except Exception:
                    parsed_resp = {"raw": resp_body}
                return JSONResponse(
                    content={
                        "id": cleaned_id,
                        "status": log_row.get("status_text") or "completed",
                        "status_code": log_row.get("status_code"),
                        "progress": log_row.get("progress"),
                        "operation": log_row.get("operation"),
                        "source": "request_log",
                        "result": parsed_resp,
                    }
                )

    raise HTTPException(status_code=404, detail=f"Generation '{cleaned_id}' not found")


_OPENAI_VIDEO_STATUS_MAP = {
    "queued": "queued",
    "processing": "in_progress",
    "in_progress": "in_progress",
    "completed": "completed",
    "failed": "failed",
}


def _serialize_openai_video_job(task: Task) -> Dict[str, Any]:
    created_ts = (
        int(task.created_at.timestamp())
        if getattr(task, "created_at", None) is not None
        else int(time.time())
    )
    completed_ts = (
        int(task.completed_at.timestamp())
        if getattr(task, "completed_at", None) is not None
        else None
    )
    status = _OPENAI_VIDEO_STATUS_MAP.get(str(task.status or "").lower(), "in_progress")
    urls = list(task.result_urls or [])
    job: Dict[str, Any] = {
        "id": task.task_id,
        "object": "video",
        "created_at": created_ts,
        "status": status,
        "model": task.model,
        "progress": int(task.progress or 0),
        "prompt": task.prompt,
        "completed_at": completed_ts,
        "error": (
            {"code": "generation_failed", "message": task.error_message}
            if task.error_message
            else None
        ),
    }
    if urls:
        job["url"] = urls[0]
        job["result_urls"] = urls
    return job


def _extract_openai_video_aspect_ratio_override(
    size: Optional[str],
    explicit_aspect: Optional[str] = None,
) -> Optional[str]:
    """Return a Flow video aspect ratio enum override when requested via size/aspect_ratio."""
    for candidate in (explicit_aspect, size):
        norm = str(candidate or "").strip().lower()
        if not norm:
            continue
        if norm in {"1:1", "square", "video_aspect_ratio_square"}:
            return "VIDEO_ASPECT_RATIO_SQUARE"
        if norm in {"9:16", "portrait", "video_aspect_ratio_portrait"}:
            return "VIDEO_ASPECT_RATIO_PORTRAIT"
        if norm in {"16:9", "landscape", "video_aspect_ratio_landscape"}:
            return "VIDEO_ASPECT_RATIO_LANDSCAPE"
        if "x" in norm:
            parts = norm.split("x", 1)
            try:
                w, h = int(parts[0]), int(parts[1])
                if w > 0 and h > 0:
                    if w == h:
                        return "VIDEO_ASPECT_RATIO_SQUARE"
                    return (
                        "VIDEO_ASPECT_RATIO_PORTRAIT"
                        if h > w
                        else "VIDEO_ASPECT_RATIO_LANDSCAPE"
                    )
            except Exception:
                continue
    return None


def _parse_http_byte_range(
    range_header: str, total_size: int
) -> tuple[Optional[tuple[int, int]], bool]:
    """Parse a single HTTP byte Range header.

    Returns ((start, end), valid). If range_header is empty, returns (None, True).
    If range_header is malformed or unsatisfiable, returns (None, False) -> 416.
    """
    raw = str(range_header or "").strip()
    if not raw:
        return None, True
    if not raw.lower().startswith("bytes="):
        return None, False
    if total_size <= 0:
        return None, False
    spec = raw[6:].strip()
    if not spec or "," in spec or "-" not in spec:
        return None, False
    start_str, end_str = spec.split("-", 1)
    start_str = start_str.strip()
    end_str = end_str.strip()
    try:
        if not start_str:
            if not end_str:
                return None, False
            suffix_len = int(end_str)
            if suffix_len <= 0:
                return None, False
            start = max(0, total_size - suffix_len)
            end = total_size - 1
            return (start, end), True
        start = int(start_str)
        if start < 0 or start >= total_size:
            return None, False
        if not end_str:
            end = total_size - 1
        else:
            end = int(end_str)
            if end < start:
                return None, False
            end = min(end, total_size - 1)
        return (start, end), True
    except ValueError:
        return None, False


def _resolve_openai_video_job_model(
    raw_model: Optional[str],
    *,
    size: Optional[str] = None,
    seconds: Optional[Any] = None,
    image_size: Optional[str] = None,
    has_images: bool = False,
    remix: bool = False,
) -> str:
    raw = str(raw_model or "").strip()
    if remix:
        base = raw or "omni-1.2-flash-edit"
    else:
        aliases = {
            "sora-2": "omni-1.2-flash",
            "sora-2-pro": "omni-1.2-flash-1080p",
            "veo-3.1": "veo-3.1-lite",
        }
        base = aliases.get(raw.lower(), raw or "omni-1.2-flash")

    aspect = None
    inferred_res = str(image_size or "").strip().lower() or None
    size_norm = str(size or "").strip().lower()
    if size_norm:
        if "x" in size_norm:
            parts = size_norm.split("x", 1)
            try:
                w, h = int(parts[0]), int(parts[1])
                # For square (w == h), keep base landscape model key so we never fabricate
                # an unsupported upstream model key; square aspect is passed via aspect_ratio_override.
                aspect = "9:16" if h > w else "16:9"
                short_edge = min(w, h)
                if not inferred_res:
                    if short_edge <= 400:
                        inferred_res = "360p"
                    elif short_edge >= 2160:
                        inferred_res = "4k"
                    elif short_edge >= 1080:
                        inferred_res = "1080p"
            except Exception:
                aspect = None
        elif size_norm in {"portrait", "9:16"}:
            aspect = "9:16"
        elif size_norm in {"landscape", "16:9", "square", "1:1"}:
            aspect = "16:9"
        elif size_norm in {"360p", "720p", "1080p", "4k"} and not inferred_res:
            inferred_res = size_norm

    dur = None
    if seconds is not None and str(seconds).strip():
        try:
            dur = int(float(str(seconds).strip().rstrip("sS")))
        except Exception:
            dur = None

    class _VideoReqStub:
        def __init__(self, ar, d, res):
            self.aspect_ratio = ar
            self.duration = d
            self.image_size = res
            gen_cfg: Dict[str, Any] = {}
            if d is not None:
                gen_cfg["videoConfig"] = {"durationSeconds": d}
            if res:
                gen_cfg["imageSize"] = res
            self.generationConfig = gen_cfg or None
            self.model_extra = {
                k: v
                for k, v in (
                    ("aspectRatio", ar),
                    ("durationSeconds", d),
                    ("imageSize", res),
                )
                if v is not None
            }
            self.__pydantic_extra__ = dict(self.model_extra)

    resolved = resolve_model_name(
        base,
        request=_VideoReqStub(aspect, dur, inferred_res),
        images=[b"1"] if has_images else None,
        model_config=MODEL_CONFIG,
    )
    if resolved not in MODEL_CONFIG:
        if f"{base}-landscape" in MODEL_CONFIG:
            resolved = f"{base}-landscape"
        elif "veo_3_1_t2v_fast_landscape" in MODEL_CONFIG:
            resolved = "veo_3_1_t2v_fast_landscape"
    return resolved


async def _run_openai_video_job(
    *,
    video_id: str,
    model: str,
    requested_model: str,
    prompt: str,
    images: List[bytes],
    base_url_override: Optional[str],
    video_media_id: Optional[str] = None,
    video_bytes: Optional[bytes] = None,
    video_mime_type: Optional[str] = None,
    project_id_override: Optional[str] = None,
    project_name_override: Optional[str] = None,
    aspect_ratio_override: Optional[str] = None,
    count: int = 1,
    seed: Optional[int] = None,
    character_ids: Optional[List[str]] = None,
    reference_audio_id: Optional[str] = None,
    reference_audio_ids: Optional[List[str]] = None,
) -> None:
    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    last_progress = 10

    async def _on_submitted(
        operation_ids: List[str],
        token_id: Optional[int],
        project_id: Optional[str],
    ) -> None:
        cleaned_ops = [str(op).strip() for op in (operation_ids or []) if str(op).strip()]
        _ACTIVE_VIDEO_JOB_META[video_id] = {
            "operation_ids": cleaned_ops,
            "token_id": token_id,
            "project_id": project_id,
        }
        if db is not None and cleaned_ops:
            try:
                await db.update_task(
                    video_id,
                    status="in_progress",
                    progress=max(last_progress, 25),
                    scene_id=cleaned_ops[0],
                )
            except Exception:
                pass

    async def _on_progress(progress_value: int) -> None:
        nonlocal last_progress
        try:
            next_val = max(last_progress, min(int(progress_value), 99))
        except (TypeError, ValueError):
            return
        if next_val <= last_progress:
            return
        last_progress = next_val
        if db is not None:
            try:
                await db.update_task(
                    video_id, status="in_progress", progress=next_val
                )
            except Exception:
                pass

    cb_token = _ACTIVE_VIDEO_JOB_CALLBACKS.set(
        {"on_submitted": _on_submitted, "on_progress": _on_progress}
    )
    try:
        if db is not None:
            await db.update_task(video_id, status="in_progress", progress=10)
        collect_kwargs: Dict[str, Any] = {
            "base_url_override": base_url_override,
            "video_media_id": video_media_id,
            "video_bytes": video_bytes,
            "video_mime_type": video_mime_type,
            "requested_model": requested_model,
            "project_id_override": project_id_override,
            "project_name_override": project_name_override,
        }
        if aspect_ratio_override is not None:
            collect_kwargs["aspect_ratio_override"] = aspect_ratio_override
        if count and int(count) > 1:
            collect_kwargs["count"] = int(count)
        if seed is not None:
            collect_kwargs["seed"] = seed
        if character_ids:
            collect_kwargs["character_ids"] = character_ids
        if reference_audio_id:
            collect_kwargs["reference_audio_id"] = reference_audio_id
        if reference_audio_ids:
            collect_kwargs["reference_audio_ids"] = reference_audio_ids

        raw_result = await _collect_non_stream_result(
            model,
            prompt,
            images,
            **collect_kwargs,
        )
        payload = _parse_handler_result(raw_result)
        if isinstance(payload, dict) and "error" in payload:
            err_msg = str(
                (payload.get("error") or {}).get("message") or "Video generation failed"
            )
            if db is not None:
                await db.update_task(
                    video_id,
                    status="failed",
                    error_message=err_msg,
                    completed_at=time.time(),
                )
            return

        urls = _extract_urls_from_openai_payload(payload)
        if not urls:
            single = _extract_url_from_openai_payload(payload)
            if single:
                urls = [single]
        if db is not None:
            await db.update_task(
                video_id,
                status="completed",
                progress=100,
                result_urls=urls,
                completed_at=time.time(),
            )
    except asyncio.CancelledError:
        if db is not None:
            now_ts = time.time()
            try:
                await db.update_task(
                    video_id,
                    status="failed",
                    error_message="Video job cancelled",
                    completed_at=now_ts,
                )
            except Exception:
                pass
            meta_snapshot = _ACTIVE_VIDEO_JOB_META.get(video_id)
            if isinstance(meta_snapshot, dict):
                for op_id in meta_snapshot.get("operation_ids") or []:
                    cleaned_op = str(op_id or "").strip()
                    if cleaned_op and cleaned_op != video_id:
                        try:
                            await db.update_task(
                                cleaned_op,
                                status="failed",
                                error_message="Video job cancelled",
                                completed_at=now_ts,
                            )
                        except Exception:
                            pass
        raise
    except Exception as exc:
        if db is not None:
            try:
                await db.update_task(
                    video_id,
                    status="failed",
                    error_message=str(exc),
                    completed_at=time.time(),
                )
            except Exception:
                pass
    finally:
        _ACTIVE_VIDEO_JOB_CALLBACKS.reset(cb_token)
        _ACTIVE_VIDEO_JOBS.pop(video_id, None)
        _ACTIVE_VIDEO_JOB_META.pop(video_id, None)


@router.post("/v1/videos")
async def create_openai_video(
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Standard OpenAI Videos API (POST /v1/videos) returning an async job backed by SQLite tasks."""
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_openai_drain_response(drain_err)

    content_type = str(raw_request.headers.get("content-type") or "").lower()
    prompt = ""
    raw_model = "omni-1.2-flash"
    seconds: Optional[Any] = None
    size: Optional[str] = None
    explicit_aspect: Optional[str] = None
    image_size: Optional[str] = None
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    n: int = 1
    seed: Optional[int] = None
    character_ids: List[str] = []
    reference_audio_ids: List[str] = []
    images: List[bytes] = []

    if "application/json" in content_type or not content_type:
        try:
            body = await raw_request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        prompt = str(body.get("prompt") or "").strip()
        raw_model = str(body.get("model") or "omni-1.2-flash").strip()
        seconds = body.get("seconds") if body.get("seconds") is not None else body.get("duration")
        explicit_aspect = body.get("aspect_ratio") or body.get("aspectRatio")
        size = body.get("size") or explicit_aspect
        image_size = (
            body.get("imageSize")
            or body.get("image_size")
            or body.get("resolution")
            or body.get("quality")
        )
        raw_n = body.get("n") if body.get("n") is not None else body.get("count")
        if raw_n is not None:
            try:
                n = max(1, min(int(raw_n), 4))
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid parameter 'n'")
        if body.get("seed") is not None:
            try:
                seed = int(body["seed"])
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid parameter 'seed'")
        raw_char_ids = (
            body.get("character_ids")
            if body.get("character_ids") is not None
            else body.get("characterIds")
        )
        parsed_chars = _parse_json_string_list_field(
            raw_char_ids, field_name="character_ids"
        )
        raw_audio_ids = (
            body.get("reference_audio_ids")
            if body.get("reference_audio_ids") is not None
            else body.get("referenceAudioIds")
        )
        parsed_audio_ids = _parse_json_string_list_field(
            raw_audio_ids, field_name="reference_audio_ids"
        )
        raw_audio_id = (
            body.get("reference_audio_id")
            if body.get("reference_audio_id") is not None
            else body.get("referenceAudioId")
        )
        parsed_single_audio = _parse_json_string_list_field(
            raw_audio_id, field_name="reference_audio_id"
        )
        character_ids, reference_audio_ids = extract_character_and_audio_refs(
            character_ids=parsed_chars,
            reference_audio_ids=parsed_single_audio + parsed_audio_ids,
            extra_fields=body,
        )
        project_id = body.get("project_id") or body.get("projectId")
        project_name = body.get("project_name") or body.get("projectName")
        ref = body.get("input_reference") or body.get("image")
        if ref:
            if isinstance(ref, list):
                for item in ref:
                    images.append(await _read_upload_image_bytes(item, field_name="input_reference"))
            else:
                images.append(await _read_upload_image_bytes(ref, field_name="input_reference"))
    else:
        try:
            form = await raw_request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse form: {exc}") from exc
        prompt = str(form.get("prompt") or "").strip()
        raw_model = str(form.get("model") or "omni-1.2-flash").strip()
        seconds = form.get("seconds") or form.get("duration")
        explicit_aspect = (
            str(form.get("aspect_ratio") or form.get("aspectRatio") or "").strip()
            or None
        )
        size = str(form.get("size") or explicit_aspect or "").strip() or None
        image_size = (
            str(
                form.get("imageSize")
                or form.get("image_size")
                or form.get("resolution")
                or form.get("quality")
                or ""
            ).strip()
            or None
        )
        raw_n = form.get("n") if form.get("n") is not None else form.get("count")
        if raw_n is not None and str(raw_n).strip() != "":
            try:
                n = max(1, min(int(str(raw_n).strip()), 4))
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid parameter 'n'")
        raw_seed = form.get("seed")
        if raw_seed is not None and str(raw_seed).strip() != "":
            try:
                seed = int(str(raw_seed).strip())
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid parameter 'seed'")
        form_chars = _parse_form_string_list_field(
            form, ("character_ids", "characterIds"), field_name="character_ids"
        )
        form_audio_single = _parse_form_string_list_field(
            form,
            ("reference_audio_id", "referenceAudioId"),
            field_name="reference_audio_id",
        )
        form_audio_list = _parse_form_string_list_field(
            form,
            ("reference_audio_ids", "referenceAudioIds"),
            field_name="reference_audio_ids",
        )
        character_ids, reference_audio_ids = extract_character_and_audio_refs(
            character_ids=form_chars,
            reference_audio_ids=form_audio_single + form_audio_list,
        )
        project_id = str(form.get("project_id") or "").strip() or None
        project_name = str(form.get("project_name") or "").strip() or None
        for entry in list(form.getlist("input_reference")) + list(form.getlist("image")):
            if entry:
                images.append(await _read_upload_image_bytes(entry, field_name="input_reference"))

    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    aspect_ratio_override = _extract_openai_video_aspect_ratio_override(
        size, explicit_aspect
    )
    resolved_model = _resolve_openai_video_job_model(
        raw_model,
        size=size,
        seconds=seconds,
        image_size=image_size,
        has_images=bool(images),
    )
    model_cfg = MODEL_CONFIG.get(resolved_model)
    if not model_cfg or model_cfg.get("type") != "video":
        raise HTTPException(status_code=400, detail=f"Unsupported video model: {raw_model}")
    deprecated_msg = _get_deprecated_model_error(resolved_model) or _get_deprecated_model_error(raw_model)
    if deprecated_msg:
        return JSONResponse(
            status_code=410,
            content={"error": {"message": deprecated_msg, "type": "invalid_request_error", "code": "model_deprecated"}},
        )

    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    request_base_url = _get_request_base_url(raw_request)

    idem_payload = {
        "model": raw_model,
        "resolved_model": resolved_model,
        "prompt": prompt,
        "seconds": seconds,
        "size": size,
        "aspect_ratio_override": aspect_ratio_override,
        "image_size": image_size,
        "n": n,
        "seed": seed,
        "character_ids": character_ids or None,
        "reference_audio_ids": reference_audio_ids or None,
        "project_id": project_id,
        "project_name": project_name,
        "image_hashes": [hashlib.sha256(b).hexdigest() for b in images],
    }

    async def _create_job() -> JSONResponse:
        active_tokens = (
            await db.get_active_tokens() if hasattr(db, "get_active_tokens") else []
        )
        owner_token_id = (
            int(active_tokens[0].id)
            if active_tokens and getattr(active_tokens[0], "id", None) is not None
            else None
        )
        if owner_token_id is None:
            raise HTTPException(
                status_code=503, detail="No active Flow token available for video job"
            )
        video_id = f"video_{uuid.uuid4().hex[:24]}"
        now_dt = datetime.now(timezone.utc)
        task = Task(
            task_id=video_id,
            token_id=owner_token_id,
            model=resolved_model,
            prompt=prompt,
            status="queued",
            progress=0,
            created_at=now_dt,
        )
        await db.create_task(task)
        bg = asyncio.create_task(
            _run_openai_video_job(
                video_id=video_id,
                model=resolved_model,
                requested_model=raw_model,
                prompt=prompt,
                images=images,
                base_url_override=request_base_url,
                project_id_override=project_id,
                project_name_override=project_name,
                aspect_ratio_override=aspect_ratio_override,
                count=n,
                seed=seed,
                character_ids=character_ids or None,
                reference_audio_ids=reference_audio_ids or None,
            )
        )
        _ACTIVE_VIDEO_JOBS[video_id] = bg
        return JSONResponse(content=_serialize_openai_video_job(task))

    return await _run_with_idempotency(
        "videos_create", raw_request, _create_job, request_payload=idem_payload
    )


@router.get("/v1/videos")
async def list_openai_videos(
    limit: int = Query(20, ge=1, le=100),
    after: Optional[str] = Query(None),
    order: str = Query("desc"),
    api_key: str = Depends(verify_api_key_flexible),
):
    """List video generation jobs (GET /v1/videos)."""
    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    target = limit + 1
    matched: List[Task] = []
    cursor = after
    seen_cursors: set[str] = set()
    list_fn = db.list_tasks
    supports_prefix = False
    try:
        supports_prefix = "task_id_prefix" in inspect.signature(list_fn).parameters
    except (TypeError, ValueError):
        supports_prefix = False

    # Page through db.list_tasks (which may clamp single-call limits to <=100) so
    # limit=100 accurately detects the 101st video_* row for has_more while filtering
    # out non-video_* internal operation rows.
    for _ in range(25):
        remaining = target - len(matched)
        if remaining <= 0:
            break
        fetch_limit = min(100, remaining if supports_prefix else max(remaining, 20))
        list_kwargs: Dict[str, Any] = {
            "limit": fetch_limit,
            "after": cursor,
            "order": order,
        }
        if supports_prefix:
            list_kwargs["task_id_prefix"] = "video_"
        batch = await list_fn(**list_kwargs)
        if not batch:
            break
        for task in batch:
            tid = str(getattr(task, "task_id", "") or "")
            if tid.startswith("video_"):
                matched.append(task)
                if len(matched) >= target:
                    break
        if len(matched) >= target:
            break
        if len(batch) < fetch_limit:
            break
        next_cursor = str(getattr(batch[-1], "task_id", "") or "")
        if not next_cursor or next_cursor == cursor or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    has_more = len(matched) > limit
    page = matched[:limit]
    data = [_serialize_openai_video_job(t) for t in page]
    return {
        "object": "list",
        "data": data,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
        "has_more": has_more,
    }


@router.get("/v1/videos/{video_id}")
async def get_openai_video(
    video_id: str,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Retrieve a single video generation job (GET /v1/videos/{video_id})."""
    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    task = await db.get_task(video_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Video job '{video_id}' not found")
    return _serialize_openai_video_job(task)


@router.api_route("/v1/videos/{video_id}/content", methods=["GET", "HEAD"])
async def get_openai_video_content(
    video_id: str,
    raw_request: Request = None,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Download completed MP4 video content (GET/HEAD /v1/videos/{video_id}/content) with HTTP Range support."""
    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    task = await db.get_task(video_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Video job '{video_id}' not found")
    if str(task.status or "").lower() != "completed" or not task.result_urls:
        raise HTTPException(
            status_code=409,
            detail=f"Video job '{video_id}' is not completed (status={task.status})",
        )
    source_url = task.result_urls[0]
    is_head = (
        raw_request is not None
        and str(getattr(raw_request, "method", "GET") or "GET").upper() == "HEAD"
    )
    range_header = ""
    if raw_request is not None:
        req_headers = getattr(raw_request, "headers", None)
        if req_headers:
            range_header = str(
                req_headers.get("range") or req_headers.get("Range") or ""
            ).strip()

    base_headers = {
        "Content-Disposition": f'inline; filename="{video_id}.mp4"',
        "Accept-Ranges": "bytes",
    }

    video_bytes = (
        await _read_local_tmp_cache_bytes(source_url)
        if "/tmp/" in source_url
        else None
    )

    if not video_bytes and is_head:
        # For HEAD on a remote URL, probe metadata via upstream HEAD (or Range: bytes=0-0
        # fallback) with manual SSRF-validated redirects instead of downloading the full MP4.
        await _validate_remote_media_url(source_url)

        async def _probe_remote_head(
            method: str,
            *,
            headers: Optional[Dict[str, str]] = None,
            stream: bool = False,
        ) -> Any:
            last_exc: Optional[Exception] = None
            resp = None
            for attempt in range(3):
                fresh_session: Optional[AsyncSession] = None
                try:
                    if attempt == 0:
                        session = _get_shared_media_session()
                    else:
                        fresh_session = AsyncSession()
                        session = fresh_session
                    req_kwargs: Dict[str, Any] = {"timeout": 60}
                    if headers:
                        req_kwargs["headers"] = headers
                    if stream:
                        req_kwargs["stream"] = True
                    resp = await _request_validated_remote_media(
                        session,
                        source_url,
                        method=method,
                        **req_kwargs,
                    )
                    last_exc = None
                    break
                except HTTPException:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        await close_http_sessions()
                    if attempt < 2:
                        await asyncio.sleep(0.2 * (attempt + 1))
                finally:
                    if fresh_session is not None:
                        try:
                            await fresh_session.close()
                        except Exception:
                            pass
            if last_exc is not None or resp is None:
                raise HTTPException(
                    status_code=502,
                    detail=f"Failed to fetch video content: {last_exc}",
                )
            return resp

        head_resp = await _probe_remote_head("HEAD")
        head_status = int(getattr(head_resp, "status_code", 0) or 0)
        head_headers = getattr(head_resp, "headers", None)
        total_size: Optional[int] = None
        if head_status in {200, 206}:
            total_size = _parse_total_size_from_content_range(
                _get_header_case_insensitive(head_headers, "content-range")
            )
            if total_size is None:
                cl_raw = _get_header_case_insensitive(head_headers, "content-length")
                if cl_raw is not None:
                    try:
                        parsed_cl = int(cl_raw)
                        if parsed_cl >= 0:
                            total_size = parsed_cl
                    except ValueError:
                        pass
        await _close_http_response_quietly(head_resp)

        if head_status not in {200, 206, 403, 405, 501}:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch video content (HTTP {head_status})",
            )

        if head_status in {403, 405, 501} or total_size is None:
            range_resp = await _probe_remote_head(
                "GET", headers={"Range": "bytes=0-0"}, stream=True
            )
            range_status = int(getattr(range_resp, "status_code", 0) or 0)
            range_headers = getattr(range_resp, "headers", None)
            if range_status == 206:
                total_size = _parse_total_size_from_content_range(
                    _get_header_case_insensitive(range_headers, "content-range")
                )
            elif range_status == 200:
                cl_raw = _get_header_case_insensitive(range_headers, "content-length")
                if cl_raw is not None:
                    try:
                        parsed_cl = int(cl_raw)
                        if parsed_cl >= 0:
                            total_size = parsed_cl
                    except ValueError:
                        pass
            await _close_http_response_quietly(range_resp)
            if head_status not in {200, 206} and range_status not in {200, 206}:
                raise HTTPException(
                    status_code=502,
                    detail=f"Failed to fetch video content (HTTP {range_status})",
                )

        if range_header and total_size is not None:
            parsed_range, is_valid = _parse_http_byte_range(range_header, total_size)
            if not is_valid or parsed_range is None:
                return Response(
                    content=b"",
                    status_code=416,
                    media_type="video/mp4",
                    headers={
                        **base_headers,
                        "Content-Range": f"bytes */{total_size}",
                        "Content-Length": "0",
                    },
                )
            start, end = parsed_range
            return Response(
                content=b"",
                status_code=206,
                media_type="video/mp4",
                headers={
                    **base_headers,
                    "Content-Range": f"bytes {start}-{end}/{total_size}",
                    "Content-Length": str(end - start + 1),
                },
            )

        out_headers = dict(base_headers)
        if total_size is not None:
            out_headers["Content-Length"] = str(total_size)
        return Response(
            content=b"",
            status_code=200,
            media_type="video/mp4",
            headers=out_headers,
        )

    if not video_bytes:
        await _validate_remote_media_url(source_url)
        last_exc: Optional[Exception] = None
        resp = None
        for attempt in range(3):
            fresh_session: Optional[AsyncSession] = None
            try:
                if attempt == 0:
                    session = _get_shared_media_session()
                else:
                    fresh_session = AsyncSession()
                    session = fresh_session
                resp = await _request_validated_remote_media(
                    session, source_url, method="GET", timeout=60
                )
                last_exc = None
                break
            except HTTPException:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    # Drop the shared keep-alive session on stale socket reset (e.g. curl 55/56).
                    await close_http_sessions()
                if attempt < 2:
                    await asyncio.sleep(0.2 * (attempt + 1))
            finally:
                if fresh_session is not None:
                    try:
                        await fresh_session.close()
                    except Exception:
                        pass
        if last_exc is not None or resp is None:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch video content: {last_exc}",
            )
        if resp.status_code != 200 or not resp.content:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch video content (HTTP {resp.status_code})",
            )
        video_bytes = bytes(resp.content)

    total_size = len(video_bytes)

    if range_header:
        parsed_range, is_valid = _parse_http_byte_range(range_header, total_size)
        if not is_valid or parsed_range is None:
            return Response(
                content=b"",
                status_code=416,
                media_type="video/mp4",
                headers={
                    **base_headers,
                    "Content-Range": f"bytes */{total_size}",
                    "Content-Length": "0",
                },
            )
        start, end = parsed_range
        chunk = video_bytes[start : end + 1]
        return Response(
            content=b"" if is_head else chunk,
            status_code=206,
            media_type="video/mp4",
            headers={
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{total_size}",
                "Content-Length": str(len(chunk)),
            },
        )

    return Response(
        content=b"" if is_head else video_bytes,
        status_code=200,
        media_type="video/mp4",
        headers={
            **base_headers,
            "Content-Length": str(total_size),
        },
    )


@router.delete("/v1/videos/{video_id}")
async def delete_openai_video(
    video_id: str,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Cancel (locally and best-effort upstream via CK0Pk) and delete a video job."""
    bg = _ACTIVE_VIDEO_JOBS.pop(video_id, None)
    initial_meta = _ACTIVE_VIDEO_JOB_META.get(video_id)
    job_meta: Dict[str, Any] = dict(initial_meta) if isinstance(initial_meta, dict) else {}
    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    task = await db.get_task(video_id) if hasattr(db, "get_task") else None
    if task is None and bg is None:
        _ACTIVE_VIDEO_JOB_META.pop(video_id, None)
        raise HTTPException(status_code=404, detail=f"Video job '{video_id}' not found")

    # Cancel and await the local background task FIRST so a racing completion
    # cannot submit new operations or overwrite the cancelled/deleted DB state.
    if bg is not None:
        if not bg.done():
            bg.cancel()
        try:
            await asyncio.wait_for(bg, timeout=10.0)
        except asyncio.CancelledError:
            current_task = asyncio.current_task()
            if current_task is not None and current_task.cancelling() > 0:
                raise
        except (asyncio.TimeoutError, Exception):
            pass

    final_meta = _ACTIVE_VIDEO_JOB_META.pop(video_id, None)
    if isinstance(final_meta, dict):
        for k, v in final_meta.items():
            if v is not None:
                job_meta[k] = v

    # Re-read task after bg stops in case _on_submitted recorded scene_id just before cancel
    refreshed_task = await db.get_task(video_id) if hasattr(db, "get_task") else None
    if refreshed_task is not None:
        task = refreshed_task

    # Best-effort upstream Flow cancellation via CK0Pk when job had active operation IDs
    upstream_cancelled = False
    op_ids: List[str] = []
    meta_token_id: Optional[int] = None
    meta_project_id: Optional[str] = None
    if job_meta:
        op_ids = [
            str(oid).strip()
            for oid in (job_meta.get("operation_ids") or [])
            if str(oid).strip()
        ]
        meta_token_id = job_meta.get("token_id")
        meta_project_id = job_meta.get("project_id")
    if (
        task is not None
        and str(getattr(task, "scene_id", "") or "").strip()
    ):
        scene_op = str(task.scene_id).strip()
        if scene_op and scene_op not in op_ids:
            # Include scene_id if job was cancelled/in-progress/queued/processing
            if bg is not None or str(getattr(task, "status", "") or "").lower() in {
                "queued",
                "in_progress",
                "processing",
                "failed",
            }:
                op_ids.append(scene_op)
    if meta_token_id is None and task is not None:
        meta_token_id = getattr(task, "token_id", None)

    flow_client = getattr(handler, "flow_client", None)
    cancel_fn = (
        getattr(flow_client, "cancel_media_generation", None)
        if flow_client is not None
        else None
    )
    if op_ids and callable(cancel_fn) and inspect.iscoroutinefunction(cancel_fn):
        token_obj = None
        if meta_token_id is not None and hasattr(db, "get_token"):
            try:
                token_obj = await db.get_token(int(meta_token_id))
            except Exception:
                token_obj = None
        for op_id in op_ids:
            try:
                await cancel_fn(
                    op_id,
                    at=getattr(token_obj, "at", None),
                    token_id=meta_token_id,
                    google_cookies=getattr(token_obj, "google_cookies", None),
                    project_id=meta_project_id,
                )
                upstream_cancelled = True
            except Exception as cancel_err:
                debug_logger.log_warning(
                    f"[VIDEO DELETE] Upstream CK0Pk cancel failed for {video_id} (op={op_id}), continuing local cancel: {cancel_err}"
                )

    # Clean up any duplicate/orphaned internal operation rows in tasks
    for op_id in op_ids:
        if op_id and op_id != video_id and hasattr(db, "delete_task"):
            try:
                await db.delete_task(op_id)
            except Exception:
                pass

    deleted = await db.delete_task(video_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Video job '{video_id}' not found")
    return {
        "id": video_id,
        "object": "video.deleted",
        "deleted": True,
        "upstream_cancelled": upstream_cancelled,
    }


class OpenAIVideoRemixRequest(BaseModel):
    prompt: str
    model: Optional[str] = None


@router.post("/v1/videos/{video_id}/remix")
async def remix_openai_video(
    video_id: str,
    request: OpenAIVideoRemixRequest,
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Remix an existing completed video with a new prompt (POST /v1/videos/{video_id}/remix)."""
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_openai_drain_response(drain_err)
    prompt = str(request.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    handler = _ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    source_task = await db.get_task(video_id)
    if not source_task:
        raise HTTPException(status_code=404, detail=f"Video job '{video_id}' not found")
    if str(source_task.status or "").lower() != "completed" or not source_task.result_urls:
        raise HTTPException(
            status_code=409,
            detail=f"Source video '{video_id}' is not completed",
        )

    async def _create_remix_job() -> JSONResponse:
        source_url = source_task.result_urls[0]
        source_bytes, source_mime, _ = await _load_flow_tool_video_bytes(source_url)
        resolved_model = _resolve_openai_video_job_model(
            request.model or "omni-1.2-flash-edit", remix=True
        )
        new_video_id = f"video_{uuid.uuid4().hex[:24]}"
        now_dt = datetime.now(timezone.utc)
        owner_token_id = getattr(source_task, "token_id", None)
        if not owner_token_id:
            active_tokens = (
                await db.get_active_tokens() if hasattr(db, "get_active_tokens") else []
            )
            owner_token_id = (
                int(active_tokens[0].id)
                if active_tokens and getattr(active_tokens[0], "id", None) is not None
                else None
            )
        if owner_token_id is None:
            raise HTTPException(
                status_code=503, detail="No active Flow token available for video remix"
            )
        new_task = Task(
            task_id=new_video_id,
            token_id=int(owner_token_id),
            model=resolved_model,
            prompt=prompt,
            status="queued",
            progress=0,
            created_at=now_dt,
        )
        await db.create_task(new_task)
        bg = asyncio.create_task(
            _run_openai_video_job(
                video_id=new_video_id,
                model=resolved_model,
                requested_model=request.model or resolved_model,
                prompt=prompt,
                images=[],
                base_url_override=_get_request_base_url(raw_request),
                video_bytes=source_bytes,
                video_mime_type=source_mime or "video/mp4",
            )
        )
        _ACTIVE_VIDEO_JOBS[new_video_id] = bg
        resp_obj = _serialize_openai_video_job(new_task)
        resp_obj["remixed_from_video_id"] = video_id
        return JSONResponse(content=resp_obj)

    return await _run_with_idempotency(
        "videos_remix",
        raw_request,
        _create_remix_job,
        request_payload={
            "video_id": video_id,
            "prompt": prompt,
            "model": request.model,
        },
    )


@router.post("/v1beta/models/{model}:predict")
@router.post("/models/{model}:predict")
async def predict_imagen(
    model: str,
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Gemini / Vertex AI Imagen :predict endpoint."""
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_gemini_drain_response(drain_err)

    try:
        body = await raw_request.json()
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content=_build_gemini_error_payload(400, f"Invalid JSON body: {exc}"),
        )
    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content=_build_gemini_error_payload(400, "Request body must be a JSON object"),
        )

    instances = body.get("instances")
    if not isinstance(instances, list) or not instances:
        return JSONResponse(
            status_code=400,
            content=_build_gemini_error_payload(400, "instances must be a non-empty list"),
        )
    first_inst = instances[0] if isinstance(instances[0], dict) else {}
    prompt = str(first_inst.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse(
            status_code=400,
            content=_build_gemini_error_payload(400, "instances[0].prompt cannot be empty"),
        )

    params = body.get("parameters") if isinstance(body.get("parameters"), dict) else {}
    try:
        sample_count = max(1, min(int(params.get("sampleCount") or 1), 4))
    except Exception:
        sample_count = 1
    aspect_ratio = params.get("aspectRatio") or params.get("aspect_ratio")
    seed = params.get("seed")
    if seed is not None:
        try:
            seed = int(seed)
        except Exception:
            seed = None
    output_options = (
        params.get("outputOptions")
        if isinstance(params.get("outputOptions"), dict)
        else {}
    )
    mime_pref = str(output_options.get("mimeType") or "").strip().lower()
    output_format = None
    if mime_pref in {"image/jpeg", "image/jpg"}:
        output_format = "jpeg"
    elif mime_pref == "image/webp":
        output_format = "webp"
    elif mime_pref == "image/png":
        output_format = "png"

    try:
        img_resp = await _execute_openai_images_request(
            raw_model=model,
            prompt=prompt,
            images=[],
            n=sample_count,
            size=None,
            quality=params.get("imageSize") or params.get("quality"),
            response_format="b64_json",
            thinking_level=params.get("thinkingLevel"),
            aspect_ratio_explicit=aspect_ratio,
            raw_request=raw_request,
            seed=seed,
            output_format=output_format,
            project_id=params.get("projectId") or params.get("project_id"),
            project_name=params.get("projectName") or params.get("project_name"),
        )
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_gemini_error_payload(exc.status_code, str(exc.detail)),
        )

    if img_resp.status_code != 200:
        try:
            err_body = json.loads(img_resp.body.decode("utf-8"))
            err_msg = (err_body.get("error") or {}).get("message") or "Prediction failed"
        except Exception:
            err_msg = "Prediction failed"
        return JSONResponse(
            status_code=img_resp.status_code,
            content=_build_gemini_error_payload(img_resp.status_code, str(err_msg)),
        )

    parsed = json.loads(img_resp.body.decode("utf-8"))
    predictions: List[Dict[str, Any]] = []
    for item in parsed.get("data") or []:
        b64 = item.get("b64_json") or ""
        if b64:
            detected_mime = f"image/{output_format or 'png'}"
            try:
                header_bytes = base64.b64decode(b64[:64])
                if header_bytes:
                    detected_mime = _detect_image_mime_type(header_bytes)
            except Exception:
                pass
            predictions.append(
                {
                    "bytesBase64Encoded": b64,
                    "mimeType": detected_mime,
                }
            )
    return JSONResponse(content={"predictions": predictions})


_MCP_PROTOCOL_VERSION = "2025-03-26"
_MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "generate_image",
        "description": "Generate one or more images via Google Flow (Imagen / Nano Banana / Gemini Image).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text prompt describing the image."},
                "model": {
                    "type": "string",
                    "description": "Model name (e.g. gemini-3.1-flash-image-landscape, imagen-4).",
                    "default": "gemini-3.1-flash-image-landscape",
                },
                "n": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
                "size": {"type": "string", "description": "Optional size like 1024x1024 or 1792x1024."},
                "aspect_ratio": {"type": "string", "description": "Optional aspect ratio like 16:9, 9:16, 1:1."},
                "quality": {"type": "string", "description": "Optional quality tier (1k, 2k, 4k, hd)."},
                "output_format": {"type": "string", "enum": ["png", "jpeg", "webp"]},
                "seed": {"type": "integer"},
                "project_id": {"type": "string"},
                "project_name": {"type": "string"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "edit_image",
        "description": "Edit or compose an image using reference image URLs or data URIs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Editing instructions."},
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of reference image URLs or base64 data URIs.",
                },
                "model": {"type": "string", "default": "gemini-3.1-flash-image-landscape"},
                "n": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
                "aspect_ratio": {"type": "string"},
                "quality": {"type": "string"},
                "output_format": {"type": "string", "enum": ["png", "jpeg", "webp"]},
                "seed": {"type": "integer"},
                "project_id": {"type": "string"},
            },
            "required": ["prompt", "images"],
        },
    },
    {
        "name": "generate_video",
        "description": "Submit an async video generation job (Veo 3.1 / Omni 1.2) and return the video job ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text prompt describing the video."},
                "model": {"type": "string", "default": "omni-1.2-flash"},
                "size": {"type": "string", "description": "Optional WxH size (e.g. 1280x720, 720x1280)."},
                "seconds": {"type": "string", "description": "Optional duration in seconds (e.g. 5, 8, 10)."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "get_video_status",
        "description": "Retrieve the status and output URLs of a video generation job by video_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_id": {"type": "string", "description": "Video job ID returned by generate_video."},
            },
            "required": ["video_id"],
        },
    },
    {
        "name": "list_models",
        "description": "List available active Flow2API models, optionally filtered by type (image, video, audio).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["image", "video", "audio"]},
                "include_deprecated": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "get_capabilities",
        "description": "Return live Flow2API capabilities, token pool summary, queue status, and supported endpoints.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


async def _build_flow_capabilities_snapshot() -> Dict[str, Any]:
    active_models = [
        (mid, cfg) for mid, cfg in MODEL_CONFIG.items() if not cfg.get("deprecated", False)
    ]
    by_type: Dict[str, int] = {}
    for _, cfg in active_models:
        mtype = str(cfg.get("type") or "unknown")
        by_type[mtype] = by_type.get(mtype, 0) + 1

    tokens_summary = {"active": 0, "imageEnabled": 0, "videoEnabled": 0}
    queue_summary: Dict[str, Any] = {"draining": False}
    if generation_handler is not None:
        db = getattr(generation_handler, "db", None) or getattr(
            getattr(generation_handler, "token_manager", None), "db", None
        )
        if db is not None and hasattr(db, "get_active_tokens"):
            try:
                active_tokens = await db.get_active_tokens()
                tokens_summary = {
                    "active": len(active_tokens),
                    "imageEnabled": sum(
                        1 for t in active_tokens if bool(getattr(t, "image_enabled", True))
                    ),
                    "videoEnabled": sum(
                        1 for t in active_tokens if bool(getattr(t, "video_enabled", False))
                    ),
                }
            except Exception:
                pass
        gq = _get_generation_queue()
        if gq is not None:
            if hasattr(gq, "get_status"):
                try:
                    status_obj = gq.get_status()
                    if isinstance(status_obj, dict):
                        queue_summary = dict(status_obj)
                except Exception:
                    pass
            try:
                queue_summary["draining"] = (
                    bool(gq.is_draining()) if hasattr(gq, "is_draining") else False
                )
            except Exception:
                queue_summary.setdefault("draining", False)
            try:
                if hasattr(gq, "in_flight_total"):
                    base_in_flight = int(gq.in_flight_total())
                    video_lane = queue_summary.get("video")
                    video_lane_in_flight = (
                        int(video_lane.get("active") or 0)
                        + int(video_lane.get("queued") or 0)
                        if isinstance(video_lane, dict)
                        else 0
                    )
                    active_vid_jobs = get_active_video_job_count()
                    total_in_flight = base_in_flight + max(
                        0, active_vid_jobs - video_lane_in_flight
                    )
                    queue_summary["in_flight_total"] = total_in_flight
                    queue_summary["ready_for_restart"] = total_in_flight == 0
            except Exception:
                pass
        queue_summary["active_video_jobs"] = get_active_video_job_count()

    catalog_sync_summary: Optional[Dict[str, Any]] = None
    try:
        catalog_sync_mgr = (
            getattr(generation_handler, "model_catalog_sync", None)
            if generation_handler is not None
            else None
        )
        if catalog_sync_mgr is not None and hasattr(catalog_sync_mgr, "get_status"):
            st_obj = catalog_sync_mgr.get_status()
            if isinstance(st_obj, dict):
                live_video = int(st_obj.get("live_video_key_count") or 0)
                live_image = int(st_obj.get("live_image_key_count") or 0)
                catalog_sync_summary = {
                    **st_obj,
                    "lastSyncedAt": st_obj.get("last_sync_at"),
                    "liveModelCount": live_video + live_image,
                    "unmappedLiveKeys": st_obj.get("unmapped_live_keys") or [],
                }
    except Exception:
        pass

    return {
        "service": "flow2api",
        "endpoints": {
            "openai_chat": "/v1/chat/completions",
            "openai_images": "/v1/images/generations",
            "openai_image_edits": "/v1/images/edits",
            "openai_videos": "/v1/videos",
            "openai_audio_speech": "/v1/audio/speech",
            "openai_models": "/v1/models",
            "gemini_generate_content": "/v1beta/models/{model}:generateContent",
            "gemini_predict": "/v1beta/models/{model}:predict",
            "generations_status": "/v1/generations/{request_id}",
            "flow_projects": "/v1/flow/projects",
            "flow_media": "/v1/flow/media/{media_id}",
            "flow_media_archive": "/v1/flow/media/archive",
            "flow_media_restore": "/v1/flow/media/restore",
            "flow_capabilities": "/v1/flow/capabilities",
            "mcp": "/mcp",
            "ready": "/ready",
            "metrics": "/metrics",
        },
        "mcp": {
            "endpoint": "/mcp",
            "transport": "streamable-http",
            "protocolVersion": _MCP_PROTOCOL_VERSION,
            "tools": [t["name"] for t in _MCP_TOOLS],
        },
        "models": {
            "total": len(MODEL_CONFIG),
            "active": len(active_models),
            "deprecated": len(MODEL_CONFIG) - len(active_models),
            "byType": by_type,
        },
        "tokens": tokens_summary,
        "queue": queue_summary,
        "catalogSync": catalog_sync_summary,
        "runtimePerf": get_runtime_perf_summary(),
    }


@router.get("/v1/flow/capabilities")
async def get_flow_capabilities(
    api_key: str = Depends(verify_api_key_flexible),
):
    """Return Flow2API live capabilities, model counts, token pool summary, and endpoints."""
    return JSONResponse(content=await _build_flow_capabilities_snapshot())


def _mcp_jsonrpc_result(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _mcp_jsonrpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _mcp_tool_content(payload: Any, *, is_error: bool = False) -> Dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    out: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        out["isError"] = True
    return out


async def _dispatch_mcp_tool(
    name: str,
    arguments: Dict[str, Any],
    raw_request: Request,
) -> Dict[str, Any]:
    if name == "list_models":
        filter_type = str(arguments.get("type") or "").strip().lower()
        include_dep = bool(arguments.get("include_deprecated", False))
        models_out = []
        for mid, cfg in MODEL_CONFIG.items():
            if not include_dep and cfg.get("deprecated", False):
                continue
            if filter_type and str(cfg.get("type") or "").lower() != filter_type:
                continue
            models_out.append({"id": mid, "type": cfg.get("type"), "deprecated": bool(cfg.get("deprecated", False))})
        return _mcp_tool_content({"models": models_out, "count": len(models_out)})

    if name == "get_capabilities":
        return _mcp_tool_content(await _build_flow_capabilities_snapshot())

    if name == "generate_image":
        prompt = str(arguments.get("prompt") or "").strip()
        if not prompt:
            return _mcp_tool_content("prompt is required", is_error=True)
        resp = await _execute_openai_images_request(
            raw_model=str(arguments.get("model") or "gemini-3.1-flash-image-landscape"),
            prompt=prompt,
            images=[],
            n=max(1, min(int(arguments.get("n") or 1), 4)),
            size=arguments.get("size"),
            quality=arguments.get("quality"),
            response_format="url",
            thinking_level=arguments.get("thinking_level"),
            aspect_ratio_explicit=arguments.get("aspect_ratio"),
            raw_request=raw_request,
            seed=arguments.get("seed"),
            output_format=arguments.get("output_format"),
            project_id=arguments.get("project_id"),
            project_name=arguments.get("project_name"),
        )
        body = json.loads(resp.body.decode("utf-8"))
        return _mcp_tool_content(body, is_error=(resp.status_code != 200))

    if name == "edit_image":
        prompt = str(arguments.get("prompt") or "").strip()
        raw_images = arguments.get("images")
        if not prompt:
            return _mcp_tool_content("prompt is required", is_error=True)
        if not isinstance(raw_images, list) or not raw_images:
            return _mcp_tool_content("images must be a non-empty list", is_error=True)
        decoded_images: List[bytes] = []
        for ref in raw_images:
            img_bytes = await _load_image_bytes_from_uri(str(ref))
            if img_bytes:
                decoded_images.append(img_bytes)
        if not decoded_images:
            return _mcp_tool_content("Failed to load any reference images", is_error=True)
        resp = await _execute_openai_images_request(
            raw_model=str(arguments.get("model") or "gemini-3.1-flash-image-landscape"),
            prompt=prompt,
            images=decoded_images,
            n=max(1, min(int(arguments.get("n") or 1), 4)),
            size=arguments.get("size"),
            quality=arguments.get("quality"),
            response_format="url",
            thinking_level=arguments.get("thinking_level"),
            aspect_ratio_explicit=arguments.get("aspect_ratio"),
            raw_request=raw_request,
            seed=arguments.get("seed"),
            output_format=arguments.get("output_format"),
            project_id=arguments.get("project_id"),
            project_name=arguments.get("project_name"),
        )
        body = json.loads(resp.body.decode("utf-8"))
        return _mcp_tool_content(body, is_error=(resp.status_code != 200))

    if name == "generate_video":
        drain_err = _check_generation_drain()
        if drain_err is not None:
            return _mcp_tool_content(
                {
                    "error": {
                        "message": str(drain_err),
                        "type": "service_unavailable",
                        "code": "server_draining",
                        "retry_after_seconds": drain_err.retry_after_seconds,
                    }
                },
                is_error=True,
            )
        prompt = str(arguments.get("prompt") or "").strip()
        if not prompt:
            return _mcp_tool_content("prompt is required", is_error=True)
        raw_model = str(arguments.get("model") or "omni-1.2-flash").strip()
        resolved_model = _resolve_openai_video_job_model(
            raw_model,
            size=arguments.get("size"),
            seconds=arguments.get("seconds"),
        )
        deprecated_msg = _get_deprecated_model_error(
            resolved_model
        ) or _get_deprecated_model_error(raw_model)
        if deprecated_msg:
            return _mcp_tool_content(
                {
                    "error": {
                        "message": deprecated_msg,
                        "type": "invalid_request_error",
                        "code": "model_deprecated",
                    }
                },
                is_error=True,
            )
        model_cfg = MODEL_CONFIG.get(resolved_model)
        if not model_cfg or model_cfg.get("type") != "video":
            return _mcp_tool_content(
                f"Unsupported video model: {raw_model}", is_error=True
            )
        handler = _ensure_generation_handler()
        db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
        if db is None:
            return _mcp_tool_content("Database unavailable", is_error=True)
        active_tokens = (
            await db.get_active_tokens() if hasattr(db, "get_active_tokens") else []
        )
        owner_token_id = (
            int(active_tokens[0].id)
            if active_tokens and getattr(active_tokens[0], "id", None) is not None
            else None
        )
        if owner_token_id is None:
            return _mcp_tool_content("No active Flow token available", is_error=True)
        video_id = f"video_{uuid.uuid4().hex[:24]}"
        task = Task(
            task_id=video_id,
            token_id=owner_token_id,
            model=resolved_model,
            prompt=prompt,
            status="queued",
            progress=0,
            created_at=datetime.now(timezone.utc),
        )
        await db.create_task(task)
        bg = asyncio.create_task(
            _run_openai_video_job(
                video_id=video_id,
                model=resolved_model,
                requested_model=raw_model,
                prompt=prompt,
                images=[],
                base_url_override=_get_request_base_url(raw_request),
            )
        )
        _ACTIVE_VIDEO_JOBS[video_id] = bg
        return _mcp_tool_content(_serialize_openai_video_job(task))

    if name == "get_video_status":
        video_id = str(arguments.get("video_id") or "").strip()
        if not video_id:
            return _mcp_tool_content("video_id is required", is_error=True)
        handler = _ensure_generation_handler()
        db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
        if db is None:
            return _mcp_tool_content("Database unavailable", is_error=True)
        task = await db.get_task(video_id)
        if not task:
            return _mcp_tool_content(f"Video job '{video_id}' not found", is_error=True)
        return _mcp_tool_content(_serialize_openai_video_job(task))

    raise KeyError(name)


@router.post("/mcp")
async def mcp_streamable_http_endpoint(
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Built-in Streamable HTTP MCP server (JSON-RPC 2.0)."""
    try:
        payload = await raw_request.json()
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content=_mcp_jsonrpc_error(None, -32700, f"Parse error: {exc}"),
        )
    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content=_mcp_jsonrpc_error(None, -32600, "Invalid Request: expected JSON object"),
        )

    req_id = payload.get("id")
    method = str(payload.get("method") or "").strip()
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

    if method == "notifications/initialized":
        return Response(status_code=204)

    if method == "initialize":
        return JSONResponse(
            content=_mcp_jsonrpc_result(
                req_id,
                {
                    "protocolVersion": _MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "flow2api", "version": "1.0.0"},
                },
            )
        )

    if method == "ping":
        return JSONResponse(content=_mcp_jsonrpc_result(req_id, {}))

    if method == "tools/list":
        return JSONResponse(content=_mcp_jsonrpc_result(req_id, {"tools": _MCP_TOOLS}))

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        if not tool_name:
            return JSONResponse(
                content=_mcp_jsonrpc_error(req_id, -32602, "Missing tool name")
            )
        try:
            result = await _dispatch_mcp_tool(tool_name, tool_args, raw_request)
            return JSONResponse(content=_mcp_jsonrpc_result(req_id, result))
        except KeyError:
            return JSONResponse(
                content=_mcp_jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name}")
            )
        except HTTPException as exc:
            return JSONResponse(
                content=_mcp_jsonrpc_result(
                    req_id, _mcp_tool_content(str(exc.detail), is_error=True)
                )
            )
        except Exception as exc:
            return JSONResponse(
                content=_mcp_jsonrpc_result(
                    req_id, _mcp_tool_content(str(exc), is_error=True)
                )
            )

    return JSONResponse(
        content=_mcp_jsonrpc_error(req_id, -32601, f"Method not found: {method}")
    )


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
