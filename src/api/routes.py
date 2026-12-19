"""API routes for OpenAI-compatible and Gemini generateContent endpoints."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import asyncio
import base64
import binascii
import ipaddress
import json
import mimetypes
import re
import shutil
import socket
import time
from urllib.parse import urlparse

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
)
from ..services.egress_failover import is_proxy_transport_error
from ..services.generation_handler import (
    MAX_TOKEN_FAILOVER_ATTEMPTS,
    MODEL_CONFIG,
    GenerationHandler,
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
_SHARED_MEDIA_SESSION_LOOP: Optional[asyncio.AbstractEventLoop] = None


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
    seed: Optional[int] = None
    video_bytes: Optional[bytes] = None
    video_mime_type: Optional[str] = None
    video_duration_seconds: Optional[float] = None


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
    return {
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
        response = await session.get(
            cleaned,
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

    prompt = "\n".join(part for part in prompt_parts if part).strip()
    return prompt, images, video_media_id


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
) -> tuple[str, List[bytes], Optional[bytes], Optional[str]]:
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
    video_bytes: Optional[bytes] = None
    video_mime_type: Optional[str] = None

    for part in target_content.parts:
        if part.text:
            text = part.text.strip()
            if text:
                prompt_parts.append(text)
        elif part.inlineData is not None:
            mime_type = part.inlineData.mimeType.lower()
            if mime_type.startswith("image/"):
                images.append(base64.b64decode(part.inlineData.data))
            elif mime_type.startswith("video/"):
                if video_bytes is None:
                    video_bytes = base64.b64decode(part.inlineData.data)
                    video_mime_type = mime_type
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
    return prompt, images, video_bytes, video_mime_type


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


def _extract_request_count_and_seed(request: Any) -> tuple[int, Optional[int]]:
    """Extract optional batch count (`n` / `candidateCount`) and `seed` from OpenAI/Gemini requests."""
    raw_count: Any = None
    raw_seed: Any = None
    extra = getattr(request, "__pydantic_extra__", None) or {}
    if isinstance(extra, dict):
        raw_count = extra.get("n")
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
            if raw_count is None:
                raw_count = gen_cfg.get("candidateCount") or gen_cfg.get("candidate_count")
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
            if raw_seed is None:
                raw_seed = getattr(gen_cfg, "seed", None) or gen_extra.get("seed")

    count = 1
    if raw_count is not None:
        try:
            count = max(1, min(4, int(raw_count)))
        except (TypeError, ValueError):
            count = 1

    seed: Optional[int] = None
    if raw_seed is not None:
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError):
            seed = None
    return count, seed


async def _normalize_openai_request(
    request: ChatCompletionRequest,
) -> NormalizedGenerationRequest:
    extras = extract_generation_extras(request)
    count, seed = _extract_request_count_and_seed(request)
    if request.messages:
        (
            prompt,
            images,
            video_media_id,
        ) = await _extract_prompt_and_images_from_openai_messages(request.messages)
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
            seed=seed,
        )

    if request.contents:
        gemini_request = GeminiGenerateContentRequest(
            contents=_coerce_gemini_contents(request.contents),
            generationConfig=request.generationConfig,
        )
        normalized = await _normalize_gemini_request(request.model, gemini_request)
        normalized.messages = request.messages
        return normalized

    raise HTTPException(status_code=400, detail="Messages or contents cannot be empty")


async def _normalize_gemini_request(
    model: str,
    request: GeminiGenerateContentRequest,
) -> NormalizedGenerationRequest:
    prompt, images, video_bytes, video_mime_type = (
        await _extract_prompt_and_images_from_gemini_contents(request.contents)
    )
    video_media_id = _extract_gemini_video_media_id(request, request.contents)
    resolved_model = _resolve_request_model(model, request, images=images)
    extras = extract_generation_extras(request)
    count, seed = _extract_request_count_and_seed(request)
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
        seed=seed,
        video_bytes=video_bytes,
        video_mime_type=video_mime_type,
    )


def _allow_empty_prompt(normalized: NormalizedGenerationRequest) -> bool:
    if normalized.model in {"gemini-flow-segments", "gemini-flow-layers"}:
        return True
    if normalized.segment_edits and normalized.images:
        return True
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
    seed: Optional[int] = None,
    video_bytes: Optional[bytes] = None,
    video_mime_type: Optional[str] = None,
    video_duration_seconds: Optional[float] = None,
) -> str:
    handler = _ensure_generation_handler()
    result = None
    extra_kwargs: Dict[str, Any] = {}
    if thinking_level is not None:
        extra_kwargs["thinking_level"] = thinking_level
    if segment_edits is not None:
        extra_kwargs["segment_edits"] = segment_edits
    if aspect_ratio_override is not None:
        extra_kwargs["aspect_ratio_override"] = aspect_ratio_override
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

    async for chunk in handler.handle_generation(
        model=model,
        prompt=prompt,
        images=images if images else None,
        stream=False,
        base_url_override=base_url_override,
        video_media_id=video_media_id,
        **extra_kwargs,
    ):
        result = chunk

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


def _build_openai_json_response(payload: Dict[str, Any]) -> JSONResponse:
    retry_after = _get_error_retry_after(payload)
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse(
        content=payload,
        status_code=_get_error_status_code(payload),
        headers=headers,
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


def _build_gemini_error_response_from_handler(payload: Dict[str, Any]) -> JSONResponse:
    error = payload.get("error", {})
    status_code = _get_error_status_code(payload)
    message = error.get("message", "Generation failed")
    retry_after = _get_error_retry_after(payload)
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse(
        status_code=status_code,
        content=_build_gemini_error_payload(status_code, message),
        headers=headers,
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


async def _build_gemini_success_payload(
    payload: Dict[str, Any],
    response_model: str,
) -> Dict[str, Any]:
    choices = payload.get("choices") or []
    if len(choices) > 1:
        candidates: List[Dict[str, Any]] = []
        for idx, choice in enumerate(choices):
            msg = choice.get("message", {}) if isinstance(choice, dict) else {}
            text = msg.get("content", "") if isinstance(msg, dict) else ""
            candidates.append(
                {
                    "content": {
                        "role": "model",
                        "parts": await _build_gemini_parts_from_output(
                            text if isinstance(text, str) else ""
                        ),
                    },
                    "finishReason": "STOP",
                    "index": idx,
                }
            )
        return {
            "candidates": candidates,
            "modelVersion": response_model,
        }

    output = _extract_openai_message_content(payload)
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": await _build_gemini_parts_from_output(output),
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "modelVersion": response_model,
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
    choices = payload.get("choices", [])
    if not choices:
        return None

    choice = choices[0]
    delta = choice.get("delta", {})
    text = delta.get("reasoning_content") or delta.get("content") or ""
    finish_reason = _normalize_finish_reason(choice.get("finish_reason"))

    candidate: Dict[str, Any] = {"index": choice.get("index", 0)}
    if text:
        candidate["content"] = {
            "role": "model",
            "parts": await _build_gemini_parts_from_output(text),
        }
    if finish_reason:
        candidate["finishReason"] = finish_reason

    if len(candidate) == 1:
        return None

    chunk = {
        "candidates": [candidate],
        "modelVersion": response_model,
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


async def _iterate_openai_stream(
    normalized: NormalizedGenerationRequest,
    base_url_override: Optional[str] = None,
):
    handler = _ensure_generation_handler()
    extra_kwargs: Dict[str, Any] = {}
    if normalized.thinking_level is not None:
        extra_kwargs["thinking_level"] = normalized.thinking_level
    if normalized.segment_edits is not None:
        extra_kwargs["segment_edits"] = normalized.segment_edits
    if normalized.aspect_ratio_override is not None:
        extra_kwargs["aspect_ratio_override"] = normalized.aspect_ratio_override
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

    async for chunk in handler.handle_generation(
        model=normalized.model,
        prompt=normalized.prompt,
        images=normalized.images if normalized.images else None,
        stream=True,
        base_url_override=base_url_override,
        video_media_id=normalized.video_media_id,
        **extra_kwargs,
    ):
        if chunk.startswith("data: "):
            yield chunk
            continue

        payload = _parse_handler_result(chunk)
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"


async def _iterate_gemini_stream(
    normalized: NormalizedGenerationRequest,
    response_model: str,
    base_url_override: Optional[str] = None,
):
    handler = _ensure_generation_handler()
    extra_kwargs: Dict[str, Any] = {}
    if normalized.thinking_level is not None:
        extra_kwargs["thinking_level"] = normalized.thinking_level
    if normalized.segment_edits is not None:
        extra_kwargs["segment_edits"] = normalized.segment_edits
    if normalized.aspect_ratio_override is not None:
        extra_kwargs["aspect_ratio_override"] = normalized.aspect_ratio_override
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

    async for chunk in handler.handle_generation(
        model=normalized.model,
        prompt=normalized.prompt,
        images=normalized.images if normalized.images else None,
        stream=True,
        base_url_override=base_url_override,
        video_media_id=normalized.video_media_id,
        **extra_kwargs,
    ):
        if chunk.startswith("data: "):
            payload_text = chunk[6:].strip()
            if payload_text == "[DONE]":
                continue
            payload = _parse_handler_result(payload_text)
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

        payload = _parse_handler_result(chunk)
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
        normalized = await _normalize_openai_request(request)
        deprecated_msg = (
            _get_deprecated_model_error(normalized.model)
            or _get_deprecated_model_error(request.model)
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
                _iterate_openai_stream(normalized, request_base_url),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        payload = _parse_handler_result(
            await _collect_non_stream_result(
                normalized.model,
                normalized.prompt,
                normalized.images,
                base_url_override=request_base_url,
                video_media_id=normalized.video_media_id,
                thinking_level=normalized.thinking_level,
                segment_edits=normalized.segment_edits,
                aspect_ratio_override=normalized.aspect_ratio_override,
                count=normalized.count,
                seed=normalized.seed,
                video_bytes=normalized.video_bytes,
                video_mime_type=normalized.video_mime_type,
                video_duration_seconds=normalized.video_duration_seconds,
            )
        )
        return _build_openai_json_response(payload)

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
    thinking_level: Optional[str] = None
    aspect_ratio: Optional[str] = None
    seed: Optional[int] = None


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

    # Upgrade to -2k / -4k model variant if explicitly requested via quality or size
    want_suffix = None
    if quality_key in {"4k", "ultra"} or "4096" in size_key or size_key == "4k":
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
):
    drain_err = _check_generation_drain()
    if drain_err is not None:
        return _build_openai_drain_response(drain_err)

    cleaned_prompt = str(prompt or "").strip()
    if not cleaned_prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    proxy_req = OpenAIImageGenerationRequest(
        model=raw_model or "nano-banana-3",
        prompt=cleaned_prompt,
        n=n,
        size=size,
        quality=quality,
        response_format=response_format,
        thinking_level=thinking_level,
        aspect_ratio=aspect_ratio_explicit,
        seed=seed,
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
        payload = _parse_handler_result(
            await _collect_non_stream_result(
                model,
                cleaned_prompt,
                images,
                base_url_override=request_base_url,
                thinking_level=thinking_level,
                aspect_ratio_override=aspect_ratio_override,
                count=batch_size,
                seed=batch_seed,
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
                    b64_str = match.group("data") if match else ""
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
                    b64_str = base64.b64encode(img_bytes).decode("ascii")
                items.append({"b64_json": b64_str, "revised_prompt": cleaned_prompt})
            else:
                items.append({"url": image_url, "revised_prompt": cleaned_prompt})

        got_count = min(len(batch_urls), remaining)
        remaining -= got_count
        batch_offset += got_count
        if got_count == 0:
            break

    return JSONResponse(
        content={
            "created": int(time.time()),
            "data": items,
        }
    )


@router.post("/v1/images/generations")
async def create_image_generation(
    request: OpenAIImageGenerationRequest,
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Standard OpenAI Images API (/v1/images/generations) backed by Flow2API image pipeline."""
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
    thinking_level: Optional[str] = None
    aspect_ratio_explicit: Optional[str] = None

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
        thinking_level = body.get("thinking_level")
        aspect_ratio_explicit = body.get("aspect_ratio") or body.get("aspectRatio")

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
        thinking_level = (
            str(form.get("thinking_level")).strip()
            if form.get("thinking_level")
            else None
        )
        aspect_ratio_explicit = (
            str(form.get("aspect_ratio") or form.get("aspectRatio") or "").strip()
            or None
        )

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
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    if mask_bytes is not None:
        raw_images.append(mask_bytes)
        prompt = (
            f"{prompt}\n\n"
            "[Edit Mask Guidance: Apply the requested edit strictly to the masked/transparent "
            "region indicated by the final reference mask image while preserving all other areas.]"
        )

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
        normalized = await _normalize_gemini_request(model, request)
        deprecated_msg = (
            _get_deprecated_model_error(normalized.model)
            or _get_deprecated_model_error(model)
        )
        if deprecated_msg:
            return JSONResponse(
                status_code=410,
                content=_build_gemini_error_payload(410, deprecated_msg),
            )
        audio_msg = (
            _get_audio_model_error(normalized.model)
            or _get_audio_model_error(model)
        )
        if audio_msg:
            raise HTTPException(status_code=400, detail=audio_msg)
        if not normalized.prompt and not _allow_empty_prompt(normalized):
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")

        request_base_url = _get_request_base_url(raw_request)

        payload = _enrich_payload_with_direct_url(
            _parse_handler_result(
                await _collect_non_stream_result(
                    normalized.model,
                    normalized.prompt,
                    normalized.images,
                    base_url_override=request_base_url,
                    video_media_id=normalized.video_media_id,
                    thinking_level=normalized.thinking_level,
                    segment_edits=normalized.segment_edits,
                    aspect_ratio_override=normalized.aspect_ratio_override,
                    count=normalized.count,
                    seed=normalized.seed,
                    video_bytes=normalized.video_bytes,
                    video_mime_type=normalized.video_mime_type,
                    video_duration_seconds=normalized.video_duration_seconds,
                )
            )
        )
        if "error" in payload:
            return _build_gemini_error_response_from_handler(payload)

        return JSONResponse(
            content=await _build_gemini_success_payload(payload, normalized.model)
        )

    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_gemini_error_payload(exc.status_code, str(exc.detail)),
        )
    except Exception as exc:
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
        normalized = await _normalize_gemini_request(model, request)
        deprecated_msg = (
            _get_deprecated_model_error(normalized.model)
            or _get_deprecated_model_error(model)
        )
        if deprecated_msg:
            return JSONResponse(
                status_code=410,
                content=_build_gemini_error_payload(410, deprecated_msg),
            )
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
            _iterate_gemini_stream(normalized, normalized.model, request_base_url),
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
    title: Optional[str] = None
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


async def _select_flow_video_tool_context(
    *,
    source_media_id: Optional[str] = None,
    model: Optional[str] = None,
    exclude_token_ids: Optional[set[int]] = None,
):
    handler = _ensure_generation_handler()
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

    project_id = await handler.token_manager.ensure_project_exists(token.id)
    resolved_media_id = (media_id or "").strip() or None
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
            _raise_flow_image_tool_error(exc)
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
            _raise_flow_image_tool_error(exc)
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
            _raise_flow_image_tool_error(exc)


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
        _raise_flow_image_tool_error(exc)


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
            _raise_flow_image_tool_error(exc)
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
                        await egress_mgr.record_risk_rejection(token.id, str(exc))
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
                    attempt_source_media_id = await handler.flow_client.upload_video(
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
                            await egress_mgr.record_risk_rejection(token.id, str(exc))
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
    origin = (
        await handler._get_video_media_origin(media_id)
        if media_id and hasattr(handler, "_get_video_media_origin")
        else None
    )
    preferred_token_id = token_id if token_id is not None else (origin[0] if origin else None)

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
        "deleted": normalized_ids,
        "projectId": resolved_project_id or "",
        "tokenId": token.id,
        "frontendRpc": "cz8Z4b",
    }


@router.post("/v1/flow/projects")
async def flow_create_project(
    request: FlowProjectCreateRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Create a new Flow project via jHPbke."""
    title = str(request.title or "").strip() or f"Flow2API Project {int(time.time())}"
    handler, token, _ = await _select_flow_control_context(token_id=request.tokenId)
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
    }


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
                break
            except HTTPException:
                raise
            except Exception as exc:
                last_error = exc
                if is_fatal_session_auth_error(exc):
                    if hasattr(handler, "_maybe_quarantine_expired_token"):
                        await handler._maybe_quarantine_expired_token(token, exc)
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
            finally:
                if token is not None and hasattr(
                    handler.token_manager, "persist_rotated_cookies"
                ):
                    try:
                        await handler.token_manager.persist_rotated_cookies(token)
                    except Exception:
                        pass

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
