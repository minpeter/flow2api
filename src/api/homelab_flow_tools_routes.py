"""Homelab Flow tools, media/project management, and TTS routes."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import mimetypes
import os
import re
import struct
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel

from ..core.auth import verify_api_key_flexible
from ..core.config import config
from ..core.logger import debug_logger
from ..core.memory_trim import (
    LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES,
    maybe_trim_process_memory,
)
from ..core.models import RequestLog
from ..core.monitoring import record_generation_result, record_upload_cache
from ..core.quota_models import (
    estimate_model_credit_cost,
    normalize_quota_model_family,
    parse_upstream_reset_seconds,
)
from ..services.egress_failover import is_proxy_transport_error
from ..services.generation_handler import (
    GenerationHandler,
    is_fatal_session_auth_error,
)
from ..services.image_tools import (
    ImageDecodeError,
    LayerDownloadError,
    download_and_package_layers,
    enrich_segments_result,
)
from . import routes as _routes

router = APIRouter()


class FlowMediaToolRequest(BaseModel):
    mediaId: Optional[str] = None
    image: Optional[str] = None
    prompt: Optional[str] = None
    aspectRatio: Optional[str] = None
    include_crops: bool = False
    download_local: bool = False



class FlowSvgGenerateRequest(BaseModel):
    prompt: str
    aspectRatio: Optional[str] = None
    mediaId: Optional[str] = None
    image: Optional[str] = None
    referenceMediaIds: Optional[List[str]] = None
    embed: bool = False
    download_local: bool = False



class FlowCropRequest(BaseModel):
    mediaId: Optional[str] = None
    image: Optional[str] = None
    top: float = 0.0
    left: float = 0.0
    bottom: float = 1.0
    right: float = 1.0
    aspectRatio: Optional[str] = None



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
        mime_type, video_bytes = _routes._decode_data_url(
            cleaned, max_bytes=_routes.MAX_VIDEO_UPLOAD_BYTES
        )
        ext = mimetypes.guess_extension(mime_type or "video/mp4") or ".mp4"
        return video_bytes, mime_type or "video/mp4", f"input{ext}"
    if (
        cleaned.startswith("http://")
        or cleaned.startswith("https://")
        or "/tmp/" in cleaned
    ):
        video_bytes = await _routes.retrieve_image_data(
            cleaned, max_bytes=_routes.MAX_VIDEO_UPLOAD_BYTES
        )
        if not video_bytes:
            raise HTTPException(
                status_code=400, detail=f"Failed to load video from {cleaned}"
            )
        mime_type = _routes._guess_mime_type(cleaned, "video/mp4")
        path_name = urlparse(cleaned).path.rstrip("/").rsplit("/", 1)[-1] or "input.mp4"
        if "." not in path_name:
            ext = mimetypes.guess_extension(mime_type) or ".mp4"
            path_name = f"{path_name}{ext}"
        return video_bytes, mime_type, path_name
    video_bytes = _routes._decode_base64_payload(
        cleaned, max_bytes=_routes.MAX_VIDEO_UPLOAD_BYTES, label="video payload"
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
    ffmpeg_bin = _routes.shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return audio_bytes, native_content_type
    ffmpeg_args, target_mime = AUDIO_TRANSCODE_FORMATS[target]
    proc = None
    try:
        proc = await _routes.asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            *ffmpeg_args,
            "pipe:1",
            stdin=_routes.asyncio.subprocess.PIPE,
            stdout=_routes.asyncio.subprocess.PIPE,
            stderr=_routes.asyncio.subprocess.PIPE,
        )
        out, err = await _routes.asyncio.wait_for(proc.communicate(audio_bytes), timeout=30)
        if proc.returncode == 0 and out:
            return out, target_mime
        _routes.debug_logger.log_warning(
            f"[TTS] ffmpeg transcode {native_format}->{target} failed "
            f"(rc={proc.returncode}): {(err or b'').decode('utf-8', 'ignore')[:200]}"
        )
    except Exception as exc:
        _routes.debug_logger.log_warning(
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
    telemetry_scope = (
        "audio"
        if (model and normalize_quota_model_family(model) == "gemini-tts")
        else scope
    )
    if hasattr(handler.token_manager, "persist_rotated_cookies"):
        try:
            await handler.token_manager.persist_rotated_cookies(token)
        except Exception as persist_exc:
            _routes.debug_logger.log_warning(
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
                    _routes.debug_logger.log_warning(
                        f"[DIRECT_FLOW] record_usage failed for token {token_id}: {usage_exc}"
                    )
            if hasattr(handler.token_manager, "record_success"):
                try:
                    await handler.token_manager.record_success(token_id)
                except Exception as success_exc:
                    _routes.debug_logger.log_warning(
                        f"[DIRECT_FLOW] record_success failed for token {token_id}: {success_exc}"
                    )
            was_quota_recovered = False
            if handler.load_balancer is not None and hasattr(
                handler.load_balancer, "record_generation_success"
            ):
                try:
                    was_quota_recovered = bool(
                        handler.load_balancer.record_generation_success(
                            token_id,
                            scope=scope,
                            model=model,
                        )
                    )
                except Exception as lb_exc:
                    _routes.debug_logger.log_warning(
                        f"[DIRECT_FLOW] record_generation_success failed for token {token_id}: {lb_exc}"
                    )
            if model:
                telemetry_fn = getattr(handler, "_record_quota_telemetry_success", None)
                if callable(telemetry_fn):
                    try:
                        res = telemetry_fn(
                            token,
                            telemetry_scope,
                            model,
                            recovered=was_quota_recovered,
                        )
                        if inspect.isawaitable(res):
                            await res
                    except Exception as tel_exc:
                        _routes.debug_logger.log_warning(
                            f"[DIRECT_FLOW] quota telemetry success failed for token {token_id}: {tel_exc}"
                        )
                else:
                    db = getattr(handler, "db", None) or getattr(
                        handler.token_manager, "db", None
                    )
                    usage_event_fn = getattr(db, "record_quota_usage_event", None)
                    if callable(usage_event_fn):
                        try:
                            res = usage_event_fn(token_id, telemetry_scope, model)
                            if inspect.isawaitable(res):
                                await res
                        except Exception as tel_exc:
                            _routes.debug_logger.log_warning(
                                f"[DIRECT_FLOW] record_quota_usage_event failed for token {token_id}: {tel_exc}"
                            )
        return

    if is_fatal_session_auth_error(exc) and hasattr(
        handler, "_maybe_quarantine_expired_token"
    ):
        try:
            await handler._maybe_quarantine_expired_token(token, exc)
        except Exception as quarantine_exc:
            _routes.debug_logger.log_warning(
                f"[DIRECT_FLOW] _maybe_quarantine_expired_token failed for token {token_id}: {quarantine_exc}"
            )
    if token_id is not None and handler.load_balancer is not None:
        event_type: Optional[str] = None
        event_credits: Optional[int] = getattr(token, "credits", None)
        try:
            if GenerationHandler._is_quota_exhausted_error(exc):
                err_lower = str(exc or "").lower()
                is_credit_err = GenerationHandler._is_credit_exhausted_error(exc)
                is_per_model_daily = (
                    not is_credit_err
                    and "per_model_daily_quota_reached" in err_lower
                )
                is_daily_model_quota = (
                    not is_credit_err
                    and (
                        is_per_model_daily
                        or "daily_quota_reached" in err_lower
                    )
                )
                refreshed_credits = None
                if not is_daily_model_quota and hasattr(handler, "_refresh_token_credits"):
                    try:
                        refreshed_credits = await handler._refresh_token_credits(token)
                    except Exception:
                        refreshed_credits = getattr(token, "credits", None)
                cooldown_kwargs: Dict[str, Any] = {
                    "credits": refreshed_credits,
                    "model": model if is_daily_model_quota else None,
                }
                parsed_reset = parse_upstream_reset_seconds(exc)
                if parsed_reset is not None:
                    cooldown_kwargs["seconds"] = parsed_reset
                handler.load_balancer.mark_quota_cooldown(
                    token_id,
                    scope,
                    **cooldown_kwargs,
                )
                event_type = (
                    "insufficient_credits"
                    if is_credit_err
                    else (
                        "per_model_daily_quota"
                        if is_per_model_daily
                        else ("daily_quota" if is_daily_model_quota else "user_quota")
                    )
                )
                if refreshed_credits is not None:
                    event_credits = refreshed_credits
            elif GenerationHandler._is_soft_throttle_error(exc):
                throttle_s = parse_upstream_reset_seconds(exc) or 35.0
                if hasattr(handler.load_balancer, "mark_soft_throttle"):
                    handler.load_balancer.mark_soft_throttle(
                        token_id,
                        scope,
                        seconds=throttle_s,
                        model=model,
                    )
                else:
                    handler.load_balancer.mark_risk_cooldown(
                        token_id, scope, seconds=throttle_s
                    )
                event_type = "soft_throttle"
            elif GenerationHandler._is_unusual_activity_error(exc):
                handler.load_balancer.mark_risk_cooldown(token_id, scope)
                event_type = "risk_cooldown"
        except Exception as cd_exc:
            _routes.debug_logger.log_warning(
                f"[DIRECT_FLOW] cooldown update failed for token {token_id}: {cd_exc}"
            )
        if event_type is not None:
            ev_fn = getattr(handler, "_record_quota_telemetry_event", None)
            if callable(ev_fn):
                try:
                    res = ev_fn(
                        token,
                        telemetry_scope,
                        model or scope,
                        event_type,
                        credits=event_credits,
                        detail=str(exc)[:240],
                    )
                    if inspect.isawaitable(res):
                        await res
                except Exception as ev_exc:
                    _routes.debug_logger.log_warning(
                        f"[DIRECT_FLOW] quota telemetry event failed for token {token_id}: {ev_exc}"
                    )



async def _select_flow_video_tool_context(
    *,
    source_media_id: Optional[str] = None,
    model: Optional[str] = None,
    exclude_token_ids: Optional[set[int]] = None,
    image_sha256s: Optional[List[str]] = None,
    track_pending: bool = False,
):
    handler = _routes._ensure_generation_handler()
    if hasattr(handler.flow_client, "clear_request_fingerprint"):
        handler.flow_client.clear_request_fingerprint()
    origin = (
        await handler._get_video_media_origin(source_media_id)
        if source_media_id and hasattr(handler, "_get_video_media_origin")
        else None
    )
    preferred_token_id = origin[0] if origin else None
    preferred_tiebreak_token_id = None
    if (
        preferred_token_id is None
        and image_sha256s
        and hasattr(handler, "_find_upload_cache_affinity_token_id_async")
    ):
        try:
            preferred_tiebreak_token_id = (
                await handler._find_upload_cache_affinity_token_id_async(
                    image_sha256s, exclude_token_ids=exclude_token_ids
                )
            )
        except Exception:
            preferred_tiebreak_token_id = None
    should_track_pending = bool(
        track_pending and hasattr(handler.load_balancer, "release_pending")
    )
    select_kwargs: Dict[str, Any] = {
        "for_video_generation": True,
        "preferred_token_id": preferred_token_id,
        "reserve": False,
        "enforce_concurrency_filter": False,
        "track_pending": should_track_pending,
        "skip_quota_exhausted": True,
        "allow_quota_probe": not bool(exclude_token_ids),
    }
    if preferred_tiebreak_token_id is not None:
        select_kwargs["preferred_tiebreak_token_id"] = preferred_tiebreak_token_id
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

    selected_token_id = getattr(token, "id", None)
    try:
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
            affinity_project_id = None
            if (
                image_sha256s
                and hasattr(handler, "_find_upload_cache_affinity_project_id_async")
            ):
                try:
                    affinity_project_id = (
                        await handler._find_upload_cache_affinity_project_id_async(
                            token.id, image_sha256s
                        )
                    )
                except Exception:
                    affinity_project_id = None
            if affinity_project_id:
                project_id = affinity_project_id
            else:
                project_id = await handler.token_manager.ensure_project_exists(token.id)
    except BaseException:
        if (
            should_track_pending
            and selected_token_id is not None
            and hasattr(handler.load_balancer, "release_pending")
        ):
            try:
                await handler.load_balancer.release_pending(
                    selected_token_id, for_video_generation=True
                )
            except Exception:
                pass
        raise

    return handler, token, project_id



_REF_SHA256_RE = re.compile(r"^(?:ref://)?([0-9a-fA-F]{64})$")
_MAX_MEDIA_UPLOAD_BYTES = 32 * 1024 * 1024


def _get_media_uploads_dir() -> Path:
    configured = str(os.environ.get("FLOW2API_MEDIA_UPLOADS_DIR") or "").strip()
    base = Path(configured) if configured else (Path("tmp") / "media_uploads")
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        base = Path("tmp") / "media_uploads"
        base.mkdir(parents=True, exist_ok=True)
    return base


def _resolve_ref_upload_bytes(raw_ref: str) -> Optional[bytes]:
    m = _REF_SHA256_RE.match(str(raw_ref or "").strip())
    if not m:
        return None
    sha = m.group(1).lower()
    target = _get_media_uploads_dir() / f"{sha}.bin"
    if target.exists() and target.is_file():
        return target.read_bytes()
    return None


def _sniff_image_mime(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def _sniff_image_dimensions(raw_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Read (width, height) from PNG/GIF/JPEG/WEBP headers using stdlib only."""
    if not raw_bytes:
        return None
    if len(raw_bytes) >= 24 and raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        w, h = struct.unpack(">II", raw_bytes[16:24])
        if w > 0 and h > 0:
            return (int(w), int(h))
    if len(raw_bytes) >= 10 and raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw_bytes[6:10])
        if w > 0 and h > 0:
            return (int(w), int(h))
    if len(raw_bytes) >= 30 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        chunk = raw_bytes[12:16]
        if chunk == b"VP8X" and len(raw_bytes) >= 30:
            w = 1 + int.from_bytes(raw_bytes[24:27], "little")
            h = 1 + int.from_bytes(raw_bytes[27:30], "little")
            if w > 0 and h > 0:
                return (w, h)
        if chunk == b"VP8 " and len(raw_bytes) >= 30 and raw_bytes[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", raw_bytes[26:30])
            w &= 0x3FFF
            h &= 0x3FFF
            if w > 0 and h > 0:
                return (int(w), int(h))
        if chunk == b"VP8L" and len(raw_bytes) >= 25 and raw_bytes[20] == 0x2F:
            bits = int.from_bytes(raw_bytes[21:25], "little")
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            if w > 0 and h > 0:
                return (int(w), int(h))
    if raw_bytes.startswith(b"\xff\xd8"):
        idx = 2
        n = len(raw_bytes)
        while idx + 4 <= n:
            if raw_bytes[idx] != 0xFF:
                idx += 1
                continue
            while idx < n and raw_bytes[idx] == 0xFF:
                idx += 1
            if idx >= n:
                break
            marker = raw_bytes[idx]
            idx += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", raw_bytes[idx : idx + 2])[0]
            if seg_len < 2 or idx + seg_len > n:
                break
            if marker in (
                0xC0, 0xC1, 0xC2, 0xC3,
                0xC5, 0xC6, 0xC7,
                0xC9, 0xCA, 0xCB,
                0xCD, 0xCE, 0xCF,
            ) and seg_len >= 7:
                h, w = struct.unpack(">HH", raw_bytes[idx + 3 : idx + 7])
                if w > 0 and h > 0:
                    return (int(w), int(h))
            idx += seg_len
    return None


def _compute_segment_pixel_box(
    box: Any,
    image_width: int,
    image_height: int,
) -> Optional[Dict[str, int]]:
    """Convert Google Flow normalized [y1, x1, y2, x2] (0..1000) to pixel coordinates."""
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    if image_width <= 0 or image_height <= 0:
        return None
    try:
        y1_n, x1_n, y2_n, x2_n = (
            float(box[0]),
            float(box[1]),
            float(box[2]),
            float(box[3]),
        )
    except (TypeError, ValueError):
        return None
    y1 = max(0, min(image_height, int(round(y1_n * image_height / 1000.0))))
    x1 = max(0, min(image_width, int(round(x1_n * image_width / 1000.0))))
    y2 = max(y1, min(image_height, int(round(y2_n * image_height / 1000.0))))
    x2 = max(x1, min(image_width, int(round(x2_n * image_width / 1000.0))))
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "width": max(0, x2 - x1),
        "height": max(0, y2 - y1),
    }


async def _load_flow_tool_image_bytes(image_str: str) -> bytes:
    cleaned = str(image_str or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="image cannot be empty")
    if cleaned.lower().startswith("ref://"):
        ref_bytes = _resolve_ref_upload_bytes(cleaned)
        if ref_bytes is None:
            raise HTTPException(
                status_code=404, detail=f"Media reference not found: {cleaned}"
            )
        return ref_bytes
    if (
        cleaned.startswith("data:")
        or cleaned.startswith("http://")
        or cleaned.startswith("https://")
        or "/tmp/" in cleaned
    ):
        return await _routes._load_image_bytes_from_uri(cleaned)
    return _routes._decode_base64_payload(
        cleaned, max_bytes=_routes.MAX_IMAGE_UPLOAD_BYTES, label="image payload"
    )



def _normalize_tool_aspect_ratio(aspect_ratio: Optional[str]) -> Optional[str]:
    if not aspect_ratio:
        return None
    raw = str(aspect_ratio).strip()
    return _routes.ASPECT_RATIO_MAP.get(raw) or _routes.ASPECT_RATIO_MAP.get(raw.lower()) or raw



async def _prepare_flow_image_tool_context(
    *,
    model_for_tier: Optional[str] = None,
    media_id: Optional[str] = None,
    image: Optional[str] = None,
    image_bytes: Optional[bytes] = None,
    aspect_ratio: Optional[str] = None,
    require_media: bool = False,
):
    handler = _routes._ensure_generation_handler()
    if hasattr(handler.flow_client, "clear_request_fingerprint"):
        handler.flow_client.clear_request_fingerprint()

    resolved_media_id = (media_id or "").strip() or None
    required_token_id: Optional[int] = None
    origin_project_id: Optional[str] = None
    token = None
    project_id = None

    # When an existing Flow mediaId is supplied (e.g. SPrCad upsample, segments,
    # decompose-layers, crop), enforce its recorded owner token and projectId so
    # multi-token pools never send another account's mediaId.
    if resolved_media_id:
        lookup_fn = getattr(handler.flow_client, "lookup_media_origin", None)
        if callable(lookup_fn):
            media_origin = None
            try:
                lookup_result = lookup_fn(resolved_media_id)
                if inspect.isawaitable(lookup_result):
                    media_origin = await lookup_result
            except Exception as exc:
                debug_logger.log_warning(
                    f"[FLOW_TOOL] Media origin lookup failed: {type(exc).__name__}"
                )
                raise HTTPException(
                    status_code=503, detail="无法查询图片来源"
                ) from exc
            if isinstance(media_origin, dict) and media_origin.get("token_id") is not None:
                required_token_id = int(media_origin["token_id"])
                origin_project_id = (
                    str(media_origin.get("project_id") or "").strip() or None
                )
                if origin_project_id and hasattr(
                    handler.token_manager, "find_generation_project"
                ):
                    try:
                        project = await handler.token_manager.find_generation_project(
                            origin_project_id, None
                        )
                    except ValueError as exc:
                        raise HTTPException(
                            status_code=409, detail="图片来源项目不可用"
                        ) from exc
                    if not project or project.token_id != required_token_id:
                        raise HTTPException(
                            status_code=409, detail="图片来源与项目归属不匹配"
                        )

        if required_token_id is None:
            origin = (
                await handler._get_video_media_origin(resolved_media_id)
                if hasattr(handler, "_get_video_media_origin")
                else None
            )
            if (
                origin
                and origin[0] is not None
                and hasattr(handler.token_manager, "get_token")
            ):
                try:
                    cand = await handler.token_manager.get_token(int(origin[0]))
                    if cand and getattr(cand, "is_active", True):
                        cand = await handler.token_manager.ensure_valid_token(cand)
                        if cand:
                            token = cand
                            project_id = origin[1] or None
                except Exception:
                    token = None

        if (
            required_token_id is None
            and token is None
            and hasattr(handler.flow_client, "get_media")
        ):
            db = getattr(handler, "db", None) or getattr(
                handler.token_manager, "db", None
            )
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
                            project_id = (
                                str(media_res.get("projectId") or "").strip() or None
                            )
                            if project_id and hasattr(
                                handler, "_record_video_media_origin"
                            ):
                                try:
                                    await handler._record_video_media_origin(
                                        resolved_media_id, token.id, project_id
                                    )
                                except Exception:
                                    pass
                            if hasattr(handler.flow_client, "record_media_origin"):
                                try:
                                    await handler.flow_client.record_media_origin(
                                        resolved_media_id,
                                        token.id,
                                        project_id,
                                        source="probe",
                                    )
                                except Exception:
                                    pass
                            break
                    except Exception:
                        continue

    if token is None:
        select_kwargs: Dict[str, Any] = {
            "for_image_generation": True,
            "model": model_for_tier,
            "reserve": False,
            "enforce_concurrency_filter": False,
            "track_pending": False,
        }
        if required_token_id is not None:
            select_kwargs["required_token_id"] = required_token_id
        token = await handler.load_balancer.select_token(**select_kwargs)
        if required_token_id is not None and (
            not token or token.id != required_token_id
        ):
            raise HTTPException(status_code=503, detail="图片来源账号不可用")
        if not token:
            reason = None
            if hasattr(handler.load_balancer, "get_unavailable_reason"):
                reason = await handler.load_balancer.get_unavailable_reason(
                    for_image_generation=True,
                    model=model_for_tier,
                )
            raise HTTPException(
                status_code=503, detail=reason or "No available Flow token"
            )

        token = await handler.token_manager.ensure_valid_token(token)
        if not token:
            raise HTTPException(status_code=503, detail="Failed to validate Flow token")
    if hasattr(handler, "_refresh_token_credentials_snapshot"):
        await handler._refresh_token_credentials_snapshot(token)

    if not project_id:
        project_id = origin_project_id or await handler.token_manager.ensure_project_exists(
            token.id
        )
    if not resolved_media_id and image:
        if image_bytes is None:
            image_bytes = await _load_flow_tool_image_bytes(image)
        upload_aspect = (
            _normalize_tool_aspect_ratio(aspect_ratio) or "IMAGE_ASPECT_RATIO_LANDSCAPE"
        )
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



_NON_RETRYABLE_FLOW_TOOL_MARKERS = (
    "FLOW_SDK_REQUIRED",
    "MODEL_REQUIREMENT_MISMATCH",
    "PUBLIC_ERROR_UNSAFE_GENERATION",
    "PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED",
    "INVALID_ARGUMENT",
    "PERMISSION_DENIED",
)


def _is_retryable_flow_tool_error(
    exc: Exception,
    *,
    has_fixed_media_id: bool = False,
    origin_confirmed: bool = False,
) -> bool:
    """Return True if a Flow image-tool error should be retried on another account.

    When the caller passes an existing mediaId whose owner is not yet confirmed,
    hitting another account yields code=[3]/[5]/[7] (INVALID_ARGUMENT / NOT_FOUND /
    PERMISSION_DENIED), so rotating accounts resolves ownership.
    FLOW_SDK_REQUIRED, MODEL_REQUIREMENT_MISMATCH, and safety filter errors always fast-fail.
    """
    if isinstance(exc, HTTPException):
        if origin_confirmed and exc.status_code in (400, 422):
            return False
        if (
            has_fixed_media_id
            and not origin_confirmed
            and exc.status_code in (400, 403, 404)
        ):
            return True
        return exc.status_code in (401, 408, 429, 500, 502, 503, 504)
    msg = str(exc) or exc.__class__.__name__
    upper = msg.upper()
    if any(
        marker in upper
        for marker in (
            "FLOW_SDK_REQUIRED",
            "MODEL_REQUIREMENT_MISMATCH",
            "PUBLIC_ERROR_UNSAFE_GENERATION",
            "PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED",
        )
    ):
        return False
    if has_fixed_media_id and not origin_confirmed:
        return True
    if any(marker in upper for marker in _NON_RETRYABLE_FLOW_TOOL_MARKERS):
        return False
    if (
        FLOW_RPC_INVALID_ARGUMENT_CODE_RE.search(msg)
        or FLOW_RPC_PERMISSION_DENIED_CODE_RE.search(msg)
    ):
        return False
    return True


def _translate_flow_image_tool_error(exc: Exception) -> HTTPException:
    """Translate structured Google Flow RPC rejections into clean HTTPException."""
    if isinstance(exc, HTTPException):
        return exc
    msg = str(exc) or exc.__class__.__name__
    upper = msg.upper()
    if "FLOW_SDK_REQUIRED" in upper:
        return HTTPException(
            status_code=422,
            detail=(
                "Google Flow rejected this RPC with FLOW_SDK_REQUIRED "
                "(account/project is not entitled to the Flow SVG SDK endpoint)."
            ),
        )
    if "MODEL_REQUIREMENT_MISMATCH" in upper:
        return HTTPException(
            status_code=422,
            detail=(
                "Google Flow rejected this upsample request with MODEL_REQUIREMENT_MISMATCH "
                "(SPrCad upsampling requires a Flow-generated mediaId compatible with the requested resolution)."
            ),
        )
    if any(
        marker in upper
        for marker in (
            "PUBLIC_ERROR_UNSAFE_GENERATION",
            "PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED",
        )
    ):
        return HTTPException(status_code=422, detail=msg)
    if "INVALID_ARGUMENT" in upper or FLOW_RPC_INVALID_ARGUMENT_CODE_RE.search(msg):
        return HTTPException(status_code=400, detail=msg)
    if "NOT_FOUND" in upper or FLOW_RPC_NOT_FOUND_CODE_RE.search(msg):
        return HTTPException(status_code=404, detail=msg)
    if "UNAUTHENTICATED" in upper or "HTTP 401" in upper:
        return HTTPException(status_code=401, detail=msg)
    if (
        "PERMISSION_DENIED" in upper
        or "MODEL_ACCESS_DENIED" in upper
        or "HTTP 403" in upper
        or FLOW_RPC_PERMISSION_DENIED_CODE_RE.search(msg)
    ):
        return HTTPException(status_code=403, detail=msg)
    if isinstance(exc, (TimeoutError, _routes.asyncio.TimeoutError)) or any(
        marker in upper
        for marker in (
            "PUBLIC_ERROR_USER_QUOTA_REACHED",
            "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
            "PUBLIC_ERROR_DAILY_QUOTA_REACHED",
            "PUBLIC_ERROR_INSUFFICIENT_CREDITS",
            "INSUFFICIENT_CREDITS",
            "NOT_ENOUGH_CREDITS",
            "OUT_OF_CREDITS",
            "CREDITS_EXHAUSTED",
            "PUBLIC_ERROR_UNUSUAL_ACTIVITY",
            "RESOURCE_EXHAUSTED",
            "ERROR_NO_SLOT_AVAILABLE",
            "TOO MUCH TRAFFIC",
            "TOO_MUCH_TRAFFIC",
        )
    ):
        return HTTPException(status_code=503, detail=msg)
    return HTTPException(status_code=502, detail=msg)


def _raise_flow_image_tool_error(exc: Exception) -> None:
    """Translate structured Google Flow RPC rejections into clean HTTP responses."""
    raise _translate_flow_image_tool_error(exc) from exc


def _resolve_tool_base_url(
    http_request: Optional[Request] = None,
    *,
    handler: Any = None,
) -> str:
    request_base = (
        _routes._get_request_base_url(http_request) if http_request is not None else ""
    )
    if handler is not None and hasattr(handler, "_get_base_url"):
        try:
            resolved = str(
                handler._get_base_url({"base_url": request_base}) or ""
            ).strip().rstrip("/")
            if resolved:
                return resolved
        except Exception:
            pass
    configured = str(getattr(config, "cache_base_url", "") or "").strip().rstrip("/")
    if configured:
        return configured
    if request_base:
        return request_base.rstrip("/")
    if http_request is not None and hasattr(http_request, "base_url"):
        return str(http_request.base_url).rstrip("/")
    return ""


async def _download_tool_image_bytes(
    url: str,
    *,
    handler: Any = None,
    token: Any = None,
) -> Optional[bytes]:
    """Download a Flow tool image URL with cookie-authenticated lh3 fallback."""
    cleaned = str(url or "").strip()
    if not cleaned:
        return None
    is_lh3 = "lh3.googleusercontent.com" in cleaned.lower()
    try:
        if (
            cleaned.startswith("http://")
            or cleaned.startswith("https://")
            or "/tmp/" in cleaned
            or cleaned.lower().startswith("ref://")
        ):
            data = await _routes.retrieve_image_data(cleaned)
        else:
            data = await _routes._load_image_bytes_from_uri(cleaned)
        if data:
            return data
    except OSError:
        if not is_lh3:
            raise
    except Exception:
        if not is_lh3:
            return None
    flow_client = getattr(handler, "flow_client", None) if handler is not None else None
    if (
        flow_client is not None
        and is_lh3
        and hasattr(flow_client, "download_lh3_with_cookies")
    ):
        try:
            return await flow_client.download_lh3_with_cookies(
                cleaned,
                google_cookies=getattr(token, "google_cookies", None),
                token_id=getattr(token, "id", None),
            )
        except Exception as exc:
            debug_logger.log_warning(
                f"[FLOW_TOOL] lh3 cookie download fallback failed: {exc}"
            )
    return None


def _enrich_segments_with_optional_pillow_sync(
    result: Dict[str, Any],
    image_bytes: bytes,
    *,
    include_crops: bool = False,
    cache_dir: Optional[Path] = None,
    base_url: str = "",
) -> Dict[str, Any]:
    segments = result.get("segments")
    if not isinstance(segments, list):
        return result

    pil_image_cls = None
    try:
        from PIL import Image as _PILImage  # type: ignore

        pil_image_cls = _PILImage
    except ImportError:
        pil_image_cls = None

    if pil_image_cls is not None:
        with pil_image_cls.open(io.BytesIO(image_bytes)) as img:
            img_w, img_h = img.size
            result["image_size"] = {"width": int(img_w), "height": int(img_h)}
            run_id = uuid.uuid4().hex[:12]
            if include_crops and cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
            base = base_url.rstrip("/")
            for idx, seg in enumerate(segments):
                if not isinstance(seg, dict):
                    continue
                pbox = _compute_segment_pixel_box(seg.get("box"), img_w, img_h)
                if pbox is None:
                    continue
                seg["pixel_box"] = pbox
                if (
                    include_crops
                    and cache_dir is not None
                    and pbox["width"] > 0
                    and pbox["height"] > 0
                ):
                    cropped = img.crop(
                        (pbox["x1"], pbox["y1"], pbox["x2"], pbox["y2"])
                    )
                    filename = f"crop_{run_id}_{idx:02d}.png"
                    out_path = cache_dir / filename
                    cropped.save(out_path, format="PNG")
                    seg["crop_url"] = (
                        f"{base}/tmp/{filename}" if base else f"/tmp/{filename}"
                    )
                    seg["crop_width"] = int(cropped.width)
                    seg["crop_height"] = int(cropped.height)
        return result

    dims = _sniff_image_dimensions(image_bytes)
    if dims is not None:
        img_w, img_h = dims
        result["image_size"] = {"width": int(img_w), "height": int(img_h)}
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            pbox = _compute_segment_pixel_box(seg.get("box"), img_w, img_h)
            if pbox is not None:
                seg["pixel_box"] = pbox
    if include_crops:
        result["crops_skipped_reason"] = "pillow_not_installed"
    return result


def _package_layers_local_sync(
    media_id: Optional[str],
    layers: List[Dict[str, Any]],
    downloaded: Dict[int, bytes],
    cache_dir: Path,
    base_url: str,
) -> Dict[str, Any]:
    """Write downloaded decompose-layers assets, manifest.json, and ZIP (stdlib-only)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    base = base_url.rstrip("/")
    zip_entries: List[Tuple[str, Path]] = []
    manifest_layers: List[Dict[str, Any]] = []

    for pos, layer in enumerate(layers):
        if not isinstance(layer, dict):
            continue
        raw = downloaded.get(pos)
        if not raw:
            manifest_layers.append(
                {
                    "index": layer.get("index", pos),
                    "is_background": bool(layer.get("is_background", pos == 0)),
                    "name": layer.get("name"),
                    "mediaId": layer.get("mediaId"),
                    "downloaded": False,
                }
            )
            continue
        mime = _sniff_image_mime(raw)
        ext_map = {
            "image/jpeg": "jpg",
            "image/webp": "webp",
            "image/gif": "gif",
            "image/png": "png",
        }
        ext = ext_map.get(mime, "png")
        role = "background" if bool(layer.get("is_background", pos == 0)) else f"layer_{pos:02d}"
        filename = f"layer_{run_id}_{pos:02d}_{role}.{ext}"
        out_path = cache_dir / filename
        out_path.write_bytes(raw)
        local_url = f"{base}/tmp/{filename}" if base else f"/tmp/{filename}"
        layer["local_url"] = local_url
        layer["size_bytes"] = len(raw)
        layer["format"] = ext.upper()
        dims = _sniff_image_dimensions(raw)
        if dims is not None:
            layer["width"] = dims[0]
            layer["height"] = dims[1]
        zip_entries.append((f"{pos:02d}_{role}.{ext}", out_path))
        manifest_layers.append(
            {
                "index": layer.get("index", pos),
                "is_background": bool(layer.get("is_background", pos == 0)),
                "name": layer.get("name"),
                "mediaId": layer.get("mediaId"),
                "file": f"{pos:02d}_{role}.{ext}",
                "local_url": local_url,
                "size_bytes": len(raw),
                "width": layer.get("width"),
                "height": layer.get("height"),
                "downloaded": True,
            }
        )

    manifest = {
        "mediaId": media_id,
        "layer_count": len(layers),
        "downloaded_count": len(downloaded),
        "layers": manifest_layers,
    }
    manifest_filename = f"layers_{run_id}_manifest.json"
    manifest_path = cache_dir / manifest_filename
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    zip_entries.append(("manifest.json", manifest_path))

    zip_filename = f"layers_{run_id}.zip"
    zip_path = cache_dir / zip_filename
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, file_path in zip_entries:
            zf.write(file_path, arcname=arcname)

    return {
        "manifest_url": (
            f"{base}/tmp/{manifest_filename}" if base else f"/tmp/{manifest_filename}"
        ),
        "zip_url": f"{base}/tmp/{zip_filename}" if base else f"/tmp/{zip_filename}",
    }


async def _record_flow_tool_request_log(
    handler: Any,
    *,
    token_id: Optional[int],
    operation: str,
    request_summary: Dict[str, Any],
    response_summary: Dict[str, Any],
    status_code: int,
    duration: float,
    model_name: Optional[str] = None,
) -> None:
    """Persist a sanitized request_logs row for REST Flow image-tool endpoints."""
    db = getattr(handler, "db", None)
    if db is None or not hasattr(db, "add_request_log"):
        return
    resolved_model_name = str(
        model_name
        or request_summary.get("modelKey")
        or request_summary.get("model")
        or ""
    ).strip()
    try:
        await db.add_request_log(
            RequestLog(
                token_id=token_id,
                operation=operation,
                model_name=resolved_model_name,
                request_body=json.dumps(request_summary, ensure_ascii=False)[:1000],
                response_body=json.dumps(response_summary, ensure_ascii=False)[:1500],
                status_code=int(status_code),
                duration=round(max(0.0, float(duration)), 3),
                status_text="completed" if 200 <= int(status_code) < 300 else "failed",
                progress=100 if 200 <= int(status_code) < 300 else 0,
            )
        )
    except Exception as log_exc:
        debug_logger.log_warning(f"[FLOW_TOOL] request_log write failed: {log_exc}")


async def _execute_flow_image_tool_with_retry(
    *,
    operation: str,
    model_for_tier: Optional[str],
    media_id: Optional[str] = None,
    image: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    require_media: bool = False,
    request_summary: Optional[Dict[str, Any]] = None,
    summarize_result: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    execute_fn: Callable[..., Awaitable[Dict[str, Any]]],
    max_attempts: int = 3,
) -> Dict[str, Any]:
    """Run a Flow image-tool REST call with media_origin affinity, multi-token retry, and request_logs."""
    handler = _routes._ensure_generation_handler()
    if hasattr(handler.flow_client, "clear_request_fingerprint"):
        handler.flow_client.clear_request_fingerprint()

    started_at = time.monotonic()
    fixed_media_id = (media_id or "").strip() or None
    image_bytes: Optional[bytes] = None
    if not fixed_media_id and image:
        image_bytes = await _load_flow_tool_image_bytes(image)
    if require_media and not fixed_media_id and not image_bytes:
        raise HTTPException(
            status_code=400, detail="Either mediaId or image must be provided"
        )

    origin_token: Any = None
    origin_project_id: Optional[str] = None
    if fixed_media_id:
        if hasattr(handler.flow_client, "lookup_media_origin"):
            try:
                media_origin = await handler.flow_client.lookup_media_origin(
                    fixed_media_id
                )
                if (
                    isinstance(media_origin, dict)
                    and media_origin.get("token_id") is not None
                    and hasattr(handler.token_manager, "get_token")
                ):
                    cand = await handler.token_manager.get_token(
                        int(media_origin["token_id"])
                    )
                    if cand and getattr(cand, "is_active", True):
                        origin_token = cand
                        origin_project_id = (
                            str(media_origin.get("project_id") or "").strip() or None
                        )
            except Exception as exc:
                debug_logger.log_warning(
                    f"[FLOW_TOOL] media_origin lookup failed: {exc}"
                )
        if origin_token is None and hasattr(handler, "_get_video_media_origin"):
            try:
                vid_origin = await handler._get_video_media_origin(fixed_media_id)
                if (
                    vid_origin
                    and vid_origin[0] is not None
                    and hasattr(handler.token_manager, "get_token")
                ):
                    cand = await handler.token_manager.get_token(int(vid_origin[0]))
                    if cand and getattr(cand, "is_active", True):
                        origin_token = cand
                        origin_project_id = vid_origin[1] or None
            except Exception:
                pass

    excluded_token_ids: List[int] = []
    last_exc: Optional[Exception] = None
    last_token_id: Optional[int] = None
    attempts_made = 0

    for attempt in range(max(1, max_attempts)):
        token = None
        project_id_hint: Optional[str] = None
        origin_confirmed = False
        if attempt == 0 and origin_token is not None:
            token = origin_token
            project_id_hint = origin_project_id
            origin_confirmed = True
        else:
            select_kwargs: Dict[str, Any] = {
                "for_image_generation": True,
                "model": model_for_tier,
                "reserve": False,
                "enforce_concurrency_filter": False,
                "track_pending": False,
            }
            if excluded_token_ids:
                select_kwargs["exclude_token_ids"] = list(excluded_token_ids)
            try:
                token = await handler.load_balancer.select_token(**select_kwargs)
            except TypeError:
                select_kwargs.pop("exclude_token_ids", None)
                token = await handler.load_balancer.select_token(**select_kwargs)

        if not token:
            if last_exc is not None:
                break
            reason = None
            if hasattr(handler.load_balancer, "get_unavailable_reason"):
                reason = await handler.load_balancer.get_unavailable_reason(
                    for_image_generation=True,
                    model=model_for_tier,
                )
            http_err = HTTPException(
                status_code=503, detail=reason or "No available Flow token"
            )
            await _record_flow_tool_request_log(
                handler,
                token_id=None,
                operation=operation,
                model_name=model_for_tier,
                request_summary=request_summary or {},
                response_summary={"error": http_err.detail, "attempts": attempts_made},
                status_code=http_err.status_code,
                duration=time.monotonic() - started_at,
            )
            record_generation_result("image", "no_token", time.monotonic() - started_at)
            raise http_err

        token_id_val = getattr(token, "id", None)
        if token_id_val is not None and token_id_val in excluded_token_ids:
            # load_balancer did not exclude previously tried token (e.g. single-token pool or mock)
            break

        attempts_made += 1
        last_token_id = token_id_val
        if token_id_val is not None and token_id_val not in excluded_token_ids:
            excluded_token_ids.append(token_id_val)

        call_exc: Optional[Exception] = None
        validated_token = None
        try:
            validated_token = await handler.token_manager.ensure_valid_token(token)
            if not validated_token:
                raise HTTPException(
                    status_code=503, detail="Failed to validate Flow token"
                )
            if hasattr(handler, "_refresh_token_credentials_snapshot"):
                await handler._refresh_token_credentials_snapshot(validated_token)
            project_id = project_id_hint or await handler.token_manager.ensure_project_exists(
                validated_token.id
            )
            resolved_media_id = fixed_media_id
            if not resolved_media_id and image_bytes is not None:
                upload_aspect = (
                    _normalize_tool_aspect_ratio(aspect_ratio)
                    or "IMAGE_ASPECT_RATIO_LANDSCAPE"
                )
                resolved_media_id = await handler.flow_client.upload_image(
                    validated_token.at,
                    image_bytes,
                    upload_aspect,
                    project_id=project_id,
                    token_id=validated_token.id,
                    google_cookies=getattr(validated_token, "google_cookies", None),
                )
            result = await execute_fn(
                handler, validated_token, project_id, resolved_media_id, image_bytes
            )
            if (
                fixed_media_id
                and not origin_confirmed
                and getattr(validated_token, "id", None) is not None
                and hasattr(handler.flow_client, "record_media_origin")
            ):
                try:
                    await handler.flow_client.record_media_origin(
                        fixed_media_id,
                        validated_token.id,
                        project_id,
                        source="retry_discovered",
                    )
                except Exception:
                    pass
            resp_summary = (
                summarize_result(result)
                if summarize_result is not None
                else {"keys": sorted(result.keys())[:10]}
            )
            resp_summary["attempts"] = attempts_made
            elapsed_s = time.monotonic() - started_at
            await _record_flow_tool_request_log(
                handler,
                token_id=validated_token.id,
                operation=operation,
                model_name=model_for_tier,
                request_summary=request_summary or {},
                response_summary=resp_summary,
                status_code=200,
                duration=elapsed_s,
            )
            record_generation_result("image", "success", elapsed_s)
            return result
        except Exception as exc:
            call_exc = exc
            last_exc = exc
            if not _is_retryable_flow_tool_error(
                exc,
                has_fixed_media_id=bool(fixed_media_id),
                origin_confirmed=origin_confirmed,
            ):
                break
            debug_logger.log_warning(
                f"[FLOW_TOOL] {operation} attempt {attempts_made} on token={last_token_id} failed: {exc}"
            )
        finally:
            if validated_token is not None:
                await _finalize_direct_flow_call(
                    handler,
                    validated_token,
                    is_video=False,
                    model=model_for_tier,
                    exc=call_exc,
                )

    http_err = _translate_flow_image_tool_error(
        last_exc or RuntimeError(f"{operation} failed")
    )
    elapsed_s = time.monotonic() - started_at
    await _record_flow_tool_request_log(
        handler,
        token_id=last_token_id,
        operation=operation,
        model_name=model_for_tier,
        request_summary=request_summary or {},
        response_summary={
            "error": str(http_err.detail)[:500],
            "attempts": attempts_made,
        },
        status_code=http_err.status_code,
        duration=elapsed_s,
    )
    record_generation_result("image", "failed", elapsed_s)
    raise http_err



@asynccontextmanager
async def _flow_image_tool_request(request: FlowMediaToolRequest, *, layers: bool):
    """Prepare one account and log a single outcome for the complete request."""
    operation = "flow_decompose_layers" if layers else "flow_segments"
    model_for_tier = "gemini-flow-layers" if layers else "gemini-flow-segments"
    handler = _routes._ensure_generation_handler()
    started = time.monotonic()
    token = None
    status = 500
    summary: Dict[str, Any] = {}
    call_exc: Optional[Exception] = None
    try:
        source = None
        if not layers and not (request.mediaId or "").strip() and request.image:
            source = await _load_flow_tool_image_bytes(request.image)
        _, token, project, media_id = await _routes._prepare_flow_image_tool_context(
            model_for_tier=model_for_tier,
            media_id=request.mediaId,
            image=request.image,
            image_bytes=source,
            aspect_ratio=request.aspectRatio,
            require_media=True,
        )
        yield handler, token, project, media_id, source, summary
        status = 200
    except HTTPException as exc:
        call_exc = exc
        status = exc.status_code
        summary["error"] = "flow_request_failed"
        raise
    except LayerDownloadError as exc:
        call_exc = exc
        status = 502
        summary["error"] = "layer_download_failed"
        raise HTTPException(status, "Failed to download image layers") from exc
    except ImageDecodeError as exc:
        call_exc = exc
        status = 502 if layers or not source else 400
        summary["error"] = "image_decode_failed"
        raise HTTPException(status, "Unable to decode image data") from exc
    except OSError as exc:
        call_exc = exc
        summary["error"] = "image_write_failed"
        raise HTTPException(
            500, "Failed to write image files to local storage"
        ) from exc
    except Exception as exc:
        call_exc = exc
        raise
    finally:
        duration = time.monotonic() - started
        if token is not None and hasattr(handler, "token_manager") and hasattr(handler, "load_balancer"):
            try:
                await _finalize_direct_flow_call(
                    handler,
                    token,
                    is_video=False,
                    model=model_for_tier,
                    exc=call_exc,
                )
            except Exception:
                pass
        req_summary = {
            "has_media_id": bool(request.mediaId),
            "has_image": bool(request.image),
            "download_local": request.download_local,
            "include_crops": request.include_crops,
        }
        if hasattr(handler, "_log_request"):
            await handler._log_request(
                token_id=token.id if token else None,
                operation=operation,
                request_data=req_summary,
                response_data=summary,
                status_code=status,
                duration=duration,
            )
        else:
            await _record_flow_tool_request_log(
                handler,
                token_id=token.id if token else None,
                operation=operation,
                model_name=model_for_tier,
                request_summary=req_summary,
                response_summary=summary,
                status_code=status,
                duration=duration,
            )
        record_generation_result(
            "image", "success" if status == 200 else "failed", duration
        )


@router.post("/v1/flow/images/segments")
async def flow_segment_image(
    request: FlowMediaToolRequest,
    http_request: Request = None,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow segmentation and optionally crop the source image."""
    async with _routes._track_direct_generation_request("image_segments"):
        async with _flow_image_tool_request(request, layers=False) as context:
            handler, token, project, media_id, source, summary = context
            try:
                result = await handler.flow_client.segment_image(
                    token.at,
                    project,
                    media_id,
                    token_id=token.id,
                    google_cookies=getattr(token, "google_cookies", None),
                )
                if request.include_crops and source is None and result.get("segments"):
                    media = await handler.flow_client.get_media(
                        token.at,
                        media_id,
                        project_id=project,
                        token_id=token.id,
                        google_cookies=getattr(token, "google_cookies", None),
                    )
                    extract_fn = getattr(
                        handler.flow_client, "_extract_resolved_image_url", None
                    )
                    url = (
                        extract_fn(media)
                        if callable(extract_fn)
                        else str(
                            ((media.get("image") or {}).get("generatedImage") or {}).get(
                                "fifeUrl"
                            )
                            or ""
                        ).strip()
                    )
                    source = (
                        await _download_tool_image_bytes(
                            url, handler=handler, token=token
                        )
                        if url
                        else None
                    )
                    if not source:
                        raise HTTPException(
                            502, "Failed to download the source image for cropping"
                        )
            except HTTPException:
                raise
            except Exception as exc:
                _raise_flow_image_tool_error(exc)

            summary["segment_count"] = len(result.get("segments") or [])
            if source:
                file_cache = getattr(handler, "file_cache", None)
                cache_dir = (
                    getattr(file_cache, "cache_dir", None) if file_cache else None
                )
                await enrich_segments_result(
                    result,
                    image_bytes=source,
                    include_crops=request.include_crops,
                    cache_dir=Path(cache_dir) if cache_dir is not None else None,
                    base_url=_resolve_tool_base_url(http_request, handler=handler),
                )
            return {"mediaId": media_id, **result}


@router.post("/v1/flow/images/decompose-layers")
async def flow_decompose_image_layers(
    request: FlowMediaToolRequest,
    http_request: Request = None,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Decompose the image once, then optionally package the returned layers."""
    async with _routes._track_direct_generation_request("image_decompose_layers"):
        async with _flow_image_tool_request(request, layers=True) as context:
            handler, token, project, media_id, _, summary = context
            try:
                result = await handler.flow_client.decompose_image_layers(
                    token.at,
                    project,
                    media_id,
                    prompt=request.prompt,
                    token_id=token.id,
                    google_cookies=getattr(token, "google_cookies", None),
                )
            except HTTPException:
                raise
            except Exception as exc:
                _raise_flow_image_tool_error(exc)

            summary["layer_count"] = len(result.get("layers") or [])
            if request.download_local:
                file_cache = getattr(handler, "file_cache", None)
                cache_dir = (
                    getattr(file_cache, "cache_dir", None) if file_cache else None
                )
                if cache_dir is not None:
                    await download_and_package_layers(
                        result,
                        media_id=media_id,
                        downloader=lambda u: _download_tool_image_bytes(
                            u, handler=handler, token=token
                        ),
                        cache_dir=Path(cache_dir),
                        base_url=_resolve_tool_base_url(http_request, handler=handler),
                    )
                    summary["downloaded_count"] = result["manifest"]["downloaded_count"]
            return {"mediaId": media_id, **result}


@router.post("/v1/flow/images/svg")
async def flow_generate_svg(
    request: FlowSvgGenerateRequest,
    http_request: Request = None,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow NY6MHc layered SVG generation."""
    async with _routes._track_direct_generation_request("image_svg"):
        if not str(request.prompt or "").strip():
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        started = time.monotonic()
        handler, token, project_id, source_media_id = (
            await _routes._prepare_flow_image_tool_context(
                model_for_tier="gemini-flow-svg",
                media_id=request.mediaId,
                image=request.image,
                aspect_ratio=request.aspectRatio,
                require_media=False,
            )
        )
        call_exc: Optional[Exception] = None
        status = 500
        resp_summary: Dict[str, Any] = {}
        try:
            result = await handler.flow_client.generate_svg_layers(
                token.at,
                project_id,
                request.prompt,
                aspect_ratio=_normalize_tool_aspect_ratio(request.aspectRatio),
                source_media_id=source_media_id,
                reference_media_ids=request.referenceMediaIds,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
            if request.embed or request.download_local:
                from ..services.svg_export import postprocess_svg_result

                async def resolve_layer_url(layer_media_id: str) -> str:
                    media = await handler.flow_client.get_media(
                        token.at,
                        layer_media_id,
                        google_cookies=getattr(token, "google_cookies", None),
                        token_id=token.id,
                        project_id=project_id,
                    )
                    image = (media.get("image") or {}).get("generatedImage") or {}
                    return str(image.get("fifeUrl") or "").strip()

                file_cache = getattr(handler, "file_cache", None)
                cache_dir = (
                    getattr(file_cache, "cache_dir", None)
                    if (request.download_local and file_cache)
                    else None
                )
                base_url = (
                    _resolve_tool_base_url(http_request, handler=handler)
                    if request.download_local
                    else ""
                )
                result = await postprocess_svg_result(
                    result,
                    embed=bool(request.embed),
                    download_local=bool(request.download_local),
                    downloader=lambda u: _download_tool_image_bytes(
                        u, handler=handler, token=token
                    ),
                    resolve_url=resolve_layer_url,
                    cache_dir=Path(cache_dir) if cache_dir is not None else None,
                    base_url=base_url,
                )
            status = 200
            resp_summary = {
                "mediaId": result.get("mediaId"),
                "layer_count": len(result.get("layers") or []),
                "embedded": bool(result.get("embedded")),
                "has_zip": bool(result.get("zip_url")),
            }
            return result
        except HTTPException as exc:
            call_exc = exc
            status = exc.status_code
            resp_summary = {"error": str(exc.detail)[:500]}
            raise
        except Exception as exc:
            call_exc = exc
            http_err = _translate_flow_image_tool_error(exc)
            status = http_err.status_code
            resp_summary = {"error": str(http_err.detail)[:500]}
            raise http_err from exc
        finally:
            elapsed_s = time.monotonic() - started
            if hasattr(handler, "token_manager") and hasattr(handler, "load_balancer"):
                try:
                    await _finalize_direct_flow_call(
                        handler,
                        token,
                        is_video=False,
                        model="gemini-flow-svg",
                        exc=call_exc,
                    )
                except Exception:
                    pass
            await _record_flow_tool_request_log(
                handler,
                token_id=getattr(token, "id", None),
                operation="flow_svg",
                model_name="gemini-flow-svg",
                request_summary={
                    "has_media_id": bool(request.mediaId),
                    "has_image": bool(request.image),
                    "embed": bool(request.embed),
                    "download_local": bool(request.download_local),
                },
                response_summary=resp_summary,
                status_code=status,
                duration=elapsed_s,
            )
            record_generation_result(
                "image", "success" if status == 200 else "failed", elapsed_s
            )


@router.post("/v1/flow/images/crop")
async def flow_crop_image(
    request: FlowCropRequest,
    http_request: Request = None,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Crop a Flow image using normalized bounds [top, left, bottom, right] in [0, 1] via sAVZzc."""
    async with _routes._track_direct_generation_request("image_crop"):
        if not (
            0.0 <= float(request.top) < float(request.bottom) <= 1.0
            and 0.0 <= float(request.left) < float(request.right) <= 1.0
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid crop bounds: require 0 <= top < bottom <= 1 and 0 <= left < right <= 1",
            )
        started = time.monotonic()
        handler, token, project_id, resolved_media_id = (
            await _routes._prepare_flow_image_tool_context(
                model_for_tier="gemini-flow-segments",
                media_id=request.mediaId,
                image=request.image,
                aspect_ratio=request.aspectRatio,
                require_media=True,
            )
        )
        call_exc: Optional[Exception] = None
        status = 500
        resp_summary: Dict[str, Any] = {}
        try:
            result = await handler.flow_client.crop_image(
                token.at,
                project_id,
                resolved_media_id,
                request.top,
                request.left,
                request.bottom,
                request.right,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
            status = 200
            resp_summary = {
                "mediaId": result.get("mediaId"),
                "has_url": bool(result.get("url")),
            }
            return result
        except ValueError as exc:
            call_exc = exc
            status = 400
            resp_summary = {"error": str(exc)[:500]}
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException as exc:
            call_exc = exc
            status = exc.status_code
            resp_summary = {"error": str(exc.detail)[:500]}
            raise
        except Exception as exc:
            call_exc = exc
            http_err = _translate_flow_image_tool_error(exc)
            status = http_err.status_code
            resp_summary = {"error": str(http_err.detail)[:500]}
            raise http_err from exc
        finally:
            elapsed_s = time.monotonic() - started
            if hasattr(handler, "token_manager") and hasattr(handler, "load_balancer"):
                try:
                    await _finalize_direct_flow_call(
                        handler,
                        token,
                        is_video=False,
                        model="gemini-flow-segments",
                        exc=call_exc,
                    )
                except Exception:
                    pass
            await _record_flow_tool_request_log(
                handler,
                token_id=getattr(token, "id", None),
                operation="flow_crop",
                model_name="gemini-flow-segments",
                request_summary={
                    "has_media_id": bool(request.mediaId),
                    "has_image": bool(request.image),
                    "bounds": [request.top, request.left, request.bottom, request.right],
                },
                response_summary=resp_summary,
                status_code=status,
                duration=elapsed_s,
            )
            record_generation_result(
                "image", "success" if status == 200 else "failed", elapsed_s
            )



async def _store_media_ref_bytes(raw_bytes: bytes) -> Dict[str, Any]:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty upload payload")
    if len(raw_bytes) > _MAX_MEDIA_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="Image exceeds maximum 32MB limit"
        )

    sha = hashlib.sha256(raw_bytes).hexdigest()
    uploads_dir = _get_media_uploads_dir()
    target = uploads_dir / f"{sha}.bin"
    if not target.exists():
        tmp_path = uploads_dir / f".{sha}.{uuid.uuid4().hex[:8]}.tmp"
        await asyncio.to_thread(tmp_path.write_bytes, raw_bytes)
        await asyncio.to_thread(tmp_path.replace, target)

    return {
        "id": f"ref://{sha}",
        "sha256": sha,
        "size_bytes": len(raw_bytes),
        "mime_type": _sniff_image_mime(raw_bytes),
    }


@router.post("/v1/media/upload")
async def upload_media_ref(
    http_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Store an image locally by SHA-256 and return a reusable ref://<sha256> handle (max 32MB)."""
    content_type = str(http_request.headers.get("content-type") or "").lower()
    raw_bytes: Optional[bytes] = None
    if "application/json" in content_type:
        body = await http_request.json()
        img_field = body.get("image") if isinstance(body, dict) else None
        if not img_field:
            raise HTTPException(
                status_code=400, detail="Missing 'image' field in JSON body"
            )
        raw_bytes = await _load_flow_tool_image_bytes(str(img_field))
    elif "multipart/form-data" in content_type:
        form = await http_request.form()
        upload = form.get("file") or form.get("image")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(
                status_code=400, detail="Missing 'file' multipart upload"
            )
        raw_bytes = await upload.read()
    else:
        raw_bytes = await http_request.body()

    return await _store_media_ref_bytes(raw_bytes)



@router.head("/v1/media/{ref_id:path}")
async def head_media_ref(
    ref_id: str,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Check whether a ref://<sha256> or <sha256> media object exists locally."""
    m = _REF_SHA256_RE.match(str(ref_id or "").strip())
    if not m:
        raise HTTPException(status_code=400, detail="Invalid sha256 media identifier")
    sha = m.group(1).lower()
    target = _get_media_uploads_dir() / f"{sha}.bin"
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media ref not found")
    size = target.stat().st_size
    return Response(
        status_code=200,
        headers={
            "Content-Length": str(size),
            "ETag": f'"{sha}"',
            "X-Media-Ref": f"ref://{sha}",
        },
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
    async with _routes._track_direct_generation_request("image_upsample"):
        started_at = time.monotonic()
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
            record_generation_result(
                "image",
                "success" if call_exc is None else "failed",
                time.monotonic() - started_at,
            )
        return {
            "mediaId": resolved_media_id,
            "resolution": target_res,
            "result": upscaled,
        }



async def _deduct_direct_video_credits(
    handler: Any,
    token: Any,
    *,
    model_key: str,
    duration_seconds: Optional[float] = None,
) -> int:
    """Optimistically decrement cached token credits after a paid direct Flow video call."""
    if token is None:
        return 0
    token_id = getattr(token, "id", None)
    if token_id is None:
        return 0
    estimated_cost = estimate_model_credit_cost(
        model_key,
        user_paygate_tier=getattr(token, "user_paygate_tier", None),
        for_video_generation=True,
        duration_seconds=duration_seconds,
    )
    if estimated_cost <= 0:
        return 0

    new_balance: Optional[int] = None
    token_manager = getattr(handler, "token_manager", None)
    deduct_fn = getattr(token_manager, "deduct_credits", None) if token_manager else None
    if inspect.iscoroutinefunction(deduct_fn):
        try:
            new_balance = await deduct_fn(token_id, estimated_cost)
        except Exception:
            new_balance = None
    if new_balance is not None:
        try:
            token.credits = new_balance
        except Exception:
            pass
    elif isinstance(getattr(token, "credits", None), int):
        new_balance = max(0, int(token.credits) - estimated_cost)
        try:
            token.credits = new_balance
        except Exception:
            pass

    post_gen_refresh_thresh = 60
    try:
        raw_refresh = os.environ.get("FLOW2API_POST_GEN_CREDIT_REFRESH_THRESHOLD", "")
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
        and hasattr(handler, "_schedule_low_credit_refresh")
    ):
        try:
            handler._schedule_low_credit_refresh(token_id)
        except Exception:
            pass
    return estimated_cost


@router.post("/v1/flow/videos/upsample")
async def flow_upsample_video(
    request: FlowVideoUpsampleRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Upsample a Flow video via p0UkFb (omni_upsampler_360p / 1080p / 4k)."""
    async with _routes._track_direct_generation_request("video_upsample"):
        started_at = time.monotonic()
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
        req_summary = {
            "sourceMediaId": source_media_id,
            "modelKey": model_key,
            "resolution": target_resolution,
            "aspectRatio": aspect_ratio,
        }

        handler, token, project_id = await _routes._select_flow_video_tool_context(
            source_media_id=source_media_id,
            model=model_key,
            track_pending=True,
        )
        if hasattr(handler.flow_client, "clear_request_fingerprint"):
            handler.flow_client.clear_request_fingerprint()
        finalized = False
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
            await _finalize_direct_flow_call(
                handler,
                token,
                is_video=True,
                model=model_key,
                exc=None,
            )
            finalized = True
            estimated_credits = await _deduct_direct_video_credits(
                handler,
                token,
                model_key=model_key,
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
            elapsed_s = time.monotonic() - started_at
            await _record_flow_tool_request_log(
                handler,
                token_id=getattr(token, "id", None),
                operation="upsample_video",
                model_name=model_key,
                request_summary=req_summary,
                response_summary={
                    "mediaId": completed["media_id"],
                    "modelKey": model_key,
                    "resolution": target_resolution,
                    "estimated_credits": estimated_credits,
                    "frontendRpc": "p0UkFb",
                },
                status_code=200,
                duration=elapsed_s,
            )
            record_generation_result("video", "success", elapsed_s)
        except HTTPException as http_err:
            elapsed_s = time.monotonic() - started_at
            await _record_flow_tool_request_log(
                handler,
                token_id=getattr(token, "id", None),
                operation="upsample_video",
                model_name=model_key,
                request_summary=req_summary,
                response_summary={"error": str(http_err.detail)[:500]},
                status_code=http_err.status_code,
                duration=elapsed_s,
            )
            record_generation_result("video", "failed", elapsed_s)
            raise
        except Exception as exc:
            await _finalize_direct_flow_call(
                handler,
                token,
                is_video=True,
                model=model_key,
                exc=exc,
            )
            finalized = True
            if GenerationHandler._is_unusual_activity_error(exc):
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
            http_err = _translate_flow_image_tool_error(exc)
            elapsed_s = time.monotonic() - started_at
            await _record_flow_tool_request_log(
                handler,
                token_id=getattr(token, "id", None),
                operation="upsample_video",
                model_name=model_key,
                request_summary=req_summary,
                response_summary={"error": str(http_err.detail)[:500]},
                status_code=http_err.status_code,
                duration=elapsed_s,
            )
            record_generation_result("video", "failed", elapsed_s)
            raise http_err
        finally:
            if (
                token is not None
                and getattr(token, "id", None) is not None
                and handler.load_balancer is not None
                and hasattr(handler.load_balancer, "release_pending")
            ):
                try:
                    await handler.load_balancer.release_pending(
                        token.id, for_video_generation=True
                    )
                except Exception:
                    pass
            if (
                not finalized
                and token is not None
                and hasattr(handler.token_manager, "persist_rotated_cookies")
            ):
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
    async with _routes._track_direct_generation_request("video_edit"):
        started_at = time.monotonic()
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
        req_summary = {
            "prompt": prompt[:240],
            "modelKey": model_key,
            "resolution": target_resolution,
            "aspectRatio": aspect_ratio,
            "hasSourceMediaId": bool(source_media_id),
            "hasVideoUpload": bool(not source_media_id and request.video),
            "refImageCount": len(raw_images),
            "refMediaIdCount": len(raw_ref_ids),
        }

        # Validate & decode media inputs up front before touching Flow tokens.
        video_upload_payload: Optional[tuple[bytes, str, str]] = None
        image_upload_payloads: List[bytes] = []
        image_sha256s: List[str] = []
        estimated_payload_bytes = 0
        raw_text_payload_bytes = (
            len(request.video) if isinstance(request.video, str) else 0
        ) + sum(len(item) for item in raw_images if isinstance(item, str))
        try:
            if not source_media_id and request.video:
                video_upload_payload = await _load_flow_tool_video_bytes(request.video)
                estimated_payload_bytes += len(video_upload_payload[0])
            for image_item in raw_images:
                img_bytes = await _load_flow_tool_image_bytes(image_item)
                image_upload_payloads.append(img_bytes)
                image_sha256s.append(hashlib.sha256(img_bytes).hexdigest())
                estimated_payload_bytes += len(img_bytes)
            estimated_payload_bytes = max(
                estimated_payload_bytes, raw_text_payload_bytes
            )
            # Release large raw base64/data-URI strings on the request object immediately.
            raw_images.clear()
            try:
                request.video = None
                request.images = None
            except Exception:
                pass

            can_failover_tokens = video_upload_payload is not None and not raw_ref_ids
            max_attempts = (
                _routes.MAX_TOKEN_FAILOVER_ATTEMPTS if can_failover_tokens else 1
            )
            failed_token_ids: set[int] = set()
            last_error: Optional[Exception] = None
            last_handler: Any = None
            last_token_id: Optional[int] = None
            completed: Optional[Dict[str, Any]] = None
            effective_source_media_id = source_media_id
            effective_duration_s: Optional[float] = (
                float(request.durationSeconds)
                if request.durationSeconds is not None and request.durationSeconds > 0
                else (
                    (trim_end_ms - trim_start_ms) / 1000.0
                    if trim_start_ms is not None and trim_end_ms is not None
                    else None
                )
            )
            attempts_made = 0
            upload_stats: Dict[str, int] = {}

            for attempt_idx in range(max_attempts):
                try:
                    select_ctx_kwargs: Dict[str, Any] = {
                        "source_media_id": source_media_id or None,
                        "model": model_key,
                        "exclude_token_ids": failed_token_ids or None,
                        "track_pending": True,
                    }
                    if image_sha256s:
                        select_ctx_kwargs["image_sha256s"] = image_sha256s
                    handler, token, project_id = await _routes._select_flow_video_tool_context(
                        **select_ctx_kwargs
                    )
                except HTTPException as select_err:
                    elapsed_s = time.monotonic() - started_at
                    if last_error is not None:
                        http_err = _translate_flow_image_tool_error(last_error)
                        if last_handler is not None:
                            await _record_flow_tool_request_log(
                                last_handler,
                                token_id=last_token_id,
                                operation="edit_video",
                                model_name=model_key,
                                request_summary=req_summary,
                                response_summary={
                                    "error": str(http_err.detail)[:500],
                                    "attempts": attempts_made,
                                },
                                status_code=http_err.status_code,
                                duration=elapsed_s,
                            )
                        record_generation_result("video", "failed", elapsed_s)
                        raise http_err
                    if last_handler is not None:
                        await _record_flow_tool_request_log(
                            last_handler,
                            token_id=last_token_id,
                            operation="edit_video",
                            model_name=model_key,
                            request_summary=req_summary,
                            response_summary={
                                "error": str(select_err.detail)[:500],
                                "attempts": attempts_made,
                            },
                            status_code=select_err.status_code,
                            duration=elapsed_s,
                        )
                    record_generation_result(
                        "video",
                        "no_token" if select_err.status_code == 503 else "failed",
                        elapsed_s,
                    )
                    raise

                last_handler = handler
                last_token_id = getattr(token, "id", None)
                attempts_made += 1
                if hasattr(handler.flow_client, "clear_request_fingerprint"):
                    handler.flow_client.clear_request_fingerprint()
                attempt_source_media_id = source_media_id
                attempt_duration_s = effective_duration_s
                finalized = False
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
                        if isinstance(uploaded_video, dict):
                            attempt_source_media_id = uploaded_video.get("mediaId")
                            raw_dur = uploaded_video.get("durationSeconds")
                            if (
                                isinstance(raw_dur, (int, float))
                                and not isinstance(raw_dur, bool)
                                and raw_dur > 0
                            ):
                                attempt_duration_s = float(raw_dur)
                        else:
                            attempt_source_media_id = uploaded_video
                        if hasattr(handler, "_record_video_media_origin"):
                            await handler._record_video_media_origin(
                                attempt_source_media_id,
                                getattr(token, "id", None),
                                project_id,
                            )

                    reference_media_ids = list(raw_ref_ids)
                    upload_stats = {}
                    if image_upload_payloads:
                        upload_aspect = (
                            "IMAGE_ASPECT_RATIO_PORTRAIT"
                            if aspect_ratio == "VIDEO_ASPECT_RATIO_PORTRAIT"
                            else "IMAGE_ASPECT_RATIO_LANDSCAPE"
                        )
                        upload_started_at = time.monotonic()
                        if hasattr(handler, "_upload_images_parallel"):
                            uploaded_ref_ids, up_hits, up_misses = await handler._upload_images_parallel(
                                token=token,
                                project_id=project_id,
                                images=image_upload_payloads,
                                aspect_ratio=upload_aspect,
                                stats=upload_stats,
                            )
                            reference_media_ids.extend(uploaded_ref_ids)
                            record_upload_cache(
                                hits=up_hits,
                                misses=up_misses,
                                duration_seconds=(time.monotonic() - upload_started_at)
                                if up_misses > 0
                                else None,
                            )
                        else:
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
                    # On the final attempt (or non-failover calls), drop raw media buffers
                    # before the long video polling loop so glibc heap doesn't stay inflated.
                    if not can_failover_tokens or attempt_idx + 1 >= max_attempts:
                        video_upload_payload = None
                        image_upload_payloads.clear()
                    completed = await handler.poll_video_operation_result(
                        token,
                        project_id,
                        submission,
                        upsample=False,
                    )
                    effective_source_media_id = attempt_source_media_id
                    effective_duration_s = attempt_duration_s
                    await _finalize_direct_flow_call(
                        handler,
                        token,
                        is_video=True,
                        model=model_key,
                        exc=None,
                    )
                    finalized = True
                    estimated_credits = await _deduct_direct_video_credits(
                        handler,
                        token,
                        model_key=model_key,
                        duration_seconds=effective_duration_s,
                    )
                    egress_mgr = getattr(handler, "egress_failover_manager", None)
                    if egress_mgr is not None and hasattr(
                        egress_mgr, "record_generation_success"
                    ):
                        token_proxy_url = getattr(token, "proxy_url", None)
                        if token_proxy_url:
                            egress_mgr.record_generation_success(
                                token.id, proxy_url=token_proxy_url
                            )
                        else:
                            egress_mgr.record_generation_success(token.id)
                    elapsed_s = time.monotonic() - started_at
                    await _record_flow_tool_request_log(
                        handler,
                        token_id=getattr(token, "id", None),
                        operation="edit_video",
                        model_name=model_key,
                        request_summary=req_summary,
                        response_summary={
                            "mediaId": completed["media_id"],
                            "sourceMediaId": effective_source_media_id,
                            "modelKey": model_key,
                            "resolution": target_resolution,
                            "durationSeconds": effective_duration_s,
                            "estimated_credits": estimated_credits,
                            "attempts": attempts_made,
                            "upload_cache_hits": upload_stats.get("cache_hits", 0),
                            "upload_cache_misses": upload_stats.get("cache_misses", 0),
                            "frontendRpc": "jIps6",
                        },
                        status_code=200,
                        duration=elapsed_s,
                    )
                    record_generation_result("video", "success", elapsed_s)
                    break
                except HTTPException as http_err:
                    elapsed_s = time.monotonic() - started_at
                    await _record_flow_tool_request_log(
                        handler,
                        token_id=getattr(token, "id", None),
                        operation="edit_video",
                        model_name=model_key,
                        request_summary=req_summary,
                        response_summary={
                            "error": str(http_err.detail)[:500],
                            "attempts": attempts_made,
                        },
                        status_code=http_err.status_code,
                        duration=elapsed_s,
                    )
                    record_generation_result("video", "failed", elapsed_s)
                    raise
                except Exception as exc:
                    last_error = exc
                    await _finalize_direct_flow_call(
                        handler,
                        token,
                        is_video=True,
                        model=model_key,
                        exc=exc,
                    )
                    finalized = True
                    if GenerationHandler._is_unusual_activity_error(exc):
                        egress_mgr = getattr(handler, "egress_failover_manager", None)
                        if egress_mgr is not None and hasattr(
                            egress_mgr, "record_risk_rejection"
                        ):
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
                            failed_token_ids.add(token.id)
                            continue
                        is_failover = (
                            GenerationHandler._is_quota_exhausted_error(exc)
                            or GenerationHandler._is_soft_throttle_error(exc)
                            or GenerationHandler._is_unusual_activity_error(exc)
                            or GenerationHandler._is_captcha_queue_timeout_error(exc)
                            or is_proxy_transport_error(exc)
                        )
                        if is_failover:
                            failed_token_ids.add(token.id)
                            continue
                    http_err = _translate_flow_image_tool_error(exc)
                    elapsed_s = time.monotonic() - started_at
                    await _record_flow_tool_request_log(
                        handler,
                        token_id=getattr(token, "id", None),
                        operation="edit_video",
                        model_name=model_key,
                        request_summary=req_summary,
                        response_summary={
                            "error": str(http_err.detail)[:500],
                            "attempts": attempts_made,
                        },
                        status_code=http_err.status_code,
                        duration=elapsed_s,
                    )
                    record_generation_result("video", "failed", elapsed_s)
                    raise http_err
                finally:
                    if (
                        token is not None
                        and getattr(token, "id", None) is not None
                        and handler.load_balancer is not None
                        and hasattr(handler.load_balancer, "release_pending")
                    ):
                        try:
                            await handler.load_balancer.release_pending(
                                token.id, for_video_generation=True
                            )
                        except Exception:
                            pass
                    if (
                        not finalized
                        and token is not None
                        and hasattr(handler.token_manager, "persist_rotated_cookies")
                    ):
                        try:
                            await handler.token_manager.persist_rotated_cookies(token)
                        except Exception:
                            pass

            if completed is None:
                http_err = (
                    _translate_flow_image_tool_error(last_error)
                    if last_error is not None
                    else HTTPException(status_code=503, detail="Failed to edit video")
                )
                elapsed_s = time.monotonic() - started_at
                if last_handler is not None:
                    await _record_flow_tool_request_log(
                        last_handler,
                        token_id=last_token_id,
                        operation="edit_video",
                        model_name=model_key,
                        request_summary=req_summary,
                        response_summary={
                            "error": str(http_err.detail)[:500],
                            "attempts": attempts_made,
                        },
                        status_code=http_err.status_code,
                        duration=elapsed_s,
                    )
                record_generation_result("video", "failed", elapsed_s)
                raise http_err

            return {
                "mediaId": completed["media_id"],
                "sourceMediaId": effective_source_media_id,
                "modelKey": model_key,
                "aspectRatio": aspect_ratio,
                "resolution": target_resolution,
                "url": completed["video_url"],
                "frontendRpc": "jIps6",
            }
        finally:
            video_upload_payload = None
            image_upload_payloads.clear()
            if estimated_payload_bytes >= LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES:
                maybe_trim_process_memory()



async def _select_flow_control_context(
    *,
    media_id: Optional[str] = None,
    token_id: Optional[int] = None,
    project_id: Optional[str] = None,
):
    handler = _routes._ensure_generation_handler()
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
    handler, token, resolved_project_id = await _routes._select_flow_control_context(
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
    handler, token, resolved_project_id = await _routes._select_flow_control_context(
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
    handler, token, resolved_project_id = await _routes._select_flow_control_context(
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
    handler, token, resolved_project_id = await _routes._select_flow_control_context(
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
    handler, token, resolved_project_id = await _routes._select_flow_control_context(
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
    handler, token, _ = await _routes._select_flow_control_context(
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
    handler, token, _ = await _routes._select_flow_control_context(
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
    handler, token, _ = await _routes._select_flow_control_context(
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
    async with _routes._track_direct_generation_request("audio_speech"):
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

        handler = _routes._ensure_generation_handler()
        failed_token_ids: set[int] = set()
        last_error: Optional[Exception] = None
        result: Optional[Dict[str, Any]] = None

        for _ in range(_routes.MAX_TOKEN_FAILOVER_ATTEMPTS):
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
                    or GenerationHandler._is_soft_throttle_error(exc)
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

