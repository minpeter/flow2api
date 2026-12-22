"""Homelab Flow tools, media/project management, and TTS routes."""

from __future__ import annotations

import inspect
import mimetypes
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from ..core.auth import verify_api_key_flexible
from ..services.egress_failover import is_proxy_transport_error
from ..services.generation_handler import (
    GenerationHandler,
    is_fatal_session_auth_error,
)
from . import routes as _routes

router = APIRouter()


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
                    _routes.debug_logger.log_warning(
                        f"[DIRECT_FLOW] record_generation_success failed for token {token_id}: {lb_exc}"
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
            _routes.debug_logger.log_warning(
                f"[DIRECT_FLOW] cooldown update failed for token {token_id}: {cd_exc}"
            )



async def _select_flow_video_tool_context(
    *,
    source_media_id: Optional[str] = None,
    model: Optional[str] = None,
    exclude_token_ids: Optional[set[int]] = None,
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
    aspect_ratio: Optional[str] = None,
    require_media: bool = False,
):
    handler = _routes._ensure_generation_handler()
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
    if isinstance(exc, (TimeoutError, _routes.asyncio.TimeoutError)) or any(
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
    async with _routes._track_direct_generation_request("image_segments"):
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
    async with _routes._track_direct_generation_request("image_decompose_layers"):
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
    async with _routes._track_direct_generation_request("image_svg"):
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
    async with _routes._track_direct_generation_request("image_upsample"):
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
    async with _routes._track_direct_generation_request("video_upsample"):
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

        handler, token, project_id = await _routes._select_flow_video_tool_context(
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
    async with _routes._track_direct_generation_request("video_edit"):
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
        max_attempts = _routes.MAX_TOKEN_FAILOVER_ATTEMPTS if can_failover_tokens else 1
        failed_token_ids: set[int] = set()
        last_error: Optional[Exception] = None
        completed: Optional[Dict[str, Any]] = None
        effective_source_media_id = source_media_id

        for _ in range(max_attempts):
            try:
                handler, token, project_id = await _routes._select_flow_video_tool_context(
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

