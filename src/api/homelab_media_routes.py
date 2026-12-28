"""Homelab generation recovery, OpenAI /v1/videos async job, and Imagen :predict routes."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import inspect
import json
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from ..core.auth import verify_api_key_flexible
from ..core.logger import debug_logger
from ..core.model_resolver import resolve_model_name
from ..core.models import Task
from ..services.flow_entities import extract_character_and_audio_refs
from ..services.generation_handler import MODEL_CONFIG
from . import routes as _routes

router = APIRouter()


@router.get("/v1/generations/{request_id}")
async def get_generation_result(
    request_id: str,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Recover a recent generation result by request ID, chatcmpl ID, Idempotency-Key, or task ID."""
    cleaned_id = str(request_id or "").strip()
    if not cleaned_id:
        raise HTTPException(status_code=400, detail="request_id cannot be empty")

    _routes._prune_idempotency_caches()
    cached = _routes._GENERATION_RESULTS_CACHE.get(cleaned_id)
    if cached is not None:
        return JSONResponse(
            content={
                "id": cleaned_id,
                "status": "completed",
                "source": "memory_cache",
                "result": cached[1],
            }
        )

    handler = _routes._ensure_generation_handler()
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
    images: Optional[List[bytes]] = None,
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

    effective_images = (
        images if images is not None else ([b"1"] if has_images else None)
    )
    resolved = resolve_model_name(
        base,
        request=_VideoReqStub(aspect, dur, inferred_res),
        images=effective_images,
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
    handler = _routes._ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    last_progress = 10

    async def _on_submitted(
        operation_ids: List[str],
        token_id: Optional[int],
        project_id: Optional[str],
    ) -> None:
        cleaned_ops = [str(op).strip() for op in (operation_ids or []) if str(op).strip()]
        _routes._ACTIVE_VIDEO_JOB_META[video_id] = {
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

    cb_token = _routes._ACTIVE_VIDEO_JOB_CALLBACKS.set(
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

        raw_result = await _routes._collect_non_stream_result(
            model,
            prompt,
            images,
            **collect_kwargs,
        )
        payload = _routes._parse_handler_result(raw_result)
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

        urls = _routes._extract_urls_from_openai_payload(payload)
        if not urls:
            single = _routes._extract_url_from_openai_payload(payload)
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
            meta_snapshot = _routes._ACTIVE_VIDEO_JOB_META.get(video_id)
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
        _routes._ACTIVE_VIDEO_JOB_CALLBACKS.reset(cb_token)
        _routes._ACTIVE_VIDEO_JOBS.pop(video_id, None)
        _routes._ACTIVE_VIDEO_JOB_META.pop(video_id, None)



_OPENAI_VIDEO_JSON_IMAGE_FIELD_GROUPS = (
    # First frame / primary reference
    (
        "input_reference",
        "first_frame",
        "start_frame",
        "first_frame_url",
        "start_frame_url",
        "firstFrame",
        "startFrame",
    ),
    # Last / end frame
    (
        "last_frame",
        "end_frame",
        "last_frame_url",
        "end_frame_url",
        "lastFrame",
        "endFrame",
    ),
    # Additional / generic image & reference fields
    (
        "input_references",
        "reference_images",
        "reference_image",
        "reference_image_urls",
        "referenceImages",
        "images",
        "image",
        "image_url",
        "image_urls",
        "imageUrl",
        "imageUrls",
    ),
)

_OPENAI_VIDEO_FORM_IMAGE_FIELDS = (
    # First frame / primary reference
    "input_reference",
    "input_reference[]",
    "first_frame",
    "start_frame",
    "first_frame_url",
    "start_frame_url",
    "firstFrame",
    "startFrame",
    # Last / end frame
    "last_frame",
    "end_frame",
    "last_frame_url",
    "end_frame_url",
    "lastFrame",
    "endFrame",
    # Additional / generic image & reference fields
    "input_references",
    "input_references[]",
    "reference_image",
    "reference_images",
    "reference_images[]",
    "referenceImages",
    "images",
    "images[]",
    "image",
    "image[]",
    "image_url",
    "image_urls",
)


async def _extract_openai_video_images_from_json(body: Dict[str, Any]) -> List[bytes]:
    extracted: List[bytes] = []
    for field_group in _OPENAI_VIDEO_JSON_IMAGE_FIELD_GROUPS:
        for field_name in field_group:
            val = body.get(field_name)
            if val is None or val == "" or val == []:
                continue
            items = val if isinstance(val, list) else [val]
            for item in items:
                if item is None or (isinstance(item, str) and not item.strip()):
                    continue
                extracted.append(
                    await _routes._read_upload_image_bytes(
                        item, field_name=field_name
                    )
                )
    return extracted


async def _extract_openai_video_images_from_form(form: Any) -> List[bytes]:
    extracted: List[bytes] = []
    for field_name in _OPENAI_VIDEO_FORM_IMAGE_FIELDS:
        entries = list(form.getlist(field_name)) if hasattr(form, "getlist") else []
        for entry in entries:
            if entry is None:
                continue
            if isinstance(entry, str):
                cleaned = entry.strip()
                if not cleaned:
                    continue
                if cleaned.startswith("["):
                    try:
                        parsed = json.loads(cleaned)
                    except Exception:
                        parsed = None
                    if isinstance(parsed, list):
                        for item in parsed:
                            if item is None or (
                                isinstance(item, str) and not item.strip()
                            ):
                                continue
                            extracted.append(
                                await _routes._read_upload_image_bytes(
                                    item, field_name=field_name
                                )
                            )
                        continue
            extracted.append(
                await _routes._read_upload_image_bytes(entry, field_name=field_name)
            )
    return extracted


def _validate_openai_video_image_count(
    resolved_model: str, model_cfg: Dict[str, Any], image_count: int
) -> None:
    video_type = model_cfg.get("video_type")
    min_images = model_cfg.get("min_images", 0) or 0
    max_images = model_cfg.get("max_images")
    if video_type == "i2v":
        if image_count < min_images or (
            max_images is not None and image_count > max_images
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{resolved_model}' requires {min_images}-{max_images} "
                    f"input image(s), got {image_count}"
                ),
            )
    elif video_type in {"omni", "r2v", "edit"}:
        if max_images is not None and image_count > max_images:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{resolved_model}' supports at most {max_images} "
                    f"input image(s), got {image_count}"
                ),
            )


@router.post("/v1/videos")
async def create_openai_video(
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Standard OpenAI Videos API (POST /v1/videos) returning an async job backed by SQLite tasks."""
    drain_err = _routes._check_generation_drain()
    if drain_err is not None:
        return _routes._build_openai_drain_response(drain_err)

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
        seconds = (
            body.get("seconds")
            if body.get("seconds") is not None
            else (
                body.get("duration_seconds")
                if body.get("duration_seconds") is not None
                else (
                    body.get("durationSeconds")
                    if body.get("durationSeconds") is not None
                    else body.get("duration")
                )
            )
        )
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
        parsed_chars = _routes._parse_json_string_list_field(
            raw_char_ids, field_name="character_ids"
        )
        raw_audio_ids = (
            body.get("reference_audio_ids")
            if body.get("reference_audio_ids") is not None
            else body.get("referenceAudioIds")
        )
        parsed_audio_ids = _routes._parse_json_string_list_field(
            raw_audio_ids, field_name="reference_audio_ids"
        )
        raw_audio_id = (
            body.get("reference_audio_id")
            if body.get("reference_audio_id") is not None
            else body.get("referenceAudioId")
        )
        parsed_single_audio = _routes._parse_json_string_list_field(
            raw_audio_id, field_name="reference_audio_id"
        )
        character_ids, reference_audio_ids = extract_character_and_audio_refs(
            character_ids=parsed_chars,
            reference_audio_ids=parsed_single_audio + parsed_audio_ids,
            extra_fields=body,
        )
        project_id = body.get("project_id") or body.get("projectId")
        project_name = body.get("project_name") or body.get("projectName")
        images = await _extract_openai_video_images_from_json(body)
    else:
        try:
            form = await raw_request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse form: {exc}") from exc
        prompt = str(form.get("prompt") or "").strip()
        raw_model = str(form.get("model") or "omni-1.2-flash").strip()
        seconds = (
            form.get("seconds")
            or form.get("duration_seconds")
            or form.get("durationSeconds")
            or form.get("duration")
        )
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
        form_chars = _routes._parse_form_string_list_field(
            form, ("character_ids", "characterIds"), field_name="character_ids"
        )
        form_audio_single = _routes._parse_form_string_list_field(
            form,
            ("reference_audio_id", "referenceAudioId"),
            field_name="reference_audio_id",
        )
        form_audio_list = _routes._parse_form_string_list_field(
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
        images = await _extract_openai_video_images_from_form(form)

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
        images=images if images else None,
    )
    model_cfg = MODEL_CONFIG.get(resolved_model)
    if not model_cfg or model_cfg.get("type") != "video":
        raise HTTPException(status_code=400, detail=f"Unsupported video model: {raw_model}")
    deprecated_msg = _routes._get_deprecated_model_error(resolved_model) or _routes._get_deprecated_model_error(raw_model)
    if deprecated_msg:
        return JSONResponse(
            status_code=410,
            content={"error": {"message": deprecated_msg, "type": "invalid_request_error", "code": "model_deprecated"}},
        )
    _validate_openai_video_image_count(resolved_model, model_cfg, len(images))

    handler = _routes._ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    request_base_url = _routes._get_request_base_url(raw_request)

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
        _routes._ACTIVE_VIDEO_JOBS[video_id] = bg
        return JSONResponse(content=_serialize_openai_video_job(task))

    _routes._release_raw_request_body(raw_request)

    return await _routes._run_with_idempotency(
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
    handler = _routes._ensure_generation_handler()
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
    handler = _routes._ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    task = await db.get_task(video_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Video job '{video_id}' not found")
    return _serialize_openai_video_job(task)



_TRANSIENT_VIDEO_CONTENT_STATUS_CODES = frozenset(
    {404, 408, 425, 429, 500, 502, 503, 504}
)
_VIDEO_CONTENT_RETRY_DELAYS = (0.3, 0.7, 1.5)


def _safe_media_host(url: str) -> str:
    try:
        return urlparse(str(url or "")).netloc or "unknown"
    except Exception:
        return "unknown"


_SIGNED_URL_QUERY_RE = re.compile(r"(https?://[^\s?\"'<>]+)\?[^\s\"'<>]+")


def _sanitize_media_error_reason(
    exc: Optional[Exception],
    *,
    max_len: int = 160,
) -> str:
    if exc is None:
        return "NoResponse"
    raw = f"{type(exc).__name__}: {str(exc)}"
    redacted = _SIGNED_URL_QUERY_RE.sub(r"\1?<redacted>", raw)
    redacted = re.sub(r"[\r\n]+", " ", redacted).strip()
    if len(redacted) > max_len:
        return f"{redacted[: max_len - 3]}..."
    return redacted


@router.api_route("/v1/videos/{video_id}/content", methods=["GET", "HEAD"])
async def get_openai_video_content(
    video_id: str,
    raw_request: Request = None,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Download completed MP4 video content (GET/HEAD /v1/videos/{video_id}/content) with HTTP Range support."""
    handler = _routes._ensure_generation_handler()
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
    safe_host = _safe_media_host(source_url)
    max_attempts = len(_VIDEO_CONTENT_RETRY_DELAYS) + 1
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

    local_cache_path = (
        _routes._resolve_local_tmp_cache_path(source_url)
        if "/tmp/" in source_url
        else None
    )

    if local_cache_path is not None:
        total_size = await asyncio.to_thread(lambda: local_cache_path.stat().st_size)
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
            slice_len = end - start + 1
            range_headers = {
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{total_size}",
                "Content-Length": str(slice_len),
            }
            if is_head:
                return Response(
                    content=b"",
                    status_code=206,
                    media_type="video/mp4",
                    headers=range_headers,
                )

            async def _stream_local_range():
                remaining = slice_len
                chunk_size = 65536
                with open(local_cache_path, "rb") as fh:
                    fh.seek(start)
                    while remaining > 0:
                        chunk = await asyncio.to_thread(
                            fh.read, min(chunk_size, remaining)
                        )
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk

            return StreamingResponse(
                _stream_local_range(),
                status_code=206,
                media_type="video/mp4",
                headers=range_headers,
            )

        full_headers = {
            **base_headers,
            "Content-Length": str(total_size),
        }
        if is_head:
            return Response(
                content=b"",
                status_code=200,
                media_type="video/mp4",
                headers=full_headers,
            )

        async def _stream_local_full():
            chunk_size = 65536
            with open(local_cache_path, "rb") as fh:
                while True:
                    chunk = await asyncio.to_thread(fh.read, chunk_size)
                    if not chunk:
                        break
                    yield chunk

        return StreamingResponse(
            _stream_local_full(),
            status_code=200,
            media_type="video/mp4",
            headers=full_headers,
        )

    video_bytes = (
        await _routes._read_local_tmp_cache_bytes(source_url)
        if "/tmp/" in source_url
        else None
    )

    if not video_bytes and is_head:
        # For HEAD on a remote URL, probe metadata via upstream HEAD (or Range: bytes=0-0
        # fallback) with manual SSRF-validated redirects instead of downloading the full MP4.
        await _routes._validate_remote_media_url(source_url)

        async def _probe_remote_head(
            method: str,
            *,
            headers: Optional[Dict[str, str]] = None,
            stream: bool = False,
        ) -> Any:
            last_exc: Optional[Exception] = None
            first_failure_reason: Optional[str] = None
            resp = None
            for attempt in range(max_attempts):
                fresh_session: Optional[_routes.AsyncSession] = None
                try:
                    if attempt == 0:
                        session = _routes._get_shared_media_session()
                    else:
                        fresh_session = _routes._create_media_session()
                        session = fresh_session
                    req_kwargs: Dict[str, Any] = {"timeout": 60}
                    if headers:
                        req_kwargs["headers"] = headers
                    if stream:
                        req_kwargs["stream"] = True
                    resp = await _routes._request_validated_remote_media(
                        session,
                        source_url,
                        method=method,
                        **req_kwargs,
                    )
                    status_code = int(getattr(resp, "status_code", 0) or 0)
                    if (
                        status_code in _TRANSIENT_VIDEO_CONTENT_STATUS_CODES
                        and attempt < len(_VIDEO_CONTENT_RETRY_DELAYS)
                    ):
                        if first_failure_reason is None:
                            first_failure_reason = f"HTTP {status_code}"
                        await _routes._close_http_response_quietly(resp)
                        if attempt == 0 and status_code >= 500:
                            await _routes.close_http_sessions()
                        await asyncio.sleep(_VIDEO_CONTENT_RETRY_DELAYS[attempt])
                        continue
                    last_exc = None
                    if attempt > 0 and status_code in {200, 206}:
                        debug_logger.log_ops(
                            f"[VIDEO_CONTENT] {method} {video_id} recovered on attempt {attempt + 1}/{max_attempts} "
                            f"(HTTP {status_code}, host={safe_host}, first_failure={first_failure_reason or 'unknown'})",
                            level="info",
                        )
                    break
                except HTTPException:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if first_failure_reason is None:
                        first_failure_reason = _sanitize_media_error_reason(exc)
                    if attempt == 0:
                        await _routes.close_http_sessions()
                    if attempt < len(_VIDEO_CONTENT_RETRY_DELAYS):
                        await asyncio.sleep(_VIDEO_CONTENT_RETRY_DELAYS[attempt])
                finally:
                    if fresh_session is not None:
                        try:
                            await fresh_session.close()
                        except Exception:
                            pass
            if last_exc is not None or resp is None:
                safe_reason = _sanitize_media_error_reason(last_exc, max_len=200)
                debug_logger.log_ops(
                    f"[VIDEO_CONTENT] {method} {video_id} failed after {max_attempts} attempts "
                    f"(host={safe_host}): {safe_reason}",
                    level="warning",
                )
                raise HTTPException(
                    status_code=502,
                    detail=f"Failed to fetch video content: {safe_reason}",
                )
            return resp

        head_resp = await _probe_remote_head("HEAD")
        head_status = int(getattr(head_resp, "status_code", 0) or 0)
        head_headers = getattr(head_resp, "headers", None)
        total_size: Optional[int] = None
        if head_status in {200, 206}:
            total_size = _routes._parse_total_size_from_content_range(
                _routes._get_header_case_insensitive(head_headers, "content-range")
            )
            if total_size is None:
                cl_raw = _routes._get_header_case_insensitive(head_headers, "content-length")
                if cl_raw is not None:
                    try:
                        parsed_cl = int(cl_raw)
                        if parsed_cl >= 0:
                            total_size = parsed_cl
                    except ValueError:
                        pass
        await _routes._close_http_response_quietly(head_resp)

        if head_status not in {200, 206, 403, 405, 501}:
            debug_logger.log_ops(
                f"[VIDEO_CONTENT] HEAD {video_id} upstream HTTP {head_status} (host={safe_host})",
                level="warning",
            )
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
                total_size = _routes._parse_total_size_from_content_range(
                    _routes._get_header_case_insensitive(range_headers, "content-range")
                )
            elif range_status == 200:
                cl_raw = _routes._get_header_case_insensitive(range_headers, "content-length")
                if cl_raw is not None:
                    try:
                        parsed_cl = int(cl_raw)
                        if parsed_cl >= 0:
                            total_size = parsed_cl
                    except ValueError:
                        pass
            await _routes._close_http_response_quietly(range_resp)
            if head_status not in {200, 206} and range_status not in {200, 206}:
                debug_logger.log_ops(
                    f"[VIDEO_CONTENT] HEAD-range-fallback {video_id} upstream HTTP {range_status} (host={safe_host})",
                    level="warning",
                )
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
        await _routes._validate_remote_media_url(source_url)
        last_exc: Optional[Exception] = None
        first_failure_reason: Optional[str] = None
        resp = None
        stream_iter = None
        first_stream_chunk: Optional[bytes] = None
        owned_stream_session: Optional[_routes.AsyncSession] = None
        req_headers = {"Range": range_header} if range_header else None

        for attempt in range(max_attempts):
            fresh_session: Optional[_routes.AsyncSession] = None
            keep_fresh_session = False
            try:
                if attempt == 0:
                    session = _routes._get_shared_media_session()
                else:
                    fresh_session = _routes._create_media_session()
                    session = fresh_session
                req_kwargs: Dict[str, Any] = {"timeout": 60, "stream": True}
                if req_headers:
                    req_kwargs["headers"] = req_headers
                resp = await _routes._request_validated_remote_media(
                    session, source_url, method="GET", **req_kwargs
                )
                status_code = int(getattr(resp, "status_code", 0) or 0)
                has_stream_iter = callable(getattr(resp, "aiter_content", None))

                if status_code == 416 and range_header:
                    cr_val = _routes._get_header_case_insensitive(
                        getattr(resp, "headers", None), "content-range"
                    )
                    await _routes._close_http_response_quietly(resp)
                    out_416_headers = {**base_headers, "Content-Length": "0"}
                    if cr_val:
                        out_416_headers["Content-Range"] = cr_val
                    return Response(
                        content=b"",
                        status_code=416,
                        media_type="video/mp4",
                        headers=out_416_headers,
                    )

                if has_stream_iter and status_code in {200, 206}:
                    candidate_iter = resp.aiter_content()
                    peek_chunk = b""
                    async for chunk in candidate_iter:
                        if chunk:
                            peek_chunk = bytes(chunk)
                            break
                    is_empty_ok = not peek_chunk
                    if is_empty_ok and attempt < len(_VIDEO_CONTENT_RETRY_DELAYS):
                        if first_failure_reason is None:
                            first_failure_reason = f"HTTP {status_code} empty_body"
                        await _routes._close_http_response_quietly(resp)
                        if attempt == 0:
                            await _routes.close_http_sessions()
                        await asyncio.sleep(_VIDEO_CONTENT_RETRY_DELAYS[attempt])
                        continue
                    last_exc = None
                    if not is_empty_ok:
                        stream_iter = candidate_iter
                        first_stream_chunk = peek_chunk
                        owned_stream_session = fresh_session
                        keep_fresh_session = True
                        if attempt > 0:
                            debug_logger.log_ops(
                                f"[VIDEO_CONTENT] GET {video_id} recovered on attempt {attempt + 1}/{max_attempts} "
                                f"(host={safe_host}, first_failure={first_failure_reason or 'unknown'})",
                                level="info",
                            )
                    break

                body_bytes = getattr(resp, "content", b"") or b""
                is_empty_ok = status_code in {200, 206} and not body_bytes
                if (
                    status_code in _TRANSIENT_VIDEO_CONTENT_STATUS_CODES or is_empty_ok
                ) and attempt < len(_VIDEO_CONTENT_RETRY_DELAYS):
                    if first_failure_reason is None:
                        first_failure_reason = (
                            "HTTP 200 empty_body" if is_empty_ok else f"HTTP {status_code}"
                        )
                    await _routes._close_http_response_quietly(resp)
                    if attempt == 0 and (status_code >= 500 or is_empty_ok):
                        await _routes.close_http_sessions()
                    await asyncio.sleep(_VIDEO_CONTENT_RETRY_DELAYS[attempt])
                    continue
                last_exc = None
                if attempt > 0 and status_code in {200, 206} and body_bytes:
                    debug_logger.log_ops(
                        f"[VIDEO_CONTENT] GET {video_id} recovered on attempt {attempt + 1}/{max_attempts} "
                        f"(host={safe_host}, first_failure={first_failure_reason or 'unknown'})",
                        level="info",
                    )
                break
            except HTTPException:
                raise
            except Exception as exc:
                last_exc = exc
                if first_failure_reason is None:
                    first_failure_reason = _sanitize_media_error_reason(exc)
                if attempt == 0:
                    # Drop the shared keep-alive session on stale socket reset (e.g. curl 55/56).
                    await _routes.close_http_sessions()
                if attempt < len(_VIDEO_CONTENT_RETRY_DELAYS):
                    await asyncio.sleep(_VIDEO_CONTENT_RETRY_DELAYS[attempt])
            finally:
                if fresh_session is not None and not keep_fresh_session:
                    try:
                        await fresh_session.close()
                    except Exception:
                        pass
        if last_exc is not None or resp is None:
            safe_reason = _sanitize_media_error_reason(last_exc, max_len=200)
            debug_logger.log_ops(
                f"[VIDEO_CONTENT] GET {video_id} failed after {max_attempts} attempts "
                f"(host={safe_host}): {safe_reason}",
                level="warning",
            )
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch video content: {safe_reason}",
            )

        final_status = int(getattr(resp, "status_code", 0) or 0)
        resp_headers = getattr(resp, "headers", None)

        if stream_iter is not None and first_stream_chunk is not None:
            out_headers = dict(base_headers)
            upstream_cl = _routes._get_header_case_insensitive(
                resp_headers, "content-length"
            )
            upstream_cr = _routes._get_header_case_insensitive(
                resp_headers, "content-range"
            )

            if final_status == 206:
                if upstream_cr:
                    out_headers["Content-Range"] = upstream_cr
                if upstream_cl:
                    out_headers["Content-Length"] = upstream_cl

                async def _stream_remote_206():
                    try:
                        yield first_stream_chunk
                        async for chunk in stream_iter:
                            if chunk:
                                yield bytes(chunk)
                    finally:
                        await _routes._close_http_response_quietly(resp)
                        if owned_stream_session is not None:
                            try:
                                await owned_stream_session.close()
                            except Exception:
                                pass

                return StreamingResponse(
                    _stream_remote_206(),
                    status_code=206,
                    media_type="video/mp4",
                    headers=out_headers,
                )

            if final_status == 200 and range_header and upstream_cl is not None:
                try:
                    total_remote = int(upstream_cl)
                except ValueError:
                    total_remote = -1
                if total_remote >= 0:
                    parsed_range, is_valid = _parse_http_byte_range(
                        range_header, total_remote
                    )
                    if not is_valid or parsed_range is None:
                        await _routes._close_http_response_quietly(resp)
                        if owned_stream_session is not None:
                            try:
                                await owned_stream_session.close()
                            except Exception:
                                pass
                        return Response(
                            content=b"",
                            status_code=416,
                            media_type="video/mp4",
                            headers={
                                **base_headers,
                                "Content-Range": f"bytes */{total_remote}",
                                "Content-Length": "0",
                            },
                        )
                    start, end = parsed_range
                    out_headers["Content-Range"] = (
                        f"bytes {start}-{end}/{total_remote}"
                    )
                    out_headers["Content-Length"] = str(end - start + 1)

                    async def _stream_remote_sliced():
                        pos = 0
                        try:
                            chunks_src = [first_stream_chunk]
                            for chunk in chunks_src:
                                c_start = pos
                                c_end = pos + len(chunk) - 1
                                pos += len(chunk)
                                if c_end >= start and c_start <= end:
                                    s_idx = max(0, start - c_start)
                                    e_idx = min(len(chunk), end - c_start + 1)
                                    yield chunk[s_idx:e_idx]
                            if pos <= end:
                                async for chunk in stream_iter:
                                    if not chunk:
                                        continue
                                    raw = bytes(chunk)
                                    c_start = pos
                                    c_end = pos + len(raw) - 1
                                    pos += len(raw)
                                    if c_end >= start and c_start <= end:
                                        s_idx = max(0, start - c_start)
                                        e_idx = min(len(raw), end - c_start + 1)
                                        yield raw[s_idx:e_idx]
                                    if pos > end:
                                        break
                        finally:
                            await _routes._close_http_response_quietly(resp)
                            if owned_stream_session is not None:
                                try:
                                    await owned_stream_session.close()
                                except Exception:
                                    pass

                    return StreamingResponse(
                        _stream_remote_sliced(),
                        status_code=206,
                        media_type="video/mp4",
                        headers=out_headers,
                    )

            if upstream_cl:
                out_headers["Content-Length"] = upstream_cl

            async def _stream_remote_200():
                try:
                    yield first_stream_chunk
                    async for chunk in stream_iter:
                        if chunk:
                            yield bytes(chunk)
                finally:
                    await _routes._close_http_response_quietly(resp)
                    if owned_stream_session is not None:
                        try:
                            await owned_stream_session.close()
                        except Exception:
                            pass

            return StreamingResponse(
                _stream_remote_200(),
                status_code=200,
                media_type="video/mp4",
                headers=out_headers,
            )

        final_content = getattr(resp, "content", b"") or b""
        if final_status == 206 and final_content:
            out_headers = dict(base_headers)
            upstream_cr = _routes._get_header_case_insensitive(
                resp_headers, "content-range"
            )
            if upstream_cr:
                out_headers["Content-Range"] = upstream_cr
            out_headers["Content-Length"] = str(len(final_content))
            await _routes._close_http_response_quietly(resp)
            return Response(
                content=bytes(final_content),
                status_code=206,
                media_type="video/mp4",
                headers=out_headers,
            )
        if final_status != 200 or not final_content:
            await _routes._close_http_response_quietly(resp)
            debug_logger.log_ops(
                f"[VIDEO_CONTENT] GET {video_id} upstream HTTP {final_status} "
                f"(empty_body={not bool(final_content)}, host={safe_host})",
                level="warning",
            )
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch video content (HTTP {final_status})",
            )
        video_bytes = bytes(final_content)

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
    bg = _routes._ACTIVE_VIDEO_JOBS.pop(video_id, None)
    initial_meta = _routes._ACTIVE_VIDEO_JOB_META.get(video_id)
    job_meta: Dict[str, Any] = dict(initial_meta) if isinstance(initial_meta, dict) else {}
    handler = _routes._ensure_generation_handler()
    db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    task = await db.get_task(video_id) if hasattr(db, "get_task") else None
    if task is None and bg is None:
        _routes._ACTIVE_VIDEO_JOB_META.pop(video_id, None)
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

    final_meta = _routes._ACTIVE_VIDEO_JOB_META.pop(video_id, None)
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
                _routes.debug_logger.log_warning(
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
    drain_err = _routes._check_generation_drain()
    if drain_err is not None:
        return _routes._build_openai_drain_response(drain_err)
    prompt = str(request.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    handler = _routes._ensure_generation_handler()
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
        source_bytes, source_mime, _ = await _routes._load_flow_tool_video_bytes(source_url)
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
                base_url_override=_routes._get_request_base_url(raw_request),
                video_bytes=source_bytes,
                video_mime_type=source_mime or "video/mp4",
            )
        )
        _routes._ACTIVE_VIDEO_JOBS[new_video_id] = bg
        resp_obj = _serialize_openai_video_job(new_task)
        resp_obj["remixed_from_video_id"] = video_id
        return JSONResponse(content=resp_obj)

    return await _routes._run_with_idempotency(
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
    drain_err = _routes._check_generation_drain()
    if drain_err is not None:
        return _routes._build_gemini_drain_response(drain_err)

    try:
        body = await raw_request.json()
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content=_routes._build_gemini_error_payload(400, f"Invalid JSON body: {exc}"),
        )
    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content=_routes._build_gemini_error_payload(400, "Request body must be a JSON object"),
        )

    instances = body.get("instances")
    if not isinstance(instances, list) or not instances:
        return JSONResponse(
            status_code=400,
            content=_routes._build_gemini_error_payload(400, "instances must be a non-empty list"),
        )
    first_inst = instances[0] if isinstance(instances[0], dict) else {}
    prompt = str(first_inst.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse(
            status_code=400,
            content=_routes._build_gemini_error_payload(400, "instances[0].prompt cannot be empty"),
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
        img_resp = await _routes._execute_openai_images_request(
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
            content=_routes._build_gemini_error_payload(exc.status_code, str(exc.detail)),
        )

    if img_resp.status_code != 200:
        try:
            err_body = json.loads(img_resp.body.decode("utf-8"))
            err_msg = (err_body.get("error") or {}).get("message") or "Prediction failed"
        except Exception:
            err_msg = "Prediction failed"
        return JSONResponse(
            status_code=img_resp.status_code,
            content=_routes._build_gemini_error_payload(img_resp.status_code, str(err_msg)),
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
                    detected_mime = _routes._detect_image_mime_type(header_bytes)
            except Exception:
                pass
            predictions.append(
                {
                    "bytesBase64Encoded": b64,
                    "mimeType": detected_mime,
                }
            )
    return JSONResponse(content={"predictions": predictions})


@router.get("/v1/usage")
async def get_usage_summary(
    refresh: bool = False,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Return active account credits/tiers, today's usage counts, and generation queue status."""
    from ..core.account_tiers import (
        get_paygate_tier_label,
        preserve_confirmed_paygate_tier,
    )
    from ..core.logger import debug_logger

    handler = _routes._ensure_generation_handler()
    tokens = await handler.db.get_all_tokens()
    active_tokens = [t for t in tokens if getattr(t, "is_active", False)]

    accounts = []
    for tok in active_tokens:
        credits = int(getattr(tok, "credits", 0) or 0)
        tier = getattr(tok, "user_paygate_tier", None) or "PAYGATE_TIER_NOT_PAID"
        next_refresh_at = None
        if refresh:
            try:
                live = await handler.flow_client.get_credits(
                    tok.at,
                    google_cookies=getattr(tok, "google_cookies", None),
                    token_id=tok.id,
                )
                credits = int(live.get("credits", credits))
                tier = (
                    preserve_confirmed_paygate_tier(tier, live.get("userPaygateTier"))
                    or tier
                )
                next_refresh_at = live.get("nextRefreshAt")
                await handler.db.update_token(
                    tok.id, credits=credits, user_paygate_tier=tier
                )
            except Exception as exc:
                debug_logger.log_warning(
                    f"[USAGE] live refresh failed for token={tok.id}: {exc}"
                )
        accounts.append(
            {
                "token_id": tok.id,
                "is_active": True,
                "credits": credits,
                "paygate_tier": tier,
                "tier_label": get_paygate_tier_label(tier),
                "next_refresh_at": next_refresh_at,
            }
        )

    today_usage = (
        await handler.db.get_today_usage_summary()
        if hasattr(handler.db, "get_today_usage_summary")
        else {"total": 0, "succeeded": 0, "failed": 0, "by_operation": {}}
    )
    queue = _routes._get_generation_queue()
    queue_status = (
        queue.get_status()
        if queue is not None and hasattr(queue, "get_status")
        else (
            queue.get_drain_status()
            if queue is not None and hasattr(queue, "get_drain_status")
            else {}
        )
    )
    return {
        "accounts": accounts,
        "today_usage": today_usage,
        "generation_queue": queue_status,
    }

