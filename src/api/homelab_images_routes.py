"""Homelab OpenAI /v1/images/generations and /v1/images/edits routes."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..core.auth import verify_api_key_flexible
from ..core.model_resolver import resolve_model_name
from ..services.generation_handler import MODEL_CONFIG
from . import routes as _routes

router = APIRouter()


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
    mapped = _routes.ASPECT_RATIO_MAP.get(text) or _routes.ASPECT_RATIO_MAP.get(lower)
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
    drain_err = _routes._check_generation_drain()
    if drain_err is not None:
        return _routes._build_openai_drain_response(drain_err)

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

    deprecated_msg = _routes._get_deprecated_model_error(model) or _routes._get_deprecated_model_error(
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
    request_base_url = _routes._get_request_base_url(raw_request)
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
            "image_count": batch_size,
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
        payload = _routes._parse_handler_result(
            await _routes._collect_non_stream_result(
                model,
                cleaned_prompt,
                images,
                **collect_kwargs,
            )
        )
        if "error" in payload:
            if items:
                break
            return _routes._build_openai_json_response(payload)

        batch_urls = _routes._extract_urls_from_openai_payload(payload)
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

        batch_media_ids = (
            payload.get("media_ids")
            if isinstance(payload.get("media_ids"), list)
            else []
        )
        for idx, image_url in enumerate(batch_urls[:remaining]):
            item_media_id = (
                str(batch_media_ids[idx]).strip()
                if idx < len(batch_media_ids) and batch_media_ids[idx]
                else None
            )
            if resp_fmt == "b64_json":
                if image_url.startswith("data:image"):
                    match = _routes.DATA_URL_RE.match(image_url)
                    raw_b64 = match.group("data") if match else ""
                    if output_format and raw_b64:
                        decoded = _routes._decode_base64_payload(
                            raw_b64, max_bytes=_routes.MAX_IMAGE_UPLOAD_BYTES, label="image"
                        )
                        converted, _ = _routes._convert_image_output_format(
                            decoded, output_format
                        )
                        b64_str = base64.b64encode(converted).decode("ascii")
                    else:
                        b64_str = raw_b64
                else:
                    img_bytes = (
                        await _routes._read_local_tmp_cache_bytes(image_url)
                        if "/tmp/" in image_url
                        else None
                    )
                    if not img_bytes:
                        img_bytes = await _routes.retrieve_image_data(image_url)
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
                        img_bytes, _ = _routes._convert_image_output_format(
                            img_bytes, output_format
                        )
                    b64_str = base64.b64encode(img_bytes).decode("ascii")
                item_obj: Dict[str, Any] = {
                    "b64_json": b64_str,
                    "revised_prompt": cleaned_prompt,
                }
                if output_format:
                    item_obj["output_format"] = output_format
                if item_media_id:
                    item_obj["media_id"] = item_media_id
                items.append(item_obj)
            else:
                item_obj = {"url": image_url, "revised_prompt": cleaned_prompt}
                if item_media_id:
                    item_obj["media_id"] = item_media_id
                items.append(item_obj)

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
        return await _routes._execute_openai_images_request(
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

    return await _routes._run_with_idempotency(
        "images_gen",
        raw_request,
        _exec,
        request_payload_factory=lambda: request.model_dump(exclude_none=True),
    )



async def _read_upload_image_bytes(upload_obj: Any, *, field_name: str) -> bytes:
    if isinstance(upload_obj, dict):
        for key in (
            "url",
            "image_url",
            "imageUrl",
            "b64_json",
            "base64",
            "data",
            "image",
        ):
            val = upload_obj.get(key)
            if isinstance(val, dict):
                val = (
                    val.get("url")
                    or val.get("b64_json")
                    or val.get("base64")
                    or val.get("data")
                )
            if isinstance(val, str) and val.strip():
                return await _routes._load_flow_tool_image_bytes(val)
        raise HTTPException(
            status_code=400, detail=f"Unsupported {field_name} payload format"
        )
    if isinstance(upload_obj, str):
        return await _routes._load_flow_tool_image_bytes(upload_obj)
    read_fn = getattr(upload_obj, "read", None)
    if callable(read_fn):
        data = await read_fn(_routes.MAX_IMAGE_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(
                status_code=400, detail=f"{field_name} file cannot be empty"
            )
        if len(data) > _routes.MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{field_name} exceeds maximum allowed size of {_routes.MAX_IMAGE_UPLOAD_BYTES} bytes",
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
        return await _routes._execute_openai_images_request(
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

    _routes._release_raw_request_body(raw_request)

    return await _routes._run_with_idempotency(
        "images_edit", raw_request, _exec_edit, request_payload=idem_payload
    )

