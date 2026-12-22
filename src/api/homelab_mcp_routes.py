"""Homelab Flow capabilities discovery and Streamable HTTP MCP routes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from ..core.auth import verify_api_key_flexible
from ..core.models import Task
from ..services.generation_handler import MODEL_CONFIG
from . import routes as _routes

router = APIRouter()


_MCP_PROTOCOL_VERSION = "2025-03-26"


def _canonicalize_schema_obj(obj: Any) -> Any:
    """Recursively sort dict keys for deterministic prompt-cache serialization (C35)."""
    if isinstance(obj, dict):
        return {k: _canonicalize_schema_obj(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [_canonicalize_schema_obj(item) for item in obj]
    return obj


_RAW_MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "generate_image",
        "description": (
            "Generate one or more new images from a text prompt via Google Flow (Imagen / Nano Banana / Gemini Image). "
            "Use for text-to-image creation. "
            "Do not use for modifying existing images or creating vector SVGs; use edit_image or generate_svg instead. "
            "Consumes Flow image credits; latency is typically 5-25s. "
            "Returns OpenAI-compatible image URLs and creation metadata."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the image to generate.",
                },
                "model": {
                    "type": "string",
                    "description": "Flow image model ID (e.g. gemini-3.1-flash-image-landscape, imagen-4).",
                    "default": "gemini-3.1-flash-image-landscape",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of images to generate (1-4).",
                    "minimum": 1,
                    "maximum": 4,
                    "default": 1,
                },
                "size": {
                    "type": "string",
                    "description": "Optional WxH size hint (e.g. 1024x1024, 1792x1024).",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio (e.g. 16:9, 9:16, 1:1, 4:3).",
                },
                "quality": {
                    "type": "string",
                    "description": "Optional quality tier (e.g. 1k, 2k, 4k, hd).",
                },
                "output_format": {
                    "type": "string",
                    "description": "Optional output image encoding.",
                    "enum": ["png", "jpeg", "webp"],
                },
                "seed": {
                    "type": "integer",
                    "description": "Optional deterministic generation seed.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Optional existing Flow project ID to place outputs in.",
                },
                "project_name": {
                    "type": "string",
                    "description": "Optional Flow project name hint.",
                },
            },
            "required": ["prompt"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "created": {"type": "integer"},
                "data": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "revised_prompt": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "edit_image",
        "description": (
            "Edit, restyle, or compose an image using one or more reference images plus a text instruction. "
            "Accepts HTTPS URLs, ref://<sha256> upload handles, or base64 data URIs. "
            "Do not use for pure text-to-image, rectangular cropping, or layer extraction; use generate_image, crop_image, or decompose_layers instead. "
            "Consumes Flow image credits; latency is 5-25s. "
            "Returns OpenAI-compatible edited image URLs."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Editing or composition instructions referencing the input images.",
                },
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Non-empty list of reference image URLs, ref://<sha256> handles, or base64 data URIs.",
                },
                "model": {
                    "type": "string",
                    "description": "Flow image editing model ID.",
                    "default": "gemini-3.1-flash-image-landscape",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of edited variations to generate (1-4).",
                    "minimum": 1,
                    "maximum": 4,
                    "default": 1,
                },
                "size": {
                    "type": "string",
                    "description": "Optional WxH output size hint (e.g. 1024x1024).",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional output aspect ratio (e.g. 16:9, 1:1).",
                },
                "quality": {
                    "type": "string",
                    "description": "Optional quality tier (e.g. 1k, 2k, 4k, hd).",
                },
                "output_format": {
                    "type": "string",
                    "description": "Optional output image encoding.",
                    "enum": ["png", "jpeg", "webp"],
                },
                "seed": {
                    "type": "integer",
                    "description": "Optional deterministic seed.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Optional existing Flow project ID.",
                },
                "project_name": {
                    "type": "string",
                    "description": "Optional Flow project name hint.",
                },
            },
            "required": ["prompt", "images"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "created": {"type": "integer"},
                "data": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "revised_prompt": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "generate_video",
        "description": (
            "Submit an asynchronous text-to-video generation job via Google Flow (Veo 3.1 / Omni 1.2) and return a queued video_id. "
            "Use when creating video clips; poll progress with get_video_status. "
            "Do not use for checking an existing job or generating still images; use get_video_status or generate_image instead. "
            "Consumes Flow video credits and runs asynchronously in the background. "
            "Returns the initial job object containing id, status, and model."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the video scene and motion.",
                },
                "model": {
                    "type": "string",
                    "description": "Flow video model ID (e.g. omni-1.2-flash, veo_3_1_t2v_fast_landscape).",
                    "default": "omni-1.2-flash",
                },
                "size": {
                    "type": "string",
                    "description": "Optional WxH video resolution hint (e.g. 1280x720, 720x1280).",
                },
                "seconds": {
                    "type": "string",
                    "description": "Optional clip duration in seconds as string (e.g. '5', '8', '10').",
                },
            },
            "required": ["prompt"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "object": {"type": "string"},
                "status": {"type": "string"},
                "model": {"type": "string"},
                "progress": {"type": "integer"},
            },
        },
    },
    {
        "name": "get_video_status",
        "description": (
            "Retrieve the current status, progress percentage, and output video URLs for an existing async video job. "
            "Use after generate_video with its returned video_id. "
            "Do not use for starting a new video job or inspecting global queue metrics; use generate_video or get_usage instead. "
            "Read-only; no credits consumed and safe to poll. "
            "Returns the serialized video job status object."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "video_id": {
                    "type": "string",
                    "description": "Video job ID returned by generate_video (e.g. video_abc123...).",
                },
            },
            "required": ["video_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "object": {"type": "string"},
                "status": {"type": "string"},
                "model": {"type": "string"},
                "progress": {"type": "integer"},
                "url": {"type": "string"},
            },
        },
    },
    {
        "name": "list_models",
        "description": (
            "List available Flow2API model IDs, optionally filtered by modality (image, video, audio) or deprecation status. "
            "Use before calling generate_image or generate_video when picking a supported model ID. "
            "Do not use for token credit balances or server endpoint discovery; use get_usage or get_capabilities instead. "
            "Read-only and instantaneous; no credits consumed. "
            "Returns a models array and total count."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "type": {
                    "type": "string",
                    "description": "Optional modality filter.",
                    "enum": ["image", "video", "audio"],
                },
                "include_deprecated": {
                    "type": "boolean",
                    "description": "Include deprecated model IDs when true (default false).",
                    "default": False,
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "models": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "type": {"type": "string"},
                            "deprecated": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "get_capabilities",
        "description": (
            "Return a live snapshot of Flow2API endpoints, MCP tool list, active model counts, token pool summary, and queue health. "
            "Use for service discovery and health/readiness inspection. "
            "Do not use for per-account credit balances or full model ID listings; use get_usage or list_models instead. "
            "Read-only and fast; no credits consumed. "
            "Returns structured service, endpoints, mcp, models, tokens, and queue objects."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "endpoints": {"type": "object"},
                "mcp": {"type": "object"},
                "models": {"type": "object"},
                "tokens": {"type": "object"},
                "queue": {"type": "object"},
            },
        },
    },
    {
        "name": "segment_image",
        "description": (
            "Detect and segment distinct objects in an image with normalized masks/bounding boxes (and optional cropped cutouts). "
            "Provide either an existing Flow media_id or an image (URL, ref://<sha256>, or data URI). "
            "Do not use for manual rectangular cropping or foreground/background PSD-style layer separation; use crop_image or decompose_layers instead. "
            "Calls Google Flow CsdYNb RPC; latency is typically 3-12s. "
            "Returns mediaId and an array of detected segments."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow mediaId (provide either media_id or image).",
                },
                "image": {
                    "type": "string",
                    "description": "Image HTTPS URL, ref://<sha256> handle, or base64 data URI.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio hint when uploading an image.",
                },
                "include_crops": {
                    "type": "boolean",
                    "description": "When true, include cropped cutout metadata per segment (default false).",
                    "default": False,
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": "string"},
                "segments": {
                    "type": "array",
                    "items": {"type": "object"},
                },
            },
        },
    },
    {
        "name": "crop_image",
        "description": (
            "Crop a rectangular region from a Flow media_id or image using normalized coordinates [top, left, bottom, right] in [0, 1]. "
            "Requires 0 <= top < bottom <= 1 and 0 <= left < right <= 1, plus media_id or image. "
            "Do not use for semantic object detection or generative edits; use segment_image or edit_image instead. "
            "Calls Google Flow sAVZzc RPC and resolves the cropped media URL; latency is 3-10s. "
            "Returns the new cropped mediaId and image URL."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow mediaId (provide either media_id or image).",
                },
                "image": {
                    "type": "string",
                    "description": "Image HTTPS URL, ref://<sha256> handle, or base64 data URI.",
                },
                "top": {
                    "type": "number",
                    "description": "Normalized top bound in [0, 1) (must be < bottom).",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 0.0,
                },
                "left": {
                    "type": "number",
                    "description": "Normalized left bound in [0, 1) (must be < right).",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 0.0,
                },
                "bottom": {
                    "type": "number",
                    "description": "Normalized bottom bound in (0, 1] (must be > top).",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 1.0,
                },
                "right": {
                    "type": "number",
                    "description": "Normalized right bound in (0, 1] (must be > left).",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 1.0,
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio hint when uploading an image.",
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": "string"},
                "url": {"type": "string"},
            },
        },
    },
    {
        "name": "decompose_layers",
        "description": (
            "Decompose an image into separate background and foreground transparent layers with resolved URLs and optional ZIP bundle. "
            "Provide either media_id or image (URL, ref://<sha256>, or data URI). "
            "Do not use for bounding-box object segmentation or SVG vector generation; use segment_image or generate_svg instead. "
            "Calls Google Flow b7qELb + as29s RPCs; consumes Flow image credits and takes 10-30s. "
            "Returns mediaId, layers array with URLs, and optional zip_url."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow mediaId (provide either media_id or image).",
                },
                "image": {
                    "type": "string",
                    "description": "Image HTTPS URL, ref://<sha256> handle, or base64 data URI.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional guidance prompt for layer decomposition.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio hint when uploading an image.",
                },
                "download_local": {
                    "type": "boolean",
                    "description": "When true, download layers locally and include a downloadable zip_url (default false).",
                    "default": False,
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": "string"},
                "layers": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "zip_url": {"type": "string"},
            },
        },
    },
    {
        "name": "generate_svg",
        "description": (
            "Generate a layered scalable vector graphic (SVG) from a prompt via Google Flow NY6MHc, with optional raster embedding and ZIP export. "
            "Use for icons, logos, diagrams, and clean vector art. "
            "Do not use for photorealistic raster images or editing existing raster photos; use generate_image or edit_image instead. "
            "Consumes Flow credits; latency is typically 8-25s. "
            "Returns mediaId, SVG markup, layer URLs, and optional zip_url."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the vector graphic to create.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio (e.g. 1:1, 16:9).",
                },
                "media_id": {
                    "type": "string",
                    "description": "Optional primary reference Flow mediaId.",
                },
                "image": {
                    "type": "string",
                    "description": "Optional reference image URL, ref://<sha256> handle, or base64 data URI.",
                },
                "reference_media_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of additional Flow reference mediaIds.",
                },
                "embed": {
                    "type": "boolean",
                    "description": "When true, inline raster assets as base64 data URIs inside the SVG (default false).",
                    "default": False,
                },
                "download_local": {
                    "type": "boolean",
                    "description": "When true, package SVG and assets into a local ZIP and return zip_url (default false).",
                    "default": False,
                },
            },
            "required": ["prompt"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": "string"},
                "svg": {"type": "string"},
                "layers": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "embedded": {"type": "boolean"},
                "zip_url": {"type": "string"},
            },
        },
    },
    {
        "name": "get_usage",
        "description": (
            "Return active Flow account credit balances, paygate tiers, today's request usage breakdown, and generation queue status. "
            "Set refresh=true to pull live credits directly from Google Flow. "
            "Do not use for model catalog listing or endpoint discovery; use list_models or get_capabilities instead. "
            "Read-only; no credits consumed (refresh=true makes one upstream credit query per active token). "
            "Returns accounts, today_usage, and generation_queue objects."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "refresh": {
                    "type": "boolean",
                    "description": "When true, fetch live credit balances from Google Flow instead of cached DB values (default false).",
                    "default": False,
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "accounts": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "today_usage": {"type": "object"},
                "generation_queue": {"type": "object"},
            },
        },
    },
]

_MCP_TOOLS: List[Dict[str, Any]] = [_canonicalize_schema_obj(t) for t in _RAW_MCP_TOOLS]
_MCP_TOOLS_BY_NAME: Dict[str, Dict[str, Any]] = {t["name"]: t for t in _MCP_TOOLS}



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
    if _routes.generation_handler is not None:
        db = getattr(_routes.generation_handler, "db", None) or getattr(
            getattr(_routes.generation_handler, "token_manager", None), "db", None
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
        gq = _routes._get_generation_queue()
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
                    active_vid_jobs = _routes.get_active_video_job_count()
                    total_in_flight = base_in_flight + max(
                        0, active_vid_jobs - video_lane_in_flight
                    )
                    queue_summary["in_flight_total"] = total_in_flight
                    queue_summary["ready_for_restart"] = total_in_flight == 0
            except Exception:
                pass
        queue_summary["active_video_jobs"] = _routes.get_active_video_job_count()

    catalog_sync_summary: Optional[Dict[str, Any]] = None
    try:
        catalog_sync_mgr = (
            getattr(_routes.generation_handler, "model_catalog_sync", None)
            if _routes.generation_handler is not None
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
            "flow_image_segments": "/v1/flow/images/segments",
            "flow_image_crop": "/v1/flow/images/crop",
            "flow_image_decompose_layers": "/v1/flow/images/decompose-layers",
            "flow_image_svg": "/v1/flow/images/svg",
            "flow_image_upsample": "/v1/flow/images/upsample",
            "flow_video_upsample": "/v1/flow/videos/upsample",
            "flow_video_edit": "/v1/flow/videos/edit",
            "media_upload": "/v1/media/upload",
            "media_ref_head": "/v1/media/{ref_id}",
            "usage": "/v1/usage",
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
        "runtimePerf": _routes.get_runtime_perf_summary(),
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


def _canonical_json_response(content: Any, *, status_code: int = 200) -> Response:
    """Return deterministic, key-sorted compact JSON for prompt-cache stability (C35)."""
    body = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return Response(content=body, status_code=status_code, media_type="application/json")


def _mcp_tool_content(payload: Any, *, is_error: bool = False) -> Dict[str, Any]:
    text = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload, sort_keys=True, ensure_ascii=False)
    )
    out: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        out["isError"] = True
    elif isinstance(payload, dict):
        out["structuredContent"] = payload
    return out


def _mcp_tool_error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    retry_hint: str = "",
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    err: Dict[str, Any] = {
        "code": str(code),
        "message": str(message),
        "retryable": bool(retryable),
    }
    if retry_hint:
        err["retry_hint"] = str(retry_hint)
    if details:
        err["details"] = details
    return _mcp_tool_content({"success": False, "error": err}, is_error=True)


def _mcp_error_from_http_exception(exc: HTTPException) -> Dict[str, Any]:
    status = int(getattr(exc, "status_code", 500) or 500)
    detail = exc.detail
    message = (
        detail
        if isinstance(detail, str)
        else json.dumps(detail, sort_keys=True, ensure_ascii=False)
    )
    if status in (400, 422):
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            message,
            retryable=True,
            retry_hint="Fix the invalid parameter values and retry.",
        )
    if status in (401, 403):
        return _mcp_tool_error(
            "AUTH_SCOPE_DENIED",
            message,
            retryable=False,
            retry_hint="Check API key permissions or Flow account credentials.",
        )
    if status == 404:
        return _mcp_tool_error(
            "NOT_FOUND",
            message,
            retryable=False,
            retry_hint="Verify the requested resource ID exists before retrying.",
        )
    if status == 429:
        return _mcp_tool_error(
            "RATE_LIMITED",
            message,
            retryable=True,
            retry_hint="Wait briefly and retry, or check queue/usage via get_usage.",
        )
    if status == 504:
        return _mcp_tool_error(
            "UPSTREAM_TIMEOUT",
            message,
            retryable=True,
            retry_hint="Upstream Flow request timed out; retry after a short backoff.",
        )
    if status == 503:
        return _mcp_tool_error(
            "UPSTREAM_UNAVAILABLE",
            message,
            retryable=True,
            retry_hint="Service or token pool is temporarily unavailable; check get_capabilities and retry shortly.",
        )
    return _mcp_tool_error(
        "INTERNAL_ERROR",
        message,
        retryable=(status >= 500),
    )


def _validate_mcp_tool_arguments(
    tool_name: str,
    arguments: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Enforce closed-object schema (C06) and basic type/enum/bound checks at runtime."""
    tool = _MCP_TOOLS_BY_NAME.get(tool_name)
    if tool is None:
        return None
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    allowed_list = ", ".join(sorted(props)) or "(none)"

    if schema.get("additionalProperties") is False:
        extra_keys = sorted(k for k in arguments if k not in props)
        if extra_keys:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Unknown argument(s) for '{tool_name}': {', '.join(extra_keys)}.",
                retryable=True,
                retry_hint=f"Remove unknown arguments. Allowed parameters for {tool_name}: {allowed_list}.",
                details={"unknown_keys": extra_keys, "allowed_keys": sorted(props)},
            )

    for req_key in schema.get("required") or []:
        if req_key not in arguments or arguments[req_key] is None:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Missing required argument '{req_key}' for '{tool_name}'.",
                retryable=True,
                retry_hint=f"Provide '{req_key}' and retry.",
            )
        prop_schema = props.get(req_key) or {}
        if prop_schema.get("type") == "string" and not str(arguments[req_key]).strip():
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Argument '{req_key}' for '{tool_name}' must be a non-empty string.",
                retryable=True,
                retry_hint=f"Provide a non-empty string for '{req_key}'.",
            )

    for key, val in arguments.items():
        if val is None or key not in props:
            continue
        ps = props[key]
        expected = ps.get("type")
        if expected == "string" and not isinstance(val, str):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Argument '{key}' must be a string.",
                retryable=True,
                retry_hint=f"Pass a string value for '{key}'.",
            )
        if expected == "boolean" and not isinstance(val, bool):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Argument '{key}' must be a boolean.",
                retryable=True,
                retry_hint=f"Pass true or false for '{key}'.",
            )
        if expected == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Argument '{key}' must be an integer.",
                retryable=True,
                retry_hint=f"Pass an integer value for '{key}'.",
            )
        if expected == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Argument '{key}' must be a number.",
                retryable=True,
                retry_hint=f"Pass a numeric value for '{key}'.",
            )
        if expected == "array":
            if not isinstance(val, list):
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' must be an array.",
                    retryable=True,
                    retry_hint=f"Pass a JSON array for '{key}'.",
                )
            min_items = ps.get("minItems")
            if min_items is not None and len(val) < int(min_items):
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' must contain at least {min_items} item(s).",
                    retryable=True,
                    retry_hint=f"Provide at least {min_items} item(s) in '{key}'.",
                )
        allowed_enum = ps.get("enum")
        if allowed_enum is not None and val not in allowed_enum:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Invalid value '{val}' for '{key}'.",
                retryable=True,
                retry_hint=f"Allowed values for '{key}': {', '.join(map(str, allowed_enum))}.",
            )
        if expected in ("integer", "number"):
            minimum = ps.get("minimum")
            maximum = ps.get("maximum")
            if minimum is not None and val < minimum:
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' ({val}) is below minimum {minimum}.",
                    retryable=True,
                    retry_hint=f"Use a value >= {minimum} for '{key}'.",
                )
            if maximum is not None and val > maximum:
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' ({val}) exceeds maximum {maximum}.",
                    retryable=True,
                    retry_hint=f"Use a value <= {maximum} for '{key}'.",
                )
    return None


async def _dispatch_mcp_tool(
    name: str,
    arguments: Dict[str, Any],
    raw_request: Request,
) -> Dict[str, Any]:
    if name not in _MCP_TOOLS_BY_NAME:
        raise KeyError(name)

    validation_err = _validate_mcp_tool_arguments(name, arguments)
    if validation_err is not None:
        return validation_err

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

    if name == "get_usage":
        res = await _routes.get_usage_summary(
            refresh=bool(arguments.get("refresh", False)),
            api_key="mcp",
        )
        return _mcp_tool_content(res)

    if name == "segment_image":
        if not arguments.get("media_id") and not arguments.get("image"):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'image' must be provided for segment_image.",
                retryable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )
        req = _routes.FlowMediaToolRequest(
            mediaId=arguments.get("media_id"),
            image=arguments.get("image"),
            aspectRatio=arguments.get("aspect_ratio"),
            include_crops=bool(arguments.get("include_crops", False)),
        )
        res = await _routes.flow_segment_image(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "crop_image":
        if not arguments.get("media_id") and not arguments.get("image"):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'image' must be provided for crop_image.",
                retryable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )
        req = _routes.FlowCropRequest(
            mediaId=arguments.get("media_id"),
            image=arguments.get("image"),
            top=float(arguments.get("top", 0.0)),
            left=float(arguments.get("left", 0.0)),
            bottom=float(arguments.get("bottom", 1.0)),
            right=float(arguments.get("right", 1.0)),
            aspectRatio=arguments.get("aspect_ratio"),
        )
        res = await _routes.flow_crop_image(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "decompose_layers":
        if not arguments.get("media_id") and not arguments.get("image"):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'image' must be provided for decompose_layers.",
                retryable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )
        req = _routes.FlowMediaToolRequest(
            mediaId=arguments.get("media_id"),
            image=arguments.get("image"),
            prompt=arguments.get("prompt"),
            aspectRatio=arguments.get("aspect_ratio"),
            download_local=bool(arguments.get("download_local", False)),
        )
        res = await _routes.flow_decompose_image_layers(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "generate_svg":
        prompt = str(arguments.get("prompt") or "").strip()
        req = _routes.FlowSvgGenerateRequest(
            prompt=prompt,
            aspectRatio=arguments.get("aspect_ratio"),
            mediaId=arguments.get("media_id"),
            image=arguments.get("image"),
            referenceMediaIds=arguments.get("reference_media_ids"),
            embed=bool(arguments.get("embed", False)),
            download_local=bool(arguments.get("download_local", False)),
        )
        res = await _routes.flow_generate_svg(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "generate_image":
        prompt = str(arguments.get("prompt") or "").strip()
        resp = await _routes._execute_openai_images_request(
            raw_model=str(arguments.get("model") or "gemini-3.1-flash-image-landscape"),
            prompt=prompt,
            images=[],
            n=max(1, min(int(arguments.get("n") or 1), 4)),
            size=arguments.get("size"),
            quality=arguments.get("quality"),
            response_format="url",
            thinking_level=None,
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
        raw_images = arguments.get("images") or []
        decoded_images: List[bytes] = []
        for ref in raw_images:
            img_bytes = await _routes._load_image_bytes_from_uri(str(ref))
            if img_bytes:
                decoded_images.append(img_bytes)
        if not decoded_images:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Failed to load any reference images from 'images'.",
                retryable=True,
                retry_hint="Verify each entry is a reachable HTTPS URL, valid ref://<sha256>, or base64 data URI.",
            )
        resp = await _routes._execute_openai_images_request(
            raw_model=str(arguments.get("model") or "gemini-3.1-flash-image-landscape"),
            prompt=prompt,
            images=decoded_images,
            n=max(1, min(int(arguments.get("n") or 1), 4)),
            size=arguments.get("size"),
            quality=arguments.get("quality"),
            response_format="url",
            thinking_level=None,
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
        drain_err = _routes._check_generation_drain()
        if drain_err is not None:
            return _mcp_tool_error(
                "UPSTREAM_UNAVAILABLE",
                str(drain_err),
                retryable=True,
                retry_hint=f"Server is draining; retry after ~{drain_err.retry_after_seconds}s.",
                details={"retry_after_seconds": drain_err.retry_after_seconds},
            )
        prompt = str(arguments.get("prompt") or "").strip()
        raw_model = str(arguments.get("model") or "omni-1.2-flash").strip()
        resolved_model = _routes._resolve_openai_video_job_model(
            raw_model,
            size=arguments.get("size"),
            seconds=arguments.get("seconds"),
        )
        deprecated_msg = _routes._get_deprecated_model_error(
            resolved_model
        ) or _routes._get_deprecated_model_error(raw_model)
        if deprecated_msg:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                deprecated_msg,
                retryable=True,
                retry_hint="Call list_models(type='video') to choose an active video model.",
            )
        model_cfg = MODEL_CONFIG.get(resolved_model)
        if not model_cfg or model_cfg.get("type") != "video":
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Unsupported video model: {raw_model}",
                retryable=True,
                retry_hint="Call list_models(type='video') to list valid video model IDs.",
            )
        handler = _routes._ensure_generation_handler()
        db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
        if db is None:
            return _mcp_tool_error(
                "UPSTREAM_UNAVAILABLE",
                "Database unavailable.",
                retryable=True,
                retry_hint="Retry shortly after checking service readiness via get_capabilities.",
            )
        active_tokens = (
            await db.get_active_tokens() if hasattr(db, "get_active_tokens") else []
        )
        owner_token_id = (
            int(active_tokens[0].id)
            if active_tokens and getattr(active_tokens[0], "id", None) is not None
            else None
        )
        if owner_token_id is None:
            return _mcp_tool_error(
                "UPSTREAM_UNAVAILABLE",
                "No active Flow token available.",
                retryable=True,
                retry_hint="Check token pool status via get_usage or get_capabilities.",
            )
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
            _routes._run_openai_video_job(
                video_id=video_id,
                model=resolved_model,
                requested_model=raw_model,
                prompt=prompt,
                images=[],
                base_url_override=_routes._get_request_base_url(raw_request),
            )
        )
        _routes._ACTIVE_VIDEO_JOBS[video_id] = bg
        return _mcp_tool_content(_routes._serialize_openai_video_job(task))

    if name == "get_video_status":
        video_id = str(arguments.get("video_id") or "").strip()
        handler = _routes._ensure_generation_handler()
        db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
        if db is None:
            return _mcp_tool_error(
                "UPSTREAM_UNAVAILABLE",
                "Database unavailable.",
                retryable=True,
                retry_hint="Retry shortly after checking get_capabilities.",
            )
        task = await db.get_task(video_id)
        if not task:
            return _mcp_tool_error(
                "NOT_FOUND",
                f"Video job '{video_id}' not found.",
                retryable=False,
                retry_hint="Check the video_id returned by generate_video.",
            )
        return _mcp_tool_content(_routes._serialize_openai_video_job(task))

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
        return _canonical_json_response(
            _mcp_jsonrpc_result(
                req_id,
                {
                    "protocolVersion": _MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "flow2api", "version": "1.0.0"},
                },
            )
        )

    if method == "ping":
        return _canonical_json_response(_mcp_jsonrpc_result(req_id, {}))

    if method == "tools/list":
        return _canonical_json_response(
            _mcp_jsonrpc_result(req_id, {"tools": _MCP_TOOLS})
        )

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        raw_args = params.get("arguments")
        if raw_args is None:
            tool_args: Dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            tool_args = raw_args
        else:
            return _canonical_json_response(
                _mcp_jsonrpc_result(
                    req_id,
                    _mcp_tool_error(
                        "VALIDATION_ERROR",
                        "Tool arguments must be a JSON object.",
                        retryable=True,
                        retry_hint="Pass an object mapping parameter names to values, or omit arguments for no-arg tools.",
                    ),
                )
            )
        if not tool_name:
            return JSONResponse(
                content=_mcp_jsonrpc_error(req_id, -32602, "Missing tool name")
            )
        try:
            result = await _dispatch_mcp_tool(tool_name, tool_args, raw_request)
            return _canonical_json_response(_mcp_jsonrpc_result(req_id, result))
        except KeyError:
            return JSONResponse(
                content=_mcp_jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name}")
            )
        except HTTPException as exc:
            return _canonical_json_response(
                _mcp_jsonrpc_result(req_id, _mcp_error_from_http_exception(exc))
            )
        except Exception as exc:
            return _canonical_json_response(
                _mcp_jsonrpc_result(
                    req_id,
                    _mcp_tool_error("INTERNAL_ERROR", str(exc), retryable=False),
                )
            )

    return JSONResponse(
        content=_mcp_jsonrpc_error(req_id, -32601, f"Method not found: {method}")
    )

