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
        "description": "Edit or compose an image using reference image URLs, ref://<sha256> handles, or data URIs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Editing instructions."},
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of reference image URLs, ref://<sha256> handles, or base64 data URIs.",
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
    {
        "name": "segment_image",
        "description": "Detect and segment objects in a Flow mediaId or image (URL, data URI, or ref://<sha256>).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Existing Flow mediaId."},
                "image": {"type": "string", "description": "Image URL, data URI, base64, or ref://<sha256>."},
                "aspect_ratio": {"type": "string"},
                "include_crops": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "crop_image",
        "description": "Crop a Flow mediaId or image using normalized bounds [top, left, bottom, right] in [0, 1].",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Existing Flow mediaId."},
                "image": {"type": "string", "description": "Image URL, data URI, base64, or ref://<sha256>."},
                "top": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0},
                "left": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0},
                "bottom": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 1.0},
                "right": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 1.0},
                "aspect_ratio": {"type": "string"},
            },
        },
    },
    {
        "name": "decompose_layers",
        "description": "Decompose a Flow mediaId or image into background + foreground layers with resolved URLs (and optional ZIP).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Existing Flow mediaId."},
                "image": {"type": "string", "description": "Image URL, data URI, base64, or ref://<sha256>."},
                "prompt": {"type": "string"},
                "aspect_ratio": {"type": "string"},
                "download_local": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "generate_svg",
        "description": "Generate a layered SVG vector graphic via Google Flow NY6MHc (with optional base64 raster embed and ZIP export).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Vector graphic prompt."},
                "aspect_ratio": {"type": "string", "description": "Optional aspect ratio (e.g. 1:1, 16:9)."},
                "media_id": {"type": "string"},
                "image": {"type": "string", "description": "Optional reference image URL, data URI, or ref://<sha256>."},
                "reference_media_ids": {"type": "array", "items": {"type": "string"}},
                "embed": {"type": "boolean", "default": False},
                "download_local": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "get_usage",
        "description": "Return active Flow account credits/tiers, today's request usage breakdown, and generation queue status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh": {"type": "boolean", "default": False, "description": "If true, fetch live credits from Google Flow."},
            },
        },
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

    if name == "get_usage":
        res = await _routes.get_usage_summary(
            refresh=bool(arguments.get("refresh", False)),
            api_key="mcp",
        )
        return _mcp_tool_content(res)

    if name == "segment_image":
        req = _routes.FlowMediaToolRequest(
            mediaId=arguments.get("media_id") or arguments.get("mediaId"),
            image=arguments.get("image"),
            aspectRatio=arguments.get("aspect_ratio") or arguments.get("aspectRatio"),
            include_crops=bool(arguments.get("include_crops", False)),
        )
        res = await _routes.flow_segment_image(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "crop_image":
        req = _routes.FlowCropRequest(
            mediaId=arguments.get("media_id") or arguments.get("mediaId"),
            image=arguments.get("image"),
            top=float(arguments.get("top", 0.0)),
            left=float(arguments.get("left", 0.0)),
            bottom=float(arguments.get("bottom", 1.0)),
            right=float(arguments.get("right", 1.0)),
            aspectRatio=arguments.get("aspect_ratio") or arguments.get("aspectRatio"),
        )
        res = await _routes.flow_crop_image(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "decompose_layers":
        req = _routes.FlowMediaToolRequest(
            mediaId=arguments.get("media_id") or arguments.get("mediaId"),
            image=arguments.get("image"),
            prompt=arguments.get("prompt"),
            aspectRatio=arguments.get("aspect_ratio") or arguments.get("aspectRatio"),
            download_local=bool(arguments.get("download_local", False)),
        )
        res = await _routes.flow_decompose_image_layers(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "generate_svg":
        prompt = str(arguments.get("prompt") or "").strip()
        if not prompt:
            return _mcp_tool_content("prompt is required", is_error=True)
        req = _routes.FlowSvgGenerateRequest(
            prompt=prompt,
            aspectRatio=arguments.get("aspect_ratio") or arguments.get("aspectRatio"),
            mediaId=arguments.get("media_id") or arguments.get("mediaId"),
            image=arguments.get("image"),
            referenceMediaIds=arguments.get("reference_media_ids")
            or arguments.get("referenceMediaIds"),
            embed=bool(arguments.get("embed", False)),
            download_local=bool(arguments.get("download_local", False)),
        )
        res = await _routes.flow_generate_svg(
            req, http_request=raw_request, api_key="mcp"
        )
        return _mcp_tool_content(res)

    if name == "generate_image":
        prompt = str(arguments.get("prompt") or "").strip()
        if not prompt:
            return _mcp_tool_content("prompt is required", is_error=True)
        resp = await _routes._execute_openai_images_request(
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
            img_bytes = await _routes._load_image_bytes_from_uri(str(ref))
            if img_bytes:
                decoded_images.append(img_bytes)
        if not decoded_images:
            return _mcp_tool_content("Failed to load any reference images", is_error=True)
        resp = await _routes._execute_openai_images_request(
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
        drain_err = _routes._check_generation_drain()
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
        resolved_model = _routes._resolve_openai_video_job_model(
            raw_model,
            size=arguments.get("size"),
            seconds=arguments.get("seconds"),
        )
        deprecated_msg = _routes._get_deprecated_model_error(
            resolved_model
        ) or _routes._get_deprecated_model_error(raw_model)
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
        handler = _routes._ensure_generation_handler()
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
        if not video_id:
            return _mcp_tool_content("video_id is required", is_error=True)
        handler = _routes._ensure_generation_handler()
        db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
        if db is None:
            return _mcp_tool_content("Database unavailable", is_error=True)
        task = await db.get_task(video_id)
        if not task:
            return _mcp_tool_content(f"Video job '{video_id}' not found", is_error=True)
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

