"""Homelab Flow capabilities discovery and Streamable HTTP MCP routes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import difflib
import json
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError as PydanticValidationError

from ..core.auth import verify_api_key_flexible
from ..core.logger import debug_logger
from ..core.models import Task
from ..services.generation_handler import MODEL_CONFIG
from . import routes as _routes

router = APIRouter()


_MCP_PROTOCOL_VERSION = "2025-11-25"
_MCP_STATELESS_PROTOCOL_VERSION = "2026-07-28"
_MCP_LEGACY_PROTOCOL_VERSIONS: Tuple[str, ...] = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
)
_MCP_SUPPORTED_PROTOCOL_VERSIONS: Tuple[str, ...] = (
    _MCP_STATELESS_PROTOCOL_VERSION,
    *_MCP_LEGACY_PROTOCOL_VERSIONS,
)
_MCP_STRUCTURED_OUTPUT_VERSIONS = {"2026-07-28", "2025-11-25", "2025-06-18"}
_MCP_DISCOVER_TTL_MS = 300_000
_MCP_TOOLS_LIST_TTL_MS = 300_000
_MCP_SERVER_INFO: Dict[str, str] = {"name": "flow2api", "version": "1.0.0"}
_MCP_SERVER_CAPABILITIES: Dict[str, Any] = {
    "prompts": {"listChanged": False},
    "resources": {"listChanged": False, "subscribe": False},
    "tools": {"listChanged": False},
}

_CONTROL_AND_BIDI_RE = re.compile(
    r"(?:\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff\u202a-\u202e\u2066-\u2069])"
)
_IDENTIFIER_CONTROL_OR_BIDI_RE = re.compile(
    r"[\x00-\x1f\x7f\u200b-\u200d\ufeff\u202a-\u202e\u2066-\u2069]"
)
_DISALLOWED_URI_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")
_ALLOWED_MEDIA_URI_SCHEMES = frozenset({"http", "https", "ref", "data"})
_REF_HANDLE_RE = re.compile(r"^ref://[0-9a-fA-F]{64}$")
_CAMEL_TO_SNAKE_RE = re.compile(r"(?<!^)(?=[A-Z])")
_STRICT_IDENTIFIER_FIELDS = frozenset(
    {
        "video_id",
        "project_id",
        "model",
        "model_key",
        "idempotency_key",
        "aspect_ratio",
        "size",
        "quality",
        "mode",
        "output_format",
        "resolution",
    }
)
_MEDIA_ID_FIELDS = frozenset({"media_id", "reference_media_ids"})
_MEDIA_SOURCE_FIELDS = frozenset({"image", "video", "images"})
_MAX_MEDIA_STRING_CHARS = 64 * 1024 * 1024
_IMAGE_OR_MEDIA_ID_TOOLS = frozenset(
    {"segment_image", "crop_image", "decompose_layers", "upsample_image"}
)


def _canonicalize_schema_obj(obj: Any) -> Any:
    """Recursively sort dict keys for deterministic prompt-cache serialization (C35)."""
    if isinstance(obj, dict):
        return {k: _canonicalize_schema_obj(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [_canonicalize_schema_obj(item) for item in obj]
    return obj


def _sanitize_error_fragment(val: Any, max_len: int = 40) -> str:
    cleaned = _CONTROL_AND_BIDI_RE.sub("", str(val or "")).replace("\r", " ").replace("\n", " ").strip()
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "..."
    return cleaned


def _sanitize_error_message(msg: Any, max_len: int = 240) -> str:
    cleaned = _CONTROL_AND_BIDI_RE.sub("", str(msg or "")).strip()
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "..."
    return cleaned


_RAW_MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "generate_image",
        "description": (
            "Generate one or more new raster images from a text prompt via Google Flow (Imagen / Nano Banana / Gemini Image). "
            "Use for text-to-image creation. "
            "Do not use for modifying existing images or creating vector SVGs; use edit_image or generate_svg instead. "
            "Consumes Flow image credits (latency 5-25s); pass idempotency_key for safe retries. "
            "Returns created timestamp and a data array with image url and Flow media_id for direct chaining."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the image to generate.",
                    "minLength": 1,
                    "maxLength": 16384,
                },
                "model": {
                    "type": "string",
                    "description": "Flow image model ID (e.g. gemini-3.1-flash-image-landscape, nano-banana-3).",
                    "default": "gemini-3.1-flash-image-landscape",
                    "maxLength": 256,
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
                    "maxLength": 64,
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio (e.g. 16:9, 9:16, 1:1, 4:3).",
                    "maxLength": 64,
                },
                "quality": {
                    "type": "string",
                    "description": "Optional quality tier (e.g. 1k, 2k, 4k, hd).",
                    "maxLength": 64,
                },
                "output_format": {
                    "type": "string",
                    "description": "Optional preferred image encoding when transcoding applies.",
                    "enum": ["png", "jpeg", "webp"],
                },
                "seed": {
                    "type": "integer",
                    "description": "Optional deterministic generation seed.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Optional existing Flow project ID to place outputs in.",
                    "maxLength": 256,
                },
                "project_name": {
                    "type": "string",
                    "description": "Optional Flow project name hint.",
                    "maxLength": 256,
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
            "required": ["prompt"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "created": {"type": "integer"},
                "output_format": {"type": ["string", "null"]},
                "data": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": ["string", "null"]},
                            "media_id": {"type": ["string", "null"]},
                            "revised_prompt": {"type": ["string", "null"]},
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
            "Accepts HTTPS URLs, ref://<sha256> handles, base64 data URIs, or raw base64 images. "
            "Do not use for pure text-to-image, rectangular cropping, or layer extraction; use generate_image, crop_image, or decompose_layers instead. "
            "Consumes Flow image credits (latency 5-25s); pass idempotency_key for safe retries. "
            "Returns created timestamp and a data array with edited image url and Flow media_id for chaining."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Editing or composition instructions referencing the input images.",
                    "minLength": 1,
                    "maxLength": 16384,
                },
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 10,
                    "description": "Non-empty list of reference image URLs, ref://<sha256> handles, or base64 data URIs.",
                },
                "model": {
                    "type": "string",
                    "description": "Flow image editing model ID.",
                    "default": "gemini-3.1-flash-image-landscape",
                    "maxLength": 256,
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
                    "maxLength": 64,
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional output aspect ratio (e.g. 16:9, 1:1).",
                    "maxLength": 64,
                },
                "quality": {
                    "type": "string",
                    "description": "Optional quality tier (e.g. 1k, 2k, 4k, hd).",
                    "maxLength": 64,
                },
                "output_format": {
                    "type": "string",
                    "description": "Optional preferred image encoding when transcoding applies.",
                    "enum": ["png", "jpeg", "webp"],
                },
                "seed": {
                    "type": "integer",
                    "description": "Optional deterministic seed.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Optional existing Flow project ID.",
                    "maxLength": 256,
                },
                "project_name": {
                    "type": "string",
                    "description": "Optional Flow project name hint.",
                    "maxLength": 256,
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
            "required": ["prompt", "images"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "created": {"type": "integer"},
                "output_format": {"type": ["string", "null"]},
                "data": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": ["string", "null"]},
                            "media_id": {"type": ["string", "null"]},
                            "revised_prompt": {"type": ["string", "null"]},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "generate_video",
        "description": (
            "Submit an asynchronous video generation job (text-to-video, image-to-video, or reference-to-video) via Google Flow (Veo 3.1 / Omni 1.2) and return a queued job id. "
            "Use for creating new video clips; pass images for I2V/R2V models, and poll every 5-15s with get_video_status using the returned id. "
            "Do not use for checking an existing job, editing an existing video, or upscaling video; use get_video_status, edit_video, or upsample_video instead. "
            "Consumes Flow video credits and runs asynchronously (typically 30-180s); pass idempotency_key for safe retries. "
            "Returns the initial job object with id, status, model, and progress."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the video scene and motion.",
                    "minLength": 1,
                    "maxLength": 16384,
                },
                "model": {
                    "type": "string",
                    "description": "Flow video model ID (e.g. omni-1.2-flash, veo_3_1_t2v_lite_landscape, veo_3_1_i2v_lite_landscape).",
                    "default": "omni-1.2-flash",
                    "maxLength": 256,
                },
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 4,
                    "description": "Optional start/end/reference images (HTTPS URLs, ref://<sha256> handles, or data URIs) for I2V/R2V models.",
                },
                "size": {
                    "type": "string",
                    "description": "Optional WxH video resolution hint (e.g. 1280x720, 720x1280, 1024x1024).",
                    "maxLength": 64,
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional explicit video aspect ratio (e.g. 16:9, 9:16, 1:1).",
                    "maxLength": 64,
                },
                "seconds": {
                    "type": "integer",
                    "description": "Optional clip duration in seconds (e.g. 4, 5, 6, 8, 10).",
                    "minimum": 1,
                    "maximum": 60,
                },
                "n": {
                    "type": "integer",
                    "description": "Optional number of video variations (1-4, default 1).",
                    "minimum": 1,
                    "maximum": 4,
                    "default": 1,
                },
                "seed": {
                    "type": "integer",
                    "description": "Optional deterministic generation seed.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Optional existing Flow project ID.",
                    "maxLength": 256,
                },
                "project_name": {
                    "type": "string",
                    "description": "Optional Flow project name hint.",
                    "maxLength": 256,
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
            "required": ["prompt"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "object": {"type": "string"},
                "created_at": {"type": "integer"},
                "status": {
                    "type": "string",
                    "enum": ["queued", "in_progress", "completed", "failed"],
                },
                "model": {"type": "string"},
                "progress": {"type": "integer"},
                "prompt": {"type": ["string", "null"]},
                "url": {"type": ["string", "null"]},
                "result_urls": {"type": "array", "items": {"type": "string"}},
                "error": {"type": ["object", "string", "null"]},
                "completed_at": {"type": ["integer", "string", "null"]},
            },
        },
    },
    {
        "name": "get_video_status",
        "description": (
            "Retrieve the current status, progress percentage, error details, and output video URLs for an existing async video job. "
            "Use after generate_video with its returned id (poll every 5-15s until completed or failed). "
            "Do not use for starting a new video job or inspecting global queue metrics; use generate_video or get_usage instead. "
            "Read-only; no credits consumed and safe to poll. "
            "Returns the serialized video job status object."
        ),
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "video_id": {
                    "type": "string",
                    "description": "Video job ID returned in generate_video's 'id' field (e.g. video_abc123...).",
                    "minLength": 1,
                    "maxLength": 256,
                },
            },
            "required": ["video_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "object": {"type": "string"},
                "created_at": {"type": "integer"},
                "status": {
                    "type": "string",
                    "enum": ["queued", "in_progress", "completed", "failed"],
                },
                "model": {"type": "string"},
                "progress": {"type": "integer"},
                "prompt": {"type": ["string", "null"]},
                "url": {"type": ["string", "null"]},
                "result_urls": {"type": "array", "items": {"type": "string"}},
                "error": {"type": ["object", "string", "null"]},
                "completed_at": {"type": ["integer", "string", "null"]},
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
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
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
                            "type": {"type": ["string", "null"]},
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
            "Return a live snapshot of Flow2API service metadata, endpoints, MCP tools, active model counts, token pool summary, and queue health. "
            "Use for service discovery and readiness inspection. "
            "Do not use for per-account credit balances or full model ID listings; use get_usage or list_models instead. "
            "Read-only and fast; no credits consumed. "
            "Returns service name plus structured endpoints, mcp, models, tokens, and queue objects."
        ),
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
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
            "Detect and segment distinct objects in an image with normalized bounding boxes, labels, priorities, and optional crop metadata. "
            "Provide either an existing Flow media_id (from prior Flow media tools) or an image (HTTPS URL, ref://<sha256>, or data URI). "
            "Do not use for manual rectangular cropping or foreground/background layer separation; use crop_image or decompose_layers instead. "
            "Uploads image if media_id is omitted; latency is typically 3-12s. "
            "Returns mediaId and an array of detected segments."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow mediaId (provide either media_id or image).",
                    "maxLength": 2048,
                },
                "image": {
                    "type": "string",
                    "description": "Image HTTPS URL, ref://<sha256> handle, or base64 data URI.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio hint when uploading an image.",
                    "maxLength": 64,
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
                "mediaId": {"type": ["string", "null"]},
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
            "Requires 0 <= top < bottom <= 1 and 0 <= left < right <= 1, plus either media_id or image. "
            "Do not use for semantic object detection or generative edits; use segment_image or edit_image instead. "
            "Creates a cropped Flow media item and resolves its URL (latency 3-10s). "
            "Returns the cropped mediaId and resolved url (null if URL resolution is temporarily unavailable)."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow mediaId (provide either media_id or image).",
                    "maxLength": 2048,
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
                    "maxLength": 64,
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": ["string", "null"]},
                "url": {"type": ["string", "null"]},
            },
        },
    },
    {
        "name": "decompose_layers",
        "description": (
            "Decompose an image into separate background and foreground transparent layers with resolved URLs and optional ZIP export. "
            "Provide either media_id or image (HTTPS URL, ref://<sha256>, or data URI). "
            "Do not use for bounding-box object detection or SVG vector generation; use segment_image or generate_svg instead. "
            "Consumes Flow image credits (latency 10-30s); pass idempotency_key for safe retries. "
            "Returns mediaId, layers array with resolved URLs, and optional zip_url."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow mediaId (provide either media_id or image).",
                    "maxLength": 2048,
                },
                "image": {
                    "type": "string",
                    "description": "Image HTTPS URL, ref://<sha256> handle, or base64 data URI.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional guidance prompt for layer decomposition.",
                    "maxLength": 16384,
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio hint when uploading an image.",
                    "maxLength": 64,
                },
                "download_local": {
                    "type": "boolean",
                    "description": "When true, download layers locally and include a downloadable zip_url (default false).",
                    "default": False,
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": ["string", "null"]},
                "layers": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "zip_url": {"type": ["string", "null"]},
            },
        },
    },
    {
        "name": "generate_svg",
        "description": (
            "Generate a layered scalable vector graphic (SVG) from a text prompt, with optional raster embedding and ZIP export. "
            "Use for icons, logos, diagrams, and clean vector art. "
            "Do not use for photorealistic raster images or editing existing raster photos; use generate_image or edit_image instead. "
            "Consumes Flow credits (latency 8-25s); pass idempotency_key for safe retries. "
            "Returns mediaId (nullable), svg markup, layers array, and optional zip_url."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the vector graphic to create.",
                    "minLength": 1,
                    "maxLength": 16384,
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio (e.g. 1:1, 16:9).",
                    "maxLength": 64,
                },
                "media_id": {
                    "type": "string",
                    "description": "Optional primary reference Flow mediaId.",
                    "maxLength": 2048,
                },
                "image": {
                    "type": "string",
                    "description": "Optional reference image URL, ref://<sha256> handle, or base64 data URI.",
                },
                "reference_media_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 10,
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
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
            "required": ["prompt"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": ["string", "null"]},
                "svg": {"type": ["string", "null"]},
                "layers": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "embedded": {"type": "boolean"},
                "zip_url": {"type": ["string", "null"]},
            },
        },
    },
    {
        "name": "get_usage",
        "description": (
            "Return active Flow account credit balances, paygate tiers, today's request usage breakdown, and generation queue status. "
            "Set refresh=true to fetch live credits from Google Flow and refresh cached token balances in the database. "
            "Do not use for model catalog listing or endpoint discovery; use list_models or get_capabilities instead. "
            "No credits consumed; refresh=false is read-only while refresh=true queries upstream once per active token. "
            "Returns accounts, today_usage, and generation_queue objects."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "refresh": {
                    "type": "boolean",
                    "description": "When true, fetch live credit balances from Google Flow and update cached DB balances (default false).",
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
    {
        "name": "upload_media",
        "description": (
            "Store an image locally by SHA-256 and return a compact reusable ref://<sha256> handle for passing across multiple MCP calls. "
            "Use once when reusing the same external URL or base64 image across edit_image, segment_image, crop_image, decompose_layers, or generate_video. "
            "Do not use for generating or editing images; use generate_image or edit_image instead. "
            "Local disk write only (max 32MB, idempotent by content hash); consumes no Flow credits. "
            "Returns id (ref://<sha256>), sha256, size_bytes, and mime_type."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "image": {
                    "type": "string",
                    "description": "Source image HTTPS URL, base64 data URI, raw base64, or existing ref://<sha256>.",
                    "minLength": 1,
                },
            },
            "required": ["image"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "sha256": {"type": "string"},
                "size_bytes": {"type": "integer"},
                "mime_type": {"type": "string"},
            },
        },
    },
    {
        "name": "upsample_image",
        "description": (
            "Upscale a Flow image media_id or uploaded image to 2K, 4K, or 8K resolution. "
            "Provide either an existing Flow media_id (such as data[].media_id from generate_image) or an image URL / ref://<sha256> / data URI. "
            "Do not use for upscaling videos or modifying image content; use upsample_video or edit_image instead. "
            "Consumes Flow credits (latency 5-25s); pass idempotency_key for safe retries. "
            "Returns mediaId, target resolution enum, and upscaled result payload."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow mediaId (provide either media_id or image).",
                    "maxLength": 2048,
                },
                "image": {
                    "type": "string",
                    "description": "Image HTTPS URL, ref://<sha256> handle, or base64 data URI.",
                },
                "resolution": {
                    "type": "string",
                    "description": "Target upscale resolution tier (default 2k).",
                    "enum": ["2k", "4k", "8k"],
                    "default": "2k",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional aspect ratio hint when uploading an image.",
                    "maxLength": 64,
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": ["string", "null"]},
                "resolution": {"type": "string"},
                "result": {"type": ["string", "object", "null"]},
            },
        },
    },
    {
        "name": "upsample_video",
        "description": (
            "Upscale an existing Flow video media_id to 720p, 1080p, or 4K resolution and wait for the completed video URL. "
            "Requires a Flow video media_id from a completed video generation. "
            "Do not use for upscaling still images or editing video content; use upsample_image or edit_video instead. "
            "Consumes Flow video credits (latency 20-120s); pass idempotency_key for safe retries. "
            "Returns the new upscaled mediaId, sourceMediaId, resolution, modelKey, and url."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Source Flow video mediaId to upscale.",
                    "minLength": 1,
                    "maxLength": 2048,
                },
                "resolution": {
                    "type": "string",
                    "description": "Target video upscale resolution (default 720p).",
                    "enum": ["720p", "1080p", "4k"],
                    "default": "720p",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional video aspect ratio (default 16:9).",
                    "default": "16:9",
                    "maxLength": 64,
                },
                "model_key": {
                    "type": "string",
                    "description": "Optional explicit Flow video upsampler model key override.",
                    "maxLength": 256,
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
            "required": ["media_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": ["string", "null"]},
                "sourceMediaId": {"type": "string"},
                "resolution": {"type": "string"},
                "modelKey": {"type": "string"},
                "aspectRatio": {"type": "string"},
                "url": {"type": ["string", "null"]},
            },
        },
    },
    {
        "name": "edit_video",
        "description": (
            "Edit an existing Flow video media_id or uploaded video using a text prompt and optional reference images (Omni 1.2 video-to-video). "
            "Provide prompt plus either media_id or video (URL/data URI). "
            "Do not use for generating a brand-new video from scratch or resolution upscaling; use generate_video or upsample_video instead. "
            "Consumes Flow video credits (latency 30-150s); pass idempotency_key for safe retries. "
            "Returns the edited mediaId, sourceMediaId, resolution, modelKey, and url."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Editing instructions describing changes to apply to the video.",
                    "minLength": 1,
                    "maxLength": 16384,
                },
                "media_id": {
                    "type": "string",
                    "description": "Existing Flow video mediaId (provide either media_id or video).",
                    "maxLength": 2048,
                },
                "video": {
                    "type": "string",
                    "description": "Source video HTTPS URL or base64 data URI.",
                },
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 5,
                    "description": "Optional reference images (HTTPS URLs, ref://<sha256> handles, or data URIs).",
                },
                "reference_media_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 5,
                    "description": "Optional existing Flow reference image mediaIds.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Output video aspect ratio (default 16:9).",
                    "default": "16:9",
                    "maxLength": 64,
                },
                "resolution": {
                    "type": "string",
                    "description": "Output video resolution (default 720p).",
                    "enum": ["360p", "720p"],
                    "default": "720p",
                },
                "mode": {
                    "type": "string",
                    "description": "Optional edit mode (standard or entry).",
                    "enum": ["standard", "entry"],
                },
                "model_key": {
                    "type": "string",
                    "description": "Optional explicit Flow video edit model key override.",
                    "maxLength": 256,
                },
                "trim_start_seconds": {
                    "type": "number",
                    "description": "Optional trim start offset in seconds (>= 0).",
                    "minimum": 0.0,
                },
                "trim_end_seconds": {
                    "type": "number",
                    "description": "Optional trim end offset in seconds (> trim_start_seconds).",
                    "minimum": 0.0,
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Optional caller-generated key (e.g. UUIDv4) to deduplicate retries safely.",
                    "maxLength": 128,
                },
            },
            "required": ["prompt"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mediaId": {"type": ["string", "null"]},
                "sourceMediaId": {"type": "string"},
                "modelKey": {"type": "string"},
                "aspectRatio": {"type": "string"},
                "resolution": {"type": "string"},
                "url": {"type": ["string", "null"]},
            },
        },
    },
]

_MCP_TOOLS: List[Dict[str, Any]] = [_canonicalize_schema_obj(t) for t in _RAW_MCP_TOOLS]
_MCP_TOOLS_LEGACY_2025_03: List[Dict[str, Any]] = [
    _canonicalize_schema_obj({k: v for k, v in t.items() if k != "outputSchema"})
    for t in _MCP_TOOLS
]
_MCP_TOOLS_BY_NAME: Dict[str, Dict[str, Any]] = {t["name"]: t for t in _MCP_TOOLS}


class _IdempotentRequestProxy:
    """Thin request wrapper injecting an Idempotency-Key header for MCP tool calls."""

    def __init__(self, raw_request: Request, idempotency_key: str):
        self._raw = raw_request
        merged = dict(getattr(raw_request, "headers", {}) or {})
        merged["idempotency-key"] = idempotency_key
        self.headers = merged

    def __getattr__(self, item: str) -> Any:
        return getattr(self._raw, item)


def _strip_layer_raw_noise(payload: Any) -> Any:
    """Drop opaque upstream 'raw' RPC arrays from decompose_layers outputs for MCP hygiene."""
    if not isinstance(payload, dict):
        return payload
    layers = payload.get("layers")
    if not isinstance(layers, list):
        return payload
    cleaned_layers = []
    for layer in layers:
        if isinstance(layer, dict) and "raw" in layer:
            cleaned_layers.append({k: v for k, v in layer.items() if k != "raw"})
        else:
            cleaned_layers.append(layer)
    return {**payload, "layers": cleaned_layers}


def _strip_internal_mcp_fields(payload: Any) -> Any:
    """Drop internal backend RPC identifiers (e.g. frontendRpc) from model-visible MCP payloads."""
    if not isinstance(payload, dict):
        return payload
    if "frontendRpc" not in payload:
        return payload
    return {k: v for k, v in payload.items() if k != "frontendRpc"}


def _suggest_close_names(raw: str, candidates: List[str], *, limit: int = 3) -> List[str]:
    """Return close valid tool or parameter names (including camelCase -> snake_case hints)."""
    if not raw or not candidates:
        return []
    snake = _CAMEL_TO_SNAKE_RE.sub("_", raw).lower()
    matches: List[str] = []
    for probe in (raw, snake):
        if probe in candidates and probe not in matches:
            matches.append(probe)
        for m in difflib.get_close_matches(probe, candidates, n=limit, cutoff=0.55):
            if m not in matches:
                matches.append(m)
    return matches[:limit]


def _is_ambiguous_mcp_mutation(tool_name: str, arguments: Dict[str, Any]) -> bool:
    """True when a timeout leaves a non-idempotent mutation's side-effect state ambiguous (C29)."""
    tool = _MCP_TOOLS_BY_NAME.get(tool_name)
    if not tool:
        return False
    annotations = tool.get("annotations") or {}
    if bool(annotations.get("readOnlyHint", False)) or bool(annotations.get("idempotentHint", False)):
        return False
    return not bool(str(arguments.get("idempotency_key") or "").strip())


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
            "supportedProtocolVersions": list(_MCP_SUPPORTED_PROTOCOL_VERSIONS),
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


def _mcp_jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _canonical_json_response(content: Any, *, status_code: int = 200) -> Response:
    """Return deterministic, RFC 8259 compliant, key-sorted compact JSON (C35)."""
    body = json.dumps(
        content,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return Response(content=body, status_code=status_code, media_type="application/json")


def _matches_schema_type(val: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_matches_schema_type(val, t) for t in expected)
    if expected == "null":
        return val is None
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        )
    if expected == "string":
        return isinstance(val, str)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return True


def _matches_output_schema(payload: Any, schema: Optional[Dict[str, Any]]) -> bool:
    """Lightweight runtime self-check so structuredContent never violates outputSchema."""
    if not isinstance(schema, dict):
        return True
    expected_type = schema.get("type")
    if expected_type is not None and not _matches_schema_type(payload, expected_type):
        return False
    if "enum" in schema and isinstance(schema["enum"], list) and payload not in schema["enum"]:
        return False
    if isinstance(payload, dict):
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for req_k in schema.get("required") or []:
            if req_k not in payload:
                return False
        for k, v in payload.items():
            if k in props and isinstance(props[k], dict):
                if not _matches_output_schema(v, props[k]):
                    return False
    elif isinstance(payload, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for item in payload:
                if not _matches_output_schema(item, items_schema):
                    return False
    return True


def _mcp_tool_content(
    payload: Any,
    *,
    is_error: bool = False,
    include_structured: bool = True,
    output_schema: Optional[Dict[str, Any]] = None,
    tool_name: Optional[str] = None,
) -> Dict[str, Any]:
    text = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )
    out: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        out["isError"] = True
    elif include_structured and isinstance(payload, dict):
        if _matches_output_schema(payload, output_schema):
            out["structuredContent"] = payload
        else:
            debug_logger.log_warning(
                f"[MCP] Omitting structuredContent for '{tool_name or 'unknown'}': payload did not match outputSchema"
            )
    return out


def _mcp_tool_error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    fixable: Optional[bool] = None,
    retry_hint: str = "",
    details: Optional[Dict[str, Any]] = None,
    outcome: Optional[str] = None,
) -> Dict[str, Any]:
    err: Dict[str, Any] = {
        "code": str(code),
        "message": _sanitize_error_message(message),
        "retryable": bool(retryable),
    }
    if fixable is not None:
        err["fixable"] = bool(fixable)
    if outcome:
        err["outcome"] = str(outcome)
    if retry_hint:
        err["retry_hint"] = _sanitize_error_message(retry_hint)
    if details:
        err["details"] = details
    return _mcp_tool_content({"success": False, "error": err}, is_error=True)


def _mcp_error_from_status(
    status: int,
    message: str,
    *,
    details: Optional[Dict[str, Any]] = None,
    ambiguous_mutation: bool = False,
) -> Dict[str, Any]:
    safe_msg = _sanitize_error_message(message)
    if status in (400, 410, 413, 422):
        hint = "Fix the invalid or unsupported parameter values and retry."
        if status == 410:
            hint = "Call list_models to choose an active, non-deprecated model ID."
        elif status == 413:
            hint = "Reduce image size or upload a smaller asset before retrying."
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            safe_msg,
            retryable=False,
            fixable=True,
            retry_hint=hint,
            details=details,
        )
    if status in (401, 403):
        return _mcp_tool_error(
            "AUTH_SCOPE_DENIED",
            safe_msg,
            retryable=False,
            fixable=False,
            retry_hint="Check API key permissions or Flow account credentials.",
            details=details,
        )
    if status == 404:
        return _mcp_tool_error(
            "NOT_FOUND",
            safe_msg,
            retryable=False,
            fixable=True,
            retry_hint="Verify the requested resource ID exists before retrying.",
            details=details,
        )
    if status == 408 or status == 504:
        if ambiguous_mutation:
            merged_details = {**(details or {}), "outcome": "ambiguous"}
            return _mcp_tool_error(
                "UPSTREAM_TIMEOUT",
                safe_msg,
                retryable=False,
                outcome="ambiguous",
                retry_hint="Upstream timed out after the mutation may have been submitted; verify whether the asset was created or retry with a caller-generated idempotency_key.",
                details=merged_details,
            )
        return _mcp_tool_error(
            "UPSTREAM_TIMEOUT",
            safe_msg,
            retryable=True,
            retry_hint="Upstream request timed out; retry after a short backoff (use idempotency_key for mutations).",
            details=details,
        )
    if status == 409:
        return _mcp_tool_error(
            "CONFLICT",
            safe_msg,
            retryable=False,
            fixable=True,
            retry_hint="Use a fresh idempotency_key for a different payload, or resend the original payload.",
            details=details,
        )
    if status == 429:
        return _mcp_tool_error(
            "RATE_LIMITED",
            safe_msg,
            retryable=True,
            retry_hint="Wait briefly and retry, or inspect queue/usage via get_usage.",
            details=details,
        )
    if status in (502, 503):
        return _mcp_tool_error(
            "UPSTREAM_UNAVAILABLE",
            safe_msg,
            retryable=True,
            retry_hint="Upstream service or token pool is temporarily unavailable; check get_capabilities and retry shortly.",
            details=details,
        )
    return _mcp_tool_error(
        "INTERNAL_ERROR",
        safe_msg,
        retryable=(status >= 500),
        details=details,
    )


def _mcp_error_from_http_exception(
    exc: HTTPException,
    *,
    ambiguous_mutation: bool = False,
) -> Dict[str, Any]:
    status = int(getattr(exc, "status_code", 500) or 500)
    detail = exc.detail
    if isinstance(detail, dict):
        err_obj = detail.get("error") if isinstance(detail.get("error"), dict) else detail
        message = str(err_obj.get("message") or json.dumps(detail, sort_keys=True, ensure_ascii=False))
    elif isinstance(detail, str):
        message = detail
    else:
        message = json.dumps(detail, sort_keys=True, ensure_ascii=False)
    return _mcp_error_from_status(
        status,
        message,
        ambiguous_mutation=ambiguous_mutation,
    )


def _validate_identifier_string(key: str, val: str, *, allow_url: bool = False) -> Optional[Dict[str, Any]]:
    """Reject control/bidi chars, CRLF, leading '-' flag smuggling (C42), and path traversal."""
    if _IDENTIFIER_CONTROL_OR_BIDI_RE.search(val):
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Argument '{key}' contains forbidden control or bidi characters.",
            retryable=False,
            fixable=True,
            retry_hint=f"Remove control, newline, or invisible characters from '{key}'.",
        )
    stripped = val.strip()
    if not stripped:
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Argument '{key}' must be a non-empty string when provided.",
            retryable=False,
            fixable=True,
            retry_hint=f"Omit '{key}' or provide a valid non-empty value.",
        )
    is_http_url = allow_url and stripped.lower().startswith(("http://", "https://"))
    if stripped.startswith("-"):
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Argument '{key}' cannot start with '-'.",
            retryable=False,
            fixable=True,
            retry_hint=f"Pass a valid identifier value for '{key}' without a leading '-'.",
        )
    if not is_http_url and (".." in stripped or "\\" in stripped):
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Argument '{key}' contains forbidden path traversal characters.",
            retryable=False,
            fixable=True,
            retry_hint=f"Pass a plain identifier without '..' or backslashes for '{key}'.",
        )
    return None


def _validate_media_source_string(key: str, val: str) -> Optional[Dict[str, Any]]:
    """Validate media URI/handle/base64 strings before any loader executes (SSRF & traversal guard)."""
    if "\x00" in val:
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Argument '{key}' contains a forbidden NUL byte.",
            retryable=False,
            fixable=True,
            retry_hint=f"Provide a valid HTTPS URL, ref://<sha256> handle, or base64 data URI for '{key}'.",
        )
    if len(val) > _MAX_MEDIA_STRING_CHARS:
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Argument '{key}' exceeds the maximum allowed payload size.",
            retryable=False,
            fixable=True,
            retry_hint="Upload a smaller asset (<= 32MB) or pass an HTTPS URL / ref://<sha256> handle.",
        )
    stripped = val.strip()
    if not stripped:
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Argument '{key}' must be a non-empty string.",
            retryable=False,
            fixable=True,
            retry_hint=f"Provide an HTTPS URL, ref://<sha256> handle, or base64 data URI for '{key}'.",
        )
    scheme_match = _DISALLOWED_URI_SCHEME_RE.match(stripped)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        if scheme not in _ALLOWED_MEDIA_URI_SCHEMES:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Unsupported URI scheme '{_sanitize_error_fragment(scheme, 24)}:' in '{key}'.",
                retryable=False,
                fixable=True,
                retry_hint="Use an https:// URL, ref://<sha256> handle, data: URI, or raw base64 payload.",
            )
        if scheme == "ref" and not _REF_HANDLE_RE.match(stripped):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Malformed ref:// handle in '{key}'.",
                retryable=False,
                fixable=True,
                retry_hint="Pass a valid ref://<64-hex-sha256> handle returned by upload_media.",
            )
    elif "/tmp/" in stripped and (".." in stripped or "\\" in stripped):
        return _mcp_tool_error(
            "VALIDATION_ERROR",
            f"Invalid cached media path in '{key}'.",
            retryable=False,
            fixable=True,
            retry_hint="Pass an HTTPS URL, ref://<sha256> handle, or base64 data URI.",
        )
    return None


def _validate_mcp_tool_arguments(
    tool_name: str,
    arguments: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Enforce closed-object schema (C06), nullability (C04), array items, finite numbers, bounds, and security guards."""
    tool = _MCP_TOOLS_BY_NAME.get(tool_name)
    if tool is None:
        return None
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    sorted_props = sorted(props)
    allowed_list = ", ".join(sorted_props) or "(none)"

    if schema.get("additionalProperties") is False:
        extra_keys = sorted(k for k in arguments if k not in props)
        if extra_keys:
            safe_extras = [_sanitize_error_fragment(k) for k in extra_keys[:8]]
            suggestions: List[str] = []
            for ek in extra_keys[:3]:
                for cand in _suggest_close_names(ek, sorted_props, limit=2):
                    if cand not in suggestions:
                        suggestions.append(cand)
            hint_prefix = (
                f"Did you mean: {', '.join(suggestions)}? "
                if suggestions
                else ""
            )
            details: Dict[str, Any] = {
                "unknown_keys": safe_extras,
                "allowed_keys": sorted_props,
            }
            if suggestions:
                details["did_you_mean"] = suggestions
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Unknown argument(s) for '{tool_name}': {', '.join(safe_extras)}.",
                retryable=False,
                fixable=True,
                retry_hint=f"{hint_prefix}Remove unknown arguments. Allowed parameters for {tool_name}: {allowed_list}.",
                details=details,
            )

    for req_key in schema.get("required") or []:
        if req_key not in arguments or arguments[req_key] is None:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Missing required argument '{req_key}' for '{tool_name}'.",
                retryable=False,
                fixable=True,
                retry_hint=f"Provide '{req_key}' and retry.",
            )
        prop_schema = props.get(req_key) or {}
        if prop_schema.get("type") == "string":
            if not isinstance(arguments[req_key], str) or not arguments[req_key].strip():
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{req_key}' for '{tool_name}' must be a non-empty string.",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Provide a non-empty string for '{req_key}'.",
                )

    for key, val in arguments.items():
        if key not in props:
            continue
        ps = props[key]
        expected = ps.get("type")
        allows_null = expected == "null" or (isinstance(expected, list) and "null" in expected)
        if val is None:
            if not allows_null:
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' cannot be null.",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Omit '{key}' to use its default, or pass a valid {expected} value.",
                )
            continue

        if expected is not None and not _matches_schema_type(val, expected):
            if expected == "number" and isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isfinite(float(val)):
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' must be a finite number (NaN/Infinity not allowed).",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Pass a finite numeric value for '{key}'.",
                )
            type_desc = " or ".join(expected) if isinstance(expected, list) else str(expected)
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Argument '{key}' must be of type {type_desc}.",
                retryable=False,
                fixable=True,
                retry_hint=f"Pass a valid {type_desc} value for '{key}'.",
            )

        if isinstance(val, str):
            if "\x00" in val:
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' contains a forbidden NUL byte.",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Remove NUL bytes from '{key}' and retry.",
                )
            min_len = ps.get("minLength")
            if min_len is not None and len(val.strip()) < int(min_len):
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' must have length >= {min_len}.",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Provide a non-empty value for '{key}'.",
                )
            max_len = ps.get("maxLength")
            if max_len is not None and len(val) > int(max_len):
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' exceeds maximum length of {max_len} characters.",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Shorten '{key}' to at most {max_len} characters.",
                )

        if expected == "array" or (isinstance(expected, list) and "array" in expected and isinstance(val, list)):
            min_items = ps.get("minItems")
            if min_items is not None and len(val) < int(min_items):
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' must contain at least {min_items} item(s).",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Provide at least {min_items} item(s) in '{key}'.",
                )
            max_items = ps.get("maxItems")
            if max_items is not None and len(val) > int(max_items):
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' cannot contain more than {max_items} item(s).",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Pass at most {max_items} item(s) in '{key}'.",
                )
            items_schema = ps.get("items")
            if isinstance(items_schema, dict):
                item_type = items_schema.get("type")
                for idx, item in enumerate(val):
                    if item_type is not None and not _matches_schema_type(item, item_type):
                        return _mcp_tool_error(
                            "VALIDATION_ERROR",
                            f"Element {idx} of '{key}' must be of type {item_type}.",
                            retryable=False,
                            fixable=True,
                            retry_hint=f"Ensure every item in '{key}' is a valid {item_type}.",
                        )
                    if item_type == "string":
                        if not str(item).strip():
                            return _mcp_tool_error(
                                "VALIDATION_ERROR",
                                f"Element {idx} of '{key}' must be a non-empty string.",
                                retryable=False,
                                fixable=True,
                                retry_hint=f"Remove empty strings from '{key}'.",
                            )
                        if key in _MEDIA_SOURCE_FIELDS:
                            media_err = _validate_media_source_string(f"{key}[{idx}]", str(item))
                            if media_err is not None:
                                return media_err
                        elif key in _MEDIA_ID_FIELDS:
                            id_err = _validate_identifier_string(
                                f"{key}[{idx}]", str(item), allow_url=True
                            )
                            if id_err is not None:
                                return id_err

        allowed_enum = ps.get("enum")
        if allowed_enum is not None and val not in allowed_enum:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Invalid value '{_sanitize_error_fragment(val)}' for '{key}'.",
                retryable=False,
                fixable=True,
                retry_hint=f"Allowed values for '{key}': {', '.join(map(str, allowed_enum))}.",
            )

        if isinstance(val, str):
            if key in _STRICT_IDENTIFIER_FIELDS:
                id_err = _validate_identifier_string(key, val, allow_url=False)
                if id_err is not None:
                    return id_err
            elif key in _MEDIA_ID_FIELDS:
                id_err = _validate_identifier_string(key, val, allow_url=True)
                if id_err is not None:
                    return id_err
            elif key in _MEDIA_SOURCE_FIELDS:
                media_err = _validate_media_source_string(key, val)
                if media_err is not None:
                    return media_err

        if isinstance(val, (int, float)) and not isinstance(val, bool):
            minimum = ps.get("minimum")
            maximum = ps.get("maximum")
            if minimum is not None and val < minimum:
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' ({val}) is below minimum {minimum}.",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Use a value >= {minimum} for '{key}'.",
                )
            if maximum is not None and val > maximum:
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Argument '{key}' ({val}) exceeds maximum {maximum}.",
                    retryable=False,
                    fixable=True,
                    retry_hint=f"Use a value <= {maximum} for '{key}'.",
                )

    # Cross-field Layer-4 invariants checked before any side effects or upstream fetches.
    if tool_name in _IMAGE_OR_MEDIA_ID_TOOLS:
        has_media_id = bool(str(arguments.get("media_id") or "").strip())
        has_image = bool(str(arguments.get("image") or "").strip())
        if not has_media_id and not has_image:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Either 'media_id' or 'image' must be provided for {tool_name}.",
                retryable=False,
                fixable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )

    if tool_name == "crop_image":
        top = 0.0 if arguments.get("top") is None else float(arguments["top"])
        left = 0.0 if arguments.get("left") is None else float(arguments["left"])
        bottom = 1.0 if arguments.get("bottom") is None else float(arguments["bottom"])
        right = 1.0 if arguments.get("right") is None else float(arguments["right"])
        if not (0.0 <= top < bottom <= 1.0 and 0.0 <= left < right <= 1.0):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Invalid crop bounds: top={top}, left={left}, bottom={bottom}, right={right}.",
                retryable=False,
                fixable=True,
                retry_hint="Ensure 0 <= top < bottom <= 1 and 0 <= left < right <= 1.",
            )

    if tool_name == "edit_video":
        has_media_id = bool(str(arguments.get("media_id") or "").strip())
        has_video = bool(str(arguments.get("video") or "").strip())
        if not has_media_id and not has_video:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'video' must be provided for edit_video.",
                retryable=False,
                fixable=True,
                retry_hint="Pass an existing Flow video media_id or a video URL / base64 data URI.",
            )
        t_start = arguments.get("trim_start_seconds")
        t_end = arguments.get("trim_end_seconds")
        if t_start is not None and t_end is not None and float(t_end) <= float(t_start):
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"trim_end_seconds ({t_end}) must be greater than trim_start_seconds ({t_start}).",
                retryable=False,
                fixable=True,
                retry_hint="Set trim_end_seconds > trim_start_seconds and retry.",
            )
        ref_count = len(arguments.get("images") or []) + len(
            arguments.get("reference_media_ids") or []
        )
        if ref_count > 5:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"edit_video supports at most 5 combined reference images (got {ref_count}).",
                retryable=False,
                fixable=True,
                retry_hint="Keep len(images) + len(reference_media_ids) <= 5.",
            )
    return None


async def _run_mcp_with_optional_idempotency(
    scope: str,
    arguments: Dict[str, Any],
    raw_request: Request,
    executor,
) -> Tuple[int, Dict[str, Any]]:
    """Run an MCP mutation through Flow2API's SQLite-backed idempotency layer when idempotency_key is supplied."""
    idem_key = str(arguments.get("idempotency_key") or "").strip()
    if not idem_key:
        status, body = await executor()
        return status, body

    proxy_req = _IdempotentRequestProxy(raw_request, idem_key)
    payload_for_hash = {k: v for k, v in arguments.items() if k != "idempotency_key"}

    async def _wrapped() -> JSONResponse:
        status, body = await executor()
        return JSONResponse(status_code=status, content=body)

    resp = await _routes._run_with_idempotency(
        scope,
        proxy_req,
        _wrapped,
        request_payload=payload_for_hash,
    )
    body = json.loads(resp.body.decode("utf-8"))
    return resp.status_code, body


def _wrap_openai_image_resp_for_mcp(
    status_code: int,
    body: Any,
    *,
    include_structured: bool,
    output_schema: Optional[Dict[str, Any]],
    tool_name: str,
    ambiguous_mutation: bool = False,
) -> Dict[str, Any]:
    if status_code == 200 and isinstance(body, dict):
        return _mcp_tool_content(
            body,
            include_structured=include_structured,
            output_schema=output_schema,
            tool_name=tool_name,
        )
    msg = "Image generation failed"
    details: Optional[Dict[str, Any]] = None
    if isinstance(body, dict):
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else body
        if err_obj.get("message"):
            msg = str(err_obj["message"])
        if err_obj.get("retry_after_seconds") is not None:
            details = {"retry_after_seconds": err_obj["retry_after_seconds"]}
    return _mcp_error_from_status(
        status_code,
        msg,
        details=details,
        ambiguous_mutation=ambiguous_mutation,
    )


async def _dispatch_mcp_tool(
    name: str,
    arguments: Dict[str, Any],
    raw_request: Request,
    *,
    protocol_version: str = _MCP_PROTOCOL_VERSION,
) -> Dict[str, Any]:
    if name not in _MCP_TOOLS_BY_NAME:
        raise KeyError(name)

    validation_err = _validate_mcp_tool_arguments(name, arguments)
    if validation_err is not None:
        return validation_err

    include_structured = protocol_version in _MCP_STRUCTURED_OUTPUT_VERSIONS
    out_schema = _MCP_TOOLS_BY_NAME[name].get("outputSchema")
    ambiguous_mutation = _is_ambiguous_mcp_mutation(name, arguments)

    def _ok(payload: Any) -> Dict[str, Any]:
        return _mcp_tool_content(
            payload,
            include_structured=include_structured,
            output_schema=out_schema,
            tool_name=name,
        )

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
        return _ok({"models": models_out, "count": len(models_out)})

    if name == "get_capabilities":
        return _ok(await _build_flow_capabilities_snapshot())

    if name == "get_usage":
        res = await _routes.get_usage_summary(
            refresh=bool(arguments.get("refresh", False)),
            api_key="mcp",
        )
        return _ok(res)

    if name == "segment_image":
        media_id = str(arguments.get("media_id") or "").strip() or None
        image = str(arguments.get("image") or "").strip() or None
        if not media_id and not image:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'image' must be provided for segment_image.",
                retryable=False,
                fixable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )
        req = _routes.FlowMediaToolRequest(
            mediaId=media_id,
            image=image,
            aspectRatio=arguments.get("aspect_ratio"),
            include_crops=bool(arguments.get("include_crops", False)),
        )
        res = await _routes.flow_segment_image(
            req, http_request=raw_request, api_key="mcp"
        )
        return _ok(res)

    if name == "crop_image":
        media_id = str(arguments.get("media_id") or "").strip() or None
        image = str(arguments.get("image") or "").strip() or None
        if not media_id and not image:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'image' must be provided for crop_image.",
                retryable=False,
                fixable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )
        top = 0.0 if arguments.get("top") is None else float(arguments["top"])
        left = 0.0 if arguments.get("left") is None else float(arguments["left"])
        bottom = 1.0 if arguments.get("bottom") is None else float(arguments["bottom"])
        right = 1.0 if arguments.get("right") is None else float(arguments["right"])
        req = _routes.FlowCropRequest(
            mediaId=media_id,
            image=image,
            top=top,
            left=left,
            bottom=bottom,
            right=right,
            aspectRatio=arguments.get("aspect_ratio"),
        )
        res = await _routes.flow_crop_image(
            req, http_request=raw_request, api_key="mcp"
        )
        return _ok(res)

    if name == "decompose_layers":
        media_id = str(arguments.get("media_id") or "").strip() or None
        image = str(arguments.get("image") or "").strip() or None
        if not media_id and not image:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'image' must be provided for decompose_layers.",
                retryable=False,
                fixable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )

        async def _exec_decompose() -> Tuple[int, Dict[str, Any]]:
            req = _routes.FlowMediaToolRequest(
                mediaId=media_id,
                image=image,
                prompt=arguments.get("prompt"),
                aspectRatio=arguments.get("aspect_ratio"),
                download_local=bool(arguments.get("download_local", False)),
            )
            res = await _routes.flow_decompose_image_layers(
                req, http_request=raw_request, api_key="mcp"
            )
            return 200, _strip_layer_raw_noise(res)

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:decompose_layers", arguments, raw_request, _exec_decompose
        )
        if status != 200:
            return _mcp_error_from_status(
                status,
                str((body.get("error") or {}).get("message") if isinstance(body, dict) else body),
                ambiguous_mutation=ambiguous_mutation,
            )
        return _ok(body)

    if name == "generate_svg":
        prompt = str(arguments.get("prompt") or "").strip()

        async def _exec_svg() -> Tuple[int, Dict[str, Any]]:
            req = _routes.FlowSvgGenerateRequest(
                prompt=prompt,
                aspectRatio=arguments.get("aspect_ratio"),
                mediaId=str(arguments.get("media_id") or "").strip() or None,
                image=str(arguments.get("image") or "").strip() or None,
                referenceMediaIds=arguments.get("reference_media_ids"),
                embed=bool(arguments.get("embed", False)),
                download_local=bool(arguments.get("download_local", False)),
            )
            res = await _routes.flow_generate_svg(
                req, http_request=raw_request, api_key="mcp"
            )
            return 200, res

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:generate_svg", arguments, raw_request, _exec_svg
        )
        if status != 200:
            return _mcp_error_from_status(
                status,
                str((body.get("error") or {}).get("message") if isinstance(body, dict) else body),
                ambiguous_mutation=ambiguous_mutation,
            )
        return _ok(body)

    if name == "generate_image":
        prompt = str(arguments.get("prompt") or "").strip()

        async def _exec_gen_img() -> Tuple[int, Dict[str, Any]]:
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
            return resp.status_code, json.loads(resp.body.decode("utf-8"))

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:generate_image", arguments, raw_request, _exec_gen_img
        )
        return _wrap_openai_image_resp_for_mcp(
            status,
            body,
            include_structured=include_structured,
            output_schema=out_schema,
            tool_name=name,
            ambiguous_mutation=ambiguous_mutation,
        )

    if name == "edit_image":
        prompt = str(arguments.get("prompt") or "").strip()
        raw_images = arguments.get("images") or []
        loader = getattr(_routes, "_load_flow_tool_image_bytes", None) or _routes._load_image_bytes_from_uri
        decoded_images: List[bytes] = []
        for ref in raw_images:
            img_bytes = await loader(str(ref))
            if img_bytes:
                decoded_images.append(img_bytes)
        if not decoded_images:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Failed to load any reference images from 'images'.",
                retryable=False,
                fixable=True,
                retry_hint="Verify each entry is a reachable HTTPS URL, valid ref://<sha256>, or base64 data URI.",
            )

        async def _exec_edit_img() -> Tuple[int, Dict[str, Any]]:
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
            return resp.status_code, json.loads(resp.body.decode("utf-8"))

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:edit_image", arguments, raw_request, _exec_edit_img
        )
        return _wrap_openai_image_resp_for_mcp(
            status,
            body,
            include_structured=include_structured,
            output_schema=out_schema,
            tool_name=name,
            ambiguous_mutation=ambiguous_mutation,
        )

    if name == "generate_video":
        drain_err = _routes._check_generation_drain()
        if drain_err is not None:
            return _mcp_tool_error(
                "UPSTREAM_UNAVAILABLE",
                str(drain_err),
                retryable=True,
                retry_hint=f"Server is draining; retry after ~{drain_err.retry_after_seconds}s.",
                details={
                    "reason": "server_draining",
                    "retry_after_seconds": drain_err.retry_after_seconds,
                },
            )
        prompt = str(arguments.get("prompt") or "").strip()
        raw_model = str(arguments.get("model") or "omni-1.2-flash").strip()
        raw_seconds = arguments.get("seconds")
        seconds_str = str(raw_seconds).strip() if raw_seconds is not None else None
        resolved_model = _routes._resolve_openai_video_job_model(
            raw_model,
            size=arguments.get("size"),
            seconds=seconds_str,
        )
        deprecated_msg = _routes._get_deprecated_model_error(
            resolved_model
        ) or _routes._get_deprecated_model_error(raw_model)
        if deprecated_msg:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                deprecated_msg,
                retryable=False,
                fixable=True,
                retry_hint="Call list_models(type='video') to choose an active video model.",
                details={"reason": "model_deprecated"},
            )
        model_cfg = MODEL_CONFIG.get(resolved_model)
        if not model_cfg or model_cfg.get("type") != "video":
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                f"Unsupported video model: {_sanitize_error_fragment(raw_model)}",
                retryable=False,
                fixable=True,
                retry_hint="Call list_models(type='video') to list valid video model IDs.",
            )
        raw_images = arguments.get("images") or []
        decoded_video_images: List[bytes] = []
        if raw_images:
            loader = getattr(_routes, "_load_flow_tool_image_bytes", None) or _routes._load_image_bytes_from_uri
            for ref in raw_images:
                img_bytes = await loader(str(ref))
                if img_bytes:
                    decoded_video_images.append(img_bytes)
            if not decoded_video_images:
                return _mcp_tool_error(
                    "VALIDATION_ERROR",
                    "Failed to load any reference images from 'images'.",
                    retryable=False,
                    fixable=True,
                    retry_hint="Verify each entry is a reachable HTTPS URL, valid ref://<sha256>, or base64 data URI.",
                )

        validate_img_count = getattr(_routes, "_validate_openai_video_image_count", None)
        if callable(validate_img_count):
            validate_img_count(resolved_model, model_cfg, len(decoded_video_images))

        aspect_override = None
        extract_aspect = getattr(_routes, "_extract_openai_video_aspect_ratio_override", None)
        if callable(extract_aspect):
            aspect_override = extract_aspect(
                arguments.get("size"), arguments.get("aspect_ratio")
            )
        video_count = max(1, min(int(arguments.get("n") or 1), 4))
        video_seed = arguments.get("seed")
        video_project_id = str(arguments.get("project_id") or "").strip() or None
        video_project_name = str(arguments.get("project_name") or "").strip() or None

        async def _exec_gen_vid() -> Tuple[int, Dict[str, Any]]:
            handler = _routes._ensure_generation_handler()
            db = getattr(handler, "db", None) or getattr(handler.token_manager, "db", None)
            if db is None:
                return 503, {"error": {"message": "Database unavailable."}}
            active_tokens = (
                await db.get_active_tokens() if hasattr(db, "get_active_tokens") else []
            )
            owner_token_id = (
                int(active_tokens[0].id)
                if active_tokens and getattr(active_tokens[0], "id", None) is not None
                else None
            )
            if owner_token_id is None:
                return 503, {"error": {"message": "No active Flow token available."}}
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
            run_kwargs: Dict[str, Any] = {
                "video_id": video_id,
                "model": resolved_model,
                "requested_model": raw_model,
                "prompt": prompt,
                "images": decoded_video_images,
                "base_url_override": _routes._get_request_base_url(raw_request),
                "count": video_count,
            }
            if aspect_override is not None:
                run_kwargs["aspect_ratio_override"] = aspect_override
            if video_seed is not None:
                run_kwargs["seed"] = int(video_seed)
            if video_project_id is not None:
                run_kwargs["project_id_override"] = video_project_id
            if video_project_name is not None:
                run_kwargs["project_name_override"] = video_project_name
            bg = asyncio.create_task(_routes._run_openai_video_job(**run_kwargs))
            _routes._ACTIVE_VIDEO_JOBS[video_id] = bg
            return 200, _routes._serialize_openai_video_job(task)

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:generate_video", arguments, raw_request, _exec_gen_vid
        )
        if status != 200:
            return _mcp_error_from_status(
                status,
                str((body.get("error") or {}).get("message") if isinstance(body, dict) else body),
                ambiguous_mutation=ambiguous_mutation,
            )
        return _ok(body)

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
                f"Video job '{_sanitize_error_fragment(video_id)}' not found.",
                retryable=False,
                fixable=True,
                retry_hint="Check the 'id' field returned by generate_video.",
            )
        return _ok(_routes._serialize_openai_video_job(task))

    if name == "upload_media":
        loader = getattr(_routes, "_load_flow_tool_image_bytes", None) or _routes._load_image_bytes_from_uri
        raw_bytes = await loader(str(arguments["image"]))
        res = await _routes._store_media_ref_bytes(raw_bytes)
        return _ok(res)

    if name == "upsample_image":
        media_id = str(arguments.get("media_id") or "").strip() or None
        image = str(arguments.get("image") or "").strip() or None
        if not media_id and not image:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'image' must be provided for upsample_image.",
                retryable=False,
                fixable=True,
                retry_hint="Pass an existing Flow media_id or an image URL / ref://<sha256> / data URI.",
            )

        async def _exec_upsample_img() -> Tuple[int, Dict[str, Any]]:
            req = _routes.FlowUpsampleRequest(
                mediaId=media_id,
                image=image,
                resolution=str(arguments.get("resolution") or "2k"),
                aspectRatio=arguments.get("aspect_ratio"),
            )
            res = await _routes.flow_upsample_image(req, api_key="mcp")
            return 200, res

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:upsample_image", arguments, raw_request, _exec_upsample_img
        )
        if status != 200:
            return _mcp_error_from_status(
                status,
                str((body.get("error") or {}).get("message") if isinstance(body, dict) else body),
                ambiguous_mutation=ambiguous_mutation,
            )
        return _ok(body)

    if name == "upsample_video":
        media_id = str(arguments.get("media_id") or "").strip()

        async def _exec_upsample_vid() -> Tuple[int, Dict[str, Any]]:
            req = _routes.FlowVideoUpsampleRequest(
                mediaId=media_id,
                resolution=str(arguments.get("resolution") or "720p"),
                aspectRatio=str(arguments.get("aspect_ratio") or "16:9"),
                modelKey=arguments.get("model_key"),
            )
            res = await _routes.flow_upsample_video(req, api_key="mcp")
            return 200, _strip_internal_mcp_fields(res)

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:upsample_video", arguments, raw_request, _exec_upsample_vid
        )
        if status != 200:
            return _mcp_error_from_status(
                status,
                str((body.get("error") or {}).get("message") if isinstance(body, dict) else body),
                ambiguous_mutation=ambiguous_mutation,
            )
        return _ok(body)

    if name == "edit_video":
        media_id = str(arguments.get("media_id") or "").strip() or None
        video = str(arguments.get("video") or "").strip() or None
        if not media_id and not video:
            return _mcp_tool_error(
                "VALIDATION_ERROR",
                "Either 'media_id' or 'video' must be provided for edit_video.",
                retryable=False,
                fixable=True,
                retry_hint="Pass an existing Flow video media_id or a video URL / base64 data URI.",
            )

        async def _exec_edit_vid() -> Tuple[int, Dict[str, Any]]:
            req = _routes.FlowVideoEditRequest(
                prompt=str(arguments["prompt"]).strip(),
                mediaId=media_id,
                video=video,
                images=arguments.get("images"),
                referenceMediaIds=arguments.get("reference_media_ids"),
                aspectRatio=str(arguments.get("aspect_ratio") or "16:9"),
                resolution=str(arguments.get("resolution") or "720p"),
                mode=arguments.get("mode"),
                modelKey=arguments.get("model_key"),
                trimStartSeconds=arguments.get("trim_start_seconds"),
                trimEndSeconds=arguments.get("trim_end_seconds"),
            )
            res = await _routes.flow_edit_video(req, api_key="mcp")
            return 200, _strip_internal_mcp_fields(res)

        status, body = await _run_mcp_with_optional_idempotency(
            "mcp:edit_video", arguments, raw_request, _exec_edit_vid
        )
        if status != 200:
            return _mcp_error_from_status(
                status,
                str((body.get("error") or {}).get("message") if isinstance(body, dict) else body),
                ambiguous_mutation=ambiguous_mutation,
            )
        return _ok(body)

    raise KeyError(name)


_MCP_RESOURCES: List[Dict[str, Any]] = _canonicalize_schema_obj(
    [
        {
            "uri": "flow2api://models",
            "name": "models",
            "title": "Active Flow2API Models",
            "description": "JSON list of active (non-deprecated) Flow image, video, and media-tool model IDs.",
            "mimeType": "application/json",
        },
        {
            "uri": "flow2api://capabilities",
            "name": "capabilities",
            "title": "Flow2API Server Capabilities",
            "description": "Live Flow2API capability snapshot including supported models, aspect ratios, quality tiers, and active pool health.",
            "mimeType": "application/json",
        },
        {
            "uri": "flow2api://usage",
            "name": "usage",
            "title": "Flow2API Usage & Quota Summary",
            "description": "Cached active account token counts, remaining Flow credits, and generation quota summary.",
            "mimeType": "application/json",
        },
    ]
)
_MCP_RESOURCES_BY_URI: Dict[str, Dict[str, Any]] = {
    item["uri"]: item for item in _MCP_RESOURCES
}

_MCP_PROMPTS: List[Dict[str, Any]] = _canonicalize_schema_obj(
    [
        {
            "name": "image_to_video_pipeline",
            "title": "Image to Video Pipeline",
            "description": "Step-by-step zero-reupload workflow to generate an image, optionally crop or upsample it by media_id, and animate it into a video.",
            "arguments": [
                {
                    "name": "subject",
                    "description": "Scene or subject to generate and animate.",
                    "required": True,
                },
                {
                    "name": "aspect_ratio",
                    "description": "Target aspect ratio such as 16:9, 9:16, or 1:1 (default 16:9).",
                    "required": False,
                },
            ],
        },
        {
            "name": "image_refinement_chain",
            "title": "Generate, Crop, and Upsample Image",
            "description": "Zero-reupload workflow chaining generate_image -> crop_image / edit_image -> upsample_image using Flow media_id.",
            "arguments": [
                {
                    "name": "prompt",
                    "description": "Initial image generation prompt.",
                    "required": True,
                },
                {
                    "name": "resolution",
                    "description": "Target upsample resolution: 2k, 4k, or 8k (default 2k).",
                    "required": False,
                },
            ],
        },
    ]
)
_MCP_PROMPTS_BY_NAME: Dict[str, Dict[str, Any]] = {
    item["name"]: item for item in _MCP_PROMPTS
}


async def _read_mcp_resource(uri: str) -> Dict[str, Any]:
    if uri not in _MCP_RESOURCES_BY_URI:
        raise KeyError(uri)
    if uri == "flow2api://models":
        models_out = [
            {
                "id": mid,
                "type": cfg.get("type"),
                "deprecated": bool(cfg.get("deprecated", False)),
            }
            for mid, cfg in MODEL_CONFIG.items()
            if not cfg.get("deprecated", False)
        ]
        payload: Any = {"models": models_out, "count": len(models_out)}
    elif uri == "flow2api://capabilities":
        payload = await _build_flow_capabilities_snapshot()
    elif uri == "flow2api://usage":
        payload = await _routes.get_usage_summary(refresh=False, api_key="mcp")
    else:
        raise KeyError(uri)
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(payload, ensure_ascii=False, sort_keys=True),
            }
        ]
    }


def _render_mcp_prompt(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if name not in _MCP_PROMPTS_BY_NAME:
        raise KeyError(name)
    if name == "image_to_video_pipeline":
        subject = _sanitize_error_message(arguments.get("subject") or "", 400)
        if not subject:
            raise ValueError("Missing required prompt argument: subject")
        aspect_ratio = _sanitize_error_fragment(arguments.get("aspect_ratio") or "16:9", 16) or "16:9"
        text = (
            f"Create an animated video of: {subject}\n"
            f"1. Call generate_image with aspect_ratio='{aspect_ratio}' and save data[0].media_id and data[0].url.\n"
            f"2. Optionally refine framing with crop_image(media_id=...) or edit_image(images=[url]).\n"
            f"3. Call generate_video with images=[url], aspect_ratio='{aspect_ratio}', and motion prompt; then poll get_video_status(video_id=...) until completed.\n"
            f"4. Optionally call upsample_video(media_id=...) for higher resolution."
        )
        return {
            "description": _MCP_PROMPTS_BY_NAME[name]["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "image_refinement_chain":
        prompt_text = _sanitize_error_message(arguments.get("prompt") or "", 400)
        if not prompt_text:
            raise ValueError("Missing required prompt argument: prompt")
        resolution = _sanitize_error_fragment(arguments.get("resolution") or "2k", 8) or "2k"
        text = (
            f"Generate and refine this image: {prompt_text}\n"
            f"1. Call generate_image and inspect data[0].media_id and data[0].url.\n"
            f"2. Chain crop_image(media_id=...) or decompose_layers(media_id=...) directly without re-uploading bytes.\n"
            f"3. Finish with upsample_image(media_id=..., resolution='{resolution}')."
        )
        return {
            "description": _MCP_PROMPTS_BY_NAME[name]["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    raise KeyError(name)


def _validate_mcp_protocol_envelope(
    method: str,
    params: Dict[str, Any],
    raw_request: Request,
) -> Tuple[Optional[Dict[str, Any]], str, bool]:
    """Validate dual-era MCP protocol versions (<= 2025-11-25 and stateless 2026-07-28).

    Returns (error_payload_or_none, resolved_version, is_stateless_2026).
    """
    hdr = str(raw_request.headers.get("mcp-protocol-version") or "").strip()
    if hdr and hdr not in _MCP_SUPPORTED_PROTOCOL_VERSIONS:
        safe_req = _sanitize_error_fragment(hdr, 64)
        return (
            {
                "code": -32022,
                "message": (
                    f"Unsupported protocol version '{safe_req}'. "
                    f"Supported versions: {', '.join(_MCP_SUPPORTED_PROTOCOL_VERSIONS)}."
                ),
                "data": {
                    "supported": list(_MCP_SUPPORTED_PROTOCOL_VERSIONS),
                    "requested": safe_req,
                },
            },
            _MCP_PROTOCOL_VERSION,
            False,
        )

    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    has_meta_ver = "io.modelcontextprotocol/protocolVersion" in meta
    raw_meta_ver = meta.get("io.modelcontextprotocol/protocolVersion") if has_meta_ver else None
    if has_meta_ver:
        if not isinstance(raw_meta_ver, str) or raw_meta_ver not in _MCP_SUPPORTED_PROTOCOL_VERSIONS:
            safe_req = _sanitize_error_fragment(raw_meta_ver, 64)
            return (
                {
                    "code": -32022,
                    "message": (
                        f"Unsupported protocol version '{safe_req}'. "
                        f"Supported versions: {', '.join(_MCP_SUPPORTED_PROTOCOL_VERSIONS)}."
                    ),
                    "data": {
                        "supported": list(_MCP_SUPPORTED_PROTOCOL_VERSIONS),
                        "requested": safe_req,
                    },
                },
                _MCP_PROTOCOL_VERSION,
                False,
            )

    if hdr and has_meta_ver and isinstance(raw_meta_ver, str) and hdr != raw_meta_ver:
        return (
            {
                "code": -32602,
                "message": (
                    f"Mismatched MCP protocol version: header '{_sanitize_error_fragment(hdr, 64)}' "
                    f"!= params._meta '{_sanitize_error_fragment(raw_meta_ver, 64)}'."
                ),
            },
            _MCP_PROTOCOL_VERSION,
            False,
        )

    is_stateless_2026 = (
        hdr == _MCP_STATELESS_PROTOCOL_VERSION
        or raw_meta_ver == _MCP_STATELESS_PROTOCOL_VERSION
    )
    if not is_stateless_2026:
        resolved = hdr or (raw_meta_ver if isinstance(raw_meta_ver, str) else "") or _MCP_PROTOCOL_VERSION
        return None, resolved, False

    if method == "initialize":
        return (
            {
                "code": -32600,
                "message": (
                    "MCP 2026-07-28 is stateless and does not use initialize; "
                    "call server/discover or tools/* directly, or negotiate <= 2025-11-25 "
                    "without the 2026-07-28 header."
                ),
            },
            _MCP_STATELESS_PROTOCOL_VERSION,
            True,
        )
    if method == "ping":
        return None, _MCP_STATELESS_PROTOCOL_VERSION, True

    client_caps = meta.get("io.modelcontextprotocol/clientCapabilities")
    if raw_meta_ver != _MCP_STATELESS_PROTOCOL_VERSION or not isinstance(client_caps, dict):
        return (
            {
                "code": -32602,
                "message": (
                    'MCP 2026-07-28 requests require '
                    'params._meta["io.modelcontextprotocol/protocolVersion"] = "2026-07-28" '
                    'and an object params._meta["io.modelcontextprotocol/clientCapabilities"].'
                ),
            },
            _MCP_STATELESS_PROTOCOL_VERSION,
            True,
        )
    return None, _MCP_STATELESS_PROTOCOL_VERSION, True


def _with_stateless_result(result: Dict[str, Any], is_stateless_2026: bool) -> Dict[str, Any]:
    if is_stateless_2026:
        return {"resultType": "complete", **result}
    return result


_MCP_PROGRESS_INTERVAL_SECONDS: float = 5.0
_FLOW_BASE_URL = "https://flow.minpeter.internal"
_LEASELINE_BASE_URL = "https://leaseline.minpeter.internal"


def _build_llms_txt() -> str:
    active_models = sum(1 for cfg in MODEL_CONFIG.values() if not cfg.get("deprecated", False))
    tool_lines = "\n".join(
        f"- `{t['name']}`: {t['description'].split('. ', 1)[0]}."
        for t in _MCP_TOOLS
    )
    resource_lines = "\n".join(
        f"- `{r['uri']}` ({r['mimeType']}): {r['description']}"
        for r in _MCP_RESOURCES
    )
    prompt_lines = "\n".join(
        f"- `{p['name']}`: {p['description']}"
        for p in _MCP_PROMPTS
    )
    return (
        "# Flow2API (`flow`) — Google Flow Backend & Native MCP Server\n\n"
        f"> Upstream Google Flow backend, admin console, and native Streamable HTTP MCP server on CT 119 (`{_FLOW_BASE_URL}`).\n"
        f"> For standard OpenAI/Gemini/fal.ai REST API calls, route through **Leaseline** (`{_LEASELINE_BASE_URL}`). "
        f"Direct `{_FLOW_BASE_URL}` exposes the CT 119 admin console, health/metrics probes, and the native 15-tool Flow MCP server (`POST /mcp`).\n\n"
        "## Discovery, TLS & Auth\n"
        f"- **Base URL**: `{_FLOW_BASE_URL}` (always verify TLS strictly via the homelab internal CA)\n"
        f"- **Machine-readable descriptor**: `GET {_FLOW_BASE_URL}/.well-known/agent.json`\n"
        f"- **Health / Readiness / Metrics**: `GET /health`, `GET /ready`, `GET /metrics`\n"
        f"- **Recommended REST Gateway**: `{_LEASELINE_BASE_URL}` (`{_LEASELINE_BASE_URL}/llms.txt`)\n"
        f"- **Active non-deprecated models**: `{active_models}`\n\n"
        "## Native Streamable HTTP MCP Server (`POST /mcp`)\n"
        f"- **Endpoint**: `POST {_FLOW_BASE_URL}/mcp` (JSON-RPC 2.0; `GET /mcp` returns `405`)\n"
        "- **Auth**: `Authorization: Bearer <flow2api_api_key>` or `X-API-Key: <flow2api_api_key>`\n"
        f"- **Supported MCP Protocol Versions**: `{', '.join(_MCP_SUPPORTED_PROTOCOL_VERSIONS)}`\n"
        "- **Long-running SSE progress**: Send `Accept: application/json, text/event-stream` with `params._meta.progressToken` on `tools/call` (or `Accept: text/event-stream`) to receive periodic `notifications/progress` / SSE keepalives and avoid read timeouts during video/image jobs.\n\n"
        f"### MCP Tools ({len(_MCP_TOOLS)})\n"
        f"{tool_lines}\n\n"
        f"### MCP Resources ({len(_MCP_RESOURCES)})\n"
        f"{resource_lines}\n\n"
        f"### MCP Prompts ({len(_MCP_PROMPTS)})\n"
        f"{prompt_lines}\n\n"
        "## Admin Console\n"
        f"- **Admin Web UI**: `GET {_FLOW_BASE_URL}/` (CT 119 operator management)\n"
    )


def _build_agent_json() -> Dict[str, Any]:
    active_models = sum(1 for cfg in MODEL_CONFIG.values() if not cfg.get("deprecated", False))
    return _canonicalize_schema_obj(
        {
            "schema_version": "1.0",
            "id": "flow",
            "name": "Flow2API (Google Flow Upstream, Admin & Native MCP)",
            "category": "ai-apps",
            "base_url": _FLOW_BASE_URL,
            "recommended_gateway": _LEASELINE_BASE_URL,
            "auth": "bearer-token",
            "protocols": [
                "mcp-streamable-http",
                "openai",
                "gemini",
                "rest",
                "sse",
                "web",
            ],
            "description": (
                "Upstream Google Flow backend, CT 119 admin console, and native 15-tool "
                "Streamable HTTP MCP server backing Nano Banana 3, layer/segment/SVG tools, "
                "media_id chaining, and Omni 1.2 Flash / Veo 3.1 video generation. "
                "Route standard REST/OpenAI/Gemini/fal.ai calls through Leaseline "
                "(https://leaseline.minpeter.internal); use POST /mcp for native Flow MCP tools."
            ),
            "docs": {
                "llms_txt": f"{_FLOW_BASE_URL}/llms.txt",
                "agent_json": f"{_FLOW_BASE_URL}/.well-known/agent.json",
                "gateway_llms_txt": f"{_LEASELINE_BASE_URL}/llms.txt",
                "mcp": f"{_FLOW_BASE_URL}/mcp",
            },
            "capabilities": {
                "health_path": "/health",
                "readiness_path": "/ready",
                "metrics_path": "/metrics",
                "mcp_endpoint": "/mcp",
                "mcp_protocol_versions": list(_MCP_SUPPORTED_PROTOCOL_VERSIONS),
                "mcp_streaming_progress": True,
                "mcp_tools": [t["name"] for t in _MCP_TOOLS],
                "mcp_resources": [r["uri"] for r in _MCP_RESOURCES],
                "mcp_prompts": [p["name"] for p in _MCP_PROMPTS],
                "active_models_count": active_models,
                "gateway_only_recommended_for_rest": True,
                "gateway_url": _LEASELINE_BASE_URL,
                "read_endpoints": [
                    "/",
                    "/health",
                    "/ready",
                    "/metrics",
                    "/llms.txt",
                    "/.well-known/agent.json",
                ],
                "gateway_endpoints": [
                    "POST /v1/images/generations",
                    "POST /v1/images/edits",
                    "POST /v1/videos",
                    "POST /v1beta/models/{model}:generateContent",
                    "POST /v1beta/models/{model}:streamGenerateContent",
                    "POST /v1beta/models/{model}:predict",
                    "POST /v1beta/models/{model}:predictLongRunning",
                    "POST /fal/{model}",
                    "POST /fal/queue/{model}",
                    "POST /v1/flow/images/segments",
                    "POST /v1/flow/images/decompose-layers",
                    "POST /v1/flow/images/svg",
                    "POST /v1/flow/images/upsample",
                ],
                "streaming": True,
                "websocket": True,
            },
            "endpoints": [
                {
                    "method": "GET",
                    "path": "/health",
                    "description": "Lightweight liveness probe.",
                },
                {
                    "method": "GET",
                    "path": "/ready",
                    "description": "Readiness probe (DB health, drain state, active token pool).",
                },
                {
                    "method": "GET",
                    "path": "/metrics",
                    "description": "Prometheus metrics exposition.",
                },
                {
                    "method": "GET",
                    "path": "/llms.txt",
                    "description": "LLM-friendly Markdown service and MCP documentation.",
                },
                {
                    "method": "GET",
                    "path": "/.well-known/agent.json",
                    "description": "Machine-readable service and MCP capability descriptor.",
                },
                {
                    "method": "POST",
                    "path": "/mcp",
                    "description": "Native Streamable HTTP MCP JSON-RPC 2.0 server (15 tools, 3 resources, 2 prompts, SSE progress).",
                },
                {
                    "method": "GET",
                    "path": "/",
                    "description": "CT 119 operator admin console.",
                },
            ],
        }
    )


@router.api_route("/llms.txt", methods=["GET", "HEAD"])
async def flow_llms_txt(request: Request) -> Response:
    """Native LLM-friendly service descriptor (supports GET and HEAD)."""
    body = _build_llms_txt()
    if request.method == "HEAD":
        return Response(
            status_code=200,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Length": str(len(body.encode("utf-8")))},
        )
    return Response(content=body, status_code=200, media_type="text/plain; charset=utf-8")


@router.api_route("/.well-known/agent.json", methods=["GET", "HEAD"])
async def flow_agent_json(request: Request) -> Response:
    """Native machine-readable service descriptor (supports GET and HEAD)."""
    raw = json.dumps(_build_agent_json(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if request.method == "HEAD":
        return Response(
            status_code=200,
            media_type="application/json",
            headers={"Content-Length": str(len(raw))},
        )
    return Response(content=raw, status_code=200, media_type="application/json")


def _wants_mcp_sse_stream(
    raw_request: Request,
    params: Dict[str, Any],
) -> Tuple[bool, Optional[Any]]:
    """Decide whether a tools/call response should stream via SSE with progress updates."""
    accept = str(raw_request.headers.get("accept") or "").lower()
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    raw_token = meta.get("progressToken")
    progress_token = (
        raw_token
        if isinstance(raw_token, (str, int)) and not isinstance(raw_token, bool)
        else None
    )
    accepts_sse = "text/event-stream" in accept
    accepts_json = ("application/json" in accept) or ("*/*" in accept) or (not accept.strip())
    use_sse = accepts_sse and (progress_token is not None or not accepts_json)
    return use_sse, progress_token


def _sse_jsonrpc_frame(payload: Any) -> str:
    data = json.dumps(
        _canonicalize_schema_obj(payload),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"event: message\ndata: {data}\n\n"


def _mcp_progress_notification(
    progress_token: Any,
    progress: int,
    total: int,
    message: str,
) -> Dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {
            "progressToken": progress_token,
            "progress": progress,
            "total": total,
            "message": message,
        },
    }


async def _execute_mcp_tool_envelope(
    req_id: Any,
    tool_name: str,
    tool_args: Dict[str, Any],
    raw_request: Request,
    *,
    protocol_version: str,
    is_stateless_2026: bool = False,
) -> Dict[str, Any]:
    try:
        result = await _dispatch_mcp_tool(
            tool_name,
            tool_args,
            raw_request,
            protocol_version=protocol_version,
        )
        return _mcp_jsonrpc_result(req_id, _with_stateless_result(result, is_stateless_2026))
    except HTTPException as exc:
        return _mcp_jsonrpc_result(
            req_id,
            _with_stateless_result(
                _mcp_error_from_http_exception(
                    exc,
                    ambiguous_mutation=_is_ambiguous_mcp_mutation(tool_name, tool_args),
                ),
                is_stateless_2026,
            ),
        )
    except PydanticValidationError as exc:
        return _mcp_jsonrpc_result(
            req_id,
            _with_stateless_result(
                _mcp_tool_error(
                    "VALIDATION_ERROR",
                    f"Invalid parameter values for '{tool_name}': {_sanitize_error_message(exc, 160)}",
                    retryable=False,
                    fixable=True,
                    retry_hint="Check parameter types and bounds against the tool inputSchema and retry.",
                ),
                is_stateless_2026,
            ),
        )
    except Exception as exc:
        debug_logger.log_error(f"[MCP] Unhandled error in tool '{tool_name}': {exc}")
        return _mcp_jsonrpc_result(
            req_id,
            _with_stateless_result(
                _mcp_tool_error(
                    "INTERNAL_ERROR",
                    "Internal server error while executing tool.",
                    retryable=True,
                    retry_hint="Retry shortly; if the issue persists, check server health via get_capabilities.",
                ),
                is_stateless_2026,
            ),
        )


@router.post("/mcp")
async def mcp_streamable_http_endpoint(
    raw_request: Request,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Built-in Streamable HTTP MCP server (JSON-RPC 2.0)."""
    try:
        raw_body = await raw_request.body()
        payload = json.loads(
            raw_body.decode("utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Non-standard JSON constant not allowed: {c}")
            ),
        )
    except Exception as exc:
        return _canonical_json_response(
            _mcp_jsonrpc_error(None, -32700, f"Parse error: {_sanitize_error_message(exc)}"),
            status_code=400,
        )
    if not isinstance(payload, dict):
        return _canonical_json_response(
            _mcp_jsonrpc_error(None, -32600, "Invalid Request: expected JSON object"),
            status_code=400,
        )

    has_id = "id" in payload
    req_id = payload.get("id")
    raw_method = payload.get("method")
    method = raw_method.strip() if isinstance(raw_method, str) else ""

    # JSON-RPC 2.0 / Streamable HTTP notifications carry no 'id' and receive 202 Accepted
    if method.startswith("notifications/") or not has_id:
        return Response(status_code=202)

    if not method:
        return _canonical_json_response(
            _mcp_jsonrpc_error(req_id, -32600, "Invalid Request: missing or non-string method"),
            status_code=400,
        )

    raw_params = payload.get("params")
    if raw_params is None:
        params: Dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return _canonical_json_response(
            _mcp_jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object")
        )

    proto_err, req_proto_ver, is_stateless_2026 = _validate_mcp_protocol_envelope(
        method, params, raw_request
    )
    if proto_err is not None:
        return _canonical_json_response(
            _mcp_jsonrpc_error(
                req_id,
                proto_err["code"],
                proto_err["message"],
                proto_err.get("data"),
            )
        )

    if method == "initialize":
        requested_ver = str(params.get("protocolVersion") or "").strip()
        negotiated_ver = (
            requested_ver
            if requested_ver in _MCP_LEGACY_PROTOCOL_VERSIONS
            else _MCP_PROTOCOL_VERSION
        )
        return _canonical_json_response(
            _mcp_jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated_ver,
                    "capabilities": _MCP_SERVER_CAPABILITIES,
                    "serverInfo": _MCP_SERVER_INFO,
                },
            )
        )

    if method == "server/discover":
        return _canonical_json_response(
            _mcp_jsonrpc_result(
                req_id,
                {
                    "resultType": "complete",
                    "protocolVersion": _MCP_STATELESS_PROTOCOL_VERSION,
                    "supportedVersions": list(_MCP_SUPPORTED_PROTOCOL_VERSIONS),
                    "serverInfo": _MCP_SERVER_INFO,
                    "capabilities": _MCP_SERVER_CAPABILITIES,
                    "ttlMs": _MCP_DISCOVER_TTL_MS,
                    "cacheScope": "public",
                },
            )
        )

    if method == "ping":
        return _canonical_json_response(_mcp_jsonrpc_result(req_id, {}))

    if method == "resources/list":
        if is_stateless_2026:
            return _canonical_json_response(
                _mcp_jsonrpc_result(
                    req_id,
                    {
                        "resultType": "complete",
                        "resources": _MCP_RESOURCES,
                        "ttlMs": _MCP_TOOLS_LIST_TTL_MS,
                        "cacheScope": "private",
                    },
                )
            )
        return _canonical_json_response(
            _mcp_jsonrpc_result(req_id, {"resources": _MCP_RESOURCES})
        )

    if method == "resources/read":
        uri = str(params.get("uri") or "").strip()
        if not uri:
            return _canonical_json_response(
                _mcp_jsonrpc_error(req_id, -32602, "Missing resource uri")
            )
        if uri not in _MCP_RESOURCES_BY_URI:
            return _canonical_json_response(
                _mcp_jsonrpc_error(
                    req_id, -32002, f"Resource not found: {_sanitize_error_fragment(uri, 80)}"
                )
            )
        try:
            res = await _read_mcp_resource(uri)
            return _canonical_json_response(
                _mcp_jsonrpc_result(req_id, _with_stateless_result(res, is_stateless_2026))
            )
        except HTTPException as exc:
            return _canonical_json_response(
                _mcp_jsonrpc_error(req_id, -32603, _sanitize_error_message(exc.detail, 200))
            )
        except Exception as exc:
            debug_logger.log_error(f"[MCP] Unhandled error reading resource '{uri}': {exc}")
            return _canonical_json_response(
                _mcp_jsonrpc_error(req_id, -32603, "Internal server error while reading resource.")
            )

    if method == "prompts/list":
        if is_stateless_2026:
            return _canonical_json_response(
                _mcp_jsonrpc_result(
                    req_id,
                    {
                        "resultType": "complete",
                        "prompts": _MCP_PROMPTS,
                        "ttlMs": _MCP_TOOLS_LIST_TTL_MS,
                        "cacheScope": "private",
                    },
                )
            )
        return _canonical_json_response(
            _mcp_jsonrpc_result(req_id, {"prompts": _MCP_PROMPTS})
        )

    if method == "prompts/get":
        prompt_name = str(params.get("name") or "").strip()
        if not prompt_name:
            return _canonical_json_response(
                _mcp_jsonrpc_error(req_id, -32602, "Missing prompt name")
            )
        if prompt_name not in _MCP_PROMPTS_BY_NAME:
            return _canonical_json_response(
                _mcp_jsonrpc_error(
                    req_id, -32602, f"Unknown prompt: {_sanitize_error_fragment(prompt_name)}"
                )
            )
        raw_prompt_args = params.get("arguments")
        if raw_prompt_args is None:
            prompt_args: Dict[str, Any] = {}
        elif isinstance(raw_prompt_args, dict):
            prompt_args = raw_prompt_args
        else:
            return _canonical_json_response(
                _mcp_jsonrpc_error(req_id, -32602, "Prompt arguments must be an object")
            )
        try:
            rendered = _render_mcp_prompt(prompt_name, prompt_args)
            return _canonical_json_response(
                _mcp_jsonrpc_result(req_id, _with_stateless_result(rendered, is_stateless_2026))
            )
        except ValueError as exc:
            return _canonical_json_response(
                _mcp_jsonrpc_error(req_id, -32602, _sanitize_error_message(exc, 160))
            )

    if method == "tools/list":
        tools_payload = (
            _MCP_TOOLS
            if req_proto_ver in _MCP_STRUCTURED_OUTPUT_VERSIONS
            else _MCP_TOOLS_LEGACY_2025_03
        )
        if is_stateless_2026:
            return _canonical_json_response(
                _mcp_jsonrpc_result(
                    req_id,
                    {
                        "resultType": "complete",
                        "tools": tools_payload,
                        "ttlMs": _MCP_TOOLS_LIST_TTL_MS,
                        "cacheScope": "private",
                    },
                )
            )
        return _canonical_json_response(
            _mcp_jsonrpc_result(req_id, {"tools": tools_payload})
        )

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        if not tool_name:
            return _canonical_json_response(
                _mcp_jsonrpc_error(req_id, -32602, "Missing tool name")
            )
        if tool_name not in _MCP_TOOLS_BY_NAME:
            enabled_names = sorted(_MCP_TOOLS_BY_NAME)
            suggestions = _suggest_close_names(tool_name, enabled_names)
            err_data: Dict[str, Any] = {"available_tools": enabled_names}
            if suggestions:
                err_data["did_you_mean"] = suggestions
            return _canonical_json_response(
                _mcp_jsonrpc_error(
                    req_id,
                    -32602,
                    f"Unknown tool: {_sanitize_error_fragment(tool_name)}",
                    data=err_data,
                )
            )

        tool_required = _MCP_TOOLS_BY_NAME[tool_name].get("inputSchema", {}).get("required") or []
        raw_args = params.get("arguments")
        if raw_args is None:
            tool_args: Dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            tool_args = raw_args
        elif isinstance(raw_args, str) and not raw_args.strip() and len(tool_required) == 0:
            tool_args = {}
        else:
            return _canonical_json_response(
                _mcp_jsonrpc_result(
                    req_id,
                    _with_stateless_result(
                        _mcp_tool_error(
                            "VALIDATION_ERROR",
                            "Tool arguments must be a JSON object.",
                            retryable=False,
                            fixable=True,
                            retry_hint="Pass an object mapping parameter names to values, or omit arguments for no-arg tools.",
                        ),
                        is_stateless_2026,
                    ),
                )
            )
        use_sse, progress_token = _wants_mcp_sse_stream(raw_request, params)
        if use_sse:
            async def _stream_tool_call():
                started = time.monotonic()
                if progress_token is not None:
                    yield _sse_jsonrpc_frame(
                        _mcp_progress_notification(
                            progress_token,
                            0,
                            100,
                            f"Starting {tool_name}...",
                        )
                    )
                task = asyncio.create_task(
                    _execute_mcp_tool_envelope(
                        req_id,
                        tool_name,
                        tool_args,
                        raw_request,
                        protocol_version=req_proto_ver,
                        is_stateless_2026=is_stateless_2026,
                    )
                )
                try:
                    interval = max(0.01, float(_MCP_PROGRESS_INTERVAL_SECONDS))
                    while not task.done():
                        await asyncio.wait({task}, timeout=interval)
                        if task.done():
                            break
                        is_disconnected = getattr(raw_request, "is_disconnected", None)
                        if callable(is_disconnected) and await is_disconnected():
                            task.cancel()
                            try:
                                await task
                            except asyncio.CancelledError:
                                pass
                            return
                        elapsed = time.monotonic() - started
                        if progress_token is not None:
                            pct = max(1, min(95, int(90.0 * (1.0 - math.exp(-elapsed / 25.0)))))
                            yield _sse_jsonrpc_frame(
                                _mcp_progress_notification(
                                    progress_token,
                                    pct,
                                    100,
                                    f"Running {tool_name} ({elapsed:.0f}s)...",
                                )
                            )
                        else:
                            yield ": keepalive\n\n"

                    envelope = await task
                    if progress_token is not None:
                        yield _sse_jsonrpc_frame(
                            _mcp_progress_notification(
                                progress_token,
                                100,
                                100,
                                f"Completed {tool_name}",
                            )
                        )
                    yield _sse_jsonrpc_frame(envelope)
                finally:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

            return StreamingResponse(
                _stream_tool_call(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        envelope = await _execute_mcp_tool_envelope(
            req_id,
            tool_name,
            tool_args,
            raw_request,
            protocol_version=req_proto_ver,
            is_stateless_2026=is_stateless_2026,
        )
        return _canonical_json_response(envelope)

    return _canonical_json_response(
        _mcp_jsonrpc_error(req_id, -32601, f"Method not found: {_sanitize_error_fragment(method)}")
    )
