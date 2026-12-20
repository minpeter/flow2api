"""FastAPI routes for Flow Characters (Entities) & Voice Catalog.

Exposes:
- GET    /v1/flow/characters
- POST   /v1/flow/characters
- GET    /v1/flow/characters/{entity_id}
- PATCH  /v1/flow/characters/{entity_id}
- DELETE /v1/flow/characters/{entity_id}
- GET    /v1/flow/voices

Kept in its own APIRouter module so merge surface with ``src/api/routes.py`` is zero.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ..core.auth import verify_api_key_flexible
from ..services.flow_entities import (
    RPC_CLEAR_CHARACTER_SLOT,
    RPC_COPY_MEDIA_INTO_ENTITY,
    RPC_CREATE_ENTITY,
    RPC_DELETE_ASSETS,
    RPC_GET_ENTITY,
    RPC_PROJECT_CONTENTS,
    RPC_UPDATE_ENTITY,
    RPC_UPLOAD_IMAGE,
    clean_project_id,
)
from .routes import (
    _finalize_direct_flow_call,
    _raise_flow_image_tool_error,
    _select_flow_control_context,
)


router = APIRouter()


class FlowCharacterCreateRequest(BaseModel):
    name: Optional[str] = None
    display_name: Optional[str] = None
    displayName: Optional[str] = None
    project_id: Optional[str] = None
    projectId: Optional[str] = None
    token_id: Optional[int] = None
    tokenId: Optional[int] = None
    collection_id: Optional[str] = None
    collectionId: Optional[str] = None
    voice: Optional[str] = None
    voice_id: Optional[str] = None
    voiceId: Optional[str] = None
    personality: Optional[str] = None
    personality_notes: Optional[str] = None
    personalityNotes: Optional[str] = None
    media_id: Optional[str] = None
    mediaId: Optional[str] = None
    media_ids: Optional[List[str]] = None
    mediaIds: Optional[List[str]] = None
    source_project_id: Optional[str] = None
    sourceProjectId: Optional[str] = None
    image: Optional[str] = None
    images: Optional[List[str]] = None
    slot_index: int = Field(default=0, ge=0, le=16)
    slotIndex: Optional[int] = Field(default=None, ge=0, le=16)


class FlowCharacterUpdateRequest(BaseModel):
    project_id: Optional[str] = None
    projectId: Optional[str] = None
    token_id: Optional[int] = None
    tokenId: Optional[int] = None
    collection_id: Optional[str] = None
    collectionId: Optional[str] = None
    name: Optional[str] = None
    display_name: Optional[str] = None
    displayName: Optional[str] = None
    voice: Optional[str] = None
    voice_id: Optional[str] = None
    voiceId: Optional[str] = None
    clear_voice: bool = False
    clearVoice: bool = False
    personality: Optional[str] = None
    personality_notes: Optional[str] = None
    personalityNotes: Optional[str] = None
    favorited: Optional[bool] = None
    is_favorited: Optional[bool] = None
    isFavorited: Optional[bool] = None
    archived: Optional[bool] = None
    is_archived: Optional[bool] = None
    isArchived: Optional[bool] = None
    media_id: Optional[str] = None
    mediaId: Optional[str] = None
    source_project_id: Optional[str] = None
    sourceProjectId: Optional[str] = None
    image: Optional[str] = None
    slot_index: Optional[int] = Field(default=None, ge=0, le=16)
    slotIndex: Optional[int] = Field(default=None, ge=0, le=16)
    clear_slot: Optional[int] = Field(default=None, ge=0, le=16)
    clearSlot: Optional[int] = Field(default=None, ge=0, le=16)


def _first_str(*values: Optional[str]) -> Optional[str]:
    for value in values:
        if value is not None:
            cleaned = str(value).strip()
            if cleaned:
                return cleaned
    return None


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _decode_base64_image_input(raw_image: str) -> bytes:
    cleaned = str(raw_image or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="image payload cannot be empty")
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1].strip()
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except Exception:
        try:
            decoded = base64.b64decode(cleaned)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid base64 image payload: {exc}",
            ) from exc
    if not decoded:
        raise HTTPException(status_code=400, detail="Decoded image payload is empty")
    return decoded


async def _ensure_resolved_project_id(
    handler: Any,
    token: Any,
    resolved_project_id: Optional[str],
) -> str:
    pid = clean_project_id(resolved_project_id)
    if pid:
        return pid
    token_manager = getattr(handler, "token_manager", None)
    if token_manager is not None and hasattr(token_manager, "ensure_project_exists"):
        ensured = await token_manager.ensure_project_exists(token.id)
        pid = clean_project_id(ensured)
        if pid:
            return pid
    raise HTTPException(
        status_code=400,
        detail="Could not resolve Flow project_id; pass project_id explicitly",
    )


async def _persist_cookies_quietly(handler: Any, token: Any) -> None:
    if token is not None and hasattr(handler.token_manager, "persist_rotated_cookies"):
        try:
            await handler.token_manager.persist_rotated_cookies(token)
        except Exception:
            pass


@router.get("/v1/flow/characters")
async def flow_list_characters(
    project_id: Optional[str] = Query(None),
    token_id: Optional[int] = Query(None),
    include_archived: bool = Query(False),
    api_key: str = Depends(verify_api_key_flexible),
):
    """List Flow characters (entities) for a project via Zzl0ze slot 5."""
    handler, token, resolved_project_id = await _select_flow_control_context(
        token_id=token_id,
        project_id=project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        effective_project_id = await _ensure_resolved_project_id(
            handler, token, resolved_project_id
        )
        result = await handler.flow_client.list_project_characters(
            getattr(token, "st", "") or getattr(token, "at", "") or "",
            effective_project_id,
            include_archived=include_archived,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
        )
        characters = (
            result.get("characters", [])
            if isinstance(result, dict)
            else list(result or [])
        )
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        await _persist_cookies_quietly(handler, token)

    return {
        "object": "list",
        "data": characters,
        "characters": characters,
        "count": len(characters),
        "projectId": effective_project_id,
        "tokenId": token.id,
        "frontendRpc": RPC_PROJECT_CONTENTS,
    }


@router.post("/v1/flow/characters")
async def flow_create_character(
    request: FlowCharacterCreateRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Create a Flow character (C4BZMd), optionally setting voice/personality (rzMKMb) and media slots (Sc7aEb / maseQ)."""
    display_name = _first_str(request.name, request.display_name, request.displayName)
    if not display_name:
        raise HTTPException(status_code=400, detail="Character name is required")

    req_project_id = _first_str(request.project_id, request.projectId)
    req_token_id = _first_present(request.token_id, request.tokenId)
    req_collection_id = _first_str(request.collection_id, request.collectionId)
    req_voice = _first_str(request.voice, request.voice_id, request.voiceId)
    req_personality = _first_present(
        request.personality, request.personality_notes, request.personalityNotes
    )
    req_source_project_id = _first_str(
        request.source_project_id, request.sourceProjectId
    )
    start_slot = int(
        request.slotIndex if request.slotIndex is not None else request.slot_index
    )

    media_ids: List[str] = []
    if request.media_id:
        media_ids.append(str(request.media_id).strip())
    if request.mediaId:
        media_ids.append(str(request.mediaId).strip())
    for item in (request.media_ids or []) + (request.mediaIds or []):
        cleaned = str(item or "").strip()
        if cleaned:
            media_ids.append(cleaned)
    # Deduplicate preserving order
    media_ids = list(dict.fromkeys(m for m in media_ids if m))

    raw_images: List[str] = []
    if request.image:
        raw_images.append(request.image)
    raw_images.extend(img for img in (request.images or []) if str(img or "").strip())
    decoded_images = [_decode_base64_image_input(img) for img in raw_images]

    handler, token, resolved_project_id = await _select_flow_control_context(
        media_id=media_ids[0] if media_ids else None,
        token_id=req_token_id,
        project_id=req_project_id,
    )
    slots: List[Dict[str, Any]] = []
    rpcs_used: List[str] = [RPC_CREATE_ENTITY]
    character_record: Optional[Dict[str, Any]] = None
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        effective_project_id = await _ensure_resolved_project_id(
            handler, token, resolved_project_id
        )
        token_at = getattr(token, "at", "") or ""
        cookies = getattr(token, "google_cookies", None)

        entity_id = await handler.flow_client.create_flow_entity(
            token_at,
            effective_project_id,
            display_name,
            collection_id=req_collection_id,
            voice=req_voice,
            personality=req_personality,
            google_cookies=cookies,
            token_id=token.id,
        )
        if req_voice is not None or req_personality is not None:
            rpcs_used.append(RPC_UPDATE_ENTITY)

        current_slot = start_slot
        for mid in media_ids:
            slot_res = await handler.flow_client.copy_project_media_to_character_slot(
                token_at,
                effective_project_id,
                entity_id,
                mid,
                slot_index=current_slot,
                source_project_id=req_source_project_id,
                google_cookies=cookies,
                token_id=token.id,
            )
            slots.append(slot_res)
            if RPC_COPY_MEDIA_INTO_ENTITY not in rpcs_used:
                rpcs_used.append(RPC_COPY_MEDIA_INTO_ENTITY)
            current_slot += 1

        for img_bytes in decoded_images:
            upload_res = await handler.flow_client.upload_image_to_character_slot(
                token_at,
                effective_project_id,
                entity_id,
                img_bytes,
                slot_index=current_slot,
                google_cookies=cookies,
                token_id=token.id,
            )
            slots.append(upload_res)
            if RPC_UPLOAD_IMAGE not in rpcs_used:
                rpcs_used.append(RPC_UPLOAD_IMAGE)
            current_slot += 1

        if hasattr(handler.flow_client, "get_flow_entity"):
            try:
                character_record = await handler.flow_client.get_flow_entity(
                    token_at,
                    effective_project_id,
                    entity_id,
                    google_cookies=cookies,
                    token_id=token.id,
                )
            except Exception:
                character_record = None
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        await _persist_cookies_quietly(handler, token)

    if not character_record:
        character_record = {
            "id": entity_id,
            "entityId": entity_id,
            "projectId": effective_project_id,
            "collectionId": req_collection_id,
            "displayName": display_name,
            "name": display_name,
            "voice": req_voice.lower() if req_voice else None,
            "personality": req_personality or "",
        }

    return {
        "id": entity_id,
        "entityId": entity_id,
        "name": display_name,
        "displayName": display_name,
        "projectId": effective_project_id,
        "tokenId": token.id,
        "character": character_record,
        "slots": slots,
        "frontendRpc": RPC_CREATE_ENTITY,
        "frontendRpcs": rpcs_used,
    }


@router.get("/v1/flow/characters/{entity_id}")
async def flow_get_character(
    entity_id: str,
    project_id: Optional[str] = Query(None),
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """Fetch a single Flow character entity via JCZWLc (with Zzl0ze fallback)."""
    normalized_entity_id = str(entity_id or "").strip()
    if not normalized_entity_id:
        raise HTTPException(status_code=400, detail="entity_id cannot be empty")

    handler, token, resolved_project_id = await _select_flow_control_context(
        token_id=token_id,
        project_id=project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        effective_project_id = await _ensure_resolved_project_id(
            handler, token, resolved_project_id
        )
        token_at = getattr(token, "at", "") or ""
        cookies = getattr(token, "google_cookies", None)
        character = None
        rpc_used = RPC_GET_ENTITY
        try:
            character = await handler.flow_client.get_flow_entity(
                token_at,
                effective_project_id,
                normalized_entity_id,
                google_cookies=cookies,
                token_id=token.id,
            )
        except Exception:
            character = None
        if character is None:
            list_res = await handler.flow_client.list_project_characters(
                token_at,
                effective_project_id,
                include_archived=True,
                google_cookies=cookies,
                token_id=token.id,
            )
            characters = (
                list_res.get("characters", [])
                if isinstance(list_res, dict)
                else list(list_res or [])
            )
            character = next(
                (c for c in characters if c.get("id") == normalized_entity_id),
                None,
            )
            rpc_used = RPC_PROJECT_CONTENTS
        if character is None:
            raise HTTPException(
                status_code=404,
                detail=f"Flow character {normalized_entity_id} not found",
            )
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        await _persist_cookies_quietly(handler, token)

    return {
        "id": normalized_entity_id,
        "entityId": normalized_entity_id,
        "projectId": effective_project_id,
        "tokenId": token.id,
        "character": character,
        "frontendRpc": rpc_used,
    }


@router.patch("/v1/flow/characters/{entity_id}")
async def flow_update_character(
    entity_id: str,
    request: FlowCharacterUpdateRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Update a Flow character's metadata (rzMKMb) and/or reference image slots (Sc7aEb / maseQ / LXpojc)."""
    normalized_entity_id = str(entity_id or "").strip()
    if not normalized_entity_id:
        raise HTTPException(status_code=400, detail="entity_id cannot be empty")

    req_project_id = _first_str(request.project_id, request.projectId)
    req_token_id = _first_present(request.token_id, request.tokenId)
    req_collection_id = _first_str(request.collection_id, request.collectionId)
    req_name = _first_str(request.name, request.display_name, request.displayName)
    req_voice = _first_str(request.voice, request.voice_id, request.voiceId)
    clear_voice = bool(request.clear_voice or request.clearVoice)
    req_personality = _first_present(
        request.personality, request.personality_notes, request.personalityNotes
    )
    req_favorited = _first_present(
        request.favorited, request.is_favorited, request.isFavorited
    )
    req_archived = _first_present(
        request.archived, request.is_archived, request.isArchived
    )
    req_media_id = _first_str(request.media_id, request.mediaId)
    req_source_project_id = _first_str(
        request.source_project_id, request.sourceProjectId
    )
    req_slot_index = _first_present(request.slotIndex, request.slot_index)
    req_clear_slot = _first_present(request.clearSlot, request.clear_slot)
    decoded_image = (
        _decode_base64_image_input(request.image)
        if request.image and str(request.image).strip()
        else None
    )

    has_metadata_update = any(
        val is not None
        for val in (req_name, req_voice, req_personality, req_favorited, req_archived)
    ) or clear_voice
    has_slot_op = any(
        val is not None for val in (req_media_id, decoded_image, req_clear_slot)
    )
    if not has_metadata_update and not has_slot_op:
        raise HTTPException(
            status_code=400,
            detail="No character fields or slot operations provided to update",
        )

    handler, token, resolved_project_id = await _select_flow_control_context(
        media_id=req_media_id,
        token_id=req_token_id,
        project_id=req_project_id,
    )
    updated_character: Optional[Dict[str, Any]] = None
    slot_result: Optional[Dict[str, Any]] = None
    rpcs_used: List[str] = []
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        effective_project_id = await _ensure_resolved_project_id(
            handler, token, resolved_project_id
        )
        token_at = getattr(token, "at", "") or ""
        cookies = getattr(token, "google_cookies", None)

        if has_metadata_update:
            updated_character = await handler.flow_client.update_flow_entity(
                token_at,
                effective_project_id,
                normalized_entity_id,
                collection_id=req_collection_id,
                display_name=req_name,
                voice=req_voice,
                clear_voice=clear_voice,
                personality=req_personality,
                is_favorited=req_favorited,
                is_archived=req_archived,
                google_cookies=cookies,
                token_id=token.id,
            )
            rpcs_used.append(RPC_UPDATE_ENTITY)

        target_slot = int(req_slot_index) if req_slot_index is not None else 0
        if req_media_id:
            slot_result = await handler.flow_client.copy_project_media_to_character_slot(
                token_at,
                effective_project_id,
                normalized_entity_id,
                req_media_id,
                slot_index=target_slot,
                source_project_id=req_source_project_id,
                google_cookies=cookies,
                token_id=token.id,
            )
            rpcs_used.append(RPC_COPY_MEDIA_INTO_ENTITY)
        elif decoded_image is not None:
            slot_result = await handler.flow_client.upload_image_to_character_slot(
                token_at,
                effective_project_id,
                normalized_entity_id,
                decoded_image,
                slot_index=target_slot,
                google_cookies=cookies,
                token_id=token.id,
            )
            rpcs_used.append(RPC_UPLOAD_IMAGE)

        if req_clear_slot is not None:
            cleared = await handler.flow_client.clear_character_reference_slot(
                token_at,
                effective_project_id,
                normalized_entity_id,
                slot_index=int(req_clear_slot),
                google_cookies=cookies,
                token_id=token.id,
            )
            if cleared:
                updated_character = cleared
            rpcs_used.append(RPC_CLEAR_CHARACTER_SLOT)
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        await _persist_cookies_quietly(handler, token)

    return {
        "id": normalized_entity_id,
        "entityId": normalized_entity_id,
        "projectId": effective_project_id,
        "tokenId": token.id,
        "character": updated_character,
        "slot": slot_result,
        "frontendRpc": rpcs_used[0] if rpcs_used else RPC_UPDATE_ENTITY,
        "frontendRpcs": rpcs_used,
    }


@router.delete("/v1/flow/characters/{entity_id}")
async def flow_delete_character(
    entity_id: str,
    project_id: Optional[str] = Query(None),
    token_id: Optional[int] = Query(None),
    api_key: str = Depends(verify_api_key_flexible),
):
    """Delete a Flow character entity via cz8Z4b (/FlowService.BatchDeleteAssets)."""
    normalized_entity_id = str(entity_id or "").strip()
    if not normalized_entity_id:
        raise HTTPException(status_code=400, detail="entity_id cannot be empty")

    handler, token, resolved_project_id = await _select_flow_control_context(
        token_id=token_id,
        project_id=project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        effective_project_id = await _ensure_resolved_project_id(
            handler, token, resolved_project_id
        )
        result = await handler.flow_client.delete_flow_entity(
            getattr(token, "at", "") or "",
            effective_project_id,
            normalized_entity_id,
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
        await _persist_cookies_quietly(handler, token)

    return {
        "deleted": result.get("deleted") or [normalized_entity_id],
        "entityId": normalized_entity_id,
        "projectId": effective_project_id,
        "tokenId": token.id,
        "frontendRpc": RPC_DELETE_ASSETS,
    }


@router.get("/v1/flow/voices")
async def flow_list_voices(
    project_id: Optional[str] = Query(None),
    token_id: Optional[int] = Query(None),
    source: Optional[str] = Query(None),
    include_builtin_fallback: bool = Query(True),
    api_key: str = Depends(verify_api_key_flexible),
):
    """List Flow TTS voices for a project via Zzl0ze slot 3."""
    normalized_source = str(source or "").strip().lower() or None
    if normalized_source == "all":
        normalized_source = None
    if normalized_source is not None and normalized_source not in {"system", "user"}:
        raise HTTPException(
            status_code=400,
            detail="source must be one of: system, user, all",
        )

    handler, token, resolved_project_id = await _select_flow_control_context(
        token_id=token_id,
        project_id=project_id,
    )
    try:
        if hasattr(handler, "_refresh_token_credentials_snapshot"):
            await handler._refresh_token_credentials_snapshot(token)
        effective_project_id = await _ensure_resolved_project_id(
            handler, token, resolved_project_id
        )
        result = await handler.flow_client.list_project_voices(
            getattr(token, "st", "") or getattr(token, "at", "") or "",
            effective_project_id,
            source=normalized_source,
            include_builtin_fallback=include_builtin_fallback,
            google_cookies=getattr(token, "google_cookies", None),
            token_id=token.id,
        )
        voices = (
            result.get("voices", [])
            if isinstance(result, dict)
            else list(result or [])
        )
    except HTTPException:
        raise
    except Exception as exc:
        await _finalize_direct_flow_call(
            handler, token, is_video=False, exc=exc, record_usage=False
        )
        _raise_flow_image_tool_error(exc)
    finally:
        await _persist_cookies_quietly(handler, token)

    return {
        "object": "list",
        "data": voices,
        "voices": voices,
        "count": len(voices),
        "projectId": effective_project_id,
        "tokenId": token.id,
        "frontendRpc": RPC_PROJECT_CONTENTS,
    }
