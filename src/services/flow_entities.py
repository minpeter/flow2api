"""Flow Characters (Entities) & Voice Catalog protocol support for flow.google.com.

Verified wire specifications (Dec 2026):
- Live `flow.google.com` Angular bundle (`boq-labs-ai-sandbox.AiSandboxAngularFrontend`,
  modules `wO1vlb,BZ3AFc,K975Nd,XRV0Af`)
- `ffroliva/gflow-cli`: `src/gflow_cli/api/transports/migrated_character.py`,
  `src/gflow_cli/api/character.py`, and
  `docs/superpowers/spikes/2026-10-16-migrated-character-lifecycle-wire.md`
- `RohaanA/google-flow-mcp`: `rpc-map.json`, `src/protocol.ts`, `test/protocol.test.mjs`
- `useapi/google-flow-api`: `omni-extend/story.json`, `omni-extend/omni-extend.py`

Verified batchexecute RPC IDs:
- `Zzl0ze` (`/FlowService.GetProjectContents`):
    Request: `["projects/<project_id>", null, null, null, [1]]`
    Reply slots:
      - slot 1: workflows `[workflow_id, _, _, [title, ts, archived, _, primary_media_id, ...], project_id, entity_id?]`
      - slot 2: media `[media_id, project_id, workflow_id, ...]`
      - slot 3: live voice catalog `[voice_id, kind (3=preset), display_name, [voice_id, ..., [10]: [[name, desc, is_builtin, sample_url]]]]`
      - slot 5: entities `[project_id, entity_id, collection_id, [entity_type (1=CHARACTER), display_name, [image_refs, audio_refs, personality_notes], is_favorited?, is_archived?], thumbnail_media_id?, [w, h]?, created_ts?, updated_ts?]`
- `C4BZMd` (`/EntityService.CreateEntity`):
    Request (`Y4b`): `[[project_id, null, collection_id, [1, display_name, []]]]`
    Reply (`a5b`): `[[project_id, entity_id, ...]]`
- `DLs3dd` (`/EntityService.ListEntities`):
    Request (`_.D5b`): `[null, null, project_id]` (field 3 = project_id)
    Reply (`F5b`): entity rows list
- `JCZWLc` (`/EntityService.GetEntity`):
    Request (`q5b`): `[null, project_id, entity_id]`
    Reply (`s5b`): `[entity_row]`
- `rzMKMb` (`/EntityService.UpdateEntity`):
    Request (`K4b`): `[[project_id, entity_id, collection_id, entity_info], [[mask, ...]]]`
    Masks:
      - `entity_info.display_name`
      - `entity_info.character_info.audio_references`
      - `entity_info.character_info.personality_notes`
      - `entity_info.is_favorited`
      - `entity_info.is_archived`
    Reply (`J5b`): `[entity_row]`
- `Sc7aEb` (copy existing project media into a character slot; `Z9b`/`X2b` in live bundle):
    Request (`_.GZa`): `[source_media_id, null, null, project_id, null, null, null, [null, null, [entity_id, [slot_index]]], null, workflow_uuid, media_uuid, source_project_resource?]`
    Reply (`_.IZa`): `[media_record, workflow_record]`
- `LXpojc` (clear character reference slot; `F6b`/`k5b` in live bundle):
    Request (`e5b`): `[null, project_id, entity_id, slot_index]`
    Reply (`h5b`): `[entity_row]`
- `YIBQMe` (`/EntityService.CopyEntity`):
    Request (`R4b`): `[project_id, entity_id]`
    Reply (`U4b`): `[entity_row, workflows, media]`
- `cz8Z4b` (`/FlowService.BatchDeleteAssets`; `t8b`/`B2b` in live bundle):
    Request (`_.aYa`): `[null, null, project_id, [entity_id, ...]]` (field 3 = project_id, field 4 = entity_ids)
    Reply (`_.Fy`): `[]`
- `maseQ` (`/FlowService.UploadImage` with character slot binding; `W6b` in live bundle):
    `argument[9]` (field 10, `tL`): `[null, null, [entity_id, [slot_index]]]`

Verified video/image generation reference fields (live Dec 2026 bundle `_.UWb`, `_.WVb`, `_.pH`):
- Structured prompt (`_.$r` -> `parts` list of `_.cWa`):
    - Plain text part (field 1): `[text]`
    - Mention part (field 2 -> `_.bWa` oneof `[1..5]`):
        - Media (field 1): `[null, [[media_id, handle]]]`
        - Audio/voice (field 2): `[null, [null, [audio_id, handle]]]`
        - Character/entity (field 3): `[null, [null, null, [entity_id, handle]]]`
- `MZZa6b` (R2V `references`): field 8 (idx 7) = `referenceAudios` (`[[audio_id], ...]`), field 10 (idx 9) = `referenceEntities` (`[[entity_id], ...]`)
- `YhhmEf` (T2V `text`): field 9 (idx 8) = `referenceEntities` (`[[entity_id], ...]`)
- `fZytfe` (Extend): field 10 (idx 9) = `referenceAudios`, field 11 (idx 10) = `referenceEntities`
- `jIps6` (Edit): field 10 (idx 9) = `referenceAudios`, field 11 (idx 10) = `referenceEntities`
- `ogiZ0b` (Image): item field 11 (idx 10) = `referenceEntities`; outer `argument[4]` = `[session_id, null, [entity_id, [slot_index]]]`
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import uuid


# Verified batchexecute RPC IDs
RPC_PROJECT_CONTENTS = "Zzl0ze"
RPC_CREATE_ENTITY = "C4BZMd"
RPC_LIST_ENTITIES = "DLs3dd"
RPC_GET_ENTITY = "JCZWLc"
RPC_UPDATE_ENTITY = "rzMKMb"
RPC_COPY_ENTITY = "YIBQMe"
RPC_COPY_MEDIA_INTO_ENTITY = "Sc7aEb"
RPC_CLEAR_CHARACTER_SLOT = "LXpojc"
RPC_DELETE_ASSETS = "cz8Z4b"
RPC_UPLOAD_IMAGE = "maseQ"

# Entity type enum (EntityInfo.entity_type)
ENTITY_TYPE_CHARACTER = 1

# Verified UpdateEntity (rzMKMb) field masks
MASK_DISPLAY_NAME = "entity_info.display_name"
MASK_AUDIO_REFERENCES = "entity_info.character_info.audio_references"
MASK_PERSONALITY_NOTES = "entity_info.character_info.personality_notes"
MASK_IS_FAVORITED = "entity_info.is_favorited"
MASK_IS_ARCHIVED = "entity_info.is_archived"

VOICE_SAMPLE_BASE_URL = "https://www.gstatic.com/aitestkitchen/voices/samples"

# All 30 built-in Gemini TTS voices exposed by Flow's live Zzl0ze slot 3 catalog.
BUILTIN_VOICES: Tuple[Dict[str, Any], ...] = (
    {"id": "achernar", "name": "Achernar", "description": "Female, soft, high pitch"},
    {"id": "achird", "name": "Achird", "description": "Male, friendly, mid pitch"},
    {"id": "algenib", "name": "Algenib", "description": "Male, gravelly, low pitch"},
    {"id": "algieba", "name": "Algieba", "description": "Male, easy-going, mid-low pitch"},
    {"id": "alnilam", "name": "Alnilam", "description": "Male, firm, mid-low pitch"},
    {"id": "aoede", "name": "Aoede", "description": "Female, breezy, mid pitch"},
    {"id": "autonoe", "name": "Autonoe", "description": "Female, bright, mid pitch"},
    {"id": "callirrhoe", "name": "Callirrhoe", "description": "Female, easy-going, mid pitch"},
    {"id": "charon", "name": "Charon", "description": "Male, informative, lower pitch"},
    {"id": "despina", "name": "Despina", "description": "Female, smooth, mid pitch"},
    {"id": "enceladus", "name": "Enceladus", "description": "Male, breathy, lower pitch"},
    {"id": "erinome", "name": "Erinome", "description": "Female, clear, mid pitch"},
    {"id": "fenrir", "name": "Fenrir", "description": "Male, excitable, younger pitch"},
    {"id": "gacrux", "name": "Gacrux", "description": "Female, mature, mid pitch"},
    {"id": "iapetus", "name": "Iapetus", "description": "Male, clear, mid-low pitch"},
    {"id": "kore", "name": "Kore", "description": "Female, firm, mid pitch"},
    {"id": "laomedeia", "name": "Laomedeia", "description": "Female, upbeat, mid-high pitch"},
    {"id": "leda", "name": "Leda", "description": "Female, youthful, mid-high pitch"},
    {"id": "orus", "name": "Orus", "description": "Male, firm, mid-low pitch"},
    {"id": "puck", "name": "Puck", "description": "Male, upbeat, mid pitch"},
    {"id": "pulcherrima", "name": "Pulcherrima", "description": "Ungendered, forward, mid-high pitch"},
    {"id": "rasalgethi", "name": "Rasalgethi", "description": "Male, informative, mid pitch"},
    {"id": "sadachbia", "name": "Sadachbia", "description": "Male, lively, low pitch"},
    {"id": "sadaltager", "name": "Sadaltager", "description": "Male, knowledgeable, mid pitch"},
    {"id": "schedar", "name": "Schedar", "description": "Male, even, mid-low pitch"},
    {"id": "sulafat", "name": "Sulafat", "description": "Female, warm, mid pitch"},
    {"id": "umbriel", "name": "Umbriel", "description": "Male, smooth, lower pitch"},
    {"id": "vindemiatrix", "name": "Vindemiatrix", "description": "Female, gentle, mid pitch"},
    {"id": "zephyr", "name": "Zephyr", "description": "Female, bright, mid-high pitch"},
    {"id": "zubenelgenubi", "name": "Zubenelgenubi", "description": "Male, casual, mid-low pitch"},
)

_BUILTIN_VOICE_BY_LOWER: Dict[str, Dict[str, Any]] = {
    item["id"]: item for item in BUILTIN_VOICES
}

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# Inline prompt mention syntax: @character_1, @referenceAudio_1, @voice_1, @referenceImage_1
_INLINE_MENTION_RE = re.compile(
    r"@(?P<kind>character|referenceAudio|voice|referenceImage)_(?P<index>[1-9][0-9]*)\b"
)


# ---------------------------------------------------------------------------
# Pure normalization helpers
# ---------------------------------------------------------------------------


def clean_project_id(project_id: Optional[str]) -> str:
    cleaned = str(project_id or "").strip()
    if cleaned.startswith("projects/"):
        cleaned = cleaned[len("projects/") :].strip()
    return cleaned


def normalize_voice_wire_id(voice: Optional[str]) -> str:
    """Normalize a voice identifier to Flow's wire format (e.g. 'Aoede' / 'voices/aoede' -> 'aoede').

    Custom voice UUIDs preserve their stripped value (without 'voices/' or path prefix).
    """
    cleaned = str(voice or "").strip()
    if not cleaned:
        return ""
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    if not cleaned:
        return ""
    if _UUID_RE.match(cleaned):
        return cleaned
    return cleaned.lower()


def normalize_voice_display_name(voice: Optional[str]) -> Optional[str]:
    """Return canonical Capitalized voice display name (e.g. 'aoede' -> 'Aoede')."""
    wire = normalize_voice_wire_id(voice)
    if not wire:
        return None
    builtin = _BUILTIN_VOICE_BY_LOWER.get(wire.lower())
    if builtin:
        return builtin["name"]
    if _UUID_RE.match(wire):
        return wire
    return wire[:1].upper() + wire[1:]


def voice_sample_url(voice: Optional[str]) -> Optional[str]:
    """Return Flow's static gstatic sample WAV URL for a built-in voice."""
    display = normalize_voice_display_name(voice)
    if not display or _UUID_RE.match(display):
        return None
    return f"{VOICE_SAMPLE_BASE_URL}/{display}.wav"


def _parse_proto_timestamp(value: Any) -> Optional[str]:
    """Convert protobuf [seconds, nanos] timestamp array to ISO-8601 UTC string."""
    if not isinstance(value, list) or not value or not isinstance(value[0], (int, float)):
        return None
    seconds = int(value[0])
    nanos = int(value[1]) if len(value) > 1 and isinstance(value[1], (int, float)) else 0
    try:
        dt = datetime.fromtimestamp(seconds + nanos / 1_000_000_000.0, tz=timezone.utc)
        return dt.isoformat().replace("+00:00", "Z")
    except (OverflowError, OSError, ValueError):
        return None


def _as_list(node: Any) -> Optional[List[Any]]:
    return node if isinstance(node, list) else None


def _as_nonempty_str(node: Any) -> Optional[str]:
    if isinstance(node, str):
        stripped = node.strip()
        return stripped or None
    return None


def _normalize_id_list(values: Optional[Sequence[Any]]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in values or []:
        if isinstance(item, dict):
            raw = (
                item.get("entityId")
                or item.get("entity_id")
                or item.get("characterId")
                or item.get("character_id")
                or item.get("mediaId")
                or item.get("media_id")
                or item.get("voiceId")
                or item.get("voice_id")
                or item.get("id")
                or ""
            )
        else:
            raw = item
        cleaned = str(raw or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def extract_character_and_audio_refs(
    *,
    character_ids: Optional[Sequence[Any]] = None,
    reference_audio_id: Optional[str] = None,
    reference_audio_ids: Optional[Sequence[Any]] = None,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[str]]:
    """Collect deduplicated character entity IDs and audio/voice reference IDs.

    Accepts both list forms (`character_ids`, `reference_audio_ids`, `reference_audio_id`)
    and numbered useapi-style keys (`character_1`..`character_10`, `referenceAudio_1`..`referenceAudio_3`).
    """
    chars: List[Any] = list(character_ids or [])
    audios: List[Any] = []
    if reference_audio_id:
        audios.append(reference_audio_id)
    if reference_audio_ids:
        audios.extend(reference_audio_ids)

    if isinstance(extra_fields, dict):
        for key in ("character_ids", "characterIds", "characters", "entity_ids", "entityIds"):
            val = extra_fields.get(key)
            if isinstance(val, (list, tuple)):
                chars.extend(val)
            elif isinstance(val, str) and val.strip():
                chars.append(val)
        for idx in range(1, 11):
            val = extra_fields.get(f"character_{idx}")
            if val:
                chars.append(val)

        for key in (
            "reference_audio_id",
            "referenceAudioId",
            "reference_audio_ids",
            "referenceAudioIds",
            "audio_reference_ids",
            "audioReferenceIds",
        ):
            val = extra_fields.get(key)
            if isinstance(val, (list, tuple)):
                audios.extend(val)
            elif isinstance(val, str) and val.strip():
                audios.append(val)
        for idx in range(1, 11):
            val = extra_fields.get(f"referenceAudio_{idx}") or extra_fields.get(
                f"reference_audio_{idx}"
            )
            if val:
                audios.append(val)

    normalized_chars = _normalize_id_list(chars)
    normalized_audios = [
        normalize_voice_wire_id(item)
        for item in _normalize_id_list(audios)
        if normalize_voice_wire_id(item)
    ]
    # Preserve order while deduplicating normalized audio IDs
    dedup_audios = list(dict.fromkeys(normalized_audios))
    return normalized_chars, dedup_audios


# ---------------------------------------------------------------------------
# Zzl0ze slot 1 / slot 3 (voices) / slot 5 (characters) parsers
# ---------------------------------------------------------------------------


def parse_zzl0ze_workflow_media_map(payload: Any) -> Dict[str, Dict[str, Any]]:
    """Parse Zzl0ze slot 1 workflows -> {workflow_id: {primaryMediaId, title, entityId}}."""
    top = _as_list(payload)
    if top is None or len(top) <= 1:
        return {}
    workflows = _as_list(top[1]) or []
    result: Dict[str, Dict[str, Any]] = {}
    for raw in workflows:
        row = _as_list(raw)
        if not row:
            continue
        workflow_id = _as_nonempty_str(row[0])
        if not workflow_id:
            continue
        meta = _as_list(row[3]) if len(row) > 3 else None
        title = _as_nonempty_str(meta[0]) if meta else None
        primary_media_id = _as_nonempty_str(meta[4]) if meta and len(meta) > 4 else None
        entity_id = _as_nonempty_str(row[5]) if len(row) > 5 else None
        result[workflow_id] = {
            "workflowId": workflow_id,
            "primaryMediaId": primary_media_id,
            "title": title,
            "entityId": entity_id,
        }
    return result


def parse_zzl0ze_voice_entry(entry: Any) -> Optional[Dict[str, Any]]:
    """Parse one voice row from Zzl0ze slot 3.

    Verified shape (`ffroliva/gflow-cli` + `RohaanA/google-flow-mcp` protocol.test.mjs):
      [voice_id, kind (3=system preset), display_name,
       [voice_id, ..., [10]: [[display_name, description, is_builtin, sample_url]]]]
    """
    cells = _as_list(entry)
    if not cells:
        return None
    raw_id = _as_nonempty_str(cells[0])
    kind = cells[1] if len(cells) > 1 and isinstance(cells[1], int) else None
    display_name = _as_nonempty_str(cells[2]) if len(cells) > 2 else None
    detail = _as_list(cells[3]) if len(cells) > 3 else None

    description: Optional[str] = None
    sample_url: Optional[str] = None
    is_builtin: Optional[bool] = None

    if detail is not None:
        if not raw_id:
            raw_id = _as_nonempty_str(detail[0])
        labels = _as_list(detail[10]) if len(detail) > 10 else None
        first_label = _as_list(labels[0]) if labels else None
        if first_label:
            if not display_name:
                display_name = _as_nonempty_str(first_label[0])
            if len(first_label) > 1:
                description = _as_nonempty_str(first_label[1])
            if len(first_label) > 2 and isinstance(first_label[2], bool):
                is_builtin = first_label[2]
            if len(first_label) > 3:
                sample_url = _as_nonempty_str(first_label[3])

    if not display_name and not raw_id:
        return None

    wire_id = normalize_voice_wire_id(raw_id or display_name)
    if not display_name:
        display_name = normalize_voice_display_name(wire_id) or wire_id

    if is_builtin is None:
        is_builtin = kind == 3 or wire_id.lower() in _BUILTIN_VOICE_BY_LOWER
    source = "system" if is_builtin else "user"

    if not description and wire_id.lower() in _BUILTIN_VOICE_BY_LOWER:
        description = _BUILTIN_VOICE_BY_LOWER[wire_id.lower()]["description"]
    if not sample_url and source == "system":
        sample_url = voice_sample_url(display_name)

    out: Dict[str, Any] = {
        "id": wire_id,
        "voiceId": wire_id,
        "name": display_name,
        "displayName": display_name,
        "source": source,
        "isBuiltin": bool(is_builtin),
    }
    if kind is not None:
        out["kind"] = kind
    if description:
        out["description"] = description
    if sample_url:
        out["sampleUrl"] = sample_url
    return out


def parse_zzl0ze_voices(
    payload: Any,
    *,
    source: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Parse Zzl0ze slot 3 voice catalog into normalized voice dicts."""
    top = _as_list(payload)
    if top is None or len(top) <= 3:
        return []
    raw_voices = _as_list(top[3]) or []
    source_filter = str(source or "").strip().lower() or None
    voices: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw_voices:
        parsed = parse_zzl0ze_voice_entry(entry)
        if not parsed:
            continue
        vid = parsed["id"]
        if vid in seen:
            continue
        if source_filter and parsed.get("source") != source_filter:
            continue
        seen.add(vid)
        voices.append(parsed)
    return voices


def parse_entity_row(
    row: Any,
    *,
    workflow_media_map: Optional[Dict[str, Dict[str, Any]]] = None,
    active_only: bool = True,
) -> Optional[Dict[str, Any]]:
    """Parse one entity row from Zzl0ze slot 5, C4BZMd, rzMKMb, JCZWLc, or DLs3dd.

    Verified shape (`_.oy` in live bundle + `gflow-cli` + `google-flow-mcp`):
      [project_id, entity_id, collection_id,
       [entity_type (1=CHARACTER), display_name, [image_refs, audio_refs, personality_notes],
        is_favorited?, is_archived?],
       thumbnail_media_id?, [width, height]?, created_ts?, updated_ts?]
    """
    cells = _as_list(row)
    if not cells or len(cells) < 4:
        return None
    project_id = _as_nonempty_str(cells[0])
    entity_id = _as_nonempty_str(cells[1])
    collection_id = _as_nonempty_str(cells[2])
    info = _as_list(cells[3])
    if not project_id or not entity_id or not info or len(info) < 2:
        return None

    entity_type = info[0] if isinstance(info[0], int) else None
    if entity_type != ENTITY_TYPE_CHARACTER:
        return None

    is_favorited = bool(len(info) > 3 and info[3] is True)
    is_archived = bool(len(info) > 4 and info[4] is True)
    if active_only and is_archived:
        return None

    display_name = str(info[1] or "") if isinstance(info[1], str) else ""
    parts = _as_list(info[2]) if len(info) > 2 else None
    parts = parts or []

    # parts[0]: image references -> [[workflow_id, ...], ...]
    workflow_ids: List[str] = []
    raw_images = _as_list(parts[0]) if len(parts) > 0 else None
    for ref in raw_images or []:
        ref_cells = _as_list(ref)
        if ref_cells:
            wf_id = _as_nonempty_str(ref_cells[0])
            if wf_id:
                workflow_ids.append(wf_id)

    # Cross-reference workflow_ids -> primaryMediaIds from Zzl0ze slot 1
    media_ids: List[str] = []
    if workflow_media_map:
        for wf_id in workflow_ids:
            wf_entry = workflow_media_map.get(wf_id)
            if wf_entry and wf_entry.get("primaryMediaId"):
                media_ids.append(str(wf_entry["primaryMediaId"]))

    # parts[1]: audio references -> [[audio_media_id_or_none, wire_voice_id], ...]
    voice_wire_id: Optional[str] = None
    voice_media_id: Optional[str] = None
    raw_audios = _as_list(parts[1]) if len(parts) > 1 else None
    if raw_audios:
        first_audio = _as_list(raw_audios[0])
        if first_audio:
            voice_media_id = _as_nonempty_str(first_audio[0])
            if len(first_audio) > 1:
                voice_wire_id = _as_nonempty_str(first_audio[1])
            if not voice_wire_id and voice_media_id:
                voice_wire_id = voice_media_id

    personality = _as_nonempty_str(parts[2]) if len(parts) > 2 else None
    thumbnail_media_id = _as_nonempty_str(cells[4]) if len(cells) > 4 else None
    dims_raw = _as_list(cells[5]) if len(cells) > 5 else None
    thumbnail_dimensions: Optional[Dict[str, int]] = None
    if (
        dims_raw
        and len(dims_raw) >= 2
        and isinstance(dims_raw[0], (int, float))
        and isinstance(dims_raw[1], (int, float))
    ):
        thumbnail_dimensions = {"width": int(dims_raw[0]), "height": int(dims_raw[1])}

    created_at = _parse_proto_timestamp(cells[6]) if len(cells) > 6 else None
    updated_at = _parse_proto_timestamp(cells[7]) if len(cells) > 7 else None

    character: Dict[str, Any] = {
        "id": entity_id,
        "entityId": entity_id,
        "projectId": project_id,
        "entityType": "CHARACTER",
        "displayName": display_name,
        "name": display_name,
        "workflowIds": workflow_ids,
        "mediaIds": media_ids,
        "isFavorited": is_favorited,
        "isArchived": is_archived,
    }
    if collection_id:
        character["collectionId"] = collection_id
    if voice_wire_id:
        character["voice"] = normalize_voice_wire_id(voice_wire_id)
        character["voiceName"] = normalize_voice_display_name(voice_wire_id)
    if voice_media_id:
        character["voiceMediaId"] = voice_media_id
    if personality is not None:
        character["personality"] = personality
    if thumbnail_media_id:
        character["thumbnailMediaId"] = thumbnail_media_id
    if thumbnail_dimensions:
        character["thumbnailDimensions"] = thumbnail_dimensions
    if created_at:
        character["createdAt"] = created_at
    if updated_at:
        character["updatedAt"] = updated_at
    return character


def parse_zzl0ze_characters(
    payload: Any,
    *,
    active_only: bool = True,
) -> List[Dict[str, Any]]:
    """Parse Zzl0ze slot 5 characters and join slot 1 workflow primary media IDs."""
    top = _as_list(payload)
    if top is None or len(top) <= 5:
        return []
    workflow_media_map = parse_zzl0ze_workflow_media_map(top)
    raw_rows = _as_list(top[5]) or []
    characters: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw_rows:
        parsed = parse_entity_row(
            row,
            workflow_media_map=workflow_media_map,
            active_only=active_only,
        )
        if not parsed:
            continue
        eid = parsed["entityId"]
        if eid in seen:
            continue
        seen.add(eid)
        characters.append(parsed)
    return characters


# ---------------------------------------------------------------------------
# Pure RPC payload builders
# ---------------------------------------------------------------------------


def build_zzl0ze_argument(project_id: str) -> List[Any]:
    """Build Zzl0ze (`GetProjectContents`) argument requesting project contents + entities + voices."""
    cleaned = clean_project_id(project_id)
    if not cleaned:
        raise ValueError("project_id cannot be empty")
    return [f"projects/{cleaned}", None, None, None, [1]]


def build_create_entity_argument(
    project_id: str,
    display_name: str = "Untitled character",
    *,
    entity_type: int = ENTITY_TYPE_CHARACTER,
    collection_id: Optional[str] = None,
) -> List[Any]:
    """Build C4BZMd (`EntityService.CreateEntity`) request payload (`Y4b`).

    Wire shape: `[[project_id, null, collection_id, [entity_type, display_name, []]]]`
    """
    cleaned = clean_project_id(project_id)
    if not cleaned:
        raise ValueError("project_id cannot be empty")
    name = str(display_name or "").strip() or "Untitled character"
    entity_payload: List[Any] = [
        cleaned,
        None,
        str(collection_id).strip() or None if collection_id else None,
        [int(entity_type), name, []],
    ]
    return [entity_payload]


def build_list_entities_argument(project_id: str) -> List[Any]:
    """Build DLs3dd (`EntityService.ListEntities`) request payload (`_.D5b`)."""
    cleaned = clean_project_id(project_id)
    if not cleaned:
        raise ValueError("project_id cannot be empty")
    return [None, None, cleaned]


def build_get_entity_argument(project_id: str, entity_id: str) -> List[Any]:
    """Build JCZWLc (`EntityService.GetEntity`) request payload (`q5b`)."""
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    if not cleaned_pid:
        raise ValueError("project_id cannot be empty")
    if not cleaned_eid:
        raise ValueError("entity_id cannot be empty")
    return [None, cleaned_pid, cleaned_eid]


def build_update_entity_argument(
    project_id: str,
    entity_id: str,
    *,
    display_name: Optional[str] = None,
    voice: Optional[str] = None,
    clear_voice: bool = False,
    personality: Optional[str] = None,
    is_favorited: Optional[bool] = None,
    is_archived: Optional[bool] = None,
    collection_id: Optional[str] = None,
) -> List[Any]:
    """Build rzMKMb (`EntityService.UpdateEntity`) request payload (`K4b`).

    Matches live `iM` / `t9b` in Dec 2026 bundle and `gflow-cli` / `google-flow-mcp` captures:
      - name:        `[[pid, eid, null, [1, "Maya"]], [["entity_info.display_name"]]]`
      - voice:       `[[pid, eid, null, [1, null, [null, [[null, "aoede"]]]]], [["entity_info.character_info.audio_references"]]]`
      - personality: `[[pid, eid, null, [1, null, [null, null, "Upbeat"]]], [["entity_info.character_info.personality_notes"]]]`
    """
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    if not cleaned_pid:
        raise ValueError("project_id cannot be empty")
    if not cleaned_eid:
        raise ValueError("entity_id cannot be empty")

    masks: List[str] = []
    name_val: Optional[str] = None
    if display_name is not None:
        name_val = str(display_name)
        masks.append(MASK_DISPLAY_NAME)

    audio_refs: Optional[List[Any]] = None
    if clear_voice:
        audio_refs = []
        masks.append(MASK_AUDIO_REFERENCES)
    elif voice is not None:
        wire_voice = normalize_voice_wire_id(voice)
        if not wire_voice:
            audio_refs = []
        elif _UUID_RE.match(wire_voice):
            # Custom voice media UUID vs preset voice ID
            audio_refs = [[wire_voice, None]]
        else:
            audio_refs = [[None, wire_voice]]
        masks.append(MASK_AUDIO_REFERENCES)

    personality_val: Optional[str] = None
    if personality is not None:
        personality_val = str(personality)
        masks.append(MASK_PERSONALITY_NOTES)

    if is_favorited is not None:
        masks.append(MASK_IS_FAVORITED)
    if is_archived is not None:
        masks.append(MASK_IS_ARCHIVED)

    if not masks:
        raise ValueError("At least one field must be provided to update an entity")

    character_info: Optional[List[Any]] = None
    if audio_refs is not None or personality_val is not None:
        character_info = [None, audio_refs, personality_val]
        while character_info and character_info[-1] is None:
            character_info.pop()

    entity_info: List[Any] = [ENTITY_TYPE_CHARACTER, name_val]
    if character_info is not None or is_favorited is not None or is_archived is not None:
        entity_info.append(character_info)
    if is_favorited is not None or is_archived is not None:
        entity_info.append(bool(is_favorited) if is_favorited is not None else None)
    if is_archived is not None:
        entity_info.append(bool(is_archived))

    entity_msg: List[Any] = [
        cleaned_pid,
        cleaned_eid,
        str(collection_id).strip() or None if collection_id else None,
        entity_info,
    ]
    return [entity_msg, [masks]]


def build_delete_entity_argument(
    project_id: str,
    entity_ids: Sequence[str],
) -> List[Any]:
    """Build cz8Z4b (`FlowService.BatchDeleteAssets`) payload for deleting entities.

    Verified in live `t8b` (`d = _.nw(d, 3, projectId); d = _.pw(d, 4, entityIds)`)
    and `ffroliva/gflow-cli` spike:
      `[null, null, project_id, [entity_id, ...]]`
    """
    cleaned_pid = clean_project_id(project_id)
    cleaned_ids = [str(eid).strip() for eid in entity_ids if str(eid or "").strip()]
    if not cleaned_pid:
        raise ValueError("project_id cannot be empty")
    if not cleaned_ids:
        raise ValueError("entity_ids cannot be empty")
    return [None, None, cleaned_pid, cleaned_ids]


def build_character_slot_destination(
    entity_id: str,
    slot_index: int = 0,
    *,
    session_id: Optional[str] = None,
) -> List[Any]:
    """Build Flow's `tL` entity-slot destination message (`SVb`/`EVb`/`FVb`/`HVb`).

    Wire shape: `[session_id_or_none, null, [entity_id, [slot_index]]]`
    - Used in `Sc7aEb` field 8 (idx 7) with `session_id=None`
    - Used in `maseQ` field 10 (idx 9) with `session_id=None`
    - Used in `ogiZ0b` outer field 5 (idx 4) with `session_id=<uuid>`
    """
    cleaned_eid = str(entity_id or "").strip()
    if not cleaned_eid:
        raise ValueError("entity_id cannot be empty")
    slot = max(0, int(slot_index or 0))
    return [
        str(session_id).strip() if session_id else None,
        None,
        [cleaned_eid, [slot]],
    ]


def build_copy_media_to_character_slot_argument(
    project_id: str,
    entity_id: str,
    source_media_id: str,
    *,
    slot_index: int = 0,
    workflow_uuid: Optional[str] = None,
    media_uuid: Optional[str] = None,
    source_project_resource: Optional[str] = None,
) -> List[Any]:
    """Build Sc7aEb (`copy_media_into_entity`, `Z9b`/`V2b` in live bundle) request payload.

    Protobuf `_.GZa` field mapping:
      - field 1 (idx 0): source media_id
      - field 4 (idx 3): destination project_id
      - field 8 (idx 7): destination `tL` = `[null, null, [entity_id, [slot_index]]]`
      - field 10 (idx 9): client-generated workflow UUID
      - field 11 (idx 10): client-generated media UUID
      - field 12 (idx 11): optional source project resource (`projects/<id>`)
    """
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    cleaned_mid = str(source_media_id or "").strip()
    if not cleaned_pid:
        raise ValueError("project_id cannot be empty")
    if not cleaned_eid:
        raise ValueError("entity_id cannot be empty")
    if not cleaned_mid:
        raise ValueError("source_media_id cannot be empty")

    dest = build_character_slot_destination(cleaned_eid, slot_index=slot_index)
    wf_id = str(workflow_uuid or uuid.uuid4()).upper()
    m_id = str(media_uuid or uuid.uuid4()).upper()
    argument: List[Any] = [
        cleaned_mid,
        None,
        None,
        cleaned_pid,
        None,
        None,
        None,
        dest,
        None,
        wf_id,
        m_id,
    ]
    if source_project_resource:
        src = str(source_project_resource).strip()
        if src:
            argument.append(src)
    return argument


def build_clear_character_slot_argument(
    project_id: str,
    entity_id: str,
    slot_index: int = 0,
) -> List[Any]:
    """Build LXpojc (`clear_character_reference_slot`, `F6b`/`e5b` in live bundle) payload."""
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    if not cleaned_pid:
        raise ValueError("project_id cannot be empty")
    if not cleaned_eid:
        raise ValueError("entity_id cannot be empty")
    return [None, cleaned_pid, cleaned_eid, max(0, int(slot_index or 0))]


# ---------------------------------------------------------------------------
# Payload helpers for @character_N, @referenceAudio_N (referenceAudio_1)
# ---------------------------------------------------------------------------


def encode_entity_references(
    character_ids: Optional[Sequence[str]],
) -> Optional[List[List[str]]]:
    """Encode character entity IDs for Flow's `referenceEntities` field (`qVb` / `hfb`): `[[entity_id], ...]`."""
    cleaned = _normalize_id_list(character_ids)
    return [[eid] for eid in cleaned] if cleaned else None


def encode_audio_references(
    reference_audio_ids: Optional[Sequence[str]],
) -> Optional[List[List[str]]]:
    """Encode audio/voice IDs for Flow's `referenceAudios` field (`sVb`): `[[audio_id], ...]`.

    Applies Flow's `_.jr` normalization (stripping any `voices/` path prefix).
    """
    cleaned: List[str] = []
    seen: set[str] = set()
    for raw in reference_audio_ids or []:
        wire = normalize_voice_wire_id(raw)
        if wire and wire not in seen:
            seen.add(wire)
            cleaned.append(wire)
    return [[aid] for aid in cleaned] if cleaned else None


def build_structured_prompt_with_mentions(
    prompt: str,
    *,
    character_ids: Optional[Sequence[str]] = None,
    character_handles: Optional[Dict[str, str]] = None,
    reference_audio_ids: Optional[Sequence[str]] = None,
    reference_audio_handles: Optional[Dict[str, str]] = None,
    reference_media_ids: Optional[Sequence[str]] = None,
) -> List[Any]:
    """Build Flow's `_.$r` StructuredPrompt array (`[parts]`) with inline mentions.

    Verified from `_.pH` & `_.RCa` in live Dec 2026 `AiSandboxAngularFrontend` bundle:
    - Plain text part (`_.cWa` field 1): `[text]`
    - Reference mention part (`_.cWa` field 2 -> `_.bWa` oneof `[1..5]`):
        - Media (`@referenceImage_N`, field 1): `[None, [[media_id, handle]]]`
        - Audio/voice (`@referenceAudio_N` / `@voice_N`, field 2): `[None, [None, [audio_id, handle]]]`
        - Character (`@character_N`, field 3): `[None, [None, None, [entity_id, handle]]]`

    If no resolvable `@character_N` / `@referenceAudio_N` / `@voice_N` / `@referenceImage_N`
    tokens appear in `prompt`, returns `[[[str(prompt or "")]]]` (exact legacy format).
    """
    text = str(prompt or "")
    chars = _normalize_id_list(character_ids)
    audios = [
        normalize_voice_wire_id(a)
        for a in _normalize_id_list(reference_audio_ids)
        if normalize_voice_wire_id(a)
    ]
    medias = _normalize_id_list(reference_media_ids)

    if not chars and not audios and not medias:
        return [[[text]]]

    parts: List[List[Any]] = []
    cursor = 0
    matched_any = False

    def _append_text(segment: str) -> None:
        if not segment:
            return
        if parts and len(parts[-1]) == 1 and isinstance(parts[-1][0], str):
            parts[-1][0] += segment
        else:
            parts.append([segment])

    for match in _INLINE_MENTION_RE.finditer(text):
        kind = match.group("kind")
        slot = int(match.group("index")) - 1
        mention_part: Optional[List[Any]] = None

        if kind == "character" and 0 <= slot < len(chars):
            entity_id = chars[slot]
            handle = (character_handles or {}).get(entity_id) or f"character_{slot + 1}"
            mention_part = [None, [None, None, [entity_id, handle]]]
        elif kind in ("referenceAudio", "voice") and 0 <= slot < len(audios):
            audio_id = audios[slot]
            handle = (
                (reference_audio_handles or {}).get(audio_id)
                or normalize_voice_display_name(audio_id)
                or f"referenceAudio_{slot + 1}"
            )
            mention_part = [None, [None, [audio_id, handle]]]
        elif kind == "referenceImage" and 0 <= slot < len(medias):
            media_id = medias[slot]
            mention_part = [None, [[media_id, f"referenceImage_{slot + 1}"]]]

        if mention_part is None:
            continue

        matched_any = True
        _append_text(text[cursor : match.start()])
        parts.append(mention_part)
        cursor = match.end()

    if not matched_any:
        return [[[text]]]

    _append_text(text[cursor:])
    return [parts or [[""]]]


# ---------------------------------------------------------------------------
# Async FlowClient RPC wrappers
# ---------------------------------------------------------------------------


async def list_project_voices(
    client: Any,
    st: str,
    project_id: str,
    *,
    source: Optional[str] = None,
    include_builtin_fallback: bool = True,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """List Flow voices from Zzl0ze slot 3 for a project."""
    cleaned_pid = clean_project_id(project_id)
    payload = await client._current_rpc(
        rpc_id=RPC_PROJECT_CONTENTS,
        argument=build_zzl0ze_argument(cleaned_pid),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )
    voices = parse_zzl0ze_voices(payload, source=source)
    source_filter = str(source or "").strip().lower() or None
    if not voices and include_builtin_fallback and source_filter != "user":
        voices = [
            {
                "id": item["id"],
                "voiceId": item["id"],
                "name": item["name"],
                "displayName": item["name"],
                "source": "system",
                "isBuiltin": True,
                "kind": 3,
                "description": item["description"],
                "sampleUrl": voice_sample_url(item["name"]),
            }
            for item in BUILTIN_VOICES
        ]
    return {
        "voices": voices,
        "count": len(voices),
        "projectId": cleaned_pid,
        "frontendRpc": RPC_PROJECT_CONTENTS,
    }


async def list_project_characters(
    client: Any,
    st: str,
    project_id: str,
    *,
    include_archived: bool = False,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """List Flow characters from Zzl0ze slot 5 (with slot 1 workflow media mapping)."""
    cleaned_pid = clean_project_id(project_id)
    payload = await client._current_rpc(
        rpc_id=RPC_PROJECT_CONTENTS,
        argument=build_zzl0ze_argument(cleaned_pid),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )
    characters = parse_zzl0ze_characters(payload, active_only=not include_archived)
    return {
        "characters": characters,
        "count": len(characters),
        "projectId": cleaned_pid,
        "frontendRpc": RPC_PROJECT_CONTENTS,
    }


async def list_flow_entities(
    client: Any,
    st: str,
    project_id: str,
    *,
    include_archived: bool = False,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """List Flow entities via DLs3dd (`EntityService.ListEntities`) with Zzl0ze slot 5 fallback."""
    cleaned_pid = clean_project_id(project_id)
    try:
        payload = await client._current_rpc(
            rpc_id=RPC_LIST_ENTITIES,
            argument=build_list_entities_argument(cleaned_pid),
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=cleaned_pid,
        )
        rows = _as_list(payload[0]) if isinstance(payload, list) and payload and isinstance(payload[0], list) else _as_list(payload)
        parsed: List[Dict[str, Any]] = []
        for row in rows or []:
            item = parse_entity_row(row, active_only=not include_archived)
            if item:
                parsed.append(item)
        if parsed:
            return {
                "characters": parsed,
                "count": len(parsed),
                "projectId": cleaned_pid,
                "frontendRpc": RPC_LIST_ENTITIES,
            }
    except Exception:
        pass
    return await list_project_characters(
        client,
        st,
        cleaned_pid,
        include_archived=include_archived,
        google_cookies=google_cookies,
        token_id=token_id,
    )


async def get_flow_entity(
    client: Any,
    st: str,
    project_id: str,
    entity_id: str,
    *,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Fetch a single entity via JCZWLc (`EntityService.GetEntity`)."""
    cleaned_pid = clean_project_id(project_id)
    payload = await client._current_rpc(
        rpc_id=RPC_GET_ENTITY,
        argument=build_get_entity_argument(cleaned_pid, entity_id),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )
    row = payload[0] if isinstance(payload, list) and payload else payload
    parsed = parse_entity_row(row, active_only=False)
    if not parsed:
        raise RuntimeError(f"Flow entity not found or invalid response for {entity_id}")
    parsed["frontendRpc"] = RPC_GET_ENTITY
    return parsed


async def create_flow_entity(
    client: Any,
    at: str,
    project_id: str,
    display_name: str = "Untitled character",
    *,
    entity_type: int = ENTITY_TYPE_CHARACTER,
    voice: Optional[str] = None,
    personality: Optional[str] = None,
    collection_id: Optional[str] = None,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> str:
    """Create a new Flow character entity via C4BZMd (and optional rzMKMb patch).

    Returns the created entity UUID (`entity_id`).
    """
    cleaned_pid = clean_project_id(project_id)
    payload = await client._current_rpc(
        rpc_id=RPC_CREATE_ENTITY,
        argument=build_create_entity_argument(
            cleaned_pid,
            display_name=display_name,
            entity_type=entity_type,
            collection_id=collection_id,
        ),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )
    row = payload[0] if isinstance(payload, list) and payload and isinstance(payload[0], list) else payload
    entity_id = ""
    if isinstance(row, list) and len(row) > 1 and isinstance(row[1], str):
        entity_id = row[1].strip()
    if not entity_id and hasattr(client, "_find_uuid_value"):
        entity_id = client._find_uuid_value(payload, excluded={cleaned_pid})
    if not entity_id:
        raise RuntimeError("Flow C4BZMd CreateEntity response missing entityId")

    if voice is not None or personality is not None:
        await update_flow_entity(
            client,
            at,
            cleaned_pid,
            entity_id,
            voice=voice,
            personality=personality,
            google_cookies=google_cookies,
            token_id=token_id,
        )
    return entity_id


async def update_flow_entity(
    client: Any,
    at: str,
    project_id: str,
    entity_id: str,
    *,
    display_name: Optional[str] = None,
    voice: Optional[str] = None,
    clear_voice: bool = False,
    personality: Optional[str] = None,
    is_favorited: Optional[bool] = None,
    is_archived: Optional[bool] = None,
    collection_id: Optional[str] = None,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Update a Flow character entity via rzMKMb (`EntityService.UpdateEntity`)."""
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    payload = await client._current_rpc(
        rpc_id=RPC_UPDATE_ENTITY,
        argument=build_update_entity_argument(
            cleaned_pid,
            cleaned_eid,
            display_name=display_name,
            voice=voice,
            clear_voice=clear_voice,
            personality=personality,
            is_favorited=is_favorited,
            is_archived=is_archived,
            collection_id=collection_id,
        ),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )
    row = payload[0] if isinstance(payload, list) and payload and isinstance(payload[0], list) else payload
    parsed = parse_entity_row(row, active_only=False)
    if parsed:
        parsed["frontendRpc"] = RPC_UPDATE_ENTITY
        return parsed
    return {
        "id": cleaned_eid,
        "entityId": cleaned_eid,
        "projectId": cleaned_pid,
        "raw": payload,
        "frontendRpc": RPC_UPDATE_ENTITY,
    }


async def delete_flow_entity(
    client: Any,
    st: str,
    project_id: str,
    entity_id: str,
    *,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Delete a Flow character entity via cz8Z4b (`FlowService.BatchDeleteAssets`)."""
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    await client._current_rpc(
        rpc_id=RPC_DELETE_ASSETS,
        argument=build_delete_entity_argument(cleaned_pid, [cleaned_eid]),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )
    return {
        "deleted": [cleaned_eid],
        "entityId": cleaned_eid,
        "projectId": cleaned_pid,
        "frontendRpc": RPC_DELETE_ASSETS,
    }


async def copy_project_media_to_character_slot(
    client: Any,
    at: str,
    project_id: str,
    entity_id: str,
    source_media_id: str,
    *,
    slot_index: int = 0,
    source_project_id: Optional[str] = None,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Copy an existing project media item into a character image slot via Sc7aEb.

    `slot_index`: 0 = portrait/face slot, 1 = body slot.
    """
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    cleaned_mid = str(source_media_id or "").strip()
    src_resource = None
    if source_project_id:
        cleaned_src = clean_project_id(source_project_id)
        if cleaned_src:
            src_resource = f"projects/{cleaned_src}"

    workflow_uuid = str(uuid.uuid4()).upper()
    media_uuid = str(uuid.uuid4()).upper()
    payload = await client._current_rpc(
        rpc_id=RPC_COPY_MEDIA_INTO_ENTITY,
        argument=build_copy_media_to_character_slot_argument(
            cleaned_pid,
            cleaned_eid,
            cleaned_mid,
            slot_index=slot_index,
            workflow_uuid=workflow_uuid,
            media_uuid=media_uuid,
            source_project_resource=src_resource,
        ),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )

    copied_media_id: Optional[str] = None
    copied_workflow_id: Optional[str] = None
    if isinstance(payload, list):
        if len(payload) > 0 and isinstance(payload[0], list) and payload[0]:
            copied_media_id = _as_nonempty_str(payload[0][0])
            if len(payload[0]) > 2:
                copied_workflow_id = _as_nonempty_str(payload[0][2])
        if len(payload) > 1 and isinstance(payload[1], list) and payload[1]:
            copied_workflow_id = copied_workflow_id or _as_nonempty_str(payload[1][0])

    return {
        "entityId": cleaned_eid,
        "projectId": cleaned_pid,
        "slotIndex": max(0, int(slot_index or 0)),
        "sourceMediaId": cleaned_mid,
        "mediaId": copied_media_id or media_uuid,
        "workflowId": copied_workflow_id or workflow_uuid,
        "raw": payload,
        "frontendRpc": RPC_COPY_MEDIA_INTO_ENTITY,
    }


async def upload_image_to_character_slot(
    client: Any,
    at: str,
    project_id: str,
    entity_id: str,
    image_bytes: bytes,
    *,
    slot_index: int = 0,
    filename: Optional[str] = None,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Upload raw image bytes directly into a character slot via maseQ with tL binding.

    Verified from `W6b` in live Dec 2026 bundle and `ffroliva/gflow-cli` spike:
    `maseQ` argument[9] = `[null, null, [entity_id, [slot_index]]]` binds the upload
    to the character entity without requiring a follow-up `rzMKMb` call.
    """
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    if not cleaned_pid:
        raise ValueError("project_id cannot be empty")
    if not cleaned_eid:
        raise ValueError("entity_id cannot be empty")
    if not image_bytes:
        raise ValueError("image_bytes cannot be empty")

    await client._frontend_cookie(google_cookies, token_id)
    mime_type = client._detect_image_mime_type(image_bytes)
    ext = "png" if "png" in mime_type else ("webp" if "webp" in mime_type else "jpg")
    resolved_filename = str(filename or "").strip() or f"character-slot-{int(slot_index or 0)}.{ext}"
    recaptcha_token, browser_id = await client._get_recaptcha_token(
        cleaned_pid,
        action="UPLOAD_IMAGE",
        token_id=token_id,
        website_url=client._build_flow_frontend_project_page_url(cleaned_pid),
    )
    if not recaptcha_token:
        try:
            await client._notify_browser_captcha_request_finished(browser_id)
        except Exception:
            pass
        raise RuntimeError("Failed to obtain reCAPTCHA token for character image upload")

    try:
        if browser_id is not None:
            await client._notify_browser_captcha_request_finished(browser_id)
            browser_id = None
        context = client._frontend_project_context(cleaned_pid, recaptcha_token)
        dest = build_character_slot_destination(cleaned_eid, slot_index=slot_index)
        wf_uuid = str(uuid.uuid4()).upper()
        media_uuid = str(uuid.uuid4()).upper()
        payload = await client._current_rpc(
            rpc_id=RPC_UPLOAD_IMAGE,
            argument=[
                context,
                base64.b64encode(image_bytes).decode("ascii"),
                mime_type,
                1,
                None,
                None,
                None,
                None,
                resolved_filename,
                dest,
                wf_uuid,
                media_uuid,
            ],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=cleaned_pid,
            timeout=max(client._get_control_plane_timeout(), 90),
        )
    finally:
        if browser_id is not None:
            await client._notify_browser_captcha_request_finished(browser_id)

    uploaded_media_id: Optional[str] = None
    uploaded_workflow_id: Optional[str] = None
    if isinstance(payload, list):
        if len(payload) > 0 and isinstance(payload[0], list) and payload[0]:
            uploaded_media_id = _as_nonempty_str(payload[0][0])
            if len(payload[0]) > 2:
                uploaded_workflow_id = _as_nonempty_str(payload[0][2])
        if len(payload) > 1 and isinstance(payload[1], list) and payload[1]:
            uploaded_workflow_id = uploaded_workflow_id or _as_nonempty_str(payload[1][0])
    if not uploaded_media_id and hasattr(client, "_find_uuid_value"):
        uploaded_media_id = client._find_uuid_value(payload, excluded={cleaned_pid, cleaned_eid})

    return {
        "entityId": cleaned_eid,
        "projectId": cleaned_pid,
        "slotIndex": max(0, int(slot_index or 0)),
        "mediaId": uploaded_media_id or media_uuid,
        "workflowId": uploaded_workflow_id or wf_uuid,
        "raw": payload,
        "frontendRpc": RPC_UPLOAD_IMAGE,
    }


async def clear_character_reference_slot(
    client: Any,
    at: str,
    project_id: str,
    entity_id: str,
    *,
    slot_index: int = 0,
    google_cookies: Optional[str] = None,
    token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Clear a character image slot via LXpojc."""
    cleaned_pid = clean_project_id(project_id)
    cleaned_eid = str(entity_id or "").strip()
    payload = await client._current_rpc(
        rpc_id=RPC_CLEAR_CHARACTER_SLOT,
        argument=build_clear_character_slot_argument(
            cleaned_pid, cleaned_eid, slot_index=slot_index
        ),
        google_cookies=google_cookies,
        token_id=token_id,
        project_id=cleaned_pid,
    )
    row = payload[0] if isinstance(payload, list) and payload and isinstance(payload[0], list) else payload
    parsed = parse_entity_row(row, active_only=False)
    if parsed:
        parsed["frontendRpc"] = RPC_CLEAR_CHARACTER_SLOT
        return parsed
    return {
        "entityId": cleaned_eid,
        "projectId": cleaned_pid,
        "slotIndex": max(0, int(slot_index or 0)),
        "raw": payload,
        "frontendRpc": RPC_CLEAR_CHARACTER_SLOT,
    }


__all__ = [
    "BUILTIN_VOICES",
    "ENTITY_TYPE_CHARACTER",
    "MASK_AUDIO_REFERENCES",
    "MASK_DISPLAY_NAME",
    "MASK_IS_ARCHIVED",
    "MASK_IS_FAVORITED",
    "MASK_PERSONALITY_NOTES",
    "RPC_CLEAR_CHARACTER_SLOT",
    "RPC_COPY_ENTITY",
    "RPC_COPY_MEDIA_INTO_ENTITY",
    "RPC_CREATE_ENTITY",
    "RPC_DELETE_ASSETS",
    "RPC_GET_ENTITY",
    "RPC_LIST_ENTITIES",
    "RPC_PROJECT_CONTENTS",
    "RPC_UPDATE_ENTITY",
    "RPC_UPLOAD_IMAGE",
    "VOICE_SAMPLE_BASE_URL",
    "build_character_slot_destination",
    "build_clear_character_slot_argument",
    "build_copy_media_to_character_slot_argument",
    "build_create_entity_argument",
    "build_delete_entity_argument",
    "build_get_entity_argument",
    "build_list_entities_argument",
    "build_structured_prompt_with_mentions",
    "build_update_entity_argument",
    "build_zzl0ze_argument",
    "clean_project_id",
    "clear_character_reference_slot",
    "copy_project_media_to_character_slot",
    "create_flow_entity",
    "delete_flow_entity",
    "encode_audio_references",
    "encode_entity_references",
    "extract_character_and_audio_refs",
    "get_flow_entity",
    "list_flow_entities",
    "list_project_characters",
    "list_project_voices",
    "normalize_voice_display_name",
    "normalize_voice_wire_id",
    "parse_entity_row",
    "parse_zzl0ze_characters",
    "parse_zzl0ze_voice_entry",
    "parse_zzl0ze_voices",
    "parse_zzl0ze_workflow_media_map",
    "update_flow_entity",
    "upload_image_to_character_slot",
    "voice_sample_url",
]
