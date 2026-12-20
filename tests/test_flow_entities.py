"""Unit tests for Flow Characters (Entities) & Voice Catalog support."""

import base64
import json
import types
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import flow_entities_routes, routes as api_routes
from src.core.auth import verify_api_key_flexible
from src.services.flow_client import FlowClient
from src.services.flow_entities import (
    BUILTIN_VOICES,
    MASK_AUDIO_REFERENCES,
    MASK_DISPLAY_NAME,
    MASK_IS_ARCHIVED,
    MASK_IS_FAVORITED,
    MASK_PERSONALITY_NOTES,
    RPC_CLEAR_CHARACTER_SLOT,
    RPC_COPY_MEDIA_INTO_ENTITY,
    RPC_CREATE_ENTITY,
    RPC_DELETE_ASSETS,
    RPC_GET_ENTITY,
    RPC_LIST_ENTITIES,
    RPC_PROJECT_CONTENTS,
    RPC_UPDATE_ENTITY,
    RPC_UPLOAD_IMAGE,
    VOICE_SAMPLE_BASE_URL,
    build_character_slot_destination,
    build_clear_character_slot_argument,
    build_copy_media_to_character_slot_argument,
    build_create_entity_argument,
    build_delete_entity_argument,
    build_get_entity_argument,
    build_list_entities_argument,
    build_structured_prompt_with_mentions,
    build_update_entity_argument,
    build_zzl0ze_argument,
    encode_audio_references,
    encode_entity_references,
    extract_character_and_audio_refs,
    normalize_voice_wire_id,
    parse_entity_row,
    parse_zzl0ze_characters,
    parse_zzl0ze_voices,
)
from src.services.generation_handler import GenerationHandler


def _sample_zzl0ze_payload(project_id: str = "11111111-1111-1111-1111-111111111111"):
    """Build a realistic Zzl0ze reply with slot 1 workflows, slot 3 voices, slot 5 characters."""
    wf_face = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    wf_body = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    media_face = "cccccccc-cccc-cccc-cccc-cccccccccccc"
    media_body = "dddddddd-dddd-dddd-dddd-dddddddddddd"
    entity_active = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"
    entity_archived = "ffffffff-ffff-ffff-ffff-ffffffffffff"
    custom_voice_id = "99999999-9999-9999-9999-999999999999"

    slot1_workflows = [
        [wf_face, None, None, ["Maya Portrait", [1760000000, 0], False, None, media_face], project_id, entity_active],
        [wf_body, None, None, ["Maya Full Body", [1760000010, 0], False, None, media_body], project_id, entity_active],
    ]
    slot2_media = [
        [media_face, project_id, wf_face],
        [media_body, project_id, wf_body],
    ]
    slot3_voices = [
        [
            "aoede",
            3,
            "Aoede",
            [
                "aoede", None, None, None, None, None, None, None, None, None,
                [["Aoede", "Female, breezy, mid pitch", True, f"{VOICE_SAMPLE_BASE_URL}/Aoede.wav"]],
            ],
        ],
        [
            "enceladus",
            3,
            "Enceladus",
            [
                "enceladus", None, None, None, None, None, None, None, None, None,
                [["Enceladus", "Male, breathy, lower pitch", True, f"{VOICE_SAMPLE_BASE_URL}/Enceladus.wav"]],
            ],
        ],
        [
            custom_voice_id,
            1,
            "Director Narrator",
            [
                custom_voice_id, None, None, None, None, None, None, None, None, None,
                [["Director Narrator", "Custom studio narration voice", False, "https://storage.example/custom.wav"]],
            ],
        ],
    ]
    slot5_entities = [
        [
            project_id,
            entity_active,
            "collection-1",
            [
                1,
                "Maya",
                [
                    [[wf_face], [wf_body]],
                    [[None, "aoede"]],
                    "Sharp-witted detective wearing a wool trench coat.",
                ],
                True,
                False,
            ],
            media_face,
            [1024, 1024],
            [1760000000, 0],
            [1760000100, 500000000],
        ],
        [
            project_id,
            entity_archived,
            None,
            [
                1,
                "Archived Extra",
                [
                    [],
                    [[custom_voice_id, None]],
                    "",
                ],
                False,
                True,
            ],
            None,
            None,
            [1759990000, 0],
            [1759990100, 0],
        ],
    ]
    return [None, slot1_workflows, slot2_media, slot3_voices, None, slot5_entities]


class Zzl0zeParsingTests(unittest.TestCase):
    def test_builtin_voice_catalog_includes_all_30_voices_and_enceladus(self):
        self.assertEqual(len(BUILTIN_VOICES), 30)
        ids = {v["id"] for v in BUILTIN_VOICES}
        self.assertIn("enceladus", ids)
        self.assertIn("aoede", ids)
        self.assertIn("zephyr", ids)

    def test_parse_zzl0ze_slot3_voices_and_source_filtering(self):
        payload = _sample_zzl0ze_payload()
        all_voices = parse_zzl0ze_voices(payload)
        self.assertEqual(len(all_voices), 3)
        self.assertEqual(all_voices[0]["id"], "aoede")
        self.assertEqual(all_voices[0]["name"], "Aoede")
        self.assertEqual(all_voices[0]["source"], "system")
        self.assertTrue(all_voices[0]["isBuiltin"])
        self.assertEqual(
            all_voices[0]["sampleUrl"], f"{VOICE_SAMPLE_BASE_URL}/Aoede.wav"
        )

        self.assertEqual(all_voices[1]["id"], "enceladus")
        self.assertEqual(all_voices[1]["source"], "system")

        self.assertEqual(all_voices[2]["id"], "99999999-9999-9999-9999-999999999999")
        self.assertEqual(all_voices[2]["name"], "Director Narrator")
        self.assertEqual(all_voices[2]["source"], "user")
        self.assertFalse(all_voices[2]["isBuiltin"])

        sys_only = parse_zzl0ze_voices(payload, source="system")
        self.assertEqual([v["id"] for v in sys_only], ["aoede", "enceladus"])

        user_only = parse_zzl0ze_voices(payload, source="user")
        self.assertEqual(
            [v["id"] for v in user_only], ["99999999-9999-9999-9999-999999999999"]
        )

        self.assertEqual(parse_zzl0ze_voices(None), [])
        self.assertEqual(parse_zzl0ze_voices([None, None]), [])

    def test_parse_zzl0ze_slot5_characters_joins_slot1_workflows(self):
        payload = _sample_zzl0ze_payload()
        active_chars = parse_zzl0ze_characters(payload, active_only=True)
        self.assertEqual(len(active_chars), 1)
        maya = active_chars[0]
        self.assertEqual(maya["id"], "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee")
        self.assertEqual(maya["displayName"], "Maya")
        self.assertEqual(maya["collectionId"], "collection-1")
        self.assertEqual(maya["voice"], "aoede")
        self.assertEqual(maya["voiceName"], "Aoede")
        self.assertEqual(
            maya["personality"], "Sharp-witted detective wearing a wool trench coat."
        )
        self.assertTrue(maya["isFavorited"])
        self.assertFalse(maya["isArchived"])
        self.assertEqual(maya["thumbnailMediaId"], "cccccccc-cccc-cccc-cccc-cccccccccccc")
        self.assertEqual(maya["thumbnailDimensions"], {"width": 1024, "height": 1024})
        self.assertEqual(
            maya["workflowIds"],
            [
                "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            ],
        )
        self.assertEqual(
            maya["mediaIds"],
            [
                "cccccccc-cccc-cccc-cccc-cccccccccccc",
                "dddddddd-dddd-dddd-dddd-dddddddddddd",
            ],
        )
        self.assertIsNotNone(maya["createdAt"])
        self.assertIsNotNone(maya["updatedAt"])

        all_chars = parse_zzl0ze_characters(payload, active_only=False)
        self.assertEqual(len(all_chars), 2)
        archived = all_chars[1]
        self.assertEqual(archived["displayName"], "Archived Extra")
        self.assertTrue(archived["isArchived"])
        self.assertEqual(archived["voice"], "99999999-9999-9999-9999-999999999999")


class EntityWirePayloadAndClientTests(unittest.IsolatedAsyncioTestCase):
    def test_pure_rpc_payload_builders_match_verified_wire_shapes(self):
        pid = "11111111-1111-1111-1111-111111111111"
        eid = "22222222-2222-2222-2222-222222222222"
        mid = "33333333-3333-3333-3333-333333333333"

        self.assertEqual(
            build_zzl0ze_argument(f"projects/{pid}"),
            [f"projects/{pid}", None, None, None, [1]],
        )
        self.assertEqual(
            build_create_entity_argument(pid, "Maya", collection_id="col-1"),
            [[pid, None, "col-1", [1, "Maya", []]]],
        )
        self.assertEqual(build_list_entities_argument(pid), [None, None, pid])
        self.assertEqual(build_get_entity_argument(pid, eid), [None, pid, eid])
        self.assertEqual(build_delete_entity_argument(pid, [eid]), [None, None, pid, [eid]])
        self.assertEqual(
            build_clear_character_slot_argument(pid, eid, slot_index=1),
            [None, pid, eid, 1],
        )
        self.assertEqual(
            build_character_slot_destination(eid, slot_index=0),
            [None, None, [eid, [0]]],
        )
        self.assertEqual(
            build_character_slot_destination(eid, slot_index=1, session_id="SESS-1"),
            ["SESS-1", None, [eid, [1]]],
        )

        sc_arg = build_copy_media_to_character_slot_argument(
            pid,
            eid,
            mid,
            slot_index=1,
            workflow_uuid="WF-1",
            media_uuid="MED-1",
            source_project_resource=f"projects/{pid}",
        )
        self.assertEqual(sc_arg[0], mid)
        self.assertEqual(sc_arg[3], pid)
        self.assertEqual(sc_arg[7], [None, None, [eid, [1]]])
        self.assertEqual(sc_arg[9], "WF-1")
        self.assertEqual(sc_arg[10], "MED-1")
        self.assertEqual(sc_arg[11], f"projects/{pid}")

        upd_arg = build_update_entity_argument(
            pid,
            eid,
            display_name="Maya Prime",
            voice="voices/Aoede",
            personality="Calm and analytical",
            is_favorited=True,
            is_archived=False,
        )
        entity_obj, mask_wrapper = upd_arg
        self.assertEqual(entity_obj[0], pid)
        self.assertEqual(entity_obj[1], eid)
        self.assertEqual(entity_obj[3][1], "Maya Prime")
        self.assertEqual(entity_obj[3][2][1], [[None, "aoede"]])
        self.assertEqual(entity_obj[3][2][2], "Calm and analytical")
        self.assertTrue(entity_obj[3][3])
        self.assertFalse(entity_obj[3][4])
        self.assertEqual(
            mask_wrapper,
            [[
                MASK_DISPLAY_NAME,
                MASK_AUDIO_REFERENCES,
                MASK_PERSONALITY_NOTES,
                MASK_IS_FAVORITED,
                MASK_IS_ARCHIVED,
            ]],
        )

        # Clear voice sends empty audio_references with audio mask
        clr_arg = build_update_entity_argument(pid, eid, clear_voice=True)
        self.assertEqual(clr_arg[0][3][2][1], [])
        self.assertEqual(clr_arg[1], [[MASK_AUDIO_REFERENCES]])

        # Empty update raises ValueError
        with self.assertRaises(ValueError):
            build_update_entity_argument(pid, eid)

    async def test_flow_client_entity_and_voice_rpc_wrappers(self):
        client = FlowClient(proxy_manager=None)
        pid = "11111111-1111-1111-1111-111111111111"
        eid = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"
        mid = "33333333-3333-3333-3333-333333333333"
        zzl0ze_reply = _sample_zzl0ze_payload(pid)

        calls = []

        async def fake_current_rpc(
            *, rpc_id, argument, google_cookies=None, token_id=None, project_id=None, timeout=None
        ):
            calls.append((rpc_id, argument))
            if rpc_id == RPC_PROJECT_CONTENTS:
                return zzl0ze_reply
            if rpc_id == RPC_CREATE_ENTITY:
                return [[pid, eid, None, [1, "Maya", []]]]
            if rpc_id == RPC_UPDATE_ENTITY:
                return [[pid, eid, None, [1, "Maya", [[], [[None, "aoede"]], "Detective"]]]]
            if rpc_id == RPC_GET_ENTITY:
                return [[pid, eid, None, [1, "Maya", [[], [[None, "aoede"]], "Detective"]]]]
            if rpc_id == RPC_LIST_ENTITIES:
                raise RuntimeError("DLs3dd temporarily unavailable")
            if rpc_id == RPC_COPY_MEDIA_INTO_ENTITY:
                return [["COPIED-MEDIA-1", pid, "COPIED-WF-1"], ["COPIED-WF-1"]]
            if rpc_id == RPC_CLEAR_CHARACTER_SLOT:
                return [[pid, eid, None, [1, "Maya", [[], [[None, "aoede"]], "Detective"]]]]
            if rpc_id == RPC_DELETE_ASSETS:
                return []
            if rpc_id == RPC_UPLOAD_IMAGE:
                return [["UPLOADED-MEDIA-1", pid, "UPLOADED-WF-1"], ["UPLOADED-WF-1"]]
            raise AssertionError(f"Unexpected RPC: {rpc_id}")

        client._current_rpc = fake_current_rpc

        # 1. list_project_voices
        voices_res = await client.list_project_voices("st", pid, source="system")
        self.assertEqual(voices_res["frontendRpc"], RPC_PROJECT_CONTENTS)
        self.assertEqual([v["id"] for v in voices_res["voices"]], ["aoede", "enceladus"])

        # 2. list_project_characters
        chars_res = await client.list_project_characters("st", pid)
        self.assertEqual(chars_res["count"], 1)
        self.assertEqual(chars_res["characters"][0]["id"], eid)

        # 3. list_flow_entities falls back to Zzl0ze when DLs3dd fails
        fallback_res = await client.list_flow_entities("st", pid)
        self.assertEqual(fallback_res["frontendRpc"], RPC_PROJECT_CONTENTS)
        self.assertEqual(fallback_res["count"], 1)

        # 4. create_flow_entity with voice + personality triggers C4BZMd then rzMKMb
        created_id = await client.create_flow_entity(
            "at", pid, "Maya", voice="Aoede", personality="Detective"
        )
        self.assertEqual(created_id, eid)
        recent_rpcs = [c[0] for c in calls[-2:]]
        self.assertEqual(recent_rpcs, [RPC_CREATE_ENTITY, RPC_UPDATE_ENTITY])

        # 5. copy_project_media_to_character_slot -> Sc7aEb
        copied = await client.copy_project_media_to_character_slot(
            "at", pid, eid, mid, slot_index=1
        )
        self.assertEqual(copied["frontendRpc"], RPC_COPY_MEDIA_INTO_ENTITY)
        self.assertEqual(copied["mediaId"], "COPIED-MEDIA-1")
        self.assertEqual(copied["workflowId"], "COPIED-WF-1")
        self.assertEqual(calls[-1][0], RPC_COPY_MEDIA_INTO_ENTITY)
        self.assertEqual(calls[-1][1][7], [None, None, [eid, [1]]])

        # 6. get_flow_entity -> JCZWLc
        fetched = await client.get_flow_entity("st", pid, eid)
        self.assertEqual(fetched["id"], eid)
        self.assertEqual(fetched["frontendRpc"], RPC_GET_ENTITY)

        # 7. clear_character_reference_slot -> LXpojc
        cleared = await client.clear_character_reference_slot("at", pid, eid, slot_index=0)
        self.assertEqual(cleared["frontendRpc"], RPC_CLEAR_CHARACTER_SLOT)
        self.assertEqual(calls[-1], (RPC_CLEAR_CHARACTER_SLOT, [None, pid, eid, 0]))

        # 8. delete_flow_entity -> cz8Z4b
        deleted = await client.delete_flow_entity("st", pid, eid)
        self.assertEqual(deleted["deleted"], [eid])
        self.assertEqual(deleted["frontendRpc"], RPC_DELETE_ASSETS)
        self.assertEqual(calls[-1], (RPC_DELETE_ASSETS, [None, None, pid, [eid]]))

        # 9. upload_image_to_character_slot -> maseQ with argument[9] = tL slot dest
        client._frontend_cookie = AsyncMock(return_value="SID=test")
        client._get_recaptcha_token = AsyncMock(return_value=("rc-tok", "browser-1"))
        client._notify_browser_captcha_request_finished = AsyncMock(return_value=None)
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        uploaded = await client.upload_image_to_character_slot(
            "at", pid, eid, png_bytes, slot_index=0
        )
        self.assertEqual(uploaded["frontendRpc"], RPC_UPLOAD_IMAGE)
        self.assertEqual(uploaded["mediaId"], "UPLOADED-MEDIA-1")
        self.assertEqual(calls[-1][0], RPC_UPLOAD_IMAGE)
        self.assertEqual(calls[-1][1][9], [None, None, [eid, [0]]])
        client._notify_browser_captcha_request_finished.assert_awaited_once_with("browser-1")

    async def test_list_project_voices_uses_builtin_fallback_when_slot3_empty(self):
        client = FlowClient(proxy_manager=None)
        client._current_rpc = AsyncMock(return_value=[None, [], [], [], None, []])
        res = await client.list_project_voices("st", "proj-1", include_builtin_fallback=True)
        self.assertEqual(res["count"], 30)
        self.assertTrue(any(v["id"] == "enceladus" for v in res["voices"]))

        # No fallback when disabled or filtering user-only voices
        no_fb = await client.list_project_voices("st", "proj-1", include_builtin_fallback=False)
        self.assertEqual(no_fb["count"], 0)
        user_only = await client.list_project_voices("st", "proj-1", source="user")
        self.assertEqual(user_only["count"], 0)


class StructuredPromptAndGenerationPayloadTests(unittest.TestCase):
    def test_structured_prompt_mentions_and_plain_fallback(self):
        # Plain prompt without mentions matches legacy [[[prompt]]]
        self.assertEqual(
            build_structured_prompt_with_mentions("A misty neon street at dusk"),
            [[["A misty neon street at dusk"]]],
        )

        # @character_1, @referenceAudio_1, @referenceImage_1
        structured = build_structured_prompt_with_mentions(
            "@character_1 speaks with @referenceAudio_1 holding @referenceImage_1 in rain",
            character_ids=["char-uuid-1"],
            reference_audio_ids=["voices/Aoede"],
            reference_media_ids=["media-uuid-1"],
        )
        self.assertEqual(
            structured,
            [[
                [None, [None, None, ["char-uuid-1", "character_1"]]],
                [" speaks with "],
                [None, [None, ["aoede", "Aoede"]]],
                [" holding "],
                [None, [["media-uuid-1", "referenceImage_1"]]],
                [" in rain"],
            ]],
        )

        # Out-of-range mention stays plain text
        self.assertEqual(
            build_structured_prompt_with_mentions(
                "@character_2 waves", character_ids=["char-uuid-1"]
            ),
            [[["@character_2 waves"]]],
        )

    def test_extract_character_and_audio_refs_and_encoders(self):
        chars, audios = extract_character_and_audio_refs(
            character_ids=["c1"],
            reference_audio_id="voices/Aoede",
            extra_fields={
                "character_2": "c2",
                "referenceAudio_1": "aoede",
                "referenceAudio_2": "Enceladus",
            },
        )
        self.assertEqual(chars, ["c1", "c2"])
        self.assertEqual(audios, ["aoede", "enceladus"])
        self.assertEqual(encode_entity_references(chars), [["c1"], ["c2"]])
        self.assertEqual(encode_audio_references(audios), [["aoede"], ["enceladus"]])
        self.assertEqual(normalize_voice_wire_id("voices/Enceladus"), "enceladus")

    def test_video_generation_arguments_encode_characters_and_reference_audio(self):
        client = FlowClient(proxy_manager=None)

        # 1. MZZa6b (references): field 8 (idx 7) = referenceAudios, field 10 (idx 9) = referenceEntities
        rpc_id, arg = client._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="@character_1 narrates using @referenceAudio_1",
            model_key="veo_3_1_r2v_fast_ultra",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-1",
            session_id="SESS-1",
            mode="references",
            reference_media_ids=["img-1"],
            character_ids=["char-1"],
            reference_audio_ids=["voices/Aoede"],
        )
        self.assertEqual(rpc_id, "MZZa6b")
        req = arg[0][0]
        self.assertEqual(req[1], [[None, "img-1"]])
        self.assertEqual(req[7], [["aoede"]])
        self.assertEqual(req[9], [["char-1"]])
        self.assertEqual(
            req[0][2],
            [[
                [None, [None, None, ["char-1", "character_1"]]],
                [" narrates using "],
                [None, [None, ["aoede", "Aoede"]]],
            ]],
        )

        # 2. YhhmEf (text) with character_ids only keeps YhhmEf and sets idx 8 (field 9)
        rpc_t2v, arg_t2v = client._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="@character_1 walks down the alley",
            model_key="veo_3_1_t2v_fast",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-1",
            session_id="SESS-1",
            mode="text",
            character_ids=["char-1"],
        )
        self.assertEqual(rpc_t2v, "YhhmEf")
        self.assertEqual(arg_t2v[0][0][8], [["char-1"]])

        # 3. YhhmEf (text) with reference_audio_ids upgrades to MZZa6b
        rpc_up, arg_up = client._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="@character_1 speaks with @referenceAudio_1",
            model_key="veo_3_1_r2v_fast",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-1",
            session_id="SESS-1",
            mode="text",
            character_ids=["char-1"],
            reference_audio_ids=["enceladus"],
        )
        self.assertEqual(rpc_up, "MZZa6b")
        self.assertEqual(arg_up[0][0][7], [["enceladus"]])
        self.assertEqual(arg_up[0][0][9], [["char-1"]])

        # 4. fZytfe (extend): idx 9 = audio_refs, idx 10 = entity_refs, idx 12 = resolution_spec
        rpc_ext, arg_ext = client._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="Continue with @character_1",
            model_key="veo_3_1_extend_fast",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-1",
            session_id="SESS-1",
            mode="extend",
            video_media_id="vid-1",
            resolution="1080p",
            character_ids=["char-1"],
            reference_audio_ids=["aoede"],
        )
        self.assertEqual(rpc_ext, "fZytfe")
        ext_req = arg_ext[0][0]
        self.assertEqual(ext_req[9], [["aoede"]])
        self.assertEqual(ext_req[10], [["char-1"]])
        self.assertEqual(ext_req[12], [2])

        # 5. jIps6 (edit): idx 8 = references, idx 9 = audio_refs, idx 10 = entity_refs
        rpc_edit, arg_edit = client._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="Replace actor with @character_1",
            model_key="macaron_cookie_v2v_fast",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-1",
            session_id="SESS-1",
            mode="edit",
            video_media_id="vid-1",
            reference_media_ids=["img-1"],
            character_ids=["char-1"],
            reference_audio_ids=["aoede"],
        )
        self.assertEqual(rpc_edit, "jIps6")
        edit_req = arg_edit[0][0]
        self.assertEqual(edit_req[8], [[None, "img-1"]])
        self.assertEqual(edit_req[9], [["aoede"]])
        self.assertEqual(edit_req[10], [["char-1"]])

    def test_image_generation_argument_encodes_character_refs_and_slot_destination(self):
        client = FlowClient(proxy_manager=None)
        arg = client._build_frontend_image_generation_argument(
            project_id="proj-1",
            prompt="Studio headshot of @character_1",
            model_name="GEM_PIX_2",
            aspect_ratio="IMAGE_ASPECT_RATIO_SQUARE",
            recaptcha_token="rc-1",
            session_id="SESS-IMG",
            character_ids=["char-1"],
            character_entity_id="char-target",
            character_slot=1,
            seed=42,
        )
        req_item = arg[1][0]
        self.assertEqual(
            req_item[8],
            [[["Studio headshot of "], [None, [None, None, ["char-1", "character_1"]]]]],
        )
        self.assertEqual(req_item[10], [["char-1"]])
        self.assertEqual(arg[4], ["SESS-IMG", None, ["char-target", [1]]])

        # Without character params, layout is unchanged
        plain_arg = client._build_frontend_image_generation_argument(
            project_id="proj-1",
            prompt="Plain landscape",
            model_name="GEM_PIX_2",
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-1",
            session_id="SESS-PLAIN",
            seed=42,
        )
        self.assertEqual(plain_arg[1][0][8], [[["Plain landscape"]]])
        self.assertIsNone(plain_arg[1][0][10])
        self.assertEqual(plain_arg[4], ["SESS-PLAIN"])


class GenerationHandlerEntityForwardingTests(unittest.IsolatedAsyncioTestCase):
    async def test_video_generation_forwards_character_ids_and_reference_audio_id(self):
        flow_client = types.SimpleNamespace(
            generate_video_reference_images=AsyncMock(
                return_value={
                    "direct_media": True,
                    "media_id": "vid-out-1",
                    "video_url": "https://cdn.example/vid-out-1.mp4",
                }
            ),
            clear_request_fingerprint=MagicMock(),
        )
        token_manager = types.SimpleNamespace(
            persist_rotated_cookies=AsyncMock(return_value=None),
        )
        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=token_manager,
            load_balancer=MagicMock(),
            db=MagicMock(),
            concurrency_manager=None,
            proxy_manager=None,
        )
        handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)
        handler._update_request_log_progress = AsyncMock(return_value=None)
        handler._record_video_media_origin = AsyncMock(return_value=None)

        token = types.SimpleNamespace(
            id=7,
            at="at-7",
            st="st-7",
            user_paygate_tier="PAYGATE_TIER_ONE",
            video_concurrency=1,
            google_cookies="SID=ok",
        )
        model_config = {
            "type": "video",
            "video_type": "r2v",
            "model_key": "veo_3_1_r2v_fast",
            "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
            "supports_images": True,
            "min_images": 0,
            "max_images": 3,
        }

        chunks = []
        async for chunk in handler._handle_video_generation(
            token,
            "proj-7",
            model_config,
            "@character_1 speaks with @referenceAudio_1",
            None,
            False,
            character_ids=["char-uuid-1"],
            reference_audio_id="voices/Aoede",
        ):
            chunks.append(chunk)

        self.assertTrue(chunks)
        flow_client.generate_video_reference_images.assert_awaited_once()
        kwargs = flow_client.generate_video_reference_images.await_args.kwargs
        self.assertEqual(kwargs["character_ids"], ["char-uuid-1"])
        self.assertEqual(kwargs["reference_audio_ids"], ["aoede"])
        self.assertEqual(kwargs["reference_images"], [])


class FlowEntitiesHttpRoutesTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(flow_entities_routes.router)
        self.app.dependency_overrides[verify_api_key_flexible] = lambda: "test-key"
        self.client = TestClient(self.app)

    def _make_mock_context(self, project_id="proj-1"):
        token = types.SimpleNamespace(
            id=5,
            at="at-5",
            st="st-5",
            google_cookies="SID=5",
            current_project_id=project_id,
            is_active=True,
        )
        flow_client = types.SimpleNamespace(
            clear_request_fingerprint=MagicMock(),
            list_project_characters=AsyncMock(
                return_value={
                    "characters": [
                        {
                            "id": "char-1",
                            "entityId": "char-1",
                            "displayName": "Maya",
                            "name": "Maya",
                            "voice": "aoede",
                        }
                    ],
                    "count": 1,
                    "projectId": project_id,
                    "frontendRpc": RPC_PROJECT_CONTENTS,
                }
            ),
            create_flow_entity=AsyncMock(return_value="char-new-1"),
            copy_project_media_to_character_slot=AsyncMock(
                return_value={
                    "entityId": "char-new-1",
                    "slotIndex": 0,
                    "mediaId": "copied-media-1",
                    "workflowId": "copied-wf-1",
                    "frontendRpc": RPC_COPY_MEDIA_INTO_ENTITY,
                }
            ),
            upload_image_to_character_slot=AsyncMock(
                return_value={
                    "entityId": "char-new-1",
                    "slotIndex": 1,
                    "mediaId": "uploaded-media-2",
                    "workflowId": "uploaded-wf-2",
                    "frontendRpc": RPC_UPLOAD_IMAGE,
                }
            ),
            get_flow_entity=AsyncMock(
                return_value={
                    "id": "char-new-1",
                    "entityId": "char-new-1",
                    "displayName": "Maya",
                    "voice": "aoede",
                    "frontendRpc": RPC_GET_ENTITY,
                }
            ),
            update_flow_entity=AsyncMock(
                return_value={
                    "id": "char-1",
                    "entityId": "char-1",
                    "displayName": "Maya Updated",
                    "voice": "enceladus",
                    "frontendRpc": RPC_UPDATE_ENTITY,
                }
            ),
            clear_character_reference_slot=AsyncMock(
                return_value={
                    "id": "char-1",
                    "entityId": "char-1",
                    "displayName": "Maya Updated",
                    "slots": [],
                    "frontendRpc": RPC_CLEAR_CHARACTER_SLOT,
                }
            ),
            delete_flow_entity=AsyncMock(
                return_value={
                    "deleted": ["char-1"],
                    "entityId": "char-1",
                    "projectId": project_id,
                    "frontendRpc": RPC_DELETE_ASSETS,
                }
            ),
            list_project_voices=AsyncMock(
                return_value={
                    "voices": [
                        {
                            "id": "aoede",
                            "voiceId": "aoede",
                            "name": "Aoede",
                            "source": "system",
                            "isBuiltin": True,
                        },
                        {
                            "id": "enceladus",
                            "voiceId": "enceladus",
                            "name": "Enceladus",
                            "source": "system",
                            "isBuiltin": True,
                        },
                    ],
                    "count": 2,
                    "projectId": project_id,
                    "frontendRpc": RPC_PROJECT_CONTENTS,
                }
            ),
        )
        token_manager = types.SimpleNamespace(
            get_token=AsyncMock(return_value=token),
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value=project_id),
            persist_rotated_cookies=AsyncMock(return_value=None),
        )
        load_balancer = types.SimpleNamespace(
            select_token=AsyncMock(return_value=token),
        )
        handler = types.SimpleNamespace(
            flow_client=flow_client,
            token_manager=token_manager,
            load_balancer=load_balancer,
            db=None,
            _refresh_token_credentials_snapshot=AsyncMock(return_value=True),
        )
        return handler, token

    def test_get_characters_and_voices_endpoints(self):
        handler, token = self._make_mock_context("proj-99")
        with patch.object(api_routes, "generation_handler", handler):
            resp = self.client.get("/v1/flow/characters?project_id=proj-99&include_archived=true")
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            body = resp.json()
            self.assertEqual(body["object"], "list")
            self.assertEqual(body["count"], 1)
            self.assertEqual(body["characters"][0]["id"], "char-1")
            self.assertEqual(body["frontendRpc"], RPC_PROJECT_CONTENTS)
            handler.flow_client.list_project_characters.assert_awaited_once()
            self.assertTrue(
                handler.flow_client.list_project_characters.await_args.kwargs["include_archived"]
            )
            handler.token_manager.persist_rotated_cookies.assert_awaited_with(token)

            v_resp = self.client.get("/v1/flow/voices?project_id=proj-99&source=system")
            self.assertEqual(v_resp.status_code, 200, msg=v_resp.text)
            v_body = v_resp.json()
            self.assertEqual(v_body["count"], 2)
            self.assertEqual(v_body["voices"][1]["id"], "enceladus")
            self.assertEqual(
                handler.flow_client.list_project_voices.await_args.kwargs["source"],
                "system",
            )

            bad_resp = self.client.get("/v1/flow/voices?source=invalid")
            self.assertEqual(bad_resp.status_code, 400)

    def test_post_patch_delete_character_endpoints(self):
        handler, token = self._make_mock_context("proj-99")
        img_b64 = "data:image/png;base64," + base64.b64encode(
            b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        ).decode("ascii")

        with patch.object(api_routes, "generation_handler", handler):
            # POST create with existing media_id (slot 0) + uploaded image (slot 1)
            create_resp = self.client.post(
                "/v1/flow/characters",
                json={
                    "name": "Maya",
                    "project_id": "proj-99",
                    "voice": "Aoede",
                    "personality": "Sharp detective",
                    "media_id": "src-media-1",
                    "image": img_b64,
                },
            )
            self.assertEqual(create_resp.status_code, 200, msg=create_resp.text)
            c_body = create_resp.json()
            self.assertEqual(c_body["id"], "char-new-1")
            self.assertEqual(len(c_body["slots"]), 2)
            self.assertEqual(c_body["slots"][0]["slotIndex"], 0)
            self.assertEqual(c_body["slots"][1]["slotIndex"], 1)
            self.assertEqual(
                c_body["frontendRpcs"],
                [
                    RPC_CREATE_ENTITY,
                    RPC_UPDATE_ENTITY,
                    RPC_COPY_MEDIA_INTO_ENTITY,
                    RPC_UPLOAD_IMAGE,
                ],
            )
            handler.flow_client.create_flow_entity.assert_awaited_once()
            handler.flow_client.copy_project_media_to_character_slot.assert_awaited_once()
            handler.flow_client.upload_image_to_character_slot.assert_awaited_once()

            # PATCH update metadata + clear slot
            patch_resp = self.client.patch(
                "/v1/flow/characters/char-1",
                json={
                    "project_id": "proj-99",
                    "name": "Maya Updated",
                    "voice": "Enceladus",
                    "clear_slot": 0,
                },
            )
            self.assertEqual(patch_resp.status_code, 200, msg=patch_resp.text)
            p_body = patch_resp.json()
            self.assertEqual(p_body["id"], "char-1")
            self.assertEqual(
                p_body["frontendRpcs"],
                [RPC_UPDATE_ENTITY, RPC_CLEAR_CHARACTER_SLOT],
            )
            handler.flow_client.update_flow_entity.assert_awaited_once()
            handler.flow_client.clear_character_reference_slot.assert_awaited_once()

            # DELETE character
            del_resp = self.client.delete("/v1/flow/characters/char-1?project_id=proj-99")
            self.assertEqual(del_resp.status_code, 200, msg=del_resp.text)
            d_body = del_resp.json()
            self.assertEqual(d_body["deleted"], ["char-1"])
            self.assertEqual(d_body["frontendRpc"], RPC_DELETE_ASSETS)
            handler.flow_client.delete_flow_entity.assert_awaited_once()
            self.assertGreaterEqual(
                handler.token_manager.persist_rotated_cookies.await_count, 3
            )

    def test_get_single_character_jcwlc_fallback_and_404(self):
        handler, _ = self._make_mock_context("proj-99")
        with patch.object(api_routes, "generation_handler", handler):
            # Primary JCZWLc path
            ok_resp = self.client.get("/v1/flow/characters/char-new-1?project_id=proj-99")
            self.assertEqual(ok_resp.status_code, 200, msg=ok_resp.text)
            self.assertEqual(ok_resp.json()["frontendRpc"], RPC_GET_ENTITY)

            # Fallback to Zzl0ze when JCZWLc raises
            handler.flow_client.get_flow_entity = AsyncMock(
                side_effect=RuntimeError("JCZWLc unavailable")
            )
            fb_resp = self.client.get("/v1/flow/characters/char-1?project_id=proj-99")
            self.assertEqual(fb_resp.status_code, 200, msg=fb_resp.text)
            self.assertEqual(fb_resp.json()["frontendRpc"], RPC_PROJECT_CONTENTS)
            self.assertEqual(fb_resp.json()["character"]["displayName"], "Maya")

            # Missing entity returns 404
            missing_resp = self.client.get("/v1/flow/characters/missing-id?project_id=proj-99")
            self.assertEqual(missing_resp.status_code, 404)

    def test_main_app_mounts_flow_entities_routes(self):
        from src.main import app

        paths = {getattr(route, "path", "") for route in app.routes}
        self.assertIn("/v1/flow/characters", paths)
        self.assertIn("/v1/flow/characters/{entity_id}", paths)
        self.assertIn("/v1/flow/voices", paths)


class HttpEntityForwardingRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def test_videos_json_and_multipart_forward_character_and_audio_refs_to_handler(self):
        import os
        import tempfile
        from src.core.database import Database
        from src.core.models import Token

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "ent_routes.db"))
            await db.init_db()
            try:
                await db.add_token(Token(st="st-ent", email="ent@example.com"))
                captured_calls = []

                class CapturingHandler:
                    def __init__(self, database):
                        self.db = database
                        self.token_manager = SimpleNamespace(db=database)

                    async def handle_generation(self, **kwargs):
                        captured_calls.append(kwargs)
                        yield json.dumps(
                            {
                                "id": "chatcmpl-ent-1",
                                "choices": [
                                    {
                                        "message": {
                                            "content": "```html\n<video src='https://cdn.example.com/ent.mp4' controls></video>\n```"
                                        }
                                    }
                                ],
                            }
                        )

                handler = CapturingHandler(db)
                old_handler = api_routes.generation_handler
                api_routes.set_generation_handler(handler)
                try:
                    # 1. POST /v1/videos (JSON)
                    class FakeJsonReq:
                        headers = {
                            "content-type": "application/json",
                            "host": "localhost",
                        }
                        url = SimpleNamespace(scheme="http")

                        async def json(self):
                            return {
                                "prompt": "@character_1 speaks with @referenceAudio_1",
                                "model": "omni-1.2-flash",
                                "character_ids": ["char-1", "char-2"],
                                "reference_audio_id": "Enceladus",
                                "reference_audio_ids": ["aud-2"],
                            }

                    with patch.object(api_routes, "_check_generation_drain", return_value=None):
                        resp = await api_routes.create_openai_video(FakeJsonReq(), api_key="k")
                        self.assertEqual(resp.status_code, 200)
                        vid_id = json.loads(resp.body.decode("utf-8"))["id"]
                        bg = api_routes._ACTIVE_VIDEO_JOBS.get(vid_id)
                        if bg is not None:
                            await bg

                    self.assertEqual(len(captured_calls), 1)
                    self.assertEqual(captured_calls[0].get("character_ids"), ["char-1", "char-2"])
                    self.assertEqual(
                        captured_calls[0].get("reference_audio_ids"),
                        ["enceladus", "aud-2"],
                    )

                    # 2. POST /v1/videos (multipart form-data)
                    class FakeForm:
                        def __init__(self, pairs):
                            self._pairs = pairs

                        def get(self, key, default=None):
                            for k, v in self._pairs:
                                if k == key:
                                    return v
                            return default

                        def getlist(self, key):
                            return [v for k, v in self._pairs if k == key]

                    class FakeMultipartReq:
                        headers = {
                            "content-type": "multipart/form-data; boundary=---test",
                            "host": "localhost",
                        }
                        url = SimpleNamespace(scheme="http")

                        async def form(self):
                            return FakeForm(
                                [
                                    ("prompt", "@character_1 walks in rain"),
                                    ("model", "omni-1.2-flash"),
                                    ("character_ids", '["char-3", "char-4"]'),
                                    ("reference_audio_id", "Aoede"),
                                ]
                            )

                    with patch.object(api_routes, "_check_generation_drain", return_value=None):
                        resp2 = await api_routes.create_openai_video(
                            FakeMultipartReq(), api_key="k"
                        )
                        self.assertEqual(resp2.status_code, 200)
                        vid_id2 = json.loads(resp2.body.decode("utf-8"))["id"]
                        bg2 = api_routes._ACTIVE_VIDEO_JOBS.get(vid_id2)
                        if bg2 is not None:
                            await bg2

                    self.assertEqual(len(captured_calls), 2)
                    self.assertEqual(captured_calls[1].get("character_ids"), ["char-3", "char-4"])
                    self.assertEqual(captured_calls[1].get("reference_audio_ids"), ["aoede"])
                finally:
                    api_routes.set_generation_handler(old_handler)
            finally:
                await db.close()

    async def test_chat_completions_forwards_character_and_audio_refs_non_stream_and_stream(self):
        from src.core.models import ChatCompletionRequest

        captured_calls = []

        class CapturingHandler:
            def __init__(self):
                self.db = None
                self.token_manager = SimpleNamespace(db=None)

            async def handle_generation(self, **kwargs):
                captured_calls.append(kwargs)
                yield json.dumps(
                    {
                        "id": "chatcmpl-ent-2",
                        "choices": [{"message": {"content": "ok"}}],
                    }
                )

        handler = CapturingHandler()
        old_handler = api_routes.generation_handler
        api_routes.set_generation_handler(handler)
        try:
            class FakeRawReq:
                headers = {"host": "localhost"}
                url = SimpleNamespace(scheme="http")

                async def is_disconnected(self):
                    return False

            # Non-streaming with top-level character_ids + reference_audio_id
            req_non_stream = ChatCompletionRequest.model_validate(
                {
                    "model": "omni-1.2-flash-landscape",
                    "messages": [{"role": "user", "content": "@character_1 waves"}],
                    "stream": False,
                    "character_ids": ["char-a", "char-b"],
                    "reference_audio_id": "Enceladus",
                }
            )
            with patch.object(api_routes, "_check_generation_drain", return_value=None):
                resp = await api_routes.create_chat_completion(
                    req_non_stream, FakeRawReq(), api_key="k"
                )
                self.assertEqual(resp.status_code, 200)

            self.assertEqual(len(captured_calls), 1)
            self.assertEqual(captured_calls[0].get("character_ids"), ["char-a", "char-b"])
            self.assertEqual(captured_calls[0].get("reference_audio_ids"), ["enceladus"])

            # Streaming with extra_body character_ids + reference_audio_ids
            req_stream = ChatCompletionRequest.model_validate(
                {
                    "model": "omni-1.2-flash-landscape",
                    "messages": [{"role": "user", "content": "@character_1 laughs"}],
                    "stream": True,
                    "extra_body": {
                        "character_ids": ["char-c"],
                        "reference_audio_ids": ["aud-9"],
                    },
                }
            )
            with patch.object(api_routes, "_check_generation_drain", return_value=None):
                stream_resp = await api_routes.create_chat_completion(
                    req_stream, FakeRawReq(), api_key="k"
                )
                chunks = []
                async for part in stream_resp.body_iterator:
                    chunks.append(part)
                self.assertTrue(any("[DONE]" in str(c) for c in chunks))

            self.assertEqual(len(captured_calls), 2)
            self.assertEqual(captured_calls[1].get("character_ids"), ["char-c"])
            self.assertEqual(captured_calls[1].get("reference_audio_ids"), ["aud-9"])
        finally:
            api_routes.set_generation_handler(old_handler)


if __name__ == "__main__":
    unittest.main()
