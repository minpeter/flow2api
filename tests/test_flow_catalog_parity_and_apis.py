"""Tests for Google Flow catalog parity (Omni 1.2 I2V/FL, Veo 3.1 Lite Relaxed,
Edit Entry, 360p->720p upsampler), OpenAI /v1/images/edits, Flow Media/Project APIs,
and Nano Banana Pro (GEM_PIX_2) sunset safeguards.
"""

import base64
import json
import types
import unittest
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import routes as api_routes
from src.core.auth import verify_api_key_flexible
from src.core.model_resolver import get_base_model_aliases, resolve_model_name
from src.services.flow_current import CurrentFlowClientMixin
from src.services.generation_handler import MODEL_CONFIG, GenerationHandler
from src.services.model_catalog_sync import ModelCatalogSyncManager, _collect_mapped_keys


TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _DummyLowPriorityClient(CurrentFlowClientMixin):
    def __init__(self):
        self.called_keys = []

    def _get_runtime_config(self):
        return types.SimpleNamespace(flow_max_retries=2)

    async def _frontend_cookie(self, google_cookies=None, token_id=None):
        return "SID=ok"

    async def _get_recaptcha_token(self, project_id, action="VIDEO_GENERATION", token_id=None, website_url=None):
        return "tok-123", "browser-1"

    async def _notify_browser_captcha_request_finished(self, browser_id):
        return None

    async def _notify_browser_captcha_error(self, **kwargs):
        return None

    def _build_flow_frontend_project_page_url(self, project_id):
        return f"https://flow.google.com/project/{project_id}"

    def _build_frontend_video_generation_argument(self, **kwargs):
        self.called_keys.append(kwargs["model_key"])
        return "YhhmEf", [kwargs["model_key"]]

    def _get_video_submit_timeout(self):
        return 30

    async def _current_rpc(self, *, rpc_id, argument, **kwargs):
        if argument[0].endswith("_low_priority"):
            raise RuntimeError("Flow RPC failed: code=[5] NOT_FOUND")
        return {"ok": True, "key": argument[0]}

    def _normalize_frontend_video_submission(self, payload, **kwargs):
        return {"operations": [{"operation": {"name": "op-1"}}], "model_key": kwargs["model_key"]}


class TestCatalogParityAndModelResolution(unittest.TestCase):
    def test_all_58_live_flow_keys_are_mapped(self):
        live_keys = [
            "GEM_PIX_2_UPSAMPLE_2K",
            "GEM_PIX_2_UPSAMPLE_4K",
            "UPSAMPLER_E",
            "macaron_cookie_edit_entry",
            "macaron_cookie_edit_entry_360p",
            "omni_upsampler_360p",
            "veo_3_1_i2v_lite_low_priority",
            "veo_3_1_i2v_s_lite_4s_fl_low_priority",
            "veo_3_1_i2v_s_lite_4s_low_priority",
            "veo_3_1_i2v_s_lite_6s_fl_low_priority",
            "veo_3_1_i2v_s_lite_6s_low_priority",
            "veo_3_1_interpolation_lite_low_priority",
            "veo_3_1_r2v_lite_low_priority",
            "veo_3_1_t2v_lite_4s_low_priority",
            "veo_3_1_t2v_lite_6s_low_priority",
            "veo_3_1_t2v_lite_low_priority",
        ]
        for s in range(3, 16):
            live_keys.append(f"macaron_cookie_i2v_{s}s")
            live_keys.append(f"macaron_cookie_i2v_{s}s_360p")
        for s in range(3, 11):
            live_keys.append(f"macaron_cookie_i2v_fl_{s}s")
            live_keys.append(f"macaron_cookie_i2v_fl_{s}s_360p")

        mapped = _collect_mapped_keys(MODEL_CONFIG)
        missing = [k for k in live_keys if k not in mapped]
        self.assertEqual(missing, [])

    def test_omni_i2v_and_fl_resolution(self):
        req_9_16_6s_360p = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(
                aspectRatio="9:16", durationSeconds=6, imageSize="360p"
            )
        )
        resolved = resolve_model_name(
            "omni-1.2-flash-i2v", request=req_9_16_6s_360p, model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved, "omni-1.2-flash-i2v-6s-portrait-360p")
        cfg = MODEL_CONFIG[resolved]
        self.assertEqual(cfg["video_type"], "i2v")
        self.assertEqual(cfg["model_key"], "macaron_cookie_i2v_fl_6s_360p")
        self.assertEqual(cfg["start_model_key"], "macaron_cookie_i2v_6s_360p")
        self.assertEqual(cfg["max_images"], 2)

        req_14s_4k = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(
                aspectRatio="16:9", durationSeconds=14, imageSize="4k"
            )
        )
        resolved_14s = resolve_model_name(
            "omni-1.2-flash-i2v", request=req_14s_4k, model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved_14s, "omni-1.2-flash-i2v-14s-landscape-4k")
        cfg_14s = MODEL_CONFIG[resolved_14s]
        self.assertEqual(cfg_14s["model_key"], "macaron_cookie_i2v_14s")
        self.assertEqual(cfg_14s["max_images"], 1)
        self.assertEqual(cfg_14s["upsample"]["model_key"], "veo_3_1_upsampler_4k")

        req_fl = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(
                aspectRatio="16:9", durationSeconds=5, imageSize="1080p"
            )
        )
        resolved_fl = resolve_model_name(
            "omni-1.2-flash-fl", request=req_fl, model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved_fl, "omni-1.2-flash-fl-5s-landscape-1080p")
        self.assertEqual(MODEL_CONFIG[resolved_fl]["min_images"], 2)
        self.assertEqual(MODEL_CONFIG[resolved_fl]["max_images"], 2)

    def test_omni_360p_to_720p_and_edit_entry_resolution(self):
        req = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(aspectRatio="9:16", durationSeconds=10)
        )
        resolved_up = resolve_model_name(
            "omni-1.2-flash-360p-720p", request=req, model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved_up, "omni-1.2-flash-10s-portrait-360p-720p")
        self.assertEqual(
            MODEL_CONFIG[resolved_up]["upsample"]["model_key"], "omni_upsampler_360p"
        )

        req_entry = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(aspectRatio="9:16", imageSize="360p")
        )
        resolved_entry = resolve_model_name(
            "omni-1.2-flash-edit-entry", request=req_entry, model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved_entry, "omni-1.2-flash-edit-entry-portrait-360p")
        self.assertEqual(
            MODEL_CONFIG[resolved_entry]["model_key"], "macaron_cookie_edit_entry_360p"
        )

    def test_veo_3_1_lite_relaxed_resolution_and_keys(self):
        req_t2v = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(aspectRatio="16:9", durationSeconds=4)
        )
        self.assertEqual(
            resolve_model_name("veo-3.1-lite-relaxed", request=req_t2v, model_config=MODEL_CONFIG),
            "veo-3.1-lite-4s-landscape-relaxed",
        )
        self.assertEqual(
            MODEL_CONFIG["veo-3.1-lite-4s-landscape-relaxed"]["model_key"],
            "veo_3_1_t2v_lite_4s_low_priority",
        )

        # 1 image -> i2v 8s relaxed (start_model_key handles interpolation -> i2v mapping)
        req_i2v_8s = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(aspectRatio="9:16", durationSeconds=8)
        )
        resolved_i2v = resolve_model_name(
            "veo-3.1-lite-relaxed",
            request=req_i2v_8s,
            model_config=MODEL_CONFIG,
            images=[TINY_PNG],
        )
        self.assertEqual(resolved_i2v, "veo-3.1-lite-i2v-8s-portrait-relaxed")
        self.assertEqual(
            MODEL_CONFIG[resolved_i2v]["model_key"],
            "veo_3_1_interpolation_lite_low_priority",
        )
        self.assertEqual(
            MODEL_CONFIG[resolved_i2v]["start_model_key"],
            "veo_3_1_i2v_lite_low_priority",
        )

        # 3 images -> r2v relaxed
        resolved_r2v = resolve_model_name(
            "veo-3.1-lite-relaxed",
            request=req_i2v_8s,
            model_config=MODEL_CONFIG,
            images=[TINY_PNG, TINY_PNG, TINY_PNG],
        )
        self.assertEqual(resolved_r2v, "veo-3.1-lite-r2v-8s-portrait-relaxed")
        self.assertEqual(
            MODEL_CONFIG[resolved_r2v]["model_key"], "veo_3_1_r2v_lite_low_priority"
        )

    def test_aliases_include_new_canonical_models(self):
        aliases = get_base_model_aliases()
        self.assertIn("omni-1.2-flash-i2v", aliases)
        self.assertIn("omni-1.2-flash-fl", aliases)
        self.assertIn("veo-3.1-lite-relaxed", aliases)

    def test_gem_pix_2_sunset_metadata_and_post_sunset_quarantine(self):
        cfg = MODEL_CONFIG["gemini-3.0-pro-image"]
        self.assertEqual(cfg.get("sunset_date"), "2026-12-22")
        self.assertEqual(cfg.get("replacement"), "nano-banana-3")

        api_routes._MODEL_CATALOG_CACHE["signature"] = None
        catalog = api_routes._ensure_model_catalog_cache()
        by_id = {item["id"]: item for item in catalog["openai_catalog"]}
        self.assertEqual(by_id["gemini-3.0-pro-image"].get("sunset_date"), "2026-12-22")
        self.assertEqual(by_id["gemini-3.0-pro-image"].get("replacement"), "nano-banana-3")

        # Post-sunset NOT_FOUND triggers runtime quarantine cleanly on an isolated copy
        local_cfg = {
            "gemini-3.0-pro-image": {
                "type": "image",
                "model_name": "GEM_PIX_2",
                "sunset_date": "2020-01-01",
                "replacement": "nano-banana-3",
                "listed": True,
            }
        }
        sync_mgr = ModelCatalogSyncManager(model_config=local_cfg, alert_notifier=MagicMock())
        handler = object.__new__(GenerationHandler)
        handler.model_catalog_sync = sync_mgr
        handler._maybe_handle_deprecated_model_key_error(
            RuntimeError("Flow RPC failed: code=[5] NOT_FOUND"),
            "gemini-3.0-pro-image",
            local_cfg["gemini-3.0-pro-image"],
        )
        self.assertTrue(local_cfg["gemini-3.0-pro-image"].get("deprecated"))
        self.assertIn("GEM_PIX_2", sync_mgr.runtime_deprecated_keys)


class TestLowPriorityFallback(unittest.IsolatedAsyncioTestCase):
    async def test_low_priority_falls_back_to_standard_key_on_not_found(self):
        client = _DummyLowPriorityClient()
        res = await client._current_generate_video(
            project_id="proj-1",
            prompt="a cat jumping",
            model_key="veo_3_1_t2v_lite_4s_low_priority",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            mode="text",
            token_id=1,
            token_video_concurrency=1,
            google_cookies="SID=ok",
        )
        self.assertEqual(
            client.called_keys,
            ["veo_3_1_t2v_lite_4s_low_priority", "veo_3_1_t2v_lite_4s"],
        )
        self.assertEqual(res["model_key"], "veo_3_1_t2v_lite_4s")


class TestOpenAIImageEditsAndFlowControlRoutes(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(api_routes.router)
        self.app.dependency_overrides[verify_api_key_flexible] = lambda: "test-key"
        self.client = TestClient(self.app)
        self._orig_handler = api_routes.generation_handler

    def tearDown(self):
        api_routes.generation_handler = self._orig_handler

    def _build_mock_handler(self):
        token = types.SimpleNamespace(
            id=7,
            at="at-token",
            st="st-token",
            google_cookies="SID=ok",
            current_project_id="proj-7",
            is_active=True,
            video_concurrency=1,
        )
        flow_client = MagicMock()
        flow_client.get_media = AsyncMock(
            return_value={
                "name": "media-123",
                "projectId": "proj-7",
                "video": {"fifeUrl": "https://flow.google.com/video/media-123"},
                "image": {"generatedImage": {"fifeUrl": ""}},
                "audio": {"fifeUrl": ""},
                "frontendRpc": "as29s",
            }
        )
        flow_client.delete_media = AsyncMock(return_value=None)
        flow_client.create_project = AsyncMock(return_value="proj-new-99")
        flow_client.delete_project = AsyncMock(return_value=None)
        flow_client.generate_video_edit = AsyncMock(
            return_value={"operations": [{"operation": {"name": "op-edit-1"}}]}
        )
        flow_client.clear_request_fingerprint = MagicMock()

        token_manager = MagicMock()
        token_manager.get_token = AsyncMock(return_value=token)
        token_manager.ensure_valid_token = AsyncMock(return_value=token)
        token_manager.ensure_project_exists = AsyncMock(return_value="proj-7")
        token_manager.find_generation_project = AsyncMock(return_value=None)
        token_manager.resolve_or_create_project = AsyncMock(
            return_value=("proj-new-99", "My Studio", True)
        )
        token_manager.persist_rotated_cookies = AsyncMock(return_value=None)

        load_balancer = MagicMock()
        load_balancer.select_token = AsyncMock(return_value=token)

        handler = MagicMock()
        handler.flow_client = flow_client
        handler.token_manager = token_manager
        handler.load_balancer = load_balancer
        handler._get_video_media_origin = AsyncMock(return_value=(7, "proj-7"))
        handler._refresh_token_credentials_snapshot = AsyncMock(return_value=None)
        handler.poll_video_operation_result = AsyncMock(
            return_value={
                "media_id": "edited-media-9",
                "video_url": "https://flow.google.com/video/edited-media-9",
            }
        )
        return handler

    def test_images_edits_multipart_with_mask(self):
        captured = {}

        async def _fake_handle_generation(**kwargs):
            captured.update(kwargs)
            yield json.dumps(
                {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "![img](https://example.com/edited.png)",
                            }
                        }
                    ],
                }
            )

        handler = self._build_mock_handler()
        handler.handle_generation = _fake_handle_generation
        api_routes.generation_handler = handler

        resp = self.client.post(
            "/v1/images/edits",
            data={
                "prompt": "Make the sky sunset orange",
                "model": "nano-banana-3",
                "size": "1024x1024",
                "quality": "2k",
            },
            files=[
                ("image", ("src.png", BytesIO(TINY_PNG), "image/png")),
                ("mask", ("mask.png", BytesIO(TINY_PNG), "image/png")),
            ],
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["data"][0]["url"], "https://example.com/edited.png")
        self.assertEqual(len(captured["images"]), 2)
        self.assertIn("Edit Mask Guidance", captured["prompt"])
        self.assertTrue(captured["model"].endswith("-2k"))

    def test_images_edits_json_b64_and_validation(self):
        async def _fake_handle_generation(**kwargs):
            b64_png = base64.b64encode(TINY_PNG).decode("ascii")
            yield json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"![img](data:image/png;base64,{b64_png})",
                            }
                        }
                    ]
                }
            )

        handler = self._build_mock_handler()
        handler.handle_generation = _fake_handle_generation
        api_routes.generation_handler = handler

        src_b64 = base64.b64encode(TINY_PNG).decode("ascii")
        resp = self.client.post(
            "/v1/images/edits",
            json={
                "prompt": "Add neon lights",
                "image": f"data:image/png;base64,{src_b64}",
                "response_format": "b64_json",
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(
            resp.json()["data"][0]["b64_json"], base64.b64encode(TINY_PNG).decode("ascii")
        )

        # Missing image -> 400
        bad = self.client.post(
            "/v1/images/edits",
            json={"prompt": "No image provided"},
        )
        self.assertEqual(bad.status_code, 400)

    def test_flow_media_and_project_management_routes(self):
        handler = self._build_mock_handler()
        api_routes.generation_handler = handler

        # GET /v1/flow/media/{media_id}
        r_get = self.client.get("/v1/flow/media/media-123")
        self.assertEqual(r_get.status_code, 200, r_get.text)
        self.assertEqual(r_get.json()["mediaId"], "media-123")
        self.assertEqual(
            r_get.json()["videoUrl"], "https://flow.google.com/video/media-123"
        )
        handler.flow_client.get_media.assert_awaited_once()

        # DELETE /v1/flow/media/{media_id}
        r_del = self.client.delete("/v1/flow/media/media-123")
        self.assertEqual(r_del.status_code, 200, r_del.text)
        self.assertEqual(r_del.json()["deleted"], ["media-123"])
        self.assertEqual(r_del.json()["frontendRpc"], "cz8Z4b")

        # POST /v1/flow/media/delete
        r_batch = self.client.post(
            "/v1/flow/media/delete",
            json={"mediaIds": ["media-1", "media-2"], "projectId": "proj-7"},
        )
        self.assertEqual(r_batch.status_code, 200, r_batch.text)
        self.assertEqual(r_batch.json()["deleted"], ["media-1", "media-2"])

        # POST /v1/flow/projects
        r_proj = self.client.post("/v1/flow/projects", json={"name": "My Studio"})
        self.assertEqual(r_proj.status_code, 200, r_proj.text)
        self.assertEqual(r_proj.json()["project_id"], "proj-new-99")
        self.assertEqual(r_proj.json()["project_name"], "My Studio")
        self.assertTrue(r_proj.json()["created"])

        # DELETE /v1/flow/projects/{project_id}
        r_del_proj = self.client.delete("/v1/flow/projects/proj-new-99")
        self.assertEqual(r_del_proj.status_code, 200, r_del_proj.text)
        self.assertTrue(r_del_proj.json()["deleted"])
        self.assertEqual(r_del_proj.json()["frontendRpc"], "QI2zvc")

    def test_video_edit_entry_mode(self):
        handler = self._build_mock_handler()
        api_routes.generation_handler = handler

        resp = self.client.post(
            "/v1/flow/videos/edit",
            json={
                "prompt": "Replace the background with snow",
                "mediaId": "src-video-1",
                "mode": "entry",
                "resolution": "360p",
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["modelKey"], "macaron_cookie_edit_entry_360p")
        call_args = handler.flow_client.generate_video_edit.await_args
        self.assertEqual(call_args.args[3], "macaron_cookie_edit_entry_360p")


if __name__ == "__main__":
    unittest.main()
