import base64
import os
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from src.api import admin, routes
from src.core.account_tiers import (
    PAYGATE_TIER_NOT_PAID,
    PAYGATE_TIER_ONE,
    PAYGATE_TIER_TIER1P5,
    PAYGATE_TIER_TWO,
    get_required_paygate_tier_for_model,
    normalize_user_paygate_tier,
)
from src.core.database import Database
from src.core.models import Token
from src.services.file_cache import FileCache
from src.services.flow_client import FlowClient
from src.services.flow_current import _extract_nzlxg_paygate_tier
from src.services.generation_handler import MODEL_CONFIG
from src.services.load_balancer import LoadBalancer


class TestP0AuditFixes(unittest.IsolatedAsyncioTestCase):
    # P0-1: aspect_ratio_override + OpenAI Images aliases / 400 unknown / 14 ratios / local tmp b64_json
    def test_p0_1_openai_images_aliases_and_14_aspect_ratios(self):
        for alias in ("dall-e-3", "gpt-image-1", "imagen-4.0-generate-001"):
            req = routes.OpenAIImageGenerationRequest(prompt="fox", model=alias)
            resolved, _ratio = routes._resolve_openai_images_model_and_ratio(req)
            self.assertIn(resolved, MODEL_CONFIG)
            self.assertEqual(MODEL_CONFIG[resolved]["type"], "image")

        with self.assertRaises(HTTPException) as ctx:
            routes._resolve_openai_images_model_and_ratio(
                routes.OpenAIImageGenerationRequest(
                    prompt="fox", model="totally-unknown-model-xyz"
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)

        # Verify all 14 ratios normalize properly
        expected = {
            "16:9": "IMAGE_ASPECT_RATIO_LANDSCAPE",
            "9:16": "IMAGE_ASPECT_RATIO_PORTRAIT",
            "1:1": "IMAGE_ASPECT_RATIO_SQUARE",
            "4:3": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE",
            "3:4": "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR",
            "3:2": "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO",
            "2:3": "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE",
            "5:4": "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR",
            "4:5": "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE",
            "21:9": "IMAGE_ASPECT_RATIO_ULTRAWIDE",
            "4:1": "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_ONE",
            "1:4": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_FOUR",
            "8:1": "IMAGE_ASPECT_RATIO_LANDSCAPE_EIGHT_ONE",
            "1:8": "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_EIGHT",
        }
        for ratio, enum_val in expected.items():
            self.assertEqual(
                routes._normalize_image_aspect_ratio_enum(ratio), enum_val
            )
            self.assertEqual(
                routes._normalize_image_aspect_ratio_enum(enum_val), enum_val
            )

    async def test_p0_1_local_tmp_cache_read_avoids_http(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sample = b"\x89PNG\r\n\x1a\nfake-png"
            fname = "sample_test_image.png"
            (Path(tmpdir) / fname).write_bytes(sample)
            fake_cache = SimpleNamespace(cache_dir=Path(tmpdir))
            with patch.object(
                routes, "generation_handler", SimpleNamespace(file_cache=fake_cache)
            ):
                result = await routes._read_local_tmp_cache_bytes(
                    f"http://127.0.0.1:8000/tmp/{fname}"
                )
                self.assertEqual(result, sample)
                # Path traversal must be rejected with 400
                with self.assertRaises(HTTPException) as ctx:
                    await routes._read_local_tmp_cache_bytes(
                        "http://127.0.0.1:8000/tmp/../etc/passwd"
                    )
                self.assertEqual(ctx.exception.status_code, 400)

    # P0-2: Native multi-image batching (ogiZ0b count=1..4 + seed)
    def test_p0_2_ogiz0b_multi_image_batch_and_seed(self):
        client = FlowClient(proxy_manager=MagicMock())
        arg = client._build_frontend_image_generation_argument(
            project_id="proj-1",
            prompt="a red fox",
            aspect_ratio="IMAGE_ASPECT_RATIO_SQUARE",
            model_name="NARWHAL",
            recaptcha_token="rc-tok",
            session_id="sess-1",
            image_count=3,
            seed=42,
        )
        requests_list = arg[1]
        batch_count = arg[2]
        self.assertEqual(batch_count, 3)
        self.assertEqual(len(requests_list), 3)
        seeds = [entry[3] for entry in requests_list]
        self.assertEqual(seeds, [42, 43, 44])
        # Clamp upper bound to 4
        arg_clamped = client._build_frontend_image_generation_argument(
            project_id="proj-1",
            prompt="a red fox",
            aspect_ratio="IMAGE_ASPECT_RATIO_SQUARE",
            model_name="NARWHAL",
            recaptcha_token="rc-tok",
            session_id="sess-1",
            image_count=9,
            seed=100,
        )
        self.assertEqual(arg_clamped[2], 4)
        self.assertEqual(len(arg_clamped[1]), 4)

    # P0-3: Omni 360p resolution propagation
    def test_p0_3_omni_360p_model_config_has_resolution(self):
        checked = 0
        for name, cfg in MODEL_CONFIG.items():
            if "-360p" in name and cfg.get("type") == "video":
                self.assertEqual(
                    cfg.get("resolution"),
                    "VIDEO_RESOLUTION_360P",
                    f"Model {name} missing VIDEO_RESOLUTION_360P",
                )
                checked += 1
        self.assertGreater(checked, 10)

    # P0-4: nzlxg values[1] PaygateTier decoding
    def test_p0_4_nzlxg_paygate_tier_extraction(self):
        self.assertEqual(
            _extract_nzlxg_paygate_tier([1000, 1], 1000), PAYGATE_TIER_ONE
        )
        self.assertEqual(
            _extract_nzlxg_paygate_tier([25000, 2], 25000), PAYGATE_TIER_TWO
        )
        self.assertEqual(
            _extract_nzlxg_paygate_tier([0, 3], 0), PAYGATE_TIER_NOT_PAID
        )
        self.assertEqual(
            _extract_nzlxg_paygate_tier([5000, 8], 5000), PAYGATE_TIER_TIER1P5
        )
        self.assertEqual(
            normalize_user_paygate_tier("PAYGATE_TIER_ONE_POINT_FIVE"),
            PAYGATE_TIER_TIER1P5,
        )

    # P0-5: Per-token proxy_url / captcha_proxy_url resolution
    async def test_p0_5_resolve_token_proxy_url(self):
        fake_token = Token(
            id=7,
            st="st-test",
            email="u@example.com",
            google_cookies="a=b",
            proxy_url="http://proto-proxy:8080",
            captcha_proxy_url="http://captcha-proxy:9090",
        )
        fake_db = SimpleNamespace(get_token=AsyncMock(return_value=fake_token))
        client = FlowClient(proxy_manager=MagicMock(), db=fake_db)
        self.assertEqual(
            await client._resolve_token_proxy_url(7, for_captcha=False),
            "http://proto-proxy:8080",
        )
        self.assertEqual(
            await client._resolve_token_proxy_url(7, for_captcha=True),
            "http://captcha-proxy:9090",
        )
        self.assertEqual(
            await client._resolve_current_proxy_url(7),
            "http://proto-proxy:8080",
        )

    # P0-6: LoadBalancer rolling 24h deque decay
    def test_p0_6_load_balancer_rolling_24h_decay(self):
        lb = LoadBalancer(
            token_manager=MagicMock(),
            concurrency_manager=MagicMock(),
        )
        now = time.time()
        key = (1, "nano-banana-3")
        lb._window_usage_events[key] = deque(
            [(now - 90000, 5), (now - 100, 2), (now - 10, 1)]
        )
        self.assertEqual(
            lb._get_rolling_window_usage(key, now_ts=now), 3
        )
        self.assertEqual(len(lb._window_usage_events[key]), 2)

    # P0-7: Manage UI + admin config sync
    async def test_p0_7_manage_ui_and_admin_refresh_sync(self):
        manage_html = Path("static/manage.html").read_text(encoding="utf-8")
        test_html = Path("static/test.html").read_text(encoding="utf-8")
        self.assertIn("probeTokenQuota", manage_html.split("Object.assign(window,")[1])
        self.assertNotIn("formatSora2", manage_html)
        self.assertNotIn("openSora2Modal", manage_html)
        self.assertIn("warning:'bg-amber-600 text-white'", manage_html)
        self.assertIn("upsampling_720p:", manage_html)
        self.assertIn('value="360p"', manage_html)
        self.assertIn('value="720p"', manage_html)
        self.assertIn("gemini-flow-", test_html)
        self.assertIn('videoPrefix: "edit://"', test_html)

        fake_cfg = SimpleNamespace(enabled=False, refresh_interval_minutes=45)
        with patch.object(
            admin,
            "db",
            SimpleNamespace(get_token_refresh_config=AsyncMock(return_value=fake_cfg)),
        ):
            res = await admin.get_token_refresh_config(token="ok")
            self.assertFalse(res["config"]["at_auto_refresh_enabled"])
            self.assertFalse(res["config"]["protocol_refresh_enabled"])
            self.assertEqual(res["config"]["refresh_interval_minutes"], 45)

    # P0-8: account_tiers hyphenated -1080p
    def test_p0_8_account_tiers_hyphenated_1080p(self):
        self.assertEqual(
            get_required_paygate_tier_for_model("veo-3.1-quality-1080p"),
            PAYGATE_TIER_ONE,
        )
        self.assertEqual(
            get_required_paygate_tier_for_model("veo_3_1_upsampler_1080p"),
            PAYGATE_TIER_ONE,
        )
        self.assertEqual(
            get_required_paygate_tier_for_model("omni-1.2-flash-4k"),
            PAYGATE_TIER_TWO,
        )
        self.assertEqual(
            get_required_paygate_tier_for_model("omni-1.2-flash-720p"),
            PAYGATE_TIER_NOT_PAID,
        )

    # P0-9: increment_token_use_count increments use_count in SQLite
    async def test_p0_9_increment_token_use_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            test_db = Database(db_path=db_path)
            await test_db.init_db()
            token_id = await test_db.add_token(
                Token(
                    st="st-counter",
                    email="counter@example.com",
                    google_cookies="a=b",
                    use_count=0,
                )
            )
            await test_db.increment_token_use_count(token_id)
            await test_db.increment_token_use_count(token_id)
            tok = await test_db.get_token(token_id)
            self.assertEqual(tok.use_count, 2)
            self.assertIsNotNone(tok.last_used_at)

    # P0-11: upsample_image 8K excludes project_id/media_id; SPrCad raises on empty
    async def test_p0_11_upsample_8k_excludes_ids_and_sprcad_raises_on_empty(self):
        proj_uuid = "11111111-1111-1111-1111-111111111111"
        media_uuid = "22222222-2222-2222-2222-222222222222"
        new_uuid = "33333333-3333-3333-3333-333333333333"
        client = FlowClient(proxy_manager=MagicMock())

        with (
            patch.object(
                client,
                "_get_recaptcha_token",
                new=AsyncMock(return_value=("rc-tok", "browser-1")),
            ),
            patch.object(
                client,
                "_current_rpc",
                new=AsyncMock(return_value=[[proj_uuid, media_uuid, new_uuid]]),
            ),
            patch.object(
                client,
                "_poll_async_image_media",
                new=AsyncMock(return_value="https://example.com/8k.png"),
            ) as mock_poll,
        ):
            res = await client.upsample_image(
                at="at-tok",
                project_id=proj_uuid,
                media_id=media_uuid,
                google_cookies="a=b",
                target_resolution="UPSAMPLE_IMAGE_RESOLUTION_8K",
            )
            self.assertEqual(res, "https://example.com/8k.png")
            # Confirm _poll_async_image_media received new_uuid, NOT proj_uuid or media_uuid
            self.assertEqual(mock_poll.await_args.kwargs["operation_id"], new_uuid)

        with (
            patch.object(
                client,
                "_get_recaptcha_token",
                new=AsyncMock(return_value=("rc-tok", "browser-1")),
            ),
            patch.object(client, "_current_rpc", new=AsyncMock(return_value=[])),
        ):
            with self.assertRaises(RuntimeError):
                await client.upsample_image(
                    at="at-tok",
                    project_id=proj_uuid,
                    media_id=media_uuid,
                    google_cookies="a=b",
                    target_resolution="UPSAMPLE_IMAGE_RESOLUTION_2K",
                )

    # P0-12: FileCache handles data: URI directly and writes atomically
    async def test_p0_12_file_cache_data_uri(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FileCache(cache_dir=tmpdir, default_timeout=60)
            raw = b"\x89PNG\r\n\x1a\ndata-uri-bytes"
            data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
            filename = await cache.download_and_cache(data_url, media_type="image")
            cached_path = Path(tmpdir) / filename
            self.assertTrue(cached_path.exists())
            self.assertEqual(cached_path.read_bytes(), raw)

    # P0-13: jIps6 video edit duration segment + 5 reference images + Gemini inline video/*
    async def test_p0_13_video_edit_duration_and_5_refs_and_gemini_video_inline(self):
        client = FlowClient(proxy_manager=MagicMock())
        rpc_id, arg = client._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="change sky to sunset",
            model_key="macaron_cookie_edit",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-tok",
            session_id="sess-1",
            mode="edit",
            video_media_id="vid-media-1",
            reference_media_ids=["r1", "r2", "r3", "r4", "r5"],
            video_duration_seconds=8.5,
        )
        self.assertEqual(rpc_id, "jIps6")
        video_spec = arg[0][0]
        self.assertEqual(video_spec[0][1], "vid-media-1")
        self.assertEqual(video_spec[0][6], [8, 500000000])
        self.assertEqual(len(video_spec[8]), 5)

        self.assertEqual(MODEL_CONFIG["omni-1.2-flash-edit"]["max_images"], 5)
        self.assertEqual(MODEL_CONFIG["omni-1.2-flash"]["max_images"], 5)

        vid_bytes = b"\x00\x00\x00\x18ftypmp42"
        req = routes.GeminiGenerateContentRequest(
            contents=[
                {
                    "role": "user",
                    "parts": [
                        {"text": "make it cinematic"},
                        {
                            "inlineData": {
                                "mimeType": "video/mp4",
                                "data": base64.b64encode(vid_bytes).decode("ascii"),
                            }
                        },
                    ],
                }
            ]
        )
        prompt, images = await (
            routes._extract_prompt_and_images_from_gemini_contents(req.contents)
        )
        source_videos = routes._extract_source_videos_from_gemini_contents(req.contents)
        self.assertEqual(prompt, "make it cinematic")
        self.assertEqual(images, [])
        self.assertEqual(source_videos, [vid_bytes])


if __name__ == "__main__":
    unittest.main()
