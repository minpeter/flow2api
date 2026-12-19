import asyncio
import base64
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api import routes as api_routes
from src.core.auth import verify_api_key_flexible
from src.core.database import Database
from src.core.model_resolver import get_base_model_aliases, resolve_model_name
from src.core.models import GenerationConfigParam, ImageConfig
from src.services import generation_handler as gh
from src.services.flow_client import FlowClient
from src.services.flow_frontend import FlowFrontendMixin
from src.services.generation_handler import MODEL_CONFIG, GenerationHandler


class DummyFrontendClient(FlowFrontendMixin):
    pass


def _build_routes_test_client() -> TestClient:
    app = FastAPI()
    app.include_router(api_routes.router)
    app.dependency_overrides[verify_api_key_flexible] = lambda: "test-api-key"
    return TestClient(app)


class VideoResolutionAndArgumentTests(unittest.TestCase):
    def setUp(self):
        self.frontend = DummyFrontendClient()

    def test_frontend_video_resolution_matches_verified_ih_enum(self):
        self.assertEqual(self.frontend._frontend_video_resolution("720p"), 1)
        self.assertEqual(self.frontend._frontend_video_resolution("VIDEO_RESOLUTION_720P"), 1)
        self.assertEqual(self.frontend._frontend_video_resolution("1080p"), 2)
        self.assertEqual(self.frontend._frontend_video_resolution("VIDEO_RESOLUTION_1080P"), 2)
        self.assertEqual(self.frontend._frontend_video_resolution("4k"), 3)
        self.assertEqual(self.frontend._frontend_video_resolution("2160p"), 3)
        self.assertEqual(self.frontend._frontend_video_resolution("VIDEO_RESOLUTION_4K"), 3)
        self.assertEqual(self.frontend._frontend_video_resolution("360p"), 4)
        self.assertEqual(self.frontend._frontend_video_resolution("VIDEO_RESOLUTION_360P"), 4)
        self.assertIsNone(self.frontend._frontend_video_resolution(None))
        self.assertIsNone(self.frontend._frontend_video_resolution(""))

    def test_mk_resolution_wrapping_vs_scalar_upsample(self):
        # Upsample (p0UkFb) uses scalar resolution_enum at idx 6 (f7)
        for res_str, expected_enum, model_key in (
            ("VIDEO_RESOLUTION_720P", 1, "omni_upsampler_360p"),
            ("VIDEO_RESOLUTION_1080P", 2, "veo_3_1_upsampler_1080p"),
            ("VIDEO_RESOLUTION_4K", 3, "veo_3_1_upsampler_4k"),
        ):
            rpc_id, arg = self.frontend._build_frontend_video_generation_argument(
                project_id="proj-1",
                prompt="",
                model_key=model_key,
                aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
                recaptcha_token="rc",
                session_id="SESS",
                mode="upsample",
                video_media_id="media-src",
                resolution=res_str,
            )
            self.assertEqual(rpc_id, "p0UkFb")
            req = arg[0][0]
            self.assertEqual(req[0], [None, "media-src"])
            self.assertEqual(req[6], expected_enum)
            self.assertEqual(req[31], model_key)

        # Text (YhhmEf): 720p -> None (default), 360p -> [4] at idx 7
        _, arg_text_720 = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="hi",
            model_key="macaron_cookie_t2v_8s",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="text",
            resolution="720p",
        )
        self.assertIsNone(arg_text_720[0][0][7])

        _, arg_text_360 = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="hi",
            model_key="macaron_cookie_t2v_8s_360p",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="text",
            resolution="360p",
        )
        self.assertEqual(arg_text_360[0][0][7], [4])

        # References (MZZa6b) at idx 11
        rpc_ref, arg_ref = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="ref",
            model_key="macaron_cookie_r2v_8s_360p",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="references",
            reference_media_ids=["img-1"],
            resolution="360p",
        )
        self.assertEqual(rpc_ref, "MZZa6b")
        self.assertEqual(arg_ref[0][0][11], [4])

        # Start (eb1hJf) at idx 9
        rpc_start, arg_start = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="start",
            model_key="veo_3_1_i2v_lite",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="start",
            start_media_id="img-1",
            resolution="1080p",
        )
        self.assertEqual(rpc_start, "eb1hJf")
        self.assertEqual(arg_start[0][0][9], [2])

        # Start-End (nprQif): compact length 9 when unset, idx 9 when set
        rpc_se, arg_se_default = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="se",
            model_key="veo_3_1_interpolation_lite",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="start_end",
            start_media_id="img-1",
            end_media_id="img-2",
        )
        self.assertEqual(rpc_se, "nprQif")
        self.assertEqual(len(arg_se_default[0][0]), 9)

        _, arg_se_4k = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="se",
            model_key="veo_3_1_interpolation_lite",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="start_end",
            start_media_id="img-1",
            end_media_id="img-2",
            resolution="4k",
        )
        self.assertEqual(len(arg_se_4k[0][0]), 10)
        self.assertEqual(arg_se_4k[0][0][9], [3])

        # Extend (fZytfe): compact length 8 when unset, idx 12 when set
        rpc_ext, arg_ext_default = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="ext",
            model_key="macaron_cookie_extend_8s",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="extend",
            video_media_id="vid-1",
        )
        self.assertEqual(rpc_ext, "fZytfe")
        self.assertEqual(len(arg_ext_default[0][0]), 8)

        _, arg_ext_360 = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="ext",
            model_key="macaron_cookie_extend_8s_360p",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS",
            mode="extend",
            video_media_id="vid-1",
            resolution="360p",
        )
        self.assertEqual(len(arg_ext_360[0][0]), 13)
        self.assertEqual(arg_ext_360[0][0][12], [4])

    def test_v2v_edit_jips6_argument_layout_and_compactness(self):
        # Compact 6-element payload when no refs and default 720p
        rpc_id, arg_base = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="turn day into neon night",
            model_key="macaron_cookie_edit",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS-1",
            mode="edit",
            video_media_id="vid-source-1",
            resolution="720p",
        )
        self.assertEqual(rpc_id, "jIps6")
        req = arg_base[0][0]
        self.assertEqual(len(req), 6)
        self.assertEqual(req[0], [None, "vid-source-1"])
        self.assertEqual(req[1], [None, None, [[["turn day into neon night"]]]])
        self.assertEqual(req[2], "macaron_cookie_edit")
        self.assertEqual(req[3], 2)  # landscape
        self.assertEqual(req[4][4], "SESS-1")  # f5 metadata
        self.assertIsNone(req[5])  # f6 output_spec

        # With reference images only -> len 9, refs at idx 8 (f9)
        _, arg_refs = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="add hat",
            model_key="macaron_cookie_edit",
            aspect_ratio="VIDEO_ASPECT_RATIO_PORTRAIT",
            recaptcha_token="rc",
            session_id="SESS-2",
            mode="edit",
            video_media_id="vid-source-2",
            reference_media_ids=["ref-a", "ref-b"],
        )
        req_refs = arg_refs[0][0]
        self.assertEqual(len(req_refs), 9)
        self.assertEqual(req_refs[3], 1)  # portrait
        self.assertEqual(req_refs[8], [[None, "ref-a"], [None, "ref-b"]])

        # With 360p resolution and refs -> len 13, refs at idx 8, [4] at idx 12
        _, arg_full = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="make cartoon",
            model_key="macaron_cookie_edit_360p",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS-3",
            mode="edit",
            video_media_id="vid-source-3",
            reference_media_ids=["ref-c"],
            resolution="VIDEO_RESOLUTION_360P",
        )
        req_full = arg_full[0][0]
        self.assertEqual(len(req_full), 13)
        self.assertEqual(req_full[8], [[None, "ref-c"]])
        self.assertEqual(req_full[12], [4])

        # With 360p resolution and no refs -> idx 8 is None, idx 12 is [4]
        _, arg_360_only = self.frontend._build_frontend_video_generation_argument(
            project_id="proj-1",
            prompt="make cartoon",
            model_key="macaron_cookie_edit_360p",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc",
            session_id="SESS-4",
            mode="edit",
            video_media_id="vid-source-4",
            resolution="360p",
        )
        req_360 = arg_360_only[0][0]
        self.assertEqual(len(req_360), 13)
        self.assertIsNone(req_360[8])
        self.assertEqual(req_360[12], [4])


class VideoUpsampleEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = Database(db_path=str(Path(self.tmpdir.name) / "test.db"))
        self.client = _build_routes_test_client()
        gh._VIDEO_MEDIA_ORIGINS.clear()

    def tearDown(self):
        gh._VIDEO_MEDIA_ORIGINS.clear()
        self.tmpdir.cleanup()

    async def test_upsample_routing_origin_preference_and_persistence(self):
        await self.db.init_db()
        src_id = "11111111-1111-1111-1111-111111111111"
        out_id = "22222222-2222-2222-2222-222222222222"
        await self.db.upsert_video_media_origin(src_id, 7, "proj-origin-7")

        token = types.SimpleNamespace(
            id=7,
            at="at-7",
            st="st-7",
            user_paygate_tier="PAYGATE_TIER_ONE",
            video_concurrency=2,
            google_cookies="SID=cookie-7",
        )
        flow_client = types.SimpleNamespace(
            upsample_video=AsyncMock(
                return_value={
                    "operations": [{"operation": {"name": "op-up-1"}, "name": "op-up-1"}]
                }
            ),
            check_video_status=AsyncMock(
                return_value={
                    "operations": [
                        {
                            "status": "MEDIA_GENERATION_STATUS_SUCCESSFUL",
                            "operation": {
                                "name": "op-up-1",
                                "metadata": {
                                    "video": {
                                        "fifeUrl": f"https://flow-content.google/video/{out_id}?sig=ok",
                                        "mediaGenerationId": out_id,
                                        "aspectRatio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
                                    }
                                },
                            },
                        }
                    ]
                }
            ),
        )
        load_balancer = types.SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            get_unavailable_reason=AsyncMock(return_value="no video tokens"),
        )
        token_manager = types.SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="proj-fallback"),
            get_token=AsyncMock(return_value=token),
        )
        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=token_manager,
            load_balancer=load_balancer,
            db=self.db,
            concurrency_manager=types.SimpleNamespace(),
            proxy_manager=None,
        )
        handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)

        cases = [
            ("720p", "VIDEO_RESOLUTION_720P", "omni_upsampler_360p"),
            ("omni", "VIDEO_RESOLUTION_720P", "omni_upsampler_360p"),
            ("1080p", "VIDEO_RESOLUTION_1080P", "veo_3_1_upsampler_1080p"),
            ("4k", "VIDEO_RESOLUTION_4K", "veo_3_1_upsampler_4k"),
        ]
        with (
            patch.object(api_routes, "generation_handler", handler),
            patch.object(gh.asyncio, "sleep", AsyncMock(return_value=None)),
        ):
            for res_input, expected_res, expected_model in cases:
                flow_client.upsample_video.reset_mock()
                load_balancer.select_token.reset_mock()
                token_manager.ensure_project_exists.reset_mock()
                handler._refresh_token_credentials_snapshot.reset_mock()

                resp = self.client.post(
                    "/v1/flow/videos/upsample",
                    json={
                        "mediaId": f"https://flow-content.google/video/{src_id}?sig=abc",
                        "resolution": res_input,
                        "aspectRatio": "16:9",
                    },
                )
                self.assertEqual(resp.status_code, 200, msg=resp.text)
                body = resp.json()
                self.assertEqual(body["mediaId"], out_id)
                self.assertEqual(body["sourceMediaId"], src_id)
                self.assertEqual(body["resolution"], expected_res)
                self.assertEqual(body["modelKey"], expected_model)
                self.assertEqual(body["aspectRatio"], "VIDEO_ASPECT_RATIO_LANDSCAPE")
                self.assertEqual(body["frontendRpc"], "p0UkFb")
                self.assertIn(out_id, body["url"])

                # Strict video_enabled enforcement + origin token preference
                lb_kwargs = load_balancer.select_token.await_args.kwargs
                self.assertTrue(lb_kwargs["for_video_generation"])
                self.assertEqual(lb_kwargs["preferred_token_id"], 7)

                # Used origin project_id instead of ensure_project_exists
                token_manager.ensure_project_exists.assert_not_awaited()
                handler._refresh_token_credentials_snapshot.assert_awaited_once_with(token)
                up_args = flow_client.upsample_video.await_args.args
                self.assertEqual(up_args[1], "proj-origin-7")
                self.assertEqual(up_args[2], src_id)
                self.assertEqual(up_args[4], expected_res)
                self.assertEqual(up_args[5], expected_model)

        # Persisted new upsampled media origin
        self.assertEqual(
            await self.db.get_video_media_origin(out_id),
            (7, "proj-origin-7"),
        )

    async def test_upsample_fallback_project_and_error_mapping(self):
        await self.db.init_db()
        src_id = "33333333-3333-3333-3333-333333333333"
        await self.db.upsert_video_media_origin(src_id, 99, "proj-old-99")

        token = types.SimpleNamespace(
            id=12,
            at="at-12",
            st="st-12",
            user_paygate_tier="PAYGATE_TIER_ONE",
            video_concurrency=1,
            google_cookies="SID=cookie-12",
        )
        flow_client = types.SimpleNamespace(
            upsample_video=AsyncMock(
                side_effect=RuntimeError(
                    "Flow frontend RPC rejected: rpc=p0UkFb, error=PERMISSION_DENIED"
                )
            ),
            check_video_status=AsyncMock(),
        )
        load_balancer = types.SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            get_unavailable_reason=AsyncMock(return_value="no video tokens"),
        )
        token_manager = types.SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="proj-12"),
        )
        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=token_manager,
            load_balancer=load_balancer,
            db=self.db,
            concurrency_manager=types.SimpleNamespace(),
            proxy_manager=None,
        )

        with patch.object(api_routes, "generation_handler", handler):
            # Fallback to ensure_project_exists(12) because origin token 99 != selected token 12
            r_403 = self.client.post(
                "/v1/flow/videos/upsample",
                json={"mediaId": src_id, "resolution": "720p"},
            )
            self.assertEqual(r_403.status_code, 403)
            token_manager.ensure_project_exists.assert_awaited_once_with(12)

            # Unsupported resolution -> 400
            r_400 = self.client.post(
                "/v1/flow/videos/upsample",
                json={"mediaId": src_id, "resolution": "360p"},
            )
            self.assertEqual(r_400.status_code, 400)

            # No available video token -> 503
            load_balancer.select_token = AsyncMock(return_value=None)
            r_503 = self.client.post(
                "/v1/flow/videos/upsample",
                json={"mediaId": src_id, "resolution": "720p"},
            )
            self.assertEqual(r_503.status_code, 503)


class GeminiTtsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = FlowClient(None)
        self.client._get_runtime_config = lambda: types.SimpleNamespace(
            flow_max_retries=1,
            flow_image_request_timeout=30,
        )
        self.client._frontend_cookie = AsyncMock(return_value="SID=ok")
        self.client._get_recaptcha_token = AsyncMock(return_value=("CAP-AUDIO", "browser-1"))
        self.client._notify_browser_captcha_request_finished = AsyncMock()
        self.client._current_rpc = AsyncMock()
        self.http_client = _build_routes_test_client()

    def test_voice_normalization_and_no0p6_argument(self):
        expected_aliases = {
            "alloy": "Kore",
            "echo": "Charon",
            "fable": "Puck",
            "onyx": "Fenrir",
            "nova": "Aoede",
            "shimmer": "Zephyr",
            "ash": "Orus",
            "sage": "Leda",
            "coral": "Callirrhoe",
        }
        for openai_voice, gemini_voice in expected_aliases.items():
            self.assertEqual(
                self.client._normalize_frontend_tts_voice(openai_voice),
                gemini_voice,
            )
            self.assertEqual(
                self.client._normalize_frontend_tts_voice(f"voices/{openai_voice.upper()}"),
                gemini_voice,
            )
        self.assertEqual(self.client._normalize_frontend_tts_voice("voices/Sulafat"), "Sulafat")
        self.assertEqual(self.client._normalize_frontend_tts_voice("Puck"), "Puck")
        self.assertEqual(self.client._normalize_frontend_tts_voice(""), "Kore")
        self.assertEqual(self.client._normalize_frontend_tts_voice(None), "Kore")

        arg = self.client._build_frontend_audio_generation_argument(
            project_id="proj-tts",
            text="Hello world",
            recaptcha_token="CAP-1",
            voice="nova",
            style_prompt="warm and cheerful",
        )
        self.assertEqual(len(arg), 2)
        item = arg[0][0]
        self.assertEqual(
            item,
            [
                "Hello world",
                [["Aoede", "Aoede"]],
                "gemini_v4s_tts_flow",
                "warm and cheerful",
                2,
            ],
        )
        self.assertEqual(arg[1][5], "proj-tts")
        self.assertEqual(arg[1][10], ["CAP-1", 1])

    def test_extract_audio_url_ur_case11_and_magic_bytes(self):
        ur_payload = [
            "44444444-4444-4444-4444-444444444444",
            "proj-1",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            [None, "https://storage.googleapis.com/flow-tts/clip.wav?Signature=xyz"],
        ]
        self.assertEqual(
            self.client._extract_frontend_audio_url(ur_payload),
            "https://storage.googleapis.com/flow-tts/clip.wav?Signature=xyz",
        )
        self.assertEqual(
            self.client._detect_audio_format(b"RIFF\x24\x00\x00\x00WAVEfmt "),
            ("wav", "audio/wav"),
        )
        self.assertEqual(
            self.client._detect_audio_format(b"ID3\x03\x00"),
            ("mp3", "audio/mpeg"),
        )
        self.assertEqual(
            self.client._detect_audio_format(b"\xff\xfb\x90\x00"),
            ("mp3", "audio/mpeg"),
        )
        self.assertEqual(
            self.client._detect_audio_format(b"OggS\x00\x02"),
            ("ogg", "audio/ogg"),
        )
        self.assertEqual(
            self.client._detect_audio_format(b"fLaC\x00\x00"),
            ("flac", "audio/flac"),
        )
        self.assertEqual(
            self.client._detect_audio_format(b"\x00\x01\x02", "audio/mpeg; charset=binary"),
            ("mp3", "audio/mpeg"),
        )
        self.assertEqual(
            self.client._detect_audio_format(b"\x00\x01\x02", "application/octet-stream"),
            ("wav", "audio/wav"),
        )
        with self.assertRaises(RuntimeError):
            self.client._detect_audio_format(b"\x00\x01\x02", "")

    async def test_generate_audio_calls_no0p6_as29s_and_downloads_bytes(self):
        proj_id = "55555555-5555-5555-5555-555555555555"
        audio_media_id = "66666666-6666-6666-6666-666666666666"
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00"

        ur_payload = [
            audio_media_id,
            proj_id,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            ["https://flow-content.google/audio/66666666-6666-6666-6666-666666666666?sig=1"],
        ]
        self.client._current_rpc.side_effect = [
            [[audio_media_id, proj_id]],
            ur_payload,
        ]
        self.client._download_flow_media_bytes = AsyncMock(
            return_value=(wav_bytes, "audio/wav")
        )

        result = await self.client.generate_audio(
            "at",
            proj_id,
            "Testing Flow TTS",
            voice="alloy",
            style_prompt="calm narrator",
            token_id=1,
            google_cookies="SID=ok",
        )
        self.assertEqual(result["audio_bytes"], wav_bytes)
        self.assertEqual(result["content_type"], "audio/wav")
        self.assertEqual(result["format"], "wav")
        self.assertEqual(result["media_id"], audio_media_id)
        self.assertEqual(result["voice"], "Kore")
        self.assertEqual(result["model_key"], "gemini_v4s_tts_flow")
        self.assertEqual(result["frontendRpc"], "no0P6+as29s")

        # Verified AUDIO_GENERATION recaptcha action & browser release
        rc_kwargs = self.client._get_recaptcha_token.await_args.kwargs
        self.assertEqual(rc_kwargs["action"], "AUDIO_GENERATION")
        self.client._notify_browser_captcha_request_finished.assert_awaited_once_with("browser-1")

        # Verified RPC sequence: no0P6 then as29s
        self.assertEqual(self.client._current_rpc.call_args_list[0].kwargs["rpc_id"], "no0P6")
        self.assertEqual(self.client._current_rpc.call_args_list[1].kwargs["rpc_id"], "as29s")

    async def test_audio_speech_endpoint_instructions_failover_and_models_catalog(self):
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
        token1 = types.SimpleNamespace(id=1, at="at-1", google_cookies="SID=1")
        token2 = types.SimpleNamespace(id=2, at="at-2", google_cookies="SID=2")

        select_token = AsyncMock(side_effect=[token1, token2])
        generate_audio = AsyncMock(
            side_effect=[
                RuntimeError("Flow frontend RPC rejected: rpc=no0P6, error=PUBLIC_ERROR_USER_QUOTA_REACHED"),
                {
                    "audio_bytes": wav_bytes,
                    "content_type": "audio/wav",
                    "format": "wav",
                    "media_id": "audio-id-2",
                    "audio_url": "https://flow-content.google/audio/audio-id-2",
                    "voice": "Aoede",
                    "model_key": "gemini_v4s_tts_flow",
                    "frontendRpc": "no0P6+as29s",
                },
            ]
        )
        fake_handler = types.SimpleNamespace(
            flow_client=types.SimpleNamespace(generate_audio=generate_audio),
            load_balancer=types.SimpleNamespace(
                select_token=select_token,
                get_unavailable_reason=AsyncMock(return_value="none"),
            ),
            token_manager=types.SimpleNamespace(
                ensure_valid_token=AsyncMock(side_effect=lambda t: t),
                ensure_project_exists=AsyncMock(side_effect=lambda tid: f"proj-{tid}"),
                record_error=AsyncMock(),
            ),
            _refresh_token_credentials_snapshot=AsyncMock(return_value=False),
        )

        with patch.object(api_routes, "generation_handler", fake_handler):
            # Empty input -> 400
            r_empty = self.http_client.post(
                "/v1/audio/speech",
                json={"model": "gemini-tts", "input": "   ", "voice": "nova"},
            )
            self.assertEqual(r_empty.status_code, 400)

            # Successful request with OpenAI model alias + instructions -> style_prompt + failover
            resp = self.http_client.post(
                "/v1/audio/speech",
                json={
                    "model": "gpt-4o-mini-tts",
                    "input": "Hello from Flow!",
                    "voice": "nova",
                    "response_format": "wav",
                    "instructions": "excited announcer",
                },
            )
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            self.assertEqual(resp.content, wav_bytes)
            self.assertEqual(resp.headers["content-type"], "audio/wav")
            self.assertEqual(resp.headers["x-flow-media-id"], "audio-id-2")
            self.assertEqual(resp.headers["x-flow-voice"], "Aoede")
            self.assertEqual(resp.headers["x-flow-native-format"], "wav")

            # Verify for_image_generation=True and failover excluded token 1 without banning
            self.assertEqual(select_token.await_count, 2)
            self.assertTrue(select_token.await_args_list[0].kwargs["for_image_generation"])
            self.assertIn(1, select_token.await_args_list[1].kwargs["exclude_token_ids"])
            fake_handler.token_manager.record_error.assert_not_awaited()

            # Verify instructions passed as style_prompt and model mapped to gemini_v4s_tts_flow
            call2_kwargs = generate_audio.await_args_list[1].kwargs
            self.assertEqual(call2_kwargs["style_prompt"], "excited announcer")
            self.assertEqual(call2_kwargs["model_key"], "gemini_v4s_tts_flow")

            # /v1/models includes gemini-tts and omni-1.2-flash-edit
            models_resp = self.http_client.get("/v1/models")
            self.assertEqual(models_resp.status_code, 200)
            model_ids = {item["id"] for item in models_resp.json()["data"]}
            self.assertIn("gemini-tts", model_ids)
            self.assertIn("omni-1.2-flash-edit", model_ids)


class ScottyUploadAndV2VEditTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = Database(db_path=str(Path(self.tmpdir.name) / "test.db"))
        self.http_client = _build_routes_test_client()
        gh._VIDEO_MEDIA_ORIGINS.clear()

    def tearDown(self):
        gh._VIDEO_MEDIA_ORIGINS.clear()
        self.tmpdir.cleanup()

    def test_parse_scotty_video_upload_response_variants(self):
        frontend = DummyFrontendClient()
        u1 = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        u2 = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        u3 = "cccccccc-cccc-cccc-cccc-cccccccccccc"
        u4 = "dddddddd-dddd-dddd-dddd-dddddddddddd"
        proj_uuid = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"

        self.assertEqual(frontend._parse_scotty_video_upload_response({"mediaId": u1}), u1)
        self.assertEqual(frontend._parse_scotty_video_upload_response({"media_id": f"media/{u2}"}), u2)
        self.assertEqual(
            frontend._parse_scotty_video_upload_response({"media": {"name": f"projects/{proj_uuid}/media/{u3}"}}),
            u3,
        )
        self.assertEqual(
            frontend._parse_scotty_video_upload_response(json.dumps({"workflowId": u4})),
            u4,
        )

    def test_omni_edit_model_resolution_and_catalog(self):
        def _req(**image_config):
            return types.SimpleNamespace(
                generationConfig=GenerationConfigParam(imageConfig=ImageConfig(**image_config))
            )

        self.assertEqual(
            resolve_model_name("omni-1.2-flash-edit", request=_req(aspectRatio="16:9"), model_config=MODEL_CONFIG),
            "omni-1.2-flash-edit-landscape",
        )
        self.assertEqual(
            resolve_model_name("omni-1.2-flash-edit", request=_req(aspectRatio="9:16"), model_config=MODEL_CONFIG),
            "omni-1.2-flash-edit-portrait",
        )
        self.assertEqual(
            resolve_model_name(
                "omni-1.2-flash-edit",
                request=_req(aspectRatio="16:9", imageSize="360p"),
                model_config=MODEL_CONFIG,
            ),
            "omni-1.2-flash-edit-landscape-360p",
        )
        self.assertEqual(
            resolve_model_name(
                "omni-1.2-flash-edit",
                request=_req(aspectRatio="9:16", imageSize="360P"),
                model_config=MODEL_CONFIG,
            ),
            "omni-1.2-flash-edit-portrait-360p",
        )
        self.assertEqual(
            resolve_model_name(
                "omni-1.2-flash-edit",
                request=_req(aspectRatio="16:9", imageSize="720p"),
                model_config=MODEL_CONFIG,
            ),
            "omni-1.2-flash-edit-landscape",
        )
        self.assertEqual(MODEL_CONFIG["omni-1.2-flash-edit-landscape"]["model_key"], "macaron_cookie_edit")
        self.assertEqual(MODEL_CONFIG["omni-1.2-flash-edit-portrait-360p"]["model_key"], "macaron_cookie_edit_360p")
        self.assertEqual(
            MODEL_CONFIG["omni-1.2-flash-edit-portrait-360p"]["resolution"],
            "VIDEO_RESOLUTION_360P",
        )
        self.assertFalse(MODEL_CONFIG["omni-1.2-flash-edit"].get("deprecated", False))
        self.assertTrue(MODEL_CONFIG["omni-1.2-flash-edit"].get("listed", False))
        self.assertIn("omni-1.2-flash-edit", get_base_model_aliases())

    async def test_scotty_two_step_upload_video_handshake(self):
        client = FlowClient(None)
        proj_id = "77777777-7777-7777-7777-777777777777"
        uploaded_uuid = "88888888-8888-8888-8888-888888888888"
        client._load_flow_frontend_bootstrap = AsyncMock(
            return_value='window.WIZ_global_data = {"SNlM0e":"xsrf-token-123"};'
        )
        client._resolve_current_proxy_url = AsyncMock(return_value="http://127.0.0.1:8888")

        start_resp = types.SimpleNamespace(
            status_code=200,
            headers={"X-Goog-Upload-URL": "https://flow.google.com/upload/session/abc123"},
            infos={},
        )
        finalize_resp = types.SimpleNamespace(
            status_code=200,
            headers={},
            infos={},
            json=lambda: {"media": {"name": f"projects/{proj_id}/media/{uploaded_uuid}"}},
            text="",
        )

        mock_session = MagicMock()
        mock_session.curl_options = {}
        mock_session.post = AsyncMock(side_effect=[start_resp, finalize_resp])
        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=None)

        with patch("src.services.flow_current.AsyncSession", return_value=mock_cm):
            media_id = await client.upload_video(
                "at",
                b"fake-mp4-bytes",
                project_id=proj_id,
                filename="my clip.mp4",
                mime_type="video/mp4",
                trim_start_ms=1000,
                trim_end_ms=5500,
                google_cookies="SID=secret-cookie",
            )

        self.assertEqual(media_id, uploaded_uuid)
        self.assertEqual(mock_session.post.await_count, 2)

        first_call = mock_session.post.await_args_list[0]
        self.assertEqual(
            first_call.args[0],
            f"https://flow.google.com/upload/v1/flow/upload/video/{proj_id}",
        )
        h1 = first_call.kwargs["headers"]
        self.assertEqual(h1["X-Goog-Upload-Protocol"], "resumable")
        self.assertEqual(h1["X-Goog-Upload-Command"], "start")
        self.assertEqual(h1["X-Goog-Upload-Header-Content-Length"], str(len(b"fake-mp4-bytes")))
        self.assertEqual(h1["X-Goog-Upload-Header-Content-Type"], "video/mp4")
        self.assertEqual(h1["X-Framework-Xsrf-Token"], "xsrf-token-123")
        self.assertEqual(h1["Slug"], "my%20clip.mp4")
        self.assertEqual(h1["x-trim-start"], "1000")
        self.assertEqual(h1["x-trim-end"], "5500")
        self.assertEqual(first_call.kwargs["proxy"], "http://127.0.0.1:8888")

        second_call = mock_session.post.await_args_list[1]
        self.assertEqual(
            second_call.args[0],
            "https://flow.google.com/upload/session/abc123",
        )
        h2 = second_call.kwargs["headers"]
        self.assertEqual(h2["X-Goog-Upload-Command"], "upload, finalize")
        self.assertEqual(h2["X-Goog-Upload-Offset"], "0")
        self.assertEqual(h2["Content-Type"], "video/mp4")
        self.assertEqual(h2["X-Framework-Xsrf-Token"], "xsrf-token-123")
        self.assertEqual(second_call.kwargs["data"], b"fake-mp4-bytes")

    async def test_handler_video_type_edit_path_with_optional_refs(self):
        await self.db.init_db()
        src_vid = "99999999-9999-9999-9999-999999999999"
        out_vid = "aaaaaaaa-1111-2222-3333-444444444444"
        token = types.SimpleNamespace(
            id=5,
            at="at-5",
            st="st-5",
            user_paygate_tier="PAYGATE_TIER_ONE",
            video_concurrency=1,
            google_cookies="SID=5",
        )
        flow_client = types.SimpleNamespace(
            generate_video_edit=AsyncMock(
                return_value={
                    "operations": [{"operation": {"name": "op-edit-1"}, "name": "op-edit-1"}]
                }
            ),
            check_video_status=AsyncMock(
                return_value={
                    "operations": [
                        {
                            "status": "MEDIA_GENERATION_STATUS_SUCCESSFUL",
                            "operation": {
                                "name": "op-edit-1",
                                "metadata": {
                                    "video": {
                                        "fifeUrl": f"https://flow-content.google/video/{out_vid}?sig=1",
                                        "mediaGenerationId": out_vid,
                                        "aspectRatio": "VIDEO_ASPECT_RATIO_PORTRAIT",
                                    }
                                },
                            },
                        }
                    ]
                }
            ),
        )
        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=types.SimpleNamespace(
                record_usage=AsyncMock(),
                record_success=AsyncMock(),
            ),
            load_balancer=types.SimpleNamespace(clear_quota_cooldown=MagicMock()),
            db=self.db,
            concurrency_manager=types.SimpleNamespace(),
            proxy_manager=None,
        )
        self.db.create_task = AsyncMock(return_value=1)
        self.db.update_task = AsyncMock(return_value=None)
        handler._upload_images_parallel = AsyncMock(return_value=(["ref-img-1"], 0, 1))
        handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)
        handler._update_request_log_progress = AsyncMock(return_value=None)
        handler._log_request = AsyncMock(return_value=None)

        gen_res = handler._create_generation_result()
        resp_state = handler._create_response_state()

        with (
            patch.object(gh.asyncio, "sleep", AsyncMock(return_value=None)),
            patch.object(gh.config, "_config", {**gh.config._config, "cache": {"enabled": False}}),
        ):
            chunks = []
            async for chunk in handler._handle_video_generation(
                token=token,
                project_id="proj-edit-5",
                model_config=MODEL_CONFIG["omni-1.2-flash-edit-portrait-360p"],
                prompt="make it rainy",
                images=[b"png-bytes"],
                stream=False,
                generation_result=gen_res,
                response_state=resp_state,
                video_media_id=src_vid,
            ):
                chunks.append(chunk)

        self.assertTrue(gen_res["success"])
        self.assertEqual(len(chunks), 1)
        edit_kwargs = flow_client.generate_video_edit.await_args.kwargs
        self.assertEqual(edit_kwargs["model_key"], "macaron_cookie_edit_360p")
        self.assertEqual(edit_kwargs["aspect_ratio"], "VIDEO_ASPECT_RATIO_PORTRAIT")
        self.assertEqual(edit_kwargs["video_media_id"], src_vid)
        self.assertEqual(edit_kwargs["reference_media_ids"], ["ref-img-1"])
        self.assertEqual(edit_kwargs["resolution"], "VIDEO_RESOLUTION_360P")
        self.assertEqual(
            await self.db.get_video_media_origin(out_vid),
            (5, "proj-edit-5"),
        )

    async def test_flow_videos_edit_endpoint_media_id_and_uploaded_video(self):
        await self.db.init_db()
        src_id = "12121212-1212-1212-1212-121212121212"
        uploaded_id = "34343434-3434-3434-3434-343434343434"
        edited_id = "56565656-5656-5656-5656-565656565656"
        await self.db.upsert_video_media_origin(src_id, 9, "proj-origin-9")

        token = types.SimpleNamespace(
            id=9,
            at="at-9",
            st="st-9",
            user_paygate_tier="PAYGATE_TIER_ONE",
            video_concurrency=2,
            google_cookies="SID=9",
        )
        flow_client = types.SimpleNamespace(
            upload_video=AsyncMock(return_value=uploaded_id),
            upload_image=AsyncMock(return_value="ref-img-9"),
            generate_video_edit=AsyncMock(
                return_value={
                    "direct_media": True,
                    "video_url": f"https://flow-content.google/video/{edited_id}?sig=done",
                    "media_id": edited_id,
                }
            ),
        )
        load_balancer = types.SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            get_unavailable_reason=AsyncMock(return_value="no video tokens"),
        )
        token_manager = types.SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="proj-default-9"),
        )
        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=token_manager,
            load_balancer=load_balancer,
            db=self.db,
            concurrency_manager=types.SimpleNamespace(),
            proxy_manager=None,
        )
        handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)

        with patch.object(api_routes, "generation_handler", handler):
            # Validation: missing both mediaId and video -> 400
            r_missing = self.http_client.post(
                "/v1/flow/videos/edit",
                json={"prompt": "add snow"},
            )
            self.assertEqual(r_missing.status_code, 400)

            # Validation: empty prompt -> 400
            r_empty_prompt = self.http_client.post(
                "/v1/flow/videos/edit",
                json={"prompt": "   ", "mediaId": src_id},
            )
            self.assertEqual(r_empty_prompt.status_code, 400)

            # Case 1: existing mediaId -> prefers origin token & project
            r1 = self.http_client.post(
                "/v1/flow/videos/edit",
                json={
                    "prompt": "add fireworks in the sky",
                    "mediaId": src_id,
                    "aspectRatio": "16:9",
                    "resolution": "720p",
                },
            )
            self.assertEqual(r1.status_code, 200, msg=r1.text)
            b1 = r1.json()
            self.assertEqual(b1["mediaId"], edited_id)
            self.assertEqual(b1["sourceMediaId"], src_id)
            self.assertEqual(b1["modelKey"], "macaron_cookie_edit")
            self.assertEqual(b1["resolution"], "VIDEO_RESOLUTION_720P")
            self.assertEqual(b1["frontendRpc"], "jIps6")
            self.assertTrue(load_balancer.select_token.await_args.kwargs["for_video_generation"])
            self.assertEqual(load_balancer.select_token.await_args.kwargs["preferred_token_id"], 9)
            self.assertEqual(flow_client.generate_video_edit.await_args.args[1], "proj-origin-9")

            # Case 2: uploaded video bytes + trim + reference image + 360p
            video_data_url = "data:video/mp4;base64," + base64.b64encode(b"mp4-body").decode("ascii")
            img_data_url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
            r2 = self.http_client.post(
                "/v1/flow/videos/edit",
                json={
                    "prompt": "replace jacket with red coat",
                    "video": video_data_url,
                    "images": [img_data_url],
                    "referenceMediaIds": ["existing-ref-1"],
                    "aspectRatio": "9:16",
                    "resolution": "360p",
                    "trimStartSeconds": 1.5,
                    "trimEndSeconds": 6.0,
                },
            )
            self.assertEqual(r2.status_code, 200, msg=r2.text)
            b2 = r2.json()
            self.assertEqual(b2["mediaId"], edited_id)
            self.assertEqual(b2["sourceMediaId"], uploaded_id)
            self.assertEqual(b2["modelKey"], "macaron_cookie_edit_360p")
            self.assertEqual(b2["aspectRatio"], "VIDEO_ASPECT_RATIO_PORTRAIT")
            self.assertEqual(b2["resolution"], "VIDEO_RESOLUTION_360P")
            self.assertEqual(b2["frontendRpc"], "jIps6")

            up_kwargs = flow_client.upload_video.await_args.kwargs
            self.assertEqual(up_kwargs["trim_start_ms"], 1500)
            self.assertEqual(up_kwargs["trim_end_ms"], 6000)
            self.assertEqual(up_kwargs["mime_type"], "video/mp4")

            edit_call = flow_client.generate_video_edit.await_args
            self.assertEqual(edit_call.args[3], "macaron_cookie_edit_360p")
            self.assertEqual(edit_call.args[5], uploaded_id)
            self.assertEqual(
                edit_call.kwargs["reference_media_ids"],
                ["existing-ref-1", "ref-img-9"],
            )
            self.assertEqual(edit_call.kwargs["resolution"], "VIDEO_RESOLUTION_360P")

            # Both uploaded source and edited result origins persisted
            self.assertEqual(
                await self.db.get_video_media_origin(uploaded_id),
                (9, "proj-default-9"),
            )
            self.assertEqual(
                await self.db.get_video_media_origin(edited_id),
                (9, "proj-default-9"),
            )

    async def test_security_and_hardening_guards(self):
        # 1. Path traversal & SSRF & invalid base64 rejected with 400 before token selection
        flow_client = types.SimpleNamespace(
            clear_request_fingerprint=MagicMock(),
            upload_video=AsyncMock(),
            generate_video_edit=AsyncMock(),
            generate_audio=AsyncMock(),
        )
        load_balancer = types.SimpleNamespace(select_token=AsyncMock())
        token_manager = types.SimpleNamespace(
            ensure_valid_token=AsyncMock(),
            ensure_project_exists=AsyncMock(),
            persist_rotated_cookies=AsyncMock(),
        )
        handler = types.SimpleNamespace(
            flow_client=flow_client,
            load_balancer=load_balancer,
            token_manager=token_manager,
            file_cache=types.SimpleNamespace(cache_dir=Path(self.tmpdir.name)),
        )
        with patch.object(api_routes, "generation_handler", handler):
            for bad_payload in (
                {"prompt": "edit", "mediaId": "edit://"},
                {"prompt": "edit", "video": "not-valid-base64!!!"},
                {"prompt": "edit", "video": "/tmp/../../../etc/passwd"},
                {"prompt": "edit", "video": "/tmp//etc/passwd"},
                {"prompt": "edit", "video": "http://127.0.0.1:8000/secret.mp4"},
                {"prompt": "edit", "video": "http://169.254.169.254/latest/meta-data/"},
                {"prompt": "edit", "video": "http://10.0.0.1/internal.mp4"},
            ):
                resp = self.http_client.post("/v1/flow/videos/edit", json=bad_payload)
                self.assertEqual(resp.status_code, 400, msg=f"{bad_payload}: {resp.text}")
            load_balancer.select_token.assert_not_awaited()

            # 2. Unsupported response_format on /v1/audio/speech -> 400
            r_fmt = self.http_client.post(
                "/v1/audio/speech",
                json={"model": "gemini-tts", "input": "hello", "response_format": "bogus"},
            )
            self.assertEqual(r_fmt.status_code, 400)

            # 3. gemini-tts excluded from /v1beta/models and rejected with 400 on streaming chat
            api_routes._MODEL_CATALOG_CACHE.clear()
            r_gemini_models = self.http_client.get("/v1beta/models")
            self.assertEqual(r_gemini_models.status_code, 200)
            gemini_names = {m["name"] for m in r_gemini_models.json().get("models", [])}
            self.assertNotIn("models/gemini-tts", gemini_names)

            r_stream_tts = self.http_client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-tts",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            )
            self.assertEqual(r_stream_tts.status_code, 400)

        # 4. Audio URL extractor ignores Google avatars & video/image URLs; format detector rejects HTML/PNG
        dummy_client = FlowClient(proxy_manager=None)
        avatar_payload = [
            None, None, None, None, None, None, None, None, None, None,
            [
                "https://lh3.googleusercontent.com/a/ACg8ocAvatar",
                "https://flow.google.com/fx/api/trpc/video/11111111-1111-4111-8111-111111111111",
                "https://flow-content.google/image/22222222-2222-4222-8222-222222222222",
                "https://storage.googleapis.com/flow-tts-bucket/out.wav?Signature=abc",
            ],
        ]
        self.assertEqual(
            dummy_client._extract_frontend_audio_url(avatar_payload),
            "https://storage.googleapis.com/flow-tts-bucket/out.wav?Signature=abc",
        )
        with self.assertRaises(RuntimeError):
            dummy_client._detect_audio_format(b"<!DOCTYPE html><html>login</html>", "audio/wav")
        with self.assertRaises(RuntimeError):
            dummy_client._detect_audio_format(b"\x89PNG\r\n\x1a\nfake", "")

        # 5. _normalize_frontend_video_submission ignores echoed source video URL when operations exist
        src_uuid = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        op_uuid = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
        echo_payload = [
            [
                [op_uuid, "proj-1", "cccccccc-cccc-4ccc-8ccc-cccccccccccc"],
                f"https://flow.google.com/video/{src_uuid}",
            ]
        ]
        normalized = dummy_client._normalize_frontend_video_submission(
            echo_payload,
            project_id="proj-1",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            model_key="macaron_cookie_edit",
            rpc_id="jIps6",
            exclude_video_media_id=src_uuid,
        )
        self.assertNotIn("direct_media", normalized)
        self.assertEqual(normalized["operations"][0]["name"], op_uuid)

        # 6. ffmpeg timeout kills and reaps subprocess
        fake_proc = types.SimpleNamespace(
            returncode=None,
            communicate=AsyncMock(side_effect=asyncio.TimeoutError()),
            kill=MagicMock(),
            wait=AsyncMock(return_value=-9),
        )
        with patch.object(api_routes.shutil, "which", return_value="/usr/bin/ffmpeg"), patch.object(
            api_routes.asyncio, "create_subprocess_exec", new=AsyncMock(return_value=fake_proc)
        ):
            out_bytes, out_ct = await api_routes._maybe_transcode_audio_bytes(
                b"RIFF\x00\x00\x00\x00WAVE", "wav", "audio/wav", "mp3"
            )
            self.assertEqual(out_ct, "audio/wav")
            fake_proc.kill.assert_called_once()
            fake_proc.wait.assert_awaited_once()

        # 7. Scotty upload URL host check
        self.assertTrue(
            dummy_client._is_trusted_scotty_upload_url(
                "https://flow.google.com/upload/v1/flow/upload/video/p1?upload_id=123"
            )
        )
        self.assertFalse(
            dummy_client._is_trusted_scotty_upload_url("https://evil.example.com/upload")
        )
        self.assertFalse(
            dummy_client._is_trusted_scotty_upload_url("http://flow.google.com/upload")
        )

        # 8. Live p0UkFb & jwpduf suffixed upsampled media ID (<uuid>_720p_upsampled) & completion detection
        upsampled_id = f"{src_uuid}_720p_upsampled"
        upsample_submit_payload = [
            [[None, None, None, "", 3]],
            23453,
            None,
            [
                [
                    upsampled_id,
                    "proj-1",
                    "67c38856-0386-4e06-86b8-c03fcebc0abb",
                    None,
                    None,
                    [[1797673135, 251731000], None, None, None, None, None, None, None, [1]],
                ]
            ],
        ]
        sub = dummy_client._normalize_frontend_video_submission(
            upsample_submit_payload,
            project_id="proj-1",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            model_key="omni_upsampler_360p",
            rpc_id="p0UkFb",
            exclude_video_media_id=src_uuid,
        )
        self.assertEqual(sub["operations"][0]["name"], upsampled_id)

        # jwpduf completed record without inline URL (byte size at meta[13], status [3] at meta[8])
        jwpduf_done = [
            None,
            23453,
            [
                [
                    upsampled_id,
                    "proj-1",
                    "67c38856-0386-4e06-86b8-c03fcebc0abb",
                    None,
                    None,
                    [
                        [1797673135, 251731000],
                        None, None, None, None, None,
                        None, None, [3], 1, None, None, None, 1115301,
                    ],
                    None,
                    [[None, 0], [None, None, []], [upsampled_id]],
                ]
            ],
        ]
        polled_done = dummy_client._normalize_frontend_video_status(jwpduf_done, sub["operations"])
        self.assertEqual(polled_done["operations"][0]["status"], "MEDIA_GENERATION_STATUS_SUCCESSFUL")
        self.assertEqual(polled_done["operations"][0]["progress"], 100)

        # jwpduf still active when byte size is absent
        jwpduf_active = [
            None,
            23453,
            [
                [
                    upsampled_id,
                    "proj-1",
                    "67c38856-0386-4e06-86b8-c03fcebc0abb",
                    None,
                    None,
                    [[1797673135, 251731000], None, None, None, None, None, None, None, [1]],
                ]
            ],
        ]
        polled_active = dummy_client._normalize_frontend_video_status(jwpduf_active, sub["operations"])
        self.assertEqual(polled_active["operations"][0]["status"], "MEDIA_GENERATION_STATUS_ACTIVE")

        # _extract_video_media_id_from_url preserves _720p_upsampled suffix
        self.assertEqual(
            GenerationHandler._extract_video_media_id_from_url(
                f"https://flow-content.google/video/{upsampled_id}?Expires=123"
            ),
            upsampled_id,
        )

    async def test_submission_excludes_echoed_source_video_record(self):
        client = FlowClient(proxy_manager=None, db=self.db)
        src_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        out_id = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        payload = [
            [
                [src_id, "proj-1", "11111111-1111-1111-1111-111111111111"],
                [out_id, "proj-1", "22222222-2222-2222-2222-222222222222"],
            ]
        ]
        sub = client._normalize_frontend_video_submission(
            payload,
            project_id="proj-1",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            model_key="macaron_cookie_edit",
            rpc_id="jIps6",
            exclude_video_media_id=src_id,
        )
        self.assertEqual([op["name"] for op in sub["operations"]], [out_id])

    async def test_check_video_status_downgrades_url_less_successful_until_as29s_ready(self):
        client = FlowClient(proxy_manager=None, db=self.db)
        out_id = "cccccccc-cccc-cccc-cccc-cccccccccccc"
        op_in = [
            {
                "operation": {"name": out_id},
                "name": out_id,
                "mediaName": out_id,
                "projectId": "proj-1",
                "status": "MEDIA_GENERATION_STATUS_ACTIVE",
            }
        ]
        jwpduf_no_url = [
            None,
            23444,
            [
                [
                    out_id,
                    "proj-1",
                    "33333333-3333-3333-3333-333333333333",
                    None,
                    None,
                    [
                        [1797676942, 0],
                        None, None, None, None, None,
                        None, None, [3], 1, None, None, None, 12345,
                    ],
                ]
            ],
        ]
        client._current_rpc = AsyncMock(return_value=jwpduf_no_url)
        # First poll: as29s returns empty URL -> must downgrade to ACTIVE instead of premature SUCCESS
        client.get_media = AsyncMock(return_value={"video": {"fifeUrl": ""}})
        res1 = await client.check_video_status("at", op_in, token_id=1)
        self.assertEqual(res1["operations"][0]["status"], "MEDIA_GENERATION_STATUS_ACTIVE")

        # Second poll: as29s returns signed /video/ URL -> promotes to SUCCESSFUL with fifeUrl
        signed_url = f"https://flow-content.google/video/{out_id}?Expires=999"
        client.get_media = AsyncMock(return_value={"video": {"fifeUrl": signed_url}})
        res2 = await client.check_video_status("at", op_in, token_id=1)
        self.assertEqual(res2["operations"][0]["status"], "MEDIA_GENERATION_STATUS_SUCCESSFUL")
        self.assertEqual(
            res2["operations"][0]["operation"]["metadata"]["video"]["fifeUrl"],
            signed_url,
        )

    async def test_flow_edit_video_fails_over_to_next_token_on_unusual_activity(self):
        await self.db.init_db()
        tok1 = types.SimpleNamespace(
            id=1, at="at-1", st="st-1", user_paygate_tier="PAYGATE_TIER_TWO",
            video_concurrency=-1, google_cookies="SID=1",
        )
        tok3 = types.SimpleNamespace(
            id=3, at="at-3", st="st-3", user_paygate_tier="PAYGATE_TIER_TWO",
            video_concurrency=-1, google_cookies="SID=3",
        )

        async def select_token(**kwargs):
            excluded = kwargs.get("exclude_token_ids") or set()
            for tok in (tok1, tok3):
                if tok.id not in excluded:
                    return tok
            return None

        risk_mock = AsyncMock(return_value=None)
        success_mock = MagicMock()
        cooldown_mock = MagicMock()

        async def generate_video_edit(*args, **kwargs):
            if kwargs.get("token_id") == 1:
                raise RuntimeError(
                    "Flow frontend RPC rejected: rpc=jIps6, error=PUBLIC_ERROR_UNUSUAL_ACTIVITY_TOO_MUCH_TRAFFIC"
                )
            return {"operations": [{"name": "op-3"}]}

        handler = types.SimpleNamespace(
            generation_queue=None,
            load_balancer=types.SimpleNamespace(
                select_token=AsyncMock(side_effect=select_token),
                mark_risk_cooldown=cooldown_mock,
                get_unavailable_reason=AsyncMock(return_value=None),
            ),
            egress_failover_manager=types.SimpleNamespace(
                record_risk_rejection=risk_mock,
                record_generation_success=success_mock,
            ),
            token_manager=types.SimpleNamespace(
                ensure_valid_token=AsyncMock(side_effect=lambda t: t),
                ensure_project_exists=AsyncMock(side_effect=lambda tid: f"proj-{tid}"),
                persist_rotated_cookies=AsyncMock(),
            ),
            flow_client=types.SimpleNamespace(
                clear_request_fingerprint=MagicMock(),
                upload_video=AsyncMock(side_effect=["up-1", "up-3"]),
                generate_video_edit=AsyncMock(side_effect=generate_video_edit),
            ),
            poll_video_operation_result=AsyncMock(
                return_value={
                    "media_id": "edited-3",
                    "video_url": "https://flow-content.google/video/edited-3?sig=1",
                }
            ),
        )

        with patch.object(api_routes, "generation_handler", handler):
            resp = await api_routes.flow_edit_video(
                api_routes.FlowVideoEditRequest(
                    prompt="cyberpunk rain",
                    video="data:video/mp4;base64,ZmFrZS1tcDQ=",
                    aspectRatio="16:9",
                    resolution="720p",
                ),
                api_key="test-key",
            )

        self.assertEqual(resp["mediaId"], "edited-3")
        self.assertEqual(resp["sourceMediaId"], "up-3")
        cooldown_mock.assert_called_once_with(1, "video")
        risk_mock.assert_awaited_once()
        success_mock.assert_called_once_with(3)

    def test_omni_edit_360p_shorthand_resolves_with_aspect_ratio(self):
        self.assertEqual(
            resolve_model_name("omni-1.2-flash-edit-360p", None, MODEL_CONFIG),
            "omni-1.2-flash-edit-landscape-360p",
        )
        req_portrait = types.SimpleNamespace(
            generationConfig={"aspectRatio": "9:16"}
        )
        self.assertEqual(
            resolve_model_name("omni-1.2-flash-edit-360p", req_portrait, MODEL_CONFIG),
            "omni-1.2-flash-edit-portrait-360p",
        )


if __name__ == "__main__":
    unittest.main()
