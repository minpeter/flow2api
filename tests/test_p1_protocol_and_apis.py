import asyncio
import base64
import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from src.core.database import Database
from src.core.model_resolver import resolve_model_name
from src.core.models import (
    Project,
    RequestLog,
    Task,
    Token,
)
from src.core.quota_models import (
    classify_request_media_type,
    extract_model_resolution,
    normalize_quota_model_family,
)
from src.services.flow_client import FlowClient
from src.services.generation_handler import (
    GenerationHandler,
    MODEL_CONFIG,
    _VIDEO_MEDIA_ORIGINS,
)
from src.services.load_balancer import LoadBalancer
from src.services.model_catalog_sync import ModelCatalogSyncManager


class P1ModelAndQuotaTests(unittest.TestCase):
    def test_omni_1080p_and_4k_resolution(self):
        class ReqStub:
            def __init__(self, ar=None, dur=None):
                self.generationConfig = None
                self.__pydantic_extra__ = {
                    k: v
                    for k, v in (("aspectRatio", ar), ("durationSeconds", dur))
                    if v is not None
                }

        self.assertEqual(
            resolve_model_name(
                "omni-1.2-flash-1080p",
                request=ReqStub(ar="9:16", dur=5),
                model_config=MODEL_CONFIG,
            ),
            "omni-1.2-flash-5s-portrait-1080p",
        )
        self.assertEqual(
            resolve_model_name(
                "omni-1.2-flash-4k",
                request=ReqStub(ar="16:9", dur=10),
                model_config=MODEL_CONFIG,
            ),
            "omni-1.2-flash-10s-landscape-4k",
        )

    def test_omni_fl_and_extend_clamp_11_to_15s_to_10s(self):
        class ReqStub:
            def __init__(self, dur):
                self.generationConfig = None
                self.__pydantic_extra__ = {
                    "aspectRatio": "16:9",
                    "durationSeconds": dur,
                }

        self.assertEqual(
            resolve_model_name(
                "omni-1.2-flash-fl",
                request=ReqStub(15),
                model_config=MODEL_CONFIG,
            ),
            "omni-1.2-flash-fl-10s-landscape",
        )
        self.assertEqual(
            resolve_model_name(
                "omni-1.2-flash-extend",
                request=ReqStub(12),
                model_config=MODEL_CONFIG,
            ),
            "omni-1.2-flash-extend-10s-landscape",
        )

    def test_quota_models_macaron_tts_and_360p(self):
        self.assertEqual(
            normalize_quota_model_family("macaron_cookie_t2v_fast"),
            "omni-1.2",
        )
        self.assertEqual(normalize_quota_model_family("tts-1"), "gemini-tts")
        self.assertEqual(
            normalize_quota_model_family("gemini_v4s_tts_flow"), "gemini-tts"
        )
        self.assertEqual(extract_model_resolution("veo_3_1_t2v_fast-360p"), "360p")
        meta = classify_request_media_type(operation="audio_speech", model="tts-1")
        self.assertEqual(meta["quota_scope"], "audio:gemini-tts")

    def test_model_catalog_sync_drops_stale_secondary_video_keys(self):
        sample_cfg = {
            "test_video_model": {
                "type": "video",
                "model_key": "live_primary_key",
                "reference_model_key": "stale_ref_key",
                "start_model_key": "stale_start_key",
            }
        }
        mgr = ModelCatalogSyncManager(
            db=MagicMock(),
            flow_client=MagicMock(),
            token_manager=MagicMock(),
            model_config=sample_cfg,
        )
        fake_parsed = {
            "live_video_keys": {f"v_{i}" for i in range(15)} | {"live_primary_key"},
            "live_image_keys": {"NARWHAL", "GEM_PIX_2", "IMAGEN_3_5"},
            "live_extra_keys": set(),
            "sunsets": [],
        }
        with patch(
            "src.services.model_catalog_sync.parse_htrjv_payload",
            return_value=fake_parsed,
        ):
            res = mgr.apply_live_catalog({})
            self.assertTrue(res["applied"])
            self.assertNotIn("reference_model_key", sample_cfg["test_video_model"])
            self.assertNotIn("start_model_key", sample_cfg["test_video_model"])


class P1FlowFrontendAndCurrentTests(unittest.IsolatedAsyncioTestCase):
    async def test_rpc_skips_xsrf_retry_when_wrb_payload_valid(self):
        pm = MagicMock()
        pm.get_request_proxy_url = AsyncMock(return_value=None)
        client = FlowClient(proxy_manager=pm)
        bootstrap_html = (
            '<script>WIZ_global_data = {"cfb2h":"boq_labs-ai-sandbox-frontend_20260401.00_p0",'
            '"FdrFJe":"123","SNlM0e":"xsrf-token-1"};</script>'
        )
        valid_frame = [
            "wrb.fr",
            "as29s",
            json.dumps(["ok-payload"]),
            None,
            None,
            None,
            "generic",
        ]
        # Response has BOTH a valid wrb.fr payload AND an xsrf refresh frame
        response_text = (
            ")]}'\n\n"
            + json.dumps([valid_frame, ["xsrf", "xsrf-rotated-2"], ["e", 4, None, None, 10]])
        )
        post_mock = AsyncMock(return_value=response_text)

        with patch.object(
            client,
            "_load_flow_frontend_bootstrap",
            new=AsyncMock(return_value=bootstrap_html),
        ), patch.object(client, "_make_text_request", new=post_mock):
            payload = await client._call_flow_frontend_rpc(
                rpc_id="as29s",
                argument=["media-1"],
                cookie_header="__Secure-next-auth.session-token=st",
                timeout=30,
            )
            self.assertEqual(payload, ["ok-payload"])
            # Must NOT retry POST because wrb.fr payload was already valid!
            self.assertEqual(post_mock.await_count, 1)

    async def test_rpc_rebootstraps_once_on_cached_bl_400(self):
        pm = MagicMock()
        pm.get_request_proxy_url = AsyncMock(return_value=None)
        client = FlowClient(proxy_manager=pm)
        stale_html = (
            '<script>WIZ_global_data = {"cfb2h":"boq_labs-ai-sandbox-frontend_20260101.00_p0",'
            '"FdrFJe":"111","SNlM0e":"xsrf-old"};</script>'
        )
        fresh_html = (
            '<script>WIZ_global_data = {"cfb2h":"boq_labs-ai-sandbox-frontend_20260401.00_p0",'
            '"FdrFJe":"222","SNlM0e":"xsrf-new"};</script>'
        )
        valid_frame = [
            "wrb.fr",
            "as29s",
            json.dumps(["fresh-ok"]),
            None,
            None,
            None,
            "generic",
        ]
        ok_text = ")]}'\n\n" + json.dumps([valid_frame])
        load_bs = AsyncMock(side_effect=[stale_html, fresh_html])
        # Call 1 populates cache; Call 2 hits cached stale bl -> 400 -> re-bootstraps -> ok!
        make_text = AsyncMock(side_effect=[ok_text, "HTTP 400 Bad Request", ok_text])

        with patch.object(
            client, "_load_flow_frontend_bootstrap", new=load_bs
        ), patch.object(client, "_make_text_request", new=make_text):
            p1 = await client._call_flow_frontend_rpc(
                rpc_id="as29s",
                argument=["media-1"],
                cookie_header="__Secure-next-auth.session-token=st",
                timeout=30,
            )
            self.assertEqual(p1, ["fresh-ok"])
            p2 = await client._call_flow_frontend_rpc(
                rpc_id="as29s",
                argument=["media-1"],
                cookie_header="__Secure-next-auth.session-token=st",
                timeout=30,
            )
            self.assertEqual(p2, ["fresh-ok"])
            self.assertEqual(load_bs.await_count, 2)
            self.assertEqual(make_text.await_count, 3)

    async def test_get_media_separates_video_and_image_urls(self):
        client = FlowClient(proxy_manager=MagicMock())
        raw_payload = [
            "media-123",
            "proj-1",
            "https://storage.googleapis.com/ai-sandbox-videofx/video/clip.mp4",
            "https://storage.googleapis.com/ai-sandbox-videofx/image/thumb.png",
        ]
        with patch.object(
            client,
            "_current_rpc",
            new=AsyncMock(return_value=raw_payload),
        ):
            res = await client.get_media(
                "at-token",
                "media-123",
                google_cookies={"__Secure-next-auth.session-token": "st"},
                project_id="proj-1",
            )
            self.assertEqual(
                res["video"]["fifeUrl"],
                "https://storage.googleapis.com/ai-sandbox-videofx/video/clip.mp4",
            )
            self.assertEqual(
                res["image"]["generatedImage"]["fifeUrl"],
                "https://storage.googleapis.com/ai-sandbox-videofx/image/thumb.png",
            )

    async def test_generate_image_falls_back_to_Z9cAtf_and_iFxMud(self):
        client = FlowClient(proxy_manager=MagicMock())
        op_uuid = "11111111-2222-3333-4444-555555555555"

        async def fake_rpc(rpc_id, *args, **kwargs):
            if rpc_id == "ogiZ0b":
                raise RuntimeError("RPC ogiZ0b failed: UNIMPLEMENTED")
            if rpc_id == "Z9cAtf":
                return [op_uuid]
            if rpc_id == "iFxMud":
                return [
                    [
                        op_uuid,
                        "https://storage.googleapis.com/ai-sandbox-videofx/image/async_img.png",
                    ]
                ]
            raise AssertionError(f"Unexpected RPC: {rpc_id}")

        with patch.object(
            client, "_current_rpc", new=AsyncMock(side_effect=fake_rpc)
        ), patch.object(
            client, "_get_recaptcha_token", new=AsyncMock(return_value=("cap-tok", None))
        ):
            result, _, _ = await client.generate_image(
                at="at-tok",
                project_id="proj-1",
                prompt="a glass cube",
                model_name="NARWHAL",
                aspect_ratio="IMAGE_ASPECT_RATIO_SQUARE",
                google_cookies="SID=abc; __Secure-1PSID=def",
            )
            media = result.get("media") or []
            self.assertEqual(len(media), 1)
            self.assertEqual(
                media[0]["image"]["generatedImage"]["fifeUrl"],
                "https://storage.googleapis.com/ai-sandbox-videofx/image/async_img.png",
            )


class P1DatabaseAndLoadBalancerTests(unittest.IsolatedAsyncioTestCase):
    async def test_db_delete_token_cascades_and_prune_old_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            db = Database(db_path=db_path)
            await db.init_db()
            try:
                token = Token(st="st-1", email="u1@example.com")
                tid = await db.add_token(token)
                await db.upsert_token_quota_cooldown(
                    tid, "image:nano-banana-3", time.time() + 600
                )
                await db.upsert_video_media_origin("vid-1", tid, "proj-1")
                await db.record_quota_usage_event(tid, "image", "nano-banana-3")

                await db.delete_token(tid)
                self.assertEqual(await db.get_active_token_quota_cooldowns(), [])
                self.assertIsNone(await db.get_video_media_origin("vid-1"))

                # Tasks CRUD & list (linked to a valid token)
                tid2 = await db.add_token(Token(st="st-2", email="u2@example.com"))
                t1 = Task(
                    task_id="video_a",
                    token_id=tid2,
                    model="omni-1.2-flash",
                    prompt="p1",
                    status="completed",
                    progress=100,
                    result_urls=["https://example.com/a.mp4"],
                )
                t2 = Task(
                    task_id="video_b",
                    token_id=tid2,
                    model="omni-1.2-flash",
                    prompt="p2",
                    status="queued",
                    progress=0,
                )
                await db.create_task(t1)
                await db.create_task(t2)
                listed = await db.list_tasks(limit=10)
                self.assertEqual(len(listed), 2)
                self.assertTrue(await db.delete_task("video_a"))
                self.assertFalse(await db.delete_task("video_a"))

                # Request log lookup by request_id + prune
                await db.add_request_log(
                    RequestLog(
                        token_id=None,
                        operation="generate_image",
                        request_body=json.dumps({"model": "nano-banana-3"}),
                        response_body=json.dumps({"request_id": "req-abc-123"}),
                        status_code=200,
                        duration=1.2,
                    )
                )
                row = await db.get_request_log_by_request_id("req-abc-123")
                self.assertIsNotNone(row)
                self.assertEqual(row["operation"], "generate_image")

                pruned = await db.prune_old_records(retention_days=30)
                self.assertIn("request_logs", pruned)
                self.assertIn("tasks", pruned)
            finally:
                await db.close()

    async def test_load_balancer_clear_state_and_fast_fail_alignment(self):
        token1 = Token(
            id=1,
            st="st-1",
            email="t1@example.com",
            is_active=True,
            image_enabled=True,
            video_enabled=True,
        )
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[token1])
        tm.ensure_valid_token = AsyncMock(side_effect=RuntimeError("boom"))
        lb = LoadBalancer(tm, concurrency_manager=None)

        lb.mark_risk_cooldown(1, "image", seconds=120)
        # All eligible tokens blocked in risk cooldown -> pre-queue fast-fail triggers
        msg, retry = await lb.check_pre_queue_fast_fail(
            for_image_generation=True, model="nano-banana-3"
        )
        self.assertIsNotNone(msg)
        self.assertGreaterEqual(retry, 15)

        # Clear token state removes risk cooldown -> healthy again
        lb.clear_token_state(1)
        self.assertEqual(lb._risk_streak, {})
        self.assertEqual(lb._quota_cooldown, {})
        msg_ok, _ = await lb.check_pre_queue_fast_fail(
            for_image_generation=True, model="nano-banana-3"
        )
        self.assertIsNone(msg_ok)

        # 0 active tokens -> pre-queue fast-fails immediately
        tm.get_active_tokens = AsyncMock(return_value=[])
        msg2, retry2 = await lb.check_pre_queue_fast_fail(
            for_image_generation=True, model="nano-banana-3"
        )
        self.assertIsNotNone(msg2)
        self.assertGreaterEqual(retry2, 5)


class P1HandlerAndRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def test_handler_early_400_validation_before_queue_and_model_echo(self):
        queue_mgr = MagicMock()
        queue_mgr.reserve = MagicMock()
        handler = GenerationHandler(
            flow_client=MagicMock(),
            token_manager=MagicMock(),
            load_balancer=MagicMock(),
            db=MagicMock(),
            concurrency_manager=None,
            proxy_manager=MagicMock(),
            generation_queue=queue_mgr,
        )
        handler._log_request = AsyncMock(return_value=1)

        # i2v requires 1-2 images -> 0 images should fail early with 400 before touching queue
        chunks = []
        async for c in handler.handle_generation(
            model="omni-1.2-flash-fl-8s-landscape",
            prompt="animate this",
            images=None,
            stream=False,
            requested_model="omni-1.2-flash-fl",
        ):
            chunks.append(c)

        self.assertEqual(len(chunks), 1)
        payload = json.loads(chunks[0])
        self.assertEqual(payload["error"]["status_code"], 400)
        queue_mgr.reserve.assert_not_called()

    async def test_handler_model_echo_and_usage_fields(self):
        handler = GenerationHandler(
            flow_client=MagicMock(),
            token_manager=MagicMock(),
            load_balancer=MagicMock(),
            db=MagicMock(),
            concurrency_manager=None,
            proxy_manager=MagicMock(),
        )
        from src.services.generation_handler import (
            _ACTIVE_PROMPT_TOKENS,
            _ACTIVE_RESPONSE_MODEL,
        )

        t1 = _ACTIVE_RESPONSE_MODEL.set("nano-banana-3")
        t2 = _ACTIVE_PROMPT_TOKENS.set(12)
        try:
            chunk = handler._create_stream_chunk("hi", role="assistant")
            chunk_obj = json.loads(chunk[len("data: ") :].strip())
            self.assertEqual(chunk_obj["model"], "nano-banana-3")

            comp = json.loads(
                handler._create_completion_response(
                    "https://cdn.example.com/a.png", media_type="image"
                )
            )
            self.assertEqual(comp["model"], "nano-banana-3")
            self.assertEqual(comp["usage"]["prompt_tokens"], 12)
            self.assertGreater(comp["usage"]["total_tokens"], 12)
        finally:
            _ACTIVE_RESPONSE_MODEL.reset(t1)
            _ACTIVE_PROMPT_TOKENS.reset(t2)

    async def test_evict_video_media_origins(self):
        db = MagicMock()
        db.delete_video_media_origins = AsyncMock(return_value=1)
        handler = GenerationHandler(
            flow_client=MagicMock(),
            token_manager=MagicMock(),
            load_balancer=MagicMock(),
            db=db,
            concurrency_manager=None,
            proxy_manager=MagicMock(),
        )
        _VIDEO_MEDIA_ORIGINS["media-del-1"] = (1, "proj-1")
        await handler.evict_video_media_origins(["media-del-1"])
        self.assertNotIn("media-del-1", _VIDEO_MEDIA_ORIGINS)
        db.delete_video_media_origins.assert_awaited_once_with(["media-del-1"])

    async def test_sse_keepalive_and_client_disconnect(self):
        from src.api import routes

        closed = {"flag": False}

        async def slow_gen():
            try:
                await asyncio.sleep(0.08)
                yield 'data: {"ok": true}\n\n'
            finally:
                closed["flag"] = True

        class FakeRequest:
            def __init__(self, disconnect_after=99):
                self.calls = 0
                self.disconnect_after = disconnect_after

            async def is_disconnected(self):
                self.calls += 1
                return self.calls >= self.disconnect_after

        # 1. Keepalive emitted while generator sleeps
        items = []
        async for is_ka, val in routes._iter_with_keepalive(
            slow_gen(), raw_request=FakeRequest(99), keepalive_interval=0.02
        ):
            items.append((is_ka, val))
        self.assertTrue(any(is_ka and val == ": keepalive\n\n" for is_ka, val in items))
        self.assertTrue(any(not is_ka for is_ka, _ in items))
        self.assertTrue(closed["flag"])

        # 2. Client disconnect cancels & closes generator cleanly
        closed["flag"] = False

        async def hanging_gen():
            try:
                await asyncio.sleep(10)
                yield "never"
            finally:
                closed["flag"] = True

        items2 = []
        async for is_ka, val in routes._iter_with_keepalive(
            hanging_gen(),
            raw_request=FakeRequest(disconnect_after=2),
            keepalive_interval=0.02,
        ):
            items2.append((is_ka, val))
        self.assertTrue(closed["flag"])

    async def test_gemini_usage_metadata_and_predict_endpoint(self):
        from src.api import routes

        gemini_payload = await routes._build_gemini_success_payload(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "hello world",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
            },
            "nano-banana-3",
        )
        self.assertEqual(gemini_payload["usageMetadata"]["promptTokenCount"], 5)
        self.assertEqual(gemini_payload["usageMetadata"]["totalTokenCount"], 8)

        # Test :predict endpoint
        fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n1234").decode("ascii")
        fake_img_resp = routes.JSONResponse(
            content={"created": 1, "data": [{"b64_json": fake_b64}]}
        )

        class FakeRawRequest:
            headers = {"host": "localhost:8000"}
            url = SimpleNamespace(scheme="http")

            async def json(self):
                return {
                    "instances": [{"prompt": "red apple"}],
                    "parameters": {
                        "sampleCount": 1,
                        "aspectRatio": "1:1",
                        "outputOptions": {"mimeType": "image/png"},
                    },
                }

        with patch.object(
            routes, "_check_generation_drain", return_value=None
        ), patch.object(
            routes,
            "_execute_openai_images_request",
            new=AsyncMock(return_value=fake_img_resp),
        ):
            resp = await routes.predict_imagen(
                "imagen-3.0-generate-002", FakeRawRequest(), api_key="k"
            )
            self.assertEqual(resp.status_code, 200)
            body = json.loads(resp.body.decode("utf-8"))
            self.assertEqual(len(body["predictions"]), 1)
            self.assertEqual(body["predictions"][0]["bytesBase64Encoded"], fake_b64)
            self.assertEqual(body["predictions"][0]["mimeType"], "image/png")

    async def test_idempotency_key_and_generation_recovery(self):
        from src.api import routes

        routes._IDEMPOTENCY_CACHE.clear()
        routes._GENERATION_RESULTS_CACHE.clear()

        class FakeRawReq:
            def __init__(self, key):
                self.headers = {"Idempotency-Key": key}

        calls = {"count": 0}

        async def executor():
            calls["count"] += 1
            return routes.JSONResponse(
                content={"id": "chatcmpl-999", "choices": [{"index": 0}]}
            )

        r1 = await routes._run_with_idempotency("chat", FakeRawReq("idem-1"), executor)
        r2 = await routes._run_with_idempotency("chat", FakeRawReq("idem-1"), executor)
        self.assertEqual(calls["count"], 1)
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.headers.get("X-Idempotent-Replay"), "true")

        # Recover via GET /v1/generations/{request_id}
        rec = await routes.get_generation_result("chatcmpl-999", api_key="k")
        self.assertEqual(rec.status_code, 200)
        rec_body = json.loads(rec.body.decode("utf-8"))
        self.assertEqual(rec_body["result"]["id"], "chatcmpl-999")

    async def test_openai_videos_crud_and_flow_projects_list(self):
        from src.api import routes

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "vid.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-x", email="x@example.com"))
                await db.add_project(
                    Project(
                        project_id="proj-abc",
                        token_id=tok_id,
                        project_name="Demo Project",
                    )
                )
                from src.services.token_manager import TokenManager

                fake_handler = MagicMock()
                fake_handler.db = db
                fake_handler.token_manager = TokenManager(db, MagicMock())
                old_handler = routes.generation_handler
                routes.set_generation_handler(fake_handler)
                try:
                    # 1. GET /v1/flow/projects
                    projs = await routes.list_flow_projects(token_id=None, api_key="k")
                    self.assertEqual(projs["count"], 1)
                    self.assertEqual(projs["projects"][0]["project_id"], "proj-abc")

                    # 2. POST /v1/videos -> GET /v1/videos -> GET /v1/videos/{id} -> DELETE
                    class FakeVideoReq:
                        headers = {
                            "content-type": "application/json",
                            "host": "localhost",
                        }
                        url = SimpleNamespace(scheme="http")

                        async def json(self):
                            return {
                                "prompt": "a flying drone over mountains",
                                "model": "omni-1.2-flash",
                                "size": "1280x720",
                                "seconds": "8",
                            }

                    fake_done = json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": "```html\n<video src='https://cdn.example.com/v1.mp4' controls></video>\n```"
                                    }
                                }
                            ]
                        }
                    )
                    with patch.object(
                        routes, "_check_generation_drain", return_value=None
                    ), patch.object(
                        routes,
                        "_collect_non_stream_result",
                        new=AsyncMock(return_value=fake_done),
                    ):
                        resp = await routes.create_openai_video(
                            FakeVideoReq(), api_key="k"
                        )
                        self.assertEqual(resp.status_code, 200)
                        created = json.loads(resp.body.decode("utf-8"))
                        vid_id = created["id"]
                        self.assertTrue(vid_id.startswith("video_"))

                        # Wait for background task to complete
                        bg = routes._ACTIVE_VIDEO_JOBS.get(vid_id)
                        if bg is not None:
                            await bg

                        detail = await routes.get_openai_video(vid_id, api_key="k")
                        self.assertEqual(detail["status"], "completed")
                        self.assertEqual(detail["url"], "https://cdn.example.com/v1.mp4")

                        listed = await routes.list_openai_videos(
                            limit=10, after=None, order="desc", api_key="k"
                        )
                        self.assertEqual(len(listed["data"]), 1)

                        deleted = await routes.delete_openai_video(vid_id, api_key="k")
                        self.assertTrue(deleted["deleted"])
                        with self.assertRaises(HTTPException) as ctx:
                            await routes.get_openai_video(vid_id, api_key="k")
                        self.assertEqual(ctx.exception.status_code, 404)
                finally:
                    routes.set_generation_handler(old_handler)
            finally:
                await db.close()


class TestOpenAIVideoInputFieldsAndValidation(unittest.IsolatedAsyncioTestCase):
    async def test_post_videos_extracts_frame_and_reference_fields_and_validates_count(self):
        import base64
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from fastapi import HTTPException

        from src.api import routes
        from src.core.database import Database
        from src.core.models import Token

        img_a = b"\x89PNG\r\n\x1a\nFRAME_A"
        img_b = b"\x89PNG\r\n\x1a\nFRAME_B"
        b64_a = "data:image/png;base64," + base64.b64encode(img_a).decode("ascii")
        b64_b = "data:image/png;base64," + base64.b64encode(img_b).decode("ascii")

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=str(Path(tmpdir) / "test.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(
                    Token(st="st", at="at", email="vid-test@example.com", is_active=True)
                )
                self.assertIsNotNone(tok_id)
                handler = SimpleNamespace(db=db)
                old_handler = routes.generation_handler
                routes.set_generation_handler(handler)
                captured_calls = []

                async def _fake_collect(model, prompt, images, **kwargs):
                    captured_calls.append((model, list(images or []), kwargs))
                    return json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": "<video src='https://cdn.example.com/v.mp4'></video>"
                                    }
                                }
                            ]
                        }
                    )

                class _FakeJsonReq:
                    def __init__(self, payload):
                        self._payload = payload
                        self.headers = {
                            "content-type": "application/json",
                            "host": "localhost",
                        }
                        self.url = SimpleNamespace(scheme="http")

                    async def json(self):
                        return self._payload

                class _FakeForm:
                    def __init__(self, pairs):
                        self._pairs = pairs

                    def get(self, key, default=None):
                        for k, v in self._pairs:
                            if k == key:
                                return v
                        return default

                    def getlist(self, key):
                        return [v for k, v in self._pairs if k == key]

                class _FakeUpload:
                    def __init__(self, payload: bytes):
                        self._payload = payload

                    async def read(self, _limit=-1):
                        return self._payload

                class _FakeMultipartReq:
                    def __init__(self, pairs):
                        self._pairs = pairs
                        self.headers = {
                            "content-type": "multipart/form-data; boundary=---test",
                            "host": "localhost",
                        }
                        self.url = SimpleNamespace(scheme="http")

                    async def form(self):
                        return _FakeForm(self._pairs)

                try:
                    with patch.object(
                        routes, "_check_generation_drain", return_value=None
                    ), patch.object(
                        routes, "_collect_non_stream_result", new=_fake_collect
                    ):
                        # 1. Fail-fast HTTP 400 when FL model gets 0 images (no DB task created)
                        with self.assertRaises(HTTPException) as fl_zero_ctx:
                            await routes.create_openai_video(
                                _FakeJsonReq(
                                    {
                                        "model": "omni-1.2-flash-fl",
                                        "prompt": "rainy pond loop",
                                    }
                                ),
                                api_key="k",
                            )
                        self.assertEqual(fl_zero_ctx.exception.status_code, 400)
                        self.assertEqual(len(await db.list_tasks(limit=10)), 0)

                        # 2. Fail-fast HTTP 400 when I2V model gets 0 images
                        with self.assertRaises(HTTPException) as i2v_zero_ctx:
                            await routes.create_openai_video(
                                _FakeJsonReq(
                                    {
                                        "model": "omni-1.2-flash-i2v",
                                        "prompt": "rainy pond loop",
                                    }
                                ),
                                api_key="k",
                            )
                        self.assertEqual(i2v_zero_ctx.exception.status_code, 400)

                        # 3. JSON first_frame + last_frame + duration_seconds -> FL succeeds with [img_a, img_b]
                        resp1 = await routes.create_openai_video(
                            _FakeJsonReq(
                                {
                                    "model": "omni-1.2-flash-fl",
                                    "prompt": "rainy pond loop",
                                    "duration_seconds": 10,
                                    "first_frame": b64_a,
                                    "last_frame": b64_b,
                                }
                            ),
                            api_key="k",
                        )
                        self.assertEqual(resp1.status_code, 200)
                        vid1 = json.loads(resp1.body.decode("utf-8"))["id"]
                        await routes._ACTIVE_VIDEO_JOBS[vid1]
                        self.assertEqual(captured_calls[-1][0], "omni-1.2-flash-fl-10s-landscape")
                        self.assertEqual(captured_calls[-1][1], [img_a, img_b])

                        # 4. JSON input_reference + last_frame (Leaseline/OpenAI FL style)
                        resp2 = await routes.create_openai_video(
                            _FakeJsonReq(
                                {
                                    "model": "omni-1.2-flash-fl",
                                    "prompt": "rainy pond loop",
                                    "input_reference": b64_a,
                                    "last_frame": b64_b,
                                }
                            ),
                            api_key="k",
                        )
                        self.assertEqual(resp2.status_code, 200)
                        vid2 = json.loads(resp2.body.decode("utf-8"))["id"]
                        await routes._ACTIVE_VIDEO_JOBS[vid2]
                        self.assertEqual(captured_calls[-1][1], [img_a, img_b])

                        # 5. JSON images / reference_images with dict objects -> I2V succeeds
                        resp3 = await routes.create_openai_video(
                            _FakeJsonReq(
                                {
                                    "model": "omni-1.2-flash-i2v",
                                    "prompt": "rainy pond loop",
                                    "reference_images": [{"url": b64_a}],
                                }
                            ),
                            api_key="k",
                        )
                        self.assertEqual(resp3.status_code, 200)
                        vid3 = json.loads(resp3.body.decode("utf-8"))["id"]
                        await routes._ACTIVE_VIDEO_JOBS[vid3]
                        self.assertEqual(captured_calls[-1][1], [img_a])

                        # 6. Multipart first_frame + last_frame preserves order
                        resp4 = await routes.create_openai_video(
                            _FakeMultipartReq(
                                [
                                    ("model", "omni-1.2-flash-fl"),
                                    ("prompt", "rainy pond loop"),
                                    ("first_frame", _FakeUpload(img_a)),
                                    ("last_frame", _FakeUpload(img_b)),
                                ]
                            ),
                            api_key="k",
                        )
                        self.assertEqual(resp4.status_code, 200)
                        vid4 = json.loads(resp4.body.decode("utf-8"))["id"]
                        await routes._ACTIVE_VIDEO_JOBS[vid4]
                        self.assertEqual(captured_calls[-1][1], [img_a, img_b])
                finally:
                    routes.set_generation_handler(old_handler)
            finally:
                await db.close()


if __name__ == "__main__":
    unittest.main()
