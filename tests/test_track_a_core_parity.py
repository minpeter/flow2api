import asyncio
import base64
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from src.api import routes
from src.core.database import Database
from src.core.models import Task, Token
from src.services.flow_client import FlowClient
from src.services.generation_handler import (
    MODEL_CONFIG,
    GenerationHandler,
    _ACTIVE_VIDEO_JOB_CALLBACKS,
)


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aK1cAAAAASUVORK5CYII="
)


class TrackACoreParityTests(unittest.IsolatedAsyncioTestCase):
    # =========================================================================
    # 1. P0 #1 — generate_audio() trace NameError fix
    # =========================================================================

    async def test_p0_1_generate_audio_retry_exhaustion_raises_upstream_error_not_name_error(self):
        client = FlowClient(proxy_manager=None)
        upstream_exc = RuntimeError(
            "Flow frontend RPC no0P6 failed: PUBLIC_ERROR_UNUSUAL_ACTIVITY"
        )
        with patch.object(
            client, "_frontend_cookie", new=AsyncMock(return_value="cookie=1")
        ), patch.object(
            client, "_get_recaptcha_token", new=AsyncMock(return_value=("rc-token", None))
        ), patch.object(
            client, "_current_rpc", new=AsyncMock(side_effect=upstream_exc)
        ), patch(
            "src.core.monitoring.record_waf_retry"
        ) as mock_waf_retry, patch(
            "src.services.flow_current.asyncio.sleep", new=AsyncMock()
        ):
            with self.assertRaises(RuntimeError) as ctx:
                await client.generate_audio(
                    at="at-token",
                    project_id="proj-audio-1",
                    text="A calm ocean breeze",
                    token_id=7,
                )

        self.assertIn("PUBLIC_ERROR_UNUSUAL_ACTIVITY", str(ctx.exception))
        trace = getattr(ctx.exception, "_upstream_trace", None)
        self.assertIsInstance(trace, dict)
        self.assertEqual(trace["mode"], "flow_current_audio")
        self.assertGreaterEqual(len(trace["generation_attempts"]), 2)
        mock_waf_retry.assert_called_with("audio", recovered=False)

    async def test_p0_1_generate_audio_waf_retry_recovery_records_metric(self):
        client = FlowClient(proxy_manager=None)
        waf_exc = RuntimeError("PUBLIC_ERROR_UNUSUAL_ACTIVITY")
        audio_uuid = "11111111-2222-3333-4444-555555555555"
        ok_payload = [
            audio_uuid,
            "https://flow-content.google/audio/audio-123.mp3",
            "audio/mpeg",
        ]
        with patch.object(
            client, "_frontend_cookie", new=AsyncMock(return_value="cookie=1")
        ), patch.object(
            client, "_get_recaptcha_token", new=AsyncMock(return_value=("rc-token", None))
        ), patch.object(
            client,
            "_current_rpc",
            new=AsyncMock(side_effect=[waf_exc, ok_payload]),
        ), patch.object(
            client,
            "_download_flow_media_bytes",
            new=AsyncMock(return_value=(b"ID3fakeaudio", "audio/mpeg")),
        ), patch(
            "src.core.monitoring.record_waf_retry"
        ) as mock_waf_retry, patch(
            "src.services.flow_current.asyncio.sleep", new=AsyncMock()
        ):
            result = await client.generate_audio(
                at="at-token",
                project_id="proj-audio-2",
                text="Rain on tin roof",
                token_id=7,
            )

        self.assertEqual(result["media_id"], audio_uuid)
        self.assertEqual(
            result["audio_url"], "https://flow-content.google/audio/audio-123.mp3"
        )
        self.assertEqual(result["audio_bytes"], b"ID3fakeaudio")
        mock_waf_retry.assert_called_with("audio", recovered=True)

    # =========================================================================
    # 2. P0 #2 — /v1/flow/capabilities catalogSync
    # =========================================================================

    async def test_p0_2_capabilities_catalog_sync_uses_real_handler_instance(self):
        fake_sync = MagicMock()
        fake_sync.get_status.return_value = {
            "enabled": True,
            "interval_seconds": 3600,
            "last_sync_at": "2026-12-20T12:00:00+00:00",
            "last_sync_ok": True,
            "last_error": None,
            "live_video_key_count": 14,
            "live_image_key_count": 6,
            "deprecated_model_count": 2,
            "runtime_deprecated_keys": ["old_key"],
            "upcoming_sunsets": [],
            "unmapped_live_keys": ["new_experimental_key"],
        }
        fake_handler = MagicMock()
        fake_handler.db = None
        fake_handler.concurrency_manager = None
        fake_handler.model_catalog_sync = fake_sync

        old_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            resp = await routes.get_flow_capabilities(api_key="k")
            body = json.loads(resp.body.decode("utf-8"))
        finally:
            routes.set_generation_handler(old_handler)

        cs = body["catalogSync"]
        self.assertIsInstance(cs, dict)
        self.assertEqual(cs["last_sync_at"], "2026-12-20T12:00:00+00:00")
        self.assertEqual(cs["lastSyncedAt"], "2026-12-20T12:00:00+00:00")
        self.assertEqual(cs["live_video_key_count"], 14)
        self.assertEqual(cs["live_image_key_count"], 6)
        self.assertEqual(cs["liveModelCount"], 20)
        self.assertEqual(cs["unmapped_live_keys"], ["new_experimental_key"])
        self.assertEqual(cs["unmappedLiveKeys"], ["new_experimental_key"])
        self.assertTrue(cs["last_sync_ok"])

    # =========================================================================
    # 3. Image API parity — 8K auto-upgrade & /v1/images/edits segment_edits
    # =========================================================================

    def test_image_8k_quality_and_size_auto_upgrade(self):
        for kwargs in (
            {"model": "nano-banana-3", "prompt": "hi", "quality": "8k"},
            {"model": "nano-banana-3", "prompt": "hi", "quality": "max"},
            {"model": "nano-banana-3", "prompt": "hi", "size": "8192x4608"},
            {"model": "nano-banana-3", "prompt": "hi", "size": "7680x4320"},
            {"model": "nano-banana-3", "prompt": "hi", "size": "8k"},
        ):
            req = routes.OpenAIImageGenerationRequest(**kwargs)
            resolved, _ = routes._resolve_openai_images_model_and_ratio(req)
            self.assertTrue(
                resolved.endswith("-8k"),
                f"Expected -8k upgrade for {kwargs}, got {resolved}",
            )
            self.assertIn(resolved, MODEL_CONFIG)

        # Ensure 4k and 2k remain intact
        req_4k = routes.OpenAIImageGenerationRequest(
            model="nano-banana-3", prompt="hi", quality="4k"
        )
        res_4k, _ = routes._resolve_openai_images_model_and_ratio(req_4k)
        self.assertTrue(res_4k.endswith("-4k"))

        req_2k = routes.OpenAIImageGenerationRequest(
            model="nano-banana-3", prompt="hi", quality="2k"
        )
        res_2k, _ = routes._resolve_openai_images_model_and_ratio(req_2k)
        self.assertTrue(res_2k.endswith("-2k"))

    async def test_images_edits_forwards_segment_edits_json_and_multipart(self):
        data_uri = "data:image/png;base64," + base64.b64encode(PNG_1X1).decode("ascii")
        seg_payload = [{"segmentId": "seg-1", "instruction": "make jacket red"}]
        fake_done = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": "![Generated Image](https://cdn.example.com/edited.png)"
                        }
                    }
                ]
            }
        )

        # 1) JSON body with empty prompt allowed when segment_edits + image provided
        class FakeJsonEditReq:
            headers = {"content-type": "application/json", "host": "localhost"}
            url = SimpleNamespace(scheme="http")

            async def json(self):
                return {
                    "model": "nano-banana-3",
                    "prompt": "",
                    "image": data_uri,
                    "segment_edits": seg_payload,
                }

        captured_json = {}

        async def fake_collect(model, prompt, images, **kwargs):
            captured_json["model"] = model
            captured_json["prompt"] = prompt
            captured_json["image_count"] = len(images)
            captured_json["segment_edits"] = kwargs.get("segment_edits")
            return fake_done

        with patch.object(
            routes, "_check_generation_drain", return_value=None
        ), patch.object(routes, "_collect_non_stream_result", side_effect=fake_collect):
            resp = await routes.create_image_edit(FakeJsonEditReq(), api_key="k")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(captured_json["segment_edits"], seg_payload)
            self.assertEqual(captured_json["image_count"], 1)

        # 2) Multipart form-data with JSON-encoded segment_edits
        class FakeUpload:
            async def read(self, n=-1):
                return PNG_1X1

        class FakeForm:
            def __init__(self):
                self._single = {
                    "model": "nano-banana-3",
                    "prompt": "refine lighting",
                    "segment_edits": json.dumps(seg_payload),
                }
                self._lists = {"image": [FakeUpload()], "image[]": []}

            def get(self, key, default=None):
                return self._single.get(key, default)

            def getlist(self, key):
                return self._lists.get(key, [])

        class FakeMultipartReq:
            headers = {"content-type": "multipart/form-data; boundary=abc", "host": "localhost"}
            url = SimpleNamespace(scheme="http")

            async def form(self):
                return FakeForm()

        captured_form = {}

        async def fake_collect_form(model, prompt, images, **kwargs):
            captured_form["segment_edits"] = kwargs.get("segment_edits")
            return fake_done

        with patch.object(
            routes, "_check_generation_drain", return_value=None
        ), patch.object(
            routes, "_collect_non_stream_result", side_effect=fake_collect_form
        ):
            resp2 = await routes.create_image_edit(FakeMultipartReq(), api_key="k")
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(captured_form["segment_edits"], seg_payload)

    # =========================================================================
    # 4. Video API parity — seed, batch n>1, 1:1 square aspect
    # =========================================================================

    def test_frontend_video_arg_builder_supports_seed_batch_and_square_aspect(self):
        client = FlowClient(proxy_manager=None)
        rpc_id, arg = client._build_frontend_video_generation_argument(
            project_id="proj-vid-1",
            prompt="dancing robot",
            model_key="veo_3_1_t2v_fast_ultra_relaxed",
            aspect_ratio="VIDEO_ASPECT_RATIO_SQUARE",
            recaptcha_token="rc-1",
            session_id="sess-1",
            mode="text",
            count=3,
            seed=12345,
        )
        self.assertEqual(rpc_id, "YhhmEf")
        requests_list = arg[0]
        self.assertEqual(len(requests_list), 3)
        # Each item: [prompt_message, model_key, aspect_value, seed, metadata, ...]
        for idx, item in enumerate(requests_list):
            self.assertEqual(item[0][2], [[["dancing robot"]]])
            self.assertEqual(item[2], 0)  # SQUARE -> 0
            self.assertEqual(item[3], 12345 + idx)

        # Start-frame I2V mode (eb1hJf) puts seed at index 3
        rpc_id_i2v, arg_i2v = client._build_frontend_video_generation_argument(
            project_id="proj-vid-1",
            prompt="camera pan",
            model_key="veo_3_1_i2v_s_fast_ultra_relaxed",
            aspect_ratio="1:1",
            recaptcha_token="rc-2",
            session_id="sess-2",
            mode="start",
            start_media_id="media-start-1",
            count=2,
            seed=999,
        )
        self.assertEqual(rpc_id_i2v, "eb1hJf")
        self.assertEqual(len(arg_i2v[0]), 2)
        self.assertEqual(arg_i2v[0][0][2], 0)
        self.assertEqual(arg_i2v[0][0][3], 999)
        self.assertEqual(arg_i2v[0][1][3], 1000)

        # References mode (MZZa6b) puts seed at index 4
        rpc_id_ref, arg_ref = client._build_frontend_video_generation_argument(
            project_id="proj-vid-1",
            prompt="ref clip",
            model_key="macaron_cookie_r2v_8s",
            aspect_ratio="1:1",
            recaptcha_token="rc-ref",
            session_id="sess-ref",
            mode="references",
            reference_media_ids=["ref-1"],
            count=2,
            seed=555,
        )
        self.assertEqual(rpc_id_ref, "MZZa6b")
        self.assertEqual(arg_ref[0][0][3], 0)
        self.assertEqual(arg_ref[0][0][4], 555)
        self.assertEqual(arg_ref[0][1][4], 556)

        # Default count=1, seed=None leaves seed slot None
        rpc_id_def, arg_default = client._build_frontend_video_generation_argument(
            project_id="proj-vid-1",
            prompt="plain clip",
            model_key="veo_3_1_t2v_fast_ultra_relaxed",
            aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="rc-3",
            session_id="sess-3",
            mode="text",
        )
        self.assertEqual(rpc_id_def, "YhhmEf")
        self.assertEqual(len(arg_default[0]), 1)
        self.assertEqual(arg_default[0][0][2], 2)
        self.assertIsNone(arg_default[0][0][3])

    async def test_video_batch_seed_square_aspect_and_incremental_progress(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "vid_batch.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-1", at="at-1", email="v@e.com"))
                token_obj = await db.get_token(tok_id)
                flow_client = MagicMock()
                flow_client.generate_video_text = AsyncMock(
                    return_value={
                        "operations": [
                            {"operation": {"name": "op-batch-1"}, "sceneId": "sc-1"},
                            {"operation": {"name": "op-batch-2"}, "sceneId": "sc-2"},
                        ]
                    }
                )
                poll_calls = {"n": 0}

                async def fake_check_status(at, ops, **kwargs):
                    poll_calls["n"] += 1
                    if poll_calls["n"] == 1:
                        return {
                            "operations": [
                                {
                                    "operation": {"name": "op-batch-1"},
                                    "status": "MEDIA_GENERATION_STATUS_ACTIVE",
                                },
                                {
                                    "operation": {"name": "op-batch-2"},
                                    "status": "MEDIA_GENERATION_STATUS_ACTIVE",
                                },
                            ]
                        }
                    if poll_calls["n"] == 2:
                        return {
                            "operations": [
                                {
                                    "operation": {"name": "op-batch-1"},
                                    "status": "MEDIA_GENERATION_STATUS_SUCCESSFUL",
                                    "operation_url": "https://cdn.example.com/b1.mp4",
                                },
                                {
                                    "operation": {"name": "op-batch-2"},
                                    "status": "MEDIA_GENERATION_STATUS_ACTIVE",
                                },
                            ]
                        }
                    return {
                        "operations": [
                            {
                                "operation": {"name": "op-batch-2"},
                                "status": "MEDIA_GENERATION_STATUS_SUCCESSFUL",
                                "operation_url": "https://cdn.example.com/b2.mp4",
                            }
                        ]
                    }

                flow_client.check_video_status = AsyncMock(side_effect=fake_check_status)
                handler = GenerationHandler(
                    flow_client=flow_client,
                    token_manager=MagicMock(db=db),
                    load_balancer=MagicMock(),
                    db=db,
                    concurrency_manager=None,
                    proxy_manager=None,
                )

                async def fake_resolve_asset(tok, op):
                    op_name = op["operation"]["name"]
                    return {
                        "video_url": f"https://cdn.example.com/{op_name}.mp4",
                        "video_media_id": f"mid-{op_name}",
                        "aspect_ratio": "VIDEO_ASPECT_RATIO_SQUARE",
                        "media_name": f"media-{op_name}",
                        "metadata": {},
                        "video_info": {},
                    }

                progress_events = []
                submitted_events = []

                async def on_sub(op_ids, t_id, p_id):
                    submitted_events.append((op_ids, t_id, p_id))

                async def on_prog(p):
                    progress_events.append(p)

                model_cfg = dict(MODEL_CONFIG["veo_3_1_t2v_fast_landscape"])
                response_state = handler._create_response_state()
                gen_result = {}

                cb_tok = _ACTIVE_VIDEO_JOB_CALLBACKS.set(
                    {"on_submitted": on_sub, "on_progress": on_prog}
                )
                try:
                    with patch.object(
                        handler, "_refresh_token_credentials_snapshot", new=AsyncMock()
                    ), patch.object(
                        handler, "_resolve_video_asset", side_effect=fake_resolve_asset
                    ), patch(
                        "src.services.generation_handler.config"
                    ) as mock_cfg:
                        mock_cfg.poll_interval = 0.01
                        mock_cfg.video_timeout = 30
                        mock_cfg.cache_enabled = False
                        chunks = []
                        async for chunk in handler._handle_video_generation(
                            token_obj,
                            "proj-batch-1",
                            model_cfg,
                            "two square clips",
                            None,
                            False,
                            generation_result=gen_result,
                            response_state=response_state,
                            aspect_ratio_override="1:1",
                            count=2,
                            seed=777,
                        ):
                            chunks.append(chunk)
                finally:
                    _ACTIVE_VIDEO_JOB_CALLBACKS.reset(cb_tok)

                # Verify aspect_ratio, count, seed forwarded to FlowClient
                call_kwargs = flow_client.generate_video_text.await_args.kwargs
                self.assertEqual(call_kwargs["aspect_ratio"], "VIDEO_ASPECT_RATIO_SQUARE")
                self.assertEqual(call_kwargs["count"], 2)
                self.assertEqual(call_kwargs["seed"], 777)

                # Verify both operation IDs reported to callback & progressive progress emitted
                self.assertEqual(
                    submitted_events, [(["op-batch-1", "op-batch-2"], tok_id, "proj-batch-1")]
                )
                self.assertGreaterEqual(len(progress_events), 3)
                self.assertEqual(progress_events, sorted(progress_events))
                self.assertGreater(progress_events[-1], progress_events[0])

                # Verify multi-choice batch completion payload
                final_payload = json.loads(chunks[-1])
                self.assertEqual(len(final_payload["choices"]), 2)
                self.assertEqual(
                    final_payload["urls"],
                    [
                        "https://cdn.example.com/op-batch-1.mp4",
                        "https://cdn.example.com/op-batch-2.mp4",
                    ],
                )
            finally:
                await db.close()

    async def test_post_v1_videos_forwards_seed_count_and_square_aspect(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "vid_post.db"))
            await db.init_db()
            try:
                await db.add_token(Token(st="st-v", email="vid@example.com"))
                fake_handler = MagicMock()
                fake_handler.db = db
                fake_handler.token_manager = MagicMock(db=db)
                old_handler = routes.generation_handler
                routes.set_generation_handler(fake_handler)
                try:
                    captured = {}

                    async def fake_collect(model, prompt, images, **kwargs):
                        captured["model"] = model
                        captured["aspect_ratio_override"] = kwargs.get(
                            "aspect_ratio_override"
                        )
                        captured["count"] = kwargs.get("count")
                        captured["seed"] = kwargs.get("seed")
                        return json.dumps(
                            {
                                "choices": [
                                    {
                                        "message": {
                                            "content": "```html\n<video src='https://cdn.example.com/sq.mp4' controls></video>\n```"
                                        }
                                    }
                                ]
                            }
                        )

                    class FakeSquareVideoReq:
                        headers = {
                            "content-type": "application/json",
                            "host": "localhost",
                        }
                        url = SimpleNamespace(scheme="http")

                        async def json(self):
                            return {
                                "prompt": "square spinning cube",
                                "model": "omni-1.2-flash",
                                "size": "1024x1024",
                                "n": 2,
                                "seed": 4242,
                            }

                    with patch.object(
                        routes, "_check_generation_drain", return_value=None
                    ), patch.object(
                        routes, "_collect_non_stream_result", side_effect=fake_collect
                    ):
                        resp = await routes.create_openai_video(
                            FakeSquareVideoReq(), api_key="k"
                        )
                        self.assertEqual(resp.status_code, 200)
                        vid_id = json.loads(resp.body.decode("utf-8"))["id"]
                        bg = routes._ACTIVE_VIDEO_JOBS.get(vid_id)
                        if bg is not None:
                            await bg

                    self.assertIn(captured["model"], MODEL_CONFIG)
                    self.assertEqual(
                        captured["aspect_ratio_override"], "VIDEO_ASPECT_RATIO_SQUARE"
                    )
                    self.assertEqual(captured["count"], 2)
                    self.assertEqual(captured["seed"], 4242)
                finally:
                    routes.set_generation_handler(old_handler)
            finally:
                await db.close()

    # =========================================================================
    # 5. Async /v1/videos lifecycle: orphan sweep, CK0Pk cancel, HEAD & Range
    # =========================================================================

    async def test_startup_orphan_task_sweep_marks_queued_and_in_progress_failed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "orphan.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-o", email="o@example.com"))
                for tid, st in (
                    ("vid_queued", "queued"),
                    ("vid_in_progress", "in_progress"),
                    ("vid_processing", "processing"),
                    ("vid_done", "completed"),
                    ("vid_failed", "failed"),
                ):
                    await db.create_task(
                        Task(
                            task_id=tid,
                            token_id=tok_id,
                            model="omni-1.2-flash-landscape",
                            prompt="test",
                            status=st,
                            progress=100 if st == "completed" else 10,
                        )
                    )

                swept = await db.fail_orphaned_tasks()
                self.assertEqual(swept, 3)

                for tid in ("vid_queued", "vid_in_progress", "vid_processing"):
                    t = await db.get_task(tid)
                    self.assertEqual(t.status, "failed")
                    self.assertIn("restarted", t.error_message.lower())
                    self.assertIsNotNone(t.completed_at)

                self.assertEqual((await db.get_task("vid_done")).status, "completed")
                self.assertEqual((await db.get_task("vid_failed")).status, "failed")
            finally:
                await db.close()

    async def test_startup_orphan_request_log_sweep_finalizes_102_rows(self):
        from src.core.models import RequestLog

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "orphan_logs.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-rl", email="rl@example.com"))
                stuck_id = await db.add_request_log(
                    RequestLog(
                        token_id=tok_id,
                        operation="generate_image",
                        status_code=102,
                        duration=0.0,
                        status_text="solving_image_captcha",
                        progress=38,
                        response_body=json.dumps(
                            {
                                "status": "processing",
                                "status_text": "solving_image_captcha",
                                "progress": 38,
                            }
                        ),
                    )
                )
                done_id = await db.add_request_log(
                    RequestLog(
                        token_id=tok_id,
                        operation="generate_image",
                        status_code=200,
                        duration=42.5,
                        status_text="completed",
                        progress=100,
                        response_body=json.dumps({"status": "success"}),
                    )
                )

                swept = await db.fail_orphaned_request_logs()
                self.assertEqual(swept, 1)
                # Idempotent on second sweep
                self.assertEqual(await db.fail_orphaned_request_logs(), 0)

                logs = await db.get_logs(limit=10, include_payload=True)
                by_id = {row["id"]: row for row in logs}
                self.assertEqual(by_id[stuck_id]["status_code"], 503)
                self.assertEqual(by_id[stuck_id]["status_text"], "interrupted_by_restart")
                self.assertEqual(by_id[stuck_id]["failure_category"], "server_restarted")
                stuck_body = json.loads(by_id[stuck_id]["response_body"])
                self.assertEqual(stuck_body["status"], "failed")
                self.assertEqual(stuck_body["interrupted_stage"], "solving_image_captcha")
                self.assertIn("restarted", stuck_body["error"].lower())

                self.assertEqual(by_id[done_id]["status_code"], 200)
                self.assertEqual(by_id[done_id]["status_text"], "completed")
            finally:
                await db.close()

    async def test_flow_client_cancel_media_generation_calls_ck0pk(self):
        client = FlowClient(proxy_manager=None)
        with patch.object(
            client, "_current_rpc", new=AsyncMock(return_value=[True])
        ) as mock_rpc:
            res = await client.cancel_media_generation(
                "op-cancel-99",
                at="at-1",
                token_id=3,
                project_id="proj-1",
            )

        self.assertTrue(res["cancelled"])
        self.assertEqual(res["frontendRpc"], "CK0Pk")
        mock_rpc.assert_awaited_once()
        call_kwargs = mock_rpc.await_args.kwargs
        self.assertEqual(call_kwargs["rpc_id"], "CK0Pk")
        self.assertEqual(call_kwargs["argument"], ["op-cancel-99"])

    async def test_delete_video_calls_ck0pk_and_gracefully_falls_back_on_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "cancel.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-c", at="at-c", email="c@e.com"))
                await db.create_task(
                    Task(
                        task_id="video_active_ok",
                        token_id=tok_id,
                        model="omni-1.2-flash-landscape",
                        prompt="running job",
                        status="in_progress",
                        scene_id="upstream-op-1",
                    )
                )
                await db.create_task(
                    Task(
                        task_id="video_active_err",
                        token_id=tok_id,
                        model="omni-1.2-flash-landscape",
                        prompt="running job 2",
                        status="in_progress",
                        scene_id="upstream-op-2",
                    )
                )

                cancel_calls = []

                async def fake_cancel(media_id, **kwargs):
                    cancel_calls.append(media_id)
                    if media_id == "upstream-op-2":
                        raise RuntimeError("Upstream CK0Pk 503")
                    return {"cancelled": True, "mediaId": media_id}

                fake_flow = MagicMock()
                fake_flow.cancel_media_generation = fake_cancel
                fake_handler = MagicMock()
                fake_handler.db = db
                fake_handler.token_manager = MagicMock(db=db)
                fake_handler.flow_client = fake_flow

                old_handler = routes.generation_handler
                routes.set_generation_handler(fake_handler)
                try:
                    # 1) Upstream cancel succeeds
                    dummy_bg_1 = asyncio.create_task(asyncio.sleep(60))
                    routes._ACTIVE_VIDEO_JOBS["video_active_ok"] = dummy_bg_1
                    routes._ACTIVE_VIDEO_JOB_META["video_active_ok"] = {
                        "operation_ids": ["upstream-op-1"],
                        "token_id": tok_id,
                        "project_id": "proj-c",
                    }
                    res1 = await routes.delete_openai_video(
                        "video_active_ok", api_key="k"
                    )
                    self.assertTrue(res1["deleted"])
                    self.assertTrue(res1["upstream_cancelled"])
                    self.assertEqual(cancel_calls, ["upstream-op-1"])
                    await asyncio.sleep(0)
                    self.assertTrue(dummy_bg_1.cancelled())

                    # 2) Upstream cancel fails -> graceful fallback, local task still cancelled & deleted
                    dummy_bg_2 = asyncio.create_task(asyncio.sleep(60))
                    routes._ACTIVE_VIDEO_JOBS["video_active_err"] = dummy_bg_2
                    res2 = await routes.delete_openai_video(
                        "video_active_err", api_key="k"
                    )
                    self.assertTrue(res2["deleted"])
                    self.assertFalse(res2["upstream_cancelled"])
                    self.assertEqual(cancel_calls, ["upstream-op-1", "upstream-op-2"])
                    await asyncio.sleep(0)
                    self.assertTrue(dummy_bg_2.cancelled())
                    self.assertIsNone(await db.get_task("video_active_err"))
                finally:
                    routes.set_generation_handler(old_handler)
            finally:
                await db.close()

    async def test_video_content_head_and_http_range_206_and_416(self):
        payload_bytes = bytes(range(50))
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "range.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-r", email="r@example.com"))
                await db.create_task(
                    Task(
                        task_id="video_range_1",
                        token_id=tok_id,
                        model="omni-1.2-flash-landscape",
                        prompt="range test",
                        status="completed",
                        progress=100,
                    )
                )
                await db.update_task(
                    "video_range_1",
                    status="completed",
                    progress=100,
                    result_urls=["http://localhost/tmp/video_range_1.mp4"],
                )
                fake_handler = MagicMock()
                fake_handler.db = db
                fake_handler.token_manager = MagicMock(db=db)
                old_handler = routes.generation_handler
                routes.set_generation_handler(fake_handler)
                try:
                    with patch.object(
                        routes,
                        "_read_local_tmp_cache_bytes",
                        new=AsyncMock(return_value=payload_bytes),
                    ):
                        # Full GET
                        req_get = SimpleNamespace(method="GET", headers={})
                        r_full = await routes.get_openai_video_content(
                            "video_range_1", raw_request=req_get, api_key="k"
                        )
                        self.assertEqual(r_full.status_code, 200)
                        self.assertEqual(r_full.headers.get("accept-ranges"), "bytes")
                        self.assertEqual(r_full.headers.get("content-length"), "50")
                        self.assertEqual(r_full.body, payload_bytes)

                        # Full HEAD
                        req_head = SimpleNamespace(method="HEAD", headers={})
                        r_head = await routes.get_openai_video_content(
                            "video_range_1", raw_request=req_head, api_key="k"
                        )
                        self.assertEqual(r_head.status_code, 200)
                        self.assertEqual(r_head.headers.get("accept-ranges"), "bytes")
                        self.assertEqual(r_head.headers.get("content-length"), "50")
                        self.assertEqual(r_head.body, b"")

                        # Partial GET bytes=0-9
                        req_r1 = SimpleNamespace(
                            method="GET", headers={"Range": "bytes=0-9"}
                        )
                        r_part = await routes.get_openai_video_content(
                            "video_range_1", raw_request=req_r1, api_key="k"
                        )
                        self.assertEqual(r_part.status_code, 206)
                        self.assertEqual(
                            r_part.headers.get("content-range"), "bytes 0-9/50"
                        )
                        self.assertEqual(r_part.headers.get("content-length"), "10")
                        self.assertEqual(r_part.body, payload_bytes[0:10])

                        # Suffix Range bytes=-10
                        req_r2 = SimpleNamespace(
                            method="GET", headers={"Range": "bytes=-10"}
                        )
                        r_suffix = await routes.get_openai_video_content(
                            "video_range_1", raw_request=req_r2, api_key="k"
                        )
                        self.assertEqual(r_suffix.status_code, 206)
                        self.assertEqual(
                            r_suffix.headers.get("content-range"), "bytes 40-49/50"
                        )
                        self.assertEqual(r_suffix.body, payload_bytes[40:50])

                        # Open-ended Range bytes=30-
                        req_r3 = SimpleNamespace(
                            method="GET", headers={"Range": "bytes=30-"}
                        )
                        r_open = await routes.get_openai_video_content(
                            "video_range_1", raw_request=req_r3, api_key="k"
                        )
                        self.assertEqual(r_open.status_code, 206)
                        self.assertEqual(
                            r_open.headers.get("content-range"), "bytes 30-49/50"
                        )
                        self.assertEqual(r_open.body, payload_bytes[30:50])

                        # HEAD with Range
                        req_hr = SimpleNamespace(
                            method="HEAD", headers={"Range": "bytes=5-14"}
                        )
                        r_head_part = await routes.get_openai_video_content(
                            "video_range_1", raw_request=req_hr, api_key="k"
                        )
                        self.assertEqual(r_head_part.status_code, 206)
                        self.assertEqual(
                            r_head_part.headers.get("content-range"), "bytes 5-14/50"
                        )
                        self.assertEqual(r_head_part.headers.get("content-length"), "10")
                        self.assertEqual(r_head_part.body, b"")

                        # Invalid / unsatisfiable Range -> 416
                        req_bad = SimpleNamespace(
                            method="GET", headers={"Range": "bytes=100-200"}
                        )
                        r_416 = await routes.get_openai_video_content(
                            "video_range_1", raw_request=req_bad, api_key="k"
                        )
                        self.assertEqual(r_416.status_code, 416)
                        self.assertEqual(
                            r_416.headers.get("content-range"), "bytes */50"
                        )
                finally:
                    routes.set_generation_handler(old_handler)
            finally:
                await db.close()

    # =========================================================================
    # 6. Defensive ops (PR #213 SQLite idempotency & PR #215 lh3=s0 fallback)
    # =========================================================================

    async def test_sqlite_idempotency_alias_persistence_and_409_conflict(self):
        routes._IDEMPOTENCY_CACHE.clear()
        routes._GENERATION_RESULTS_CACHE.clear()

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "idem.db"))
            await db.init_db()
            try:
                fake_handler = MagicMock()
                fake_handler.db = db
                fake_handler.token_manager = MagicMock(db=db)
                old_handler = routes.generation_handler
                routes.set_generation_handler(fake_handler)
                try:
                    req_alias = SimpleNamespace(
                        headers={"X-Flow-Request-ID": "flow-req-abc"}
                    )
                    calls = {"count": 0}

                    async def executor():
                        calls["count"] += 1
                        return routes.JSONResponse(
                            content={"id": "img-101", "data": [{"url": "https://x/1.png"}]}
                        )

                    payload_a = {"model": "nano-banana-3", "prompt": "sunset over sea"}
                    payload_b = {"model": "nano-banana-3", "prompt": "different prompt"}

                    # Initial execution via X-Flow-Request-ID alias
                    r1 = await routes._run_with_idempotency(
                        "images_gen", req_alias, executor, request_payload=payload_a
                    )
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(calls["count"], 1)

                    # Replay with same key + same payload via Idempotency-Key (L1 hit)
                    req_std = SimpleNamespace(
                        headers={"Idempotency-Key": "flow-req-abc"}
                    )
                    r2 = await routes._run_with_idempotency(
                        "images_gen", req_std, executor, request_payload=payload_a
                    )
                    self.assertEqual(r2.status_code, 200)
                    self.assertEqual(r2.headers.get("X-Idempotent-Replay"), "true")
                    self.assertEqual(calls["count"], 1)

                    # Same key + DIFFERENT payload -> 409 Conflict (L1)
                    r_conflict_l1 = await routes._run_with_idempotency(
                        "images_gen", req_std, executor, request_payload=payload_b
                    )
                    self.assertEqual(r_conflict_l1.status_code, 409)
                    c1_body = json.loads(r_conflict_l1.body.decode("utf-8"))
                    self.assertEqual(c1_body["error"]["code"], "idempotency_conflict")
                    self.assertEqual(calls["count"], 1)

                    # Simulate process restart: clear all in-memory caches!
                    routes._IDEMPOTENCY_CACHE.clear()
                    routes._GENERATION_RESULTS_CACHE.clear()

                    # Replay after restart hits SQLite L2
                    r3 = await routes._run_with_idempotency(
                        "images_gen", req_alias, executor, request_payload=payload_a
                    )
                    self.assertEqual(r3.status_code, 200)
                    self.assertEqual(r3.headers.get("X-Idempotent-Replay"), "true")
                    self.assertEqual(calls["count"], 1)

                    # Conflict after restart also returns 409 from SQLite L2
                    routes._IDEMPOTENCY_CACHE.clear()
                    r_conflict_l2 = await routes._run_with_idempotency(
                        "images_gen", req_alias, executor, request_payload=payload_b
                    )
                    self.assertEqual(r_conflict_l2.status_code, 409)
                    self.assertEqual(calls["count"], 1)

                    # Recover via GET /v1/generations/{request_id} from SQLite after restart
                    routes._GENERATION_RESULTS_CACHE.clear()
                    rec = await routes.get_generation_result("flow-req-abc", api_key="k")
                    self.assertEqual(rec.status_code, 200)
                    rec_body = json.loads(rec.body.decode("utf-8"))
                    self.assertEqual(rec_body["source"], "idempotency_store")
                    self.assertEqual(rec_body["result"]["id"], "img-101")
                finally:
                    routes.set_generation_handler(old_handler)
            finally:
                await db.close()

    def test_lh3_url_upgrade_and_redirect_ssrf_guard(self):
        self.assertEqual(
            FlowClient._upgrade_lh3_image_url_to_full_size(
                "https://lh3.googleusercontent.com/asb/abc123=s512"
            ),
            "https://lh3.googleusercontent.com/asb/abc123=s0",
        )
        self.assertEqual(
            FlowClient._upgrade_lh3_image_url_to_full_size(
                "https://lh3.googleusercontent.com/asb/abc123=w1024-h768-rw"
            ),
            "https://lh3.googleusercontent.com/asb/abc123=s0",
        )
        self.assertEqual(
            FlowClient._upgrade_lh3_image_url_to_full_size(
                "https://lh3.googleusercontent.com/asb/abc123"
            ),
            "https://lh3.googleusercontent.com/asb/abc123=s0",
        )
        self.assertTrue(
            FlowClient._is_trusted_lh3_redirect_url(
                "https://lh3.googleusercontent.com/asb/x=s0"
            )
        )
        self.assertTrue(
            FlowClient._is_trusted_lh3_redirect_url(
                "https://labs.google/fx/api/trpc/img"
            )
        )
        self.assertFalse(
            FlowClient._is_trusted_lh3_redirect_url(
                "https://evil.example.com/steal-cookies"
            )
        )
        self.assertFalse(
            FlowClient._is_trusted_lh3_redirect_url("http://127.0.0.1:8080/internal")
        )

    async def test_lh3_cookie_authenticated_s0_download_fallback_when_as29s_fails(self):
        client = FlowClient(proxy_manager=None)
        media_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        preview_url = "https://lh3.googleusercontent.com/asb/test-img-key=s512"
        full_url = "https://lh3.googleusercontent.com/asb/test-img-key=s0"
        requested_urls = []

        class FakeResp:
            def __init__(self, status_code, content=b"", headers=None):
                self.status_code = status_code
                self.content = content
                self.headers = headers or {}

        class FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def get(self, url, **kwargs):
                requested_urls.append((url, kwargs.get("headers", {}).get("Cookie")))
                if url == full_url:
                    return FakeResp(200, PNG_1X1, {"content-type": "image/png"})
                return FakeResp(404, b"not found")

        ogiz_payload = [
            [
                [
                    media_uuid,
                    None,
                    preview_url,
                ]
            ]
        ]

        with patch(
            "src.services.flow_frontend.AsyncSession", return_value=FakeSession()
        ), patch.object(
            client,
            "get_media",
            new=AsyncMock(side_effect=RuntimeError("as29s temporary 502")),
        ):
            resolved = await client._resolve_frontend_image_generation_response(
                ogiz_payload,
                google_cookies="SID=secret-cookie",
                project_id="proj-lh3",
                token_id=5,
            )

        self.assertEqual(resolved["frontendRpc"], "ogiZ0b+lh3")
        self.assertEqual(len(resolved["media"]), 1)
        fife = resolved["media"][0]["image"]["generatedImage"]["fifeUrl"]
        self.assertTrue(fife.startswith("data:image/png;base64,"))
        # Must have attempted =s0 directly with cookies!
        self.assertEqual(requested_urls[0], (full_url, "SID=secret-cookie"))

    async def test_lh3_redirect_upgrades_s512_target_to_s0_and_falls_back_on_s0_failure(self):
        client = FlowClient(proxy_manager=None)
        redirect_start = "https://labs.google/fx/api/media/preview"
        redirect_s512 = "https://lh3.googleusercontent.com/asb/redir-key=s512"
        redirect_s0 = "https://lh3.googleusercontent.com/asb/redir-key=s0"
        requested_urls = []

        class FakeResp:
            def __init__(self, status_code, content=b"", headers=None):
                self.status_code = status_code
                self.content = content
                self.headers = headers or {}

        class FakeSession:
            async def get(self, url, **kwargs):
                requested_urls.append(url)
                if url == redirect_start:
                    return FakeResp(302, b"", {"location": redirect_s512})
                if url == redirect_s0:
                    return FakeResp(403, b"forbidden s0")
                if url == redirect_s512:
                    return FakeResp(200, PNG_1X1, {"content-type": "image/png"})
                return FakeResp(404, b"")

        fetched = await client._fetch_signed_flow_image(
            FakeSession(),
            redirect_start,
            "SID=cookie",
            project_id="proj-lh3",
        )

        self.assertIsNotNone(fetched)
        data, mime = fetched
        self.assertEqual(data, PNG_1X1)
        self.assertEqual(mime, "image/png")
        # Tried redirect -> upgraded =s0 first -> fell back to =s512
        self.assertEqual(requested_urls, [redirect_start, redirect_s0, redirect_s512])


if __name__ == "__main__":
    unittest.main()
