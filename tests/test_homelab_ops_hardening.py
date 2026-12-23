import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.api import routes
from src.core.database import Database
from src.core.models import Project, Token
from src.services.generation_handler import GenerationHandler
from src.services.generation_queue import GenerationQueueManager
from src.services.protocol_login import ProtocolLogin


class TestContentPolicyErrorMapping(unittest.IsolatedAsyncioTestCase):
    def test_content_policy_error_detected_and_exempt_from_token_error(self):
        handler = GenerationHandler.__new__(GenerationHandler)
        err = RuntimeError(
            "Upstream rejected request: PUBLIC_ERROR_UNSAFE_GENERATION (safety filter)"
        )
        self.assertTrue(handler._is_content_policy_error(err))
        self.assertFalse(handler._should_count_token_error(err))

        err2 = RuntimeError("PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED")
        self.assertTrue(handler._is_content_policy_error(err2))
        self.assertFalse(handler._should_count_token_error(err2))

        generic = RuntimeError("Unexpected 500 internal error")
        self.assertFalse(handler._is_content_policy_error(generic))
        self.assertTrue(handler._should_count_token_error(generic))

    def test_create_error_response_includes_custom_error_code(self):
        handler = GenerationHandler.__new__(GenerationHandler)
        raw = handler._create_error_response(
            "PUBLIC_ERROR_UNSAFE_GENERATION",
            status_code=400,
            error_code="content_policy_violation",
        )
        payload = json.loads(raw)
        self.assertEqual(payload["error"]["status_code"], 400)
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertEqual(payload["error"]["code"], "content_policy_violation")

    async def test_handle_generation_maps_unsafe_generation_to_400_without_token_ban(self):
        token = Token(
            id=1,
            st="st-token",
            at="at-token",
            email="u@example.com",
            is_active=True,
            image_enabled=True,
            video_enabled=True,
            current_project_id="proj-1",
            current_project_name="Proj 1",
        )
        flow_client = SimpleNamespace(prefill_remote_browser_pool=AsyncMock())
        token_manager = SimpleNamespace(
            db=SimpleNamespace(
                get_token=AsyncMock(return_value=token),
                get_active_tokens=AsyncMock(return_value=[token]),
                update_token=AsyncMock(),
                get_task=AsyncMock(return_value=None),
            ),
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="proj-1"),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            is_at_valid=AsyncMock(return_value=True),
        )
        load_balancer = SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            get_unavailable_reason=AsyncMock(return_value="unavailable"),
            is_token_quota_exhausted=MagicMock(return_value=False),
            mark_token_quota_exhausted=MagicMock(),
            clear_token_quota_exhausted=MagicMock(),
            release_quota_probe=MagicMock(),
            release_pending=AsyncMock(),
        )
        concurrency_manager = SimpleNamespace(
            acquire_image=AsyncMock(return_value=True),
            release_image=AsyncMock(),
            acquire_video=AsyncMock(return_value=True),
            release_video=AsyncMock(),
        )
        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=token_manager,
            load_balancer=load_balancer,
            db=token_manager.db,
            concurrency_manager=concurrency_manager,
            proxy_manager=SimpleNamespace(),
        )
        handler._handle_image_generation = AsyncMock(
            side_effect=RuntimeError("PUBLIC_ERROR_UNSAFE_GENERATION")
        )
        # Stub async generator method
        async def _failing_image_gen(*args, **kwargs):
            if False:
                yield ""
            raise RuntimeError("PUBLIC_ERROR_UNSAFE_GENERATION")

        handler._handle_image_generation = _failing_image_gen

        chunks = []
        async for chunk in handler.handle_generation(
            model="gemini-3.1-flash-image-landscape",
            prompt="blocked prompt",
            stream=False,
        ):
            chunks.append(chunk)

        self.assertEqual(len(chunks), 1)
        payload = json.loads(chunks[0])
        self.assertEqual(payload["error"]["status_code"], 400)
        self.assertEqual(payload["error"]["code"], "content_policy_violation")
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        token_manager.record_error.assert_not_awaited()


class TestRotateCookiesRetry(unittest.IsolatedAsyncioTestCase):
    async def test_transient_timeout_retries_once_and_succeeds(self):
        service = ProtocolLogin()
        service._ROTATE_RETRY_DELAY_SECONDS = 0.0

        calls = 0

        async def _fake_post(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Failed to perform, curl: (28) Operation timed out")
            return SimpleNamespace(status_code=200)

        fake_jar = [
            SimpleNamespace(
                name="__Secure-1PSID",
                value="v1",
                domain=".google.com",
                domain_specified=True,
            )
        ]
        fake_session = SimpleNamespace(
            post=_fake_post,
            cookies=fake_jar,
        )
        res = await service._try_rotate_google_cookies(fake_session, fake_jar)
        self.assertEqual(calls, 2)
        self.assertEqual(res["status_code"], 200)

    async def test_non_transient_error_does_not_retry(self):
        service = ProtocolLogin()
        service._ROTATE_RETRY_DELAY_SECONDS = 0.0

        calls = 0

        async def _fake_post(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise ValueError("malformed cookie header")

        fake_jar = [
            SimpleNamespace(
                name="__Secure-1PSID",
                value="v1",
                domain=".google.com",
                domain_specified=True,
            )
        ]
        fake_session = SimpleNamespace(
            post=_fake_post,
            cookies=fake_jar,
        )
        res = await service._try_rotate_google_cookies(fake_session, fake_jar)
        self.assertEqual(calls, 1)
        self.assertIsNone(res["status_code"])

    async def test_transient_tls_curl_35_retries_once_and_succeeds(self):
        service = ProtocolLogin()
        service._ROTATE_RETRY_DELAY_SECONDS = 0.0

        tls_err = (
            "Failed to perform, curl: (35) TLS connect error: "
            "error:00000000:invalid library (0):OPENSSL_internal:invalid library (0). "
            "See https://curl.se/libcurl/c/libcurl-errors.html first for more details."
        )
        self.assertTrue(ProtocolLogin._is_transient_rotate_error(RuntimeError(tls_err)))
        self.assertTrue(
            ProtocolLogin._is_transient_rotate_error(
                RuntimeError("Failed to perform, curl: (6) Could not resolve host")
            )
        )
        self.assertTrue(
            ProtocolLogin._is_transient_rotate_error(
                RuntimeError("Failed to perform, curl: (97) Proxy handshake error")
            )
        )
        self.assertFalse(
            ProtocolLogin._is_transient_rotate_error(
                RuntimeError("Failed to perform, curl: (60) SSL certificate problem")
            )
        )

        calls = 0

        async def _fake_post(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError(tls_err)
            return SimpleNamespace(status_code=200)

        fake_jar = [
            SimpleNamespace(
                name="__Secure-1PSID",
                value="v1",
                domain=".google.com",
                domain_specified=True,
            )
        ]
        fake_session = SimpleNamespace(
            post=_fake_post,
            cookies=fake_jar,
        )
        res = await service._try_rotate_google_cookies(fake_session, fake_jar)
        self.assertEqual(calls, 2)
        self.assertEqual(res["status_code"], 200)

    async def test_page_get_retries_transient_tls_error_once(self):
        service = ProtocolLogin()
        service._ROTATE_RETRY_DELAY_SECONDS = 0.0

        calls = 0

        async def _fake_get(url, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError(
                    "Failed to perform, curl: (35) TLS connect error: "
                    "error:00000000:invalid library (0):OPENSSL_internal:invalid library (0)"
                )
            return SimpleNamespace(status_code=200, url=url)

        fake_session = SimpleNamespace(get=_fake_get)
        resp = await service._get_page_with_retry(
            fake_session, "https://flow.google.com/projects", headers={}
        )
        self.assertEqual(calls, 2)
        self.assertEqual(resp.status_code, 200)

    async def test_page_get_does_not_retry_non_transient_error(self):
        service = ProtocolLogin()
        service._ROTATE_RETRY_DELAY_SECONDS = 0.0

        calls = 0

        async def _fake_get(url, **kwargs):
            nonlocal calls
            calls += 1
            raise ValueError("invalid redirect target")

        fake_session = SimpleNamespace(get=_fake_get)
        with self.assertRaises(ValueError):
            await service._get_page_with_retry(
                fake_session, "https://flow.google.com/projects", headers={}
            )
        self.assertEqual(calls, 1)


class TestDatabaseDeleteProjectCascade(unittest.IsolatedAsyncioTestCase):
    async def test_delete_project_cleans_orphan_caches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "test_proj_cascade.db"))
            await db.init_db()
            try:
                token_id = await db.add_token(
                    Token(st="st-proj-test", email="proj@example.com")
                )
                await db.add_project(
                    Project(project_id="proj-del", token_id=token_id, project_name="To Delete")
                )
                await db.add_project(
                    Project(project_id="proj-keep", token_id=token_id, project_name="Keep Me")
                )
                await db.upsert_uploaded_image_media_id(
                    token_id=token_id,
                    project_id="proj-del",
                    image_sha256="aaa",
                    media_id="media-del",
                )
                await db.upsert_uploaded_image_media_id(
                    token_id=token_id,
                    project_id="proj-keep",
                    image_sha256="bbb",
                    media_id="media-keep",
                )
                await db.upsert_video_media_origin(
                    media_id="vid-del",
                    token_id=token_id,
                    project_id="proj-del",
                )
                await db.upsert_video_media_origin(
                    media_id="vid-keep",
                    token_id=token_id,
                    project_id="proj-keep",
                )

                await db.delete_project("proj-del")

                remaining_ids = {
                    p.project_id for p in await db.get_projects_by_token(token_id)
                }
                self.assertEqual(remaining_ids, {"proj-keep"})
                self.assertIsNone(
                    await db.get_uploaded_image_media_id(token_id, "proj-del", "aaa")
                )
                self.assertIsNotNone(
                    await db.get_uploaded_image_media_id(token_id, "proj-keep", "bbb")
                )
                self.assertIsNone(await db.get_video_media_origin("vid-del"))
                self.assertIsNotNone(await db.get_video_media_origin("vid-keep"))
            finally:
                await db.close()


class TestTrackedStreamingResponseDrainLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_tracked_sse_holds_slot_until_completion_and_disconnect(self):
        queue = GenerationQueueManager(image_concurrency=2, video_concurrency=2, max_depth=4)

        async def _stream():
            yield "data: one\n\n"
            yield "data: two\n\n"

        with patch.object(routes, "_get_generation_queue", return_value=queue):
            resp = await routes._build_tracked_sse_response(
                _stream(), label="openai:stream:test"
            )
            self.assertIsInstance(resp, routes._TrackedStreamingResponse)
            self.assertEqual(queue.get_drain_status()["direct_active"], 1)

            sent = []

            async def _receive():
                await asyncio.sleep(30)
                return {"type": "http.disconnect"}

            async def _send(message):
                sent.append(message)

            await resp({"type": "http", "method": "POST", "headers": []}, _receive, _send)
            self.assertEqual(queue.get_drain_status()["direct_active"], 0)
            self.assertTrue(any(m.get("type") == "http.response.body" for m in sent))

            # Now test disconnect during ASGI send releases the drain slot
            closed_inner = False

            async def _slow_stream():
                nonlocal closed_inner
                try:
                    yield "data: first\n\n"
                    yield "data: second\n\n"
                finally:
                    closed_inner = True

            resp2 = await routes._build_tracked_sse_response(
                _slow_stream(), label="openai:stream:disconnect"
            )
            self.assertEqual(queue.get_drain_status()["direct_active"], 1)

            async def _failing_send(message):
                if message.get("type") == "http.response.body":
                    raise ConnectionResetError("client disconnected")

            with self.assertRaises(ConnectionResetError):
                await resp2(
                    {"type": "http", "method": "POST", "headers": []},
                    _receive,
                    _failing_send,
                )
            self.assertEqual(queue.get_drain_status()["direct_active"], 0)
            self.assertTrue(closed_inner)

            # While draining, _build_tracked_sse_response returns 503 + Retry-After
            queue.set_draining(True, reason="deploy", retry_after_seconds=7)
            resp3 = await routes._build_tracked_sse_response(
                _stream(), label="openai:stream:draining", gemini=True
            )
            self.assertEqual(resp3.status_code, 503)
            self.assertEqual(resp3.headers.get("Retry-After"), "7")
            self.assertEqual(queue.get_drain_status()["direct_active"], 0)


class TestModularizedRoutesWiring(unittest.TestCase):
    def test_all_expected_routes_mounted_without_duplicates(self):
        entries = [
            (r.path, tuple(sorted(getattr(r, "methods", []) or [])))
            for r in routes.router.routes
        ]
        self.assertEqual(len(entries), len(set(entries)), "Duplicate routes found")
        paths = {p for p, _ in entries}
        for expected in (
            "/v1/chat/completions",
            "/v1/images/generations",
            "/v1/images/edits",
            "/v1beta/models/{model}:generateContent",
            "/v1/flow/projects",
            "/v1/flow/images/segments",
            "/v1/flow/images/crop",
            "/v1/flow/videos/upsample",
            "/v1/flow/videos/edit",
            "/v1/audio/speech",
            "/v1/media/upload",
            "/v1/media/{ref_id:path}",
            "/v1/usage",
            "/v1/generations/{request_id}",
            "/v1/videos",
            "/v1/videos/{video_id}/content",
            "/v1beta/models/{model}:predict",
            "/v1/flow/capabilities",
            "/mcp",
            "/captcha_ws",
        ):
            self.assertIn(expected, paths)

    def test_backward_compatible_reexports_present_on_routes(self):
        for symbol in (
            "OpenAIImageGenerationRequest",
            "_execute_openai_images_request",
            "create_image_generation",
            "create_image_edit",
            "FlowVideoEditRequest",
            "AudioSpeechRequest",
            "OpenAIVideoRemixRequest",
            "shutdown_active_video_jobs",
            "_ACTIVE_VIDEO_JOBS",
            "_ACTIVE_VIDEO_JOB_META",
            "_GENERATION_RESULTS_CACHE",
            "create_openai_video",
            "get_openai_video_content",
            "predict_imagen",
            "get_flow_capabilities",
            "_dispatch_mcp_tool",
            "flow_segment_image",
            "flow_crop_image",
            "flow_edit_video",
            "create_audio_speech",
            "upload_media_ref",
            "head_media_ref",
            "get_usage_summary",
            "FlowCropRequest",
        ):
            self.assertTrue(
                hasattr(routes, symbol),
                f"Expected routes.{symbol} re-export to exist",
            )


if __name__ == "__main__":
    unittest.main()
