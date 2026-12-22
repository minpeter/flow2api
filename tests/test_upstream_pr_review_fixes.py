"""Regression tests for the 12 backported upstream PR review-fix commits.

Covers PRs #233, #235, #236, #237, #238, #239, #240, #241, #242, #243, #245, #247.
"""

import asyncio
import contextlib
import json
import os
import queue
import tempfile
import threading
import time
import types
import typing
import unittest
from http.cookiejar import Cookie, CookieJar
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from fastapi import HTTPException

from src.api import admin as admin_api
from src.api import routes
from src.core.auth import AuthManager
from src.core.config import config
from src.core.database import Database
from src.core.models import Project, Token
from src.core.quota_models import normalize_quota_model_family
from src.services import browser_captcha as bc
from src.services import generation_handler as gh
from src.services.browser_cookie_utils import (
    _is_secure_cookie_for_samesite_none,
    build_dbsc_cookie_digest,
    detect_dbsc_bound_session_cookies,
    parse_browser_cookie_payload,
)
from src.services.generation_handler import (
    GenerationHandler,
    _is_stale_uploaded_media_error,
    evict_uploaded_image_cache_for_project,
    evict_uploaded_image_cache_for_token,
)
from src.services.generation_queue import GenerationQueueManager
from src.services.load_balancer import LoadBalancer
from src.services.protocol_login import ProtocolLogin


def _make_token(token_id: int = 1, *, email: str = "", credits: int = 100) -> Token:
    return Token(
        id=token_id,
        st=f"st-{token_id}",
        at=f"at-{token_id}",
        email=email or f"user{token_id}@example.com",
        is_active=True,
        image_enabled=True,
        video_enabled=True,
        credits=credits,
        user_paygate_tier="PAYGATE_TIER_TWO",
        current_project_id=f"proj-{token_id}",
        current_project_name=f"Proj {token_id}",
    )


class TestPR233SameSiteNonePrecedence(unittest.TestCase):
    def test_type_hints_resolve_and_url_precedence_matches_playwright(self):
        hints = typing.get_type_hints(_is_secure_cookie_for_samesite_none)
        self.assertIn("cookie", hints)
        self.assertIs(hints["return"], bool)

        payload = json.dumps(
            [
                {
                    "name": "HTTPS_URL_SECURE_FALSE",
                    "value": "v1",
                    "url": "https://labs.google/",
                    "secure": False,
                    "sameSite": "None",
                },
                {
                    "name": "HTTP_URL_SECURE_TRUE",
                    "value": "v2",
                    "url": "http://labs.google/",
                    "secure": True,
                    "sameSite": "None",
                },
            ]
        )
        parsed = {c["name"]: c for c in parse_browser_cookie_payload(payload)}
        self.assertEqual(parsed["HTTPS_URL_SECURE_FALSE"]["sameSite"], "None")
        self.assertNotIn("sameSite", parsed["HTTP_URL_SECURE_TRUE"])


class TestPR235ViewportCappingAndXvfbExport(unittest.TestCase):
    def test_entrypoint_exports_xvfb_screen(self):
        script = (
            Path(__file__).resolve().parents[1] / "docker" / "entrypoint.headed.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('export XVFB_SCREEN="${XVFB_SCREEN_VALUE}"', script)

    def test_invalid_viewport_env_warns_and_falls_back_to_xvfb_and_clamps_avail_height(
        self,
    ):
        with patch.dict(
            os.environ,
            {
                "FLOW2API_BROWSER_MAX_VIEWPORT": "not-a-viewport",
                "XVFB_SCREEN": "1024x768x24",
            },
            clear=False,
        ), patch.object(bc.debug_logger, "log_warning") as warn_mock:
            bounds = bc.TokenBrowser._resolve_max_viewport_bounds()
        self.assertEqual(bounds, (1024, 768))
        warn_mock.assert_called_once()

        tb = bc.TokenBrowser.__new__(bc.TokenBrowser)
        tb.token_id = 1
        tb._profile_viewport = {"width": 120, "height": 20}
        tb._profile_user_agent = "Mozilla/5.0 Test"
        tb._profile_platform = "Win32"
        tb._profile_languages = ["en-US", "en"]
        tb._profile_device_scale_factor = 1
        tb._profile_hardware_concurrency = 4
        tb._profile_device_memory = 8
        tb._profile_webgl_vendor = "Intel"
        tb._profile_webgl_renderer = "Intel GPU"
        tb._profile_timezone = "UTC"
        patch_cfg = tb._build_browser_environment_patch_config()
        self.assertEqual(patch_cfg["screen"]["availHeight"], 0)


class TestPR236DbPoolTeardown(unittest.IsolatedAsyncioTestCase):
    async def test_drain_closed_loop_tx_items_and_worker_thread_close(self):
        closed_loop = asyncio.new_event_loop()
        live_loop = asyncio.get_running_loop()
        dead_fut = closed_loop.create_future()
        live_fut = live_loop.create_future()
        closed_loop.close()

        tx: queue.Queue = queue.Queue()
        tx.put_nowait((dead_fut, lambda: None))
        tx.put_nowait((live_fut, lambda: None))
        tx.put_nowait("SENTINEL")

        deferred = Database._drain_closed_loop_tx_items(tx)
        self.assertEqual(deferred, ["SENTINEL"])
        remaining = []
        while not tx.empty():
            remaining.append(tx.get_nowait())
        self.assertEqual(len(remaining), 1)
        self.assertIs(remaining[0][0], live_fut)

        # Verify _close_conn_sync_quietly closes raw_conn on the worker thread
        worker_close_thread = {}

        class _FakeRawConn:
            def close(self):
                worker_close_thread["ident"] = threading.get_ident()

        class _FakeAioConn:
            def __init__(self):
                self._tx = queue.Queue()
                self._connection = _FakeRawConn()
                self._running = True
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()

            def _run(self):
                while self._running or not self._tx.empty():
                    try:
                        item = self._tx.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if isinstance(item, tuple) and len(item) == 2:
                        _, fn = item
                        fn()

            def is_alive(self):
                return self._thread.is_alive()

            def _stop_running(self):
                self._running = False

            def join(self, timeout=None):
                self._thread.join(timeout=timeout)

        fake_conn = _FakeAioConn()
        caller_ident = threading.get_ident()
        Database._close_conn_sync_quietly(fake_conn)
        self.assertIn("ident", worker_close_thread)
        self.assertNotEqual(worker_close_thread["ident"], caller_ident)
        self.assertIsNone(fake_conn._connection)

    async def test_cross_loop_close_offloads_to_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(db_path=str(Path(tmp) / "cross.db"), pool_connections=True)

            def _init_on_other_thread():
                other_loop = asyncio.new_event_loop()
                try:
                    other_loop.run_until_complete(db.init_db())
                    other_loop.run_until_complete(db.get_all_tokens())
                finally:
                    other_loop.close()

            t = threading.Thread(target=_init_on_other_thread)
            t.start()
            t.join(timeout=10.0)

            with patch(
                "src.core.database.asyncio.to_thread", wraps=asyncio.to_thread
            ) as to_thread_spy:
                await db.close()
            to_thread_spy.assert_awaited()


class TestPR237ExpiredDbscTombstones(unittest.TestCase):
    def test_expired_dbsc_cookie_tombstones_are_ignored(self):
        past = int(time.time()) - 3600
        future = int(time.time()) + 3600
        expired_list = [
            {
                "name": "__Secure-1PSIDRTS",
                "value": "expired-val",
                "domain": ".google.com",
                "expires": past,
            },
            {
                "name": "__Secure-3PSIDRTS",
                "value": "expired-val-3",
                "domain": ".google.com",
                "expirationDate": past,
            },
        ]
        self.assertEqual(detect_dbsc_bound_session_cookies(json.dumps(expired_list)), [])
        self.assertEqual(build_dbsc_cookie_digest(json.dumps(expired_list)), "")

        mixed = [
            expired_list[0],
            {
                "name": "__Secure-3PSIDRTS",
                "value": "active-val-3",
                "domain": ".google.com",
                "expirationDate": future,
            },
        ]
        self.assertEqual(
            detect_dbsc_bound_session_cookies(json.dumps(mixed)),
            ["__Secure-3PSIDRTS"],
        )

        jar = CookieJar()
        jar.set_cookie(
            Cookie(
                version=0,
                name="__Secure-1PSIDRTS",
                value="tombstone",
                port=None,
                port_specified=False,
                domain=".google.com",
                domain_specified=True,
                domain_initial_dot=True,
                path="/",
                path_specified=True,
                secure=True,
                expires=0,
                discard=False,
                comment=None,
                comment_url=None,
                rest={},
            )
        )
        self.assertEqual(detect_dbsc_bound_session_cookies(jar), [])


class TestPR238ProbeLeaseOwnershipAndBuckets(unittest.IsolatedAsyncioTestCase):
    async def test_veo_and_omni_bucket_separation(self):
        self.assertEqual(
            normalize_quota_model_family("veo-3.1-quality-8s-landscape"), "veo-quality"
        )
        self.assertEqual(
            normalize_quota_model_family("veo-3.1-fast-8s-landscape"), "veo-fast"
        )
        self.assertEqual(
            normalize_quota_model_family("veo_3_1_t2v_fast_ultra"), "veo-fast-ultra"
        )
        self.assertEqual(
            normalize_quota_model_family("veo-3.1-lite-i2v-6s-landscape"), "veo-lite"
        )
        self.assertEqual(
            normalize_quota_model_family("veo-3.1-quality-extend-8s-landscape"),
            "veo-quality-extend",
        )
        self.assertEqual(
            normalize_quota_model_family("veo-3.1-fast-r2v-8s-landscape"),
            "veo-fast-r2v",
        )
        self.assertEqual(normalize_quota_model_family("omni-1.1-flash"), "omni-1.1")
        self.assertEqual(
            normalize_quota_model_family("omni-1.1-extend"), "omni-1.1-extend"
        )
        self.assertEqual(
            normalize_quota_model_family("macaron_cookie_t2v_fast"), "omni-1.2"
        )
        self.assertEqual(
            normalize_quota_model_family("omni-1.2-flash-extend-10s-landscape"),
            "omni-1.2-extend",
        )

    async def test_probe_lease_ownership_prevents_foreign_release_and_classifies_skip(
        self,
    ):
        tok = _make_token(1, credits=100)
        tm = types.SimpleNamespace(
            get_active_tokens=AsyncMock(return_value=[tok]),
            ensure_valid_token=AsyncMock(return_value=tok),
            needs_at_refresh=MagicMock(return_value=False),
        )
        lb = LoadBalancer(tm, concurrency_manager=None)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))
        lb.mark_quota_cooldown(1, "image", model="nano-banana-3", seconds=600)
        lb._quota_last_probe[(1, "image:nano-banana-3")] = time.monotonic() - 3600

        lease = {}
        selected = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            skip_quota_exhausted=True,
            allow_quota_probe=True,
            probe_lease_out=lease,
        )
        self.assertIsNotNone(selected)
        self.assertIsNotNone(lease.get("lease_token"))

        # Wrong token cannot release active probe lease
        lb.release_probe_lease(
            1, scope="image", model="nano-banana-3", lease_token="wrong-token"
        )
        self.assertTrue(lb.is_quota_probe_active(1, "image", model="nano-banana-3"))

        # Owner token releases it cleanly
        lb.release_probe_lease(
            1,
            scope="image",
            model="nano-banana-3",
            lease_token=lease["lease_token"],
            qkeys=lease["qkeys"],
        )
        self.assertFalse(lb.is_quota_probe_active(1, "image", model="nano-banana-3"))

        # Pre-upload cooldown skip distinguishes generic vs per-model cooldown
        handler = GenerationHandler.__new__(GenerationHandler)
        handler.load_balancer = lb
        lb._quota_cooldown.clear()
        tok.credits = 0
        lb.mark_quota_cooldown(1, "video", credits=0)
        with self.assertRaises(RuntimeError) as generic_ctx:
            handler._assert_token_not_in_quota_cooldown(
                tok, "video", model="veo-3.1-lite-i2v-6s-landscape", is_quota_probe=False
            )
        self.assertIn("PUBLIC_ERROR_USER_QUOTA_REACHED", str(generic_ctx.exception))

        # Probe request is allowed past pre-upload guard
        handler._assert_token_not_in_quota_cooldown(
            tok, "video", model="veo-3.1-lite-i2v-6s-landscape", is_quota_probe=True
        )

        lb._quota_cooldown.clear()
        lb.mark_quota_cooldown(1, "video", model="veo-3.1-lite-i2v-6s-landscape")
        with self.assertRaises(RuntimeError) as per_model_ctx:
            handler._assert_token_not_in_quota_cooldown(
                tok, "video", model="veo-3.1-lite-i2v-6s-landscape", is_quota_probe=False
            )
        self.assertIn(
            "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED", str(per_model_ctx.exception)
        )


class TestPR239UploadCacheHardening(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._orig_l1 = dict(gh._UPLOADED_IMAGE_CACHE)
        self._orig_inflight = dict(gh._UPLOADED_IMAGE_INFLIGHT)
        gh._UPLOADED_IMAGE_CACHE.clear()
        gh._UPLOADED_IMAGE_INFLIGHT.clear()

    async def asyncTearDown(self):
        gh._UPLOADED_IMAGE_CACHE.clear()
        gh._UPLOADED_IMAGE_CACHE.update(self._orig_l1)
        gh._UPLOADED_IMAGE_INFLIGHT.clear()
        gh._UPLOADED_IMAGE_INFLIGHT.update(self._orig_inflight)

    async def test_stale_media_detection_boundaries(self):
        self.assertFalse(_is_stale_uploaded_media_error(RuntimeError("code=[500] internal")))
        self.assertFalse(_is_stale_uploaded_media_error(RuntimeError("code=[503] unavailable")))
        self.assertTrue(_is_stale_uploaded_media_error(RuntimeError("code=[5] NOT_FOUND")))
        self.assertTrue(
            _is_stale_uploaded_media_error(
                RuntimeError("media 12401234 not_found in project")
            )
        )
        self.assertFalse(
            _is_stale_uploaded_media_error(RuntimeError("HTTP 401 media not_found"))
        )

    async def test_singleflight_owner_cancel_does_not_poison_waiter(self):
        tok = _make_token(5)
        owner_started = asyncio.Event()
        calls = 0

        async def _fake_upload(at, img, ar, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                owner_started.set()
                await asyncio.sleep(10)
            return f"media-ok-{calls}"

        handler = GenerationHandler.__new__(GenerationHandler)
        handler.db = None
        handler.token_manager = types.SimpleNamespace(persist_rotated_cookies=AsyncMock())
        handler.flow_client = types.SimpleNamespace(upload_image=AsyncMock(side_effect=_fake_upload))

        owner = asyncio.create_task(
            handler._upload_image_cached(
                token=tok,
                project_id="proj-sf",
                image_bytes=b"same-bytes",
                aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            )
        )
        await owner_started.wait()
        waiter = asyncio.create_task(
            handler._upload_image_cached(
                token=tok,
                project_id="proj-sf",
                image_bytes=b"same-bytes",
                aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            )
        )
        await asyncio.sleep(0.02)
        owner.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await owner
        media_id, cache_hit = await asyncio.wait_for(waiter, timeout=2.0)
        self.assertEqual(media_id, "media-ok-2")
        self.assertFalse(cache_hit)
        self.assertEqual(len(gh._UPLOADED_IMAGE_INFLIGHT), 0)

    async def test_db_delete_token_and_project_evict_l1_upload_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(db_path=str(Path(tmp) / "evict.db"))
            await db.init_db()
            try:
                t1 = await db.add_token(Token(st="st-1", email="t1@example.com"))
                t2 = await db.add_token(Token(st="st-2", email="t2@example.com"))
                await db.add_project(Project(project_id="p1", token_id=t1, project_name="P1"))
                await db.add_project(Project(project_id="p2", token_id=t2, project_name="P2"))
                gh._UPLOADED_IMAGE_CACHE[(t1, "p1", "sha1")] = ("m1", time.time())
                gh._UPLOADED_IMAGE_CACHE[(t2, "p2", "sha2")] = ("m2", time.time())

                await db.delete_project("p1")
                self.assertNotIn((t1, "p1", "sha1"), gh._UPLOADED_IMAGE_CACHE)
                self.assertIn((t2, "p2", "sha2"), gh._UPLOADED_IMAGE_CACHE)

                await db.delete_token(t2)
                self.assertNotIn((t2, "p2", "sha2"), gh._UPLOADED_IMAGE_CACHE)
            finally:
                await db.close()


class TestPR240AndPR241Asgi23DisconnectAndDrain(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_env_precedence_and_nullable_drain_defaults(self):
        with patch.dict(
            os.environ,
            {
                "FLOW2API_DISCONNECT_CHECK_SECONDS": "0.25",
                "FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS": "0.75",
            },
            clear=False,
        ):
            self.assertEqual(routes._get_disconnect_check_interval(), 0.25)

        with patch.dict(
            os.environ,
            {
                "FLOW2API_DISCONNECT_CHECK_SECONDS": "",
                "FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS": "0.75",
            },
            clear=False,
        ):
            self.assertEqual(routes._get_disconnect_check_interval(), 0.75)

        req_model = admin_api.DrainModeRequest(
            enabled=True,
            retry_after_seconds=None,
            max_duration_seconds=None,
        )
        self.assertIsNone(req_model.retry_after_seconds)
        gqm = GenerationQueueManager()
        status = gqm.set_draining(
            True,
            reason="maintenance",
            retry_after_seconds=None,
            max_duration_seconds=None,
        )
        self.assertTrue(status["enabled"])
        self.assertEqual(status["retry_after_seconds"], 5)

    async def test_asgi_2_3_disconnect_shields_stream_close_and_handler_cleanup(self):
        """Real Starlette spec_version='2.3' disconnect with _TrackedStreamingResponse + _iter_with_keepalive."""
        started = asyncio.Event()
        release_completed = asyncio.Event()
        log_499_completed = asyncio.Event()
        cookie_persist_completed = asyncio.Event()
        drain_released = asyncio.Event()

        tok = _make_token(21)

        async def slow_update_log(*args, **kwargs):
            await asyncio.sleep(0.02)
            if kwargs.get("status_code") == 499:
                log_499_completed.set()

        async def slow_release_pending(*args, **kwargs):
            await asyncio.sleep(0.02)
            release_completed.set()

        async def slow_persist_cookies(*args, **kwargs):
            await asyncio.sleep(0.02)
            cookie_persist_completed.set()

        db = types.SimpleNamespace(
            add_request_log=AsyncMock(return_value=99),
            update_request_log=AsyncMock(side_effect=slow_update_log),
        )
        tm = types.SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=tok),
            ensure_project_exists=AsyncMock(return_value="proj-21"),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            persist_rotated_cookies=AsyncMock(side_effect=slow_persist_cookies),
        )
        lb = types.SimpleNamespace(
            select_token=AsyncMock(return_value=tok),
            release_pending=AsyncMock(side_effect=slow_release_pending),
            clear_quota_cooldown=MagicMock(),
        )
        fc = types.SimpleNamespace(
            clear_request_fingerprint=MagicMock(),
            prefill_remote_browser_pool=AsyncMock(),
        )
        gqm = GenerationQueueManager(image_concurrency=2)
        handler = GenerationHandler(
            flow_client=fc,
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
            generation_queue=gqm,
        )

        async def slow_img(*args, **kwargs):
            started.set()
            await asyncio.sleep(10.0)
            yield handler._create_stream_chunk("never", finish_reason="stop")

        handler._handle_image_generation = slow_img

        disconnect_event = asyncio.Event()

        async def receive():
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        sent = []

        async def send(msg):
            sent.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [],
        }

        async def _release_slot_cm():
            async with gqm.track_direct_request("image"):
                try:
                    yield
                finally:
                    drain_released.set()

        stack = contextlib.AsyncExitStack()
        await stack.enter_async_context(contextlib.asynccontextmanager(_release_slot_cm)())
        self.assertEqual(gqm.get_drain_status()["in_flight_total"], 1)

        with patch.object(routes, "generation_handler", handler):
            raw_req = types.SimpleNamespace(
                is_disconnected=AsyncMock(return_value=False)
            )
            normalized = routes.NormalizedGenerationRequest(
                model="gemini-3.1-flash-image-landscape",
                prompt="asgi 2.3 disconnect",
                images=[],
            )
            sse_gen = routes._iterate_openai_stream(normalized, raw_request=raw_req)
            response = routes._TrackedStreamingResponse(
                sse_gen,
                stack,
                media_type="text/event-stream",
            )

            asgi_task = asyncio.create_task(response(scope, receive, send))
            await asyncio.wait_for(started.wait(), timeout=5.0)
            disconnect_event.set()
            await asyncio.wait_for(asgi_task, timeout=5.0)

        self.assertTrue(release_completed.is_set())
        self.assertTrue(log_499_completed.is_set())
        self.assertTrue(cookie_persist_completed.is_set())
        self.assertTrue(drain_released.is_set())
        self.assertEqual(gqm.get_drain_status()["in_flight_total"], 0)

    async def test_terminal_success_chunk_disconnect_logs_200_not_499(self):
        tok = _make_token(22)
        updates = []
        db = types.SimpleNamespace(
            add_request_log=AsyncMock(return_value=101),
            update_request_log=AsyncMock(side_effect=lambda *a, **kw: updates.append(kw)),
        )
        tm = types.SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=tok),
            ensure_project_exists=AsyncMock(return_value="proj-22"),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            persist_rotated_cookies=AsyncMock(),
        )
        lb = types.SimpleNamespace(
            select_token=AsyncMock(return_value=tok),
            release_pending=AsyncMock(),
            clear_quota_cooldown=MagicMock(),
        )
        fc = types.SimpleNamespace(
            clear_request_fingerprint=MagicMock(),
            prefill_remote_browser_pool=AsyncMock(),
        )
        handler = GenerationHandler(
            flow_client=fc,
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
        )

        async def fast_success(*args, generation_result=None, **kwargs):
            handler._mark_generation_succeeded(generation_result)
            yield handler._create_stream_chunk("done-image", finish_reason="stop")

        handler._handle_image_generation = fast_success

        gen = handler.handle_generation(
            "gemini-3.1-flash-image-landscape", "done", stream=True
        )
        first_chunk = None
        async for chunk in gen:
            first_chunk = chunk
            if '"finish_reason": "stop"' in chunk:
                break
        await gen.aclose()

        self.assertIsNotNone(first_chunk)
        status_codes = [kw.get("status_code") for kw in updates if "status_code" in kw]
        self.assertIn(200, status_codes)
        self.assertNotIn(499, status_codes)


class TestPR242VideoPollContentPolicyHttp400(unittest.IsolatedAsyncioTestCase):
    async def test_video_poll_content_policy_maps_to_400_without_token_error(self):
        tok = _make_token(31)
        db = types.SimpleNamespace(
            add_request_log=AsyncMock(return_value=201),
            update_request_log=AsyncMock(),
            update_task=AsyncMock(),
        )
        tm = types.SimpleNamespace(
            db=db,
            ensure_valid_token=AsyncMock(return_value=tok),
            ensure_project_exists=AsyncMock(return_value="proj-31"),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            persist_rotated_cookies=AsyncMock(),
        )
        lb = types.SimpleNamespace(
            select_token=AsyncMock(return_value=tok),
            release_pending=AsyncMock(),
            clear_quota_cooldown=MagicMock(),
        )
        failed_op = {
            "status": "MEDIA_GENERATION_STATUS_FAILED",
            "operation": {
                "name": "op-policy-1",
                "error": {
                    "code": "PUBLIC_ERROR_UNSAFE_GENERATION",
                    "message": "PUBLIC_ERROR_UNSAFE_GENERATION: blocked by safety policy",
                },
            },
        }
        fc = types.SimpleNamespace(
            clear_request_fingerprint=MagicMock(),
            prefill_remote_browser_pool=AsyncMock(),
            check_video_status=AsyncMock(return_value={"operations": [failed_op]}),
        )
        handler = GenerationHandler(
            flow_client=fc,
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
        )

        async def _fake_vid(
            token_arg, project_id, model_config, prompt, images, stream,
            *, generation_result=None, response_state=None, request_log_state=None, **kwargs
        ):
            async for chunk in handler._poll_video_result(
                token_arg,
                project_id,
                [{"operation": {"name": "op-policy-1"}}],
                stream,
                generation_result=generation_result,
                response_state=response_state,
                request_log_state=request_log_state,
            ):
                yield chunk

        handler._handle_video_generation = _fake_vid

        with patch.object(gh.asyncio, "sleep", AsyncMock()):
            chunks = [
                c
                async for c in handler.handle_generation(
                    model="veo_3_1_t2v_lite_portrait",
                    prompt="unsafe video",
                    stream=False,
                )
            ]

        payload = json.loads(chunks[-1])
        self.assertEqual(payload["error"]["status_code"], 400)
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertEqual(payload["error"]["code"], "content_policy_violation")
        self.assertNotIn("请重试", payload["error"]["message"])
        tm.record_error.assert_not_awaited()


class TestPR243RotateCookiesTransientErrors(unittest.TestCase):
    def test_bare_timeout_connection_and_narrowed_eof_markers(self):
        self.assertTrue(ProtocolLogin._is_transient_rotate_error(TimeoutError()))
        self.assertTrue(ProtocolLogin._is_transient_rotate_error(ConnectionError()))
        self.assertTrue(ProtocolLogin._is_transient_rotate_error(asyncio.TimeoutError()))
        self.assertFalse(
            ProtocolLogin._is_transient_rotate_error(
                RuntimeError("JSON parse error: unexpected token before eof")
            )
        )
        self.assertTrue(
            ProtocolLogin._is_transient_rotate_error(
                RuntimeError("SSL_ERROR_EOF while reading")
            )
        )
        self.assertTrue(
            ProtocolLogin._is_transient_rotate_error(
                RuntimeError("EOF occurred in violation of protocol")
            )
        )
        self.assertTrue(
            ProtocolLogin._is_transient_rotate_error(
                RuntimeError("curl: (35) unexpected EOF while reading")
            )
        )


class TestPR245ImageUriErrorSanitization(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_ipv6_and_non_http_schemes_return_400_redacted(self):
        uri = "https://alice:super-secret@[invalid-ipv6/foo?token=topsecret#frag"
        self.assertEqual(
            routes._format_untrusted_uri_for_error(uri),
            "https://[invalid-ipv6/foo?<redacted>",
        )
        with patch.object(routes, "retrieve_image_data", AsyncMock(return_value=None)):
            with self.assertRaises(HTTPException) as ctx:
                await routes._load_image_bytes_from_uri(uri)
        self.assertEqual(ctx.exception.status_code, 400)
        detail = str(ctx.exception.detail)
        self.assertNotIn("alice", detail)
        self.assertNotIn("super-secret", detail)
        self.assertNotIn("topsecret", detail)
        self.assertNotIn("#frag", detail)

        ftp_uri = "ftp://alice:secret@example.com/file?token=secret#frag"
        with self.assertRaises(HTTPException) as ftp_ctx:
            await routes._load_image_bytes_from_uri(ftp_uri)
        self.assertEqual(ftp_ctx.exception.status_code, 400)
        ftp_detail = str(ftp_ctx.exception.detail)
        self.assertIn("ftp://example.com/file?<redacted>", ftp_detail)
        self.assertNotIn("alice", ftp_detail)
        self.assertNotIn("secret", ftp_detail)


class TestPR247AuthManagerEmptyCredentials(unittest.TestCase):
    def test_verify_admin_rejects_empty_provided_or_expected_credentials(self):
        cfg_cls = type(config)
        with patch.object(
            cfg_cls, "admin_username", new_callable=PropertyMock, return_value="admin"
        ), patch.object(
            cfg_cls, "admin_password", new_callable=PropertyMock, return_value="secret"
        ):
            self.assertTrue(AuthManager.verify_admin("admin", "secret"))
            self.assertFalse(AuthManager.verify_admin("", "secret"))
            self.assertFalse(AuthManager.verify_admin("admin", ""))
            self.assertFalse(AuthManager.verify_admin(None, "secret"))

        with patch.object(
            cfg_cls, "admin_username", new_callable=PropertyMock, return_value=""
        ), patch.object(
            cfg_cls, "admin_password", new_callable=PropertyMock, return_value=""
        ):
            self.assertFalse(AuthManager.verify_admin("", ""))
            self.assertFalse(AuthManager.verify_admin("admin", "secret"))


if __name__ == "__main__":
    unittest.main()
