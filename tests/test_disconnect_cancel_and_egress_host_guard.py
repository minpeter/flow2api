import asyncio
import contextvars
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI, HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware

from src.api import routes
from src.main import SecurityAndCacheHeadersMiddleware, app as flow2api_app
from src.services.egress_failover import (
    EgressFailoverManager,
    _is_hard_tunnel_failure,
    _is_proxy_host_unreachable_error,
)
from src.services.generation_handler import (
    _ACTIVE_PROMPT_TOKENS,
    _ACTIVE_RESPONSE_MODEL,
    GenerationHandler,
)
from src.services.generation_queue import GenerationQueueManager


class FakeDisconnectRequest:
    def __init__(self, headers=None):
        self.headers = headers or {}
        self.disconnected = False

    async def is_disconnected(self) -> bool:
        return self.disconnected


class TestNonStreamDisconnectCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_non_stream_disconnect_cancels_queued_request_and_frees_queue(self):
        queue = GenerationQueueManager(
            image_concurrency=1,
            video_concurrency=1,
            max_depth=8,
            wait_timeout_seconds=30.0,
        )
        # Hold the single image slot so incoming requests queue up.
        blocker = queue.reserve("image", request_id="blocker")
        await blocker.wait()

        logged_rows = []

        async def fake_add_log(log):
            logged_rows.append(log)
            return len(logged_rows)

        db = SimpleNamespace(
            add_request_log=AsyncMock(side_effect=fake_add_log),
            update_request_log=AsyncMock(),
        )
        tm = SimpleNamespace(
            is_at_valid=AsyncMock(return_value=True),
            ensure_valid_token=AsyncMock(),
            ensure_at_valid=AsyncMock(return_value=True),
            ensure_project_exists=AsyncMock(return_value="p1"),
            get_token=AsyncMock(),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            persist_rotated_cookies=AsyncMock(),
        )
        lb = SimpleNamespace(
            count_eligible_tokens=AsyncMock(return_value=1),
            check_pre_queue_fast_fail=AsyncMock(return_value=(None, 0)),
            select_token=AsyncMock(),
            release_pending=AsyncMock(),
            release_probe_lease=MagicMock(),
        )
        handler = GenerationHandler(
            flow_client=SimpleNamespace(),
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=SimpleNamespace(),
            proxy_manager=SimpleNamespace(),
            generation_queue=queue,
        )

        req = FakeDisconnectRequest()

        async def trigger_disconnect():
            await asyncio.sleep(0.05)
            req.disconnected = True

        with patch.object(routes, "generation_handler", handler), patch.object(
            routes, "NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS", 0.02
        ):
            disc_task = asyncio.create_task(trigger_disconnect())
            try:
                with self.assertRaises(HTTPException) as ctx:
                    await routes._collect_non_stream_result(
                        "gemini-3.1-flash-image-landscape",
                        "sunset over ocean",
                        [],
                        raw_request=req,
                    )
                self.assertEqual(ctx.exception.status_code, 499)
            finally:
                await disc_task
                blocker.release()

        status = queue.get_status()["image"]
        self.assertEqual(status["queued"], 0)
        self.assertEqual(status["active"], 0)
        self.assertEqual(status["total_cancelled"], 1)
        self.assertEqual(lb.select_token.await_count, 0)
        self.assertTrue(
            any(getattr(row, "status_code", None) == 499 for row in logged_rows),
            f"Expected 499 request log, got: {logged_rows}",
        )

    async def test_non_stream_disconnect_cancels_in_flight_generation_and_releases_slot(self):
        queue = GenerationQueueManager(
            image_concurrency=1,
            video_concurrency=1,
            max_depth=8,
            wait_timeout_seconds=30.0,
        )
        started = asyncio.Event()
        cancelled_inside = asyncio.Event()
        logged_rows = []

        async def fake_add_log(log):
            logged_rows.append(log)
            return len(logged_rows)

        db = SimpleNamespace(
            add_request_log=AsyncMock(side_effect=fake_add_log),
            update_request_log=AsyncMock(),
        )
        handler = GenerationHandler(
            flow_client=SimpleNamespace(),
            token_manager=SimpleNamespace(),
            load_balancer=SimpleNamespace(
                count_eligible_tokens=AsyncMock(return_value=1),
                check_pre_queue_fast_fail=AsyncMock(return_value=(None, 0)),
            ),
            db=db,
            concurrency_manager=SimpleNamespace(),
            proxy_manager=SimpleNamespace(),
            generation_queue=queue,
        )

        async def slow_attempts(**kwargs):
            started.set()
            try:
                await asyncio.sleep(10.0)
                yield json.dumps({"choices": [{"message": {"content": "ok"}}]})
            except asyncio.CancelledError:
                cancelled_inside.set()
                raise

        handler._run_generation_attempts = slow_attempts

        req = FakeDisconnectRequest()

        async def disconnect_after_start():
            await started.wait()
            req.disconnected = True

        with patch.object(routes, "generation_handler", handler), patch.object(
            routes, "NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS", 0.02
        ):
            disc_task = asyncio.create_task(disconnect_after_start())
            try:
                with self.assertRaises(HTTPException) as ctx:
                    await routes._collect_non_stream_result(
                        "gemini-3.1-flash-image-landscape",
                        "mountain sunrise",
                        [],
                        raw_request=req,
                    )
                self.assertEqual(ctx.exception.status_code, 499)
            finally:
                await disc_task

        self.assertTrue(cancelled_inside.is_set())
        status = queue.get_status()["image"]
        self.assertEqual(status["active"], 0)
        self.assertEqual(status["queued"], 0)
        self.assertTrue(
            any(getattr(row, "status_code", None) == 499 for row in logged_rows),
            f"Expected 499 request log, got: {logged_rows}",
        )

    async def test_idempotent_non_stream_request_ignores_disconnect_for_replay(self):
        fake_handler = SimpleNamespace()

        async def fake_gen(**kwargs):
            await asyncio.sleep(0.05)
            yield json.dumps({"choices": [{"message": {"content": "done"}}]})

        fake_handler.handle_generation = fake_gen
        req = FakeDisconnectRequest(headers={"Idempotency-Key": "idem-123"})
        req.disconnected = True

        with patch.object(routes, "generation_handler", fake_handler), patch.object(
            routes, "NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS", 0.01
        ):
            out = await routes._collect_non_stream_result(
                "gemini-3.1-flash-image-landscape",
                "keep running for idempotency",
                [],
                raw_request=req,
            )
        self.assertIn("done", out)

    async def test_non_stream_happy_path_preserves_contextvars_on_reset(self):
        """Regression test: real GenerationHandler.handle_generation() sets and resets
        _ACTIVE_RESPONSE_MODEL / _ACTIVE_PROMPT_TOKENS ContextVars around yield.
        Running __anext__() in separate Tasks breaks ContextVar.reset() with ValueError.
        """
        queue = GenerationQueueManager(
            image_concurrency=1,
            video_concurrency=1,
            max_depth=8,
            wait_timeout_seconds=30.0,
        )
        db = SimpleNamespace(
            add_request_log=AsyncMock(return_value=1),
            update_request_log=AsyncMock(),
        )
        handler = GenerationHandler(
            flow_client=SimpleNamespace(),
            token_manager=SimpleNamespace(),
            load_balancer=SimpleNamespace(
                count_eligible_tokens=AsyncMock(return_value=1),
                check_pre_queue_fast_fail=AsyncMock(return_value=(None, 0)),
            ),
            db=db,
            concurrency_manager=SimpleNamespace(),
            proxy_manager=SimpleNamespace(),
            generation_queue=queue,
        )

        observed_models = []

        async def fast_attempts(**kwargs):
            observed_models.append(_ACTIVE_RESPONSE_MODEL.get())
            await asyncio.sleep(0.05)
            yield json.dumps(
                {
                    "id": "chatcmpl-ctx",
                    "choices": [{"message": {"content": "![Generated Image](https://example.com/ok.png)"}}],
                    "usage": {"prompt_tokens": _ACTIVE_PROMPT_TOKENS.get(), "completion_tokens": 1, "total_tokens": 2},
                }
            )

        handler._run_generation_attempts = fast_attempts
        req = FakeDisconnectRequest()

        with patch.object(routes, "generation_handler", handler), patch.object(
            routes, "NON_STREAM_DISCONNECT_CHECK_INTERVAL_SECONDS", 0.01
        ):
            out = await routes._collect_non_stream_result(
                "gemini-3.1-flash-image-landscape",
                "a glowing lantern",
                [],
                requested_model="nano-banana-3",
                raw_request=req,
            )

        self.assertIn("ok.png", out)
        self.assertEqual(observed_models, ["nano-banana-3"])
        self.assertEqual(_ACTIVE_RESPONSE_MODEL.get(), "flow2api")
        status = queue.get_status()["image"]
        self.assertEqual(status["active"], 0)
        self.assertEqual(status["total_completed"], 1)

    async def test_iter_with_keepalive_preserves_contextvars_across_yields_and_close(self):
        cv = contextvars.ContextVar("test_keepalive_cv", default="unset")
        reset_ok = False

        async def multi_yield_gen():
            nonlocal reset_ok
            tok = cv.set("active")
            try:
                await asyncio.sleep(0.03)
                yield f"chunk-1:{cv.get()}"
                await asyncio.sleep(0.03)
                yield f"chunk-2:{cv.get()}"
            finally:
                cv.reset(tok)
                reset_ok = True

        req = FakeDisconnectRequest()
        items = []
        async for is_keepalive, payload in routes._iter_with_keepalive(
            multi_yield_gen(), raw_request=req, keepalive_interval=0.015
        ):
            if not is_keepalive:
                items.append(payload)

        self.assertEqual(items, ["chunk-1:active", "chunk-2:active"])
        self.assertTrue(reset_ok)
        self.assertEqual(cv.get(), "unset")

    async def test_app_has_no_base_http_middleware_and_preserves_security_headers(self):
        for mw in flow2api_app.user_middleware:
            cls = mw.cls
            self.assertFalse(
                isinstance(cls, type) and issubclass(cls, BaseHTTPMiddleware),
                f"BaseHTTPMiddleware breaks Request.is_disconnected(): found {cls}",
            )

        # Verify pure ASGI SecurityAndCacheHeadersMiddleware sets expected headers.
        async def ok_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        wrapped = SecurityAndCacheHeadersMiddleware(ok_app)

        async def run_asgi(path: str):
            sent = []

            async def send(msg):
                sent.append(msg)

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            await wrapped({"type": "http", "path": path}, receive, send)
            start = next(m for m in sent if m["type"] == "http.response.start")
            return {k.lower(): v for k, v in start["headers"]}

        root_headers = await run_asgi("/v1/models")
        self.assertEqual(root_headers.get(b"x-content-type-options"), b"nosniff")
        self.assertNotIn(b"cache-control", root_headers)

        tmp_headers = await run_asgi("/tmp/sample.png")
        self.assertEqual(tmp_headers.get(b"x-content-type-options"), b"nosniff")
        self.assertEqual(
            tmp_headers.get(b"cache-control"), b"public, max-age=31536000, immutable"
        )


class TestEgressFailoverProxyHostGuard(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_host_dns_blip_does_not_rotate_same_host_sticky_slot_or_trip_breaker(
        self,
    ):
        dns_err = (
            "Failed to perform, curl: (5) Could not resolve proxy: "
            "egress.minpeter.internal."
        )
        self.assertTrue(_is_proxy_host_unreachable_error(dns_err))
        self.assertFalse(_is_hard_tunnel_failure(dns_err))
        self.assertFalse(
            _is_hard_tunnel_failure(
                "Failed to perform, curl: (7) Failed to connect to proxy"
            )
        )
        self.assertTrue(
            _is_hard_tunnel_failure(
                "Failed to perform, curl: (56) CONNECT tunnel failed, response 502"
            )
        )

        token = SimpleNamespace(
            id=4,
            email="craft@example.com",
            is_active=True,
            proxy_url="http://city=jp-tyo;sess=craft-b:x@egress.minpeter.internal:3128",
        )
        db = MagicMock()
        db.get_token = AsyncMock(return_value=token)
        db.get_all_tokens = AsyncMock(return_value=[token])
        db.update_token = AsyncMock()

        mgr = EgressFailoverManager(db=db, alert_notifier=MagicMock())
        mgr.probe_proxy = AsyncMock(return_value=(True, None))
        cfg = {
            "enabled": True,
            "failure_threshold": 3,
            "proxy_host": "egress.minpeter.internal:3128",
            "proxy_password": "x",
            "chains": {
                "craft@example.com": [
                    "city=jp-tyo;sess=craft-b",
                    "cc=jp;sess=craft-c",
                ]
            },
        }

        # Even across 3 consecutive DNS failures on the same gateway host,
        # never rotate to another username policy on the same host and never trip slot breaker.
        for _ in range(3):
            promoted = await mgr._handle_failure(
                token, cfg, dns_err, failed_proxy_url=token.proxy_url
            )
            self.assertIsNone(promoted)

        db.update_token.assert_not_awaited()
        mgr.probe_proxy.assert_not_awaited()
        self.assertFalse(mgr.is_slot_breaker_open("city=jp-tyo;sess=craft-b"))

    async def test_proxy_host_unreachable_still_promotes_alternate_proxy_host_at_threshold(
        self,
    ):
        dns_err = "Failed to perform, curl: (5) Could not resolve proxy: egress-a.internal"
        token = SimpleNamespace(
            id=4,
            email="craft@example.com",
            is_active=True,
            proxy_url="http://slot=jp1:x@egress-a.internal:3128",
        )
        db = MagicMock()
        db.get_token = AsyncMock(return_value=token)
        db.get_all_tokens = AsyncMock(return_value=[token])
        db.update_token = AsyncMock()

        mgr = EgressFailoverManager(db=db, alert_notifier=MagicMock())
        mgr.probe_proxy = AsyncMock(return_value=(True, None))
        cfg = {
            "enabled": True,
            "failure_threshold": 2,
            "proxy_host": "egress-a.internal:3128",
            "proxy_password": "x",
            "chains": {
                "craft@example.com": [
                    "slot=jp1",
                    "slot=jp2",
                    "http://slot=jp3:x@egress-b.internal:3128",
                ]
            },
        }

        # 1st failure waits for threshold
        self.assertIsNone(
            await mgr._handle_failure(
                token, cfg, dns_err, failed_proxy_url=token.proxy_url
            )
        )
        # 2nd failure skips same-host slot=jp2 and promotes alternate-host backup
        promoted = await mgr._handle_failure(
            token, cfg, dns_err, failed_proxy_url=token.proxy_url
        )
        self.assertEqual(promoted, "http://slot=jp3:x@egress-b.internal:3128")
        db.update_token.assert_awaited_once()
        self.assertFalse(mgr.is_slot_breaker_open("slot=jp1"))


if __name__ == "__main__":
    unittest.main()
