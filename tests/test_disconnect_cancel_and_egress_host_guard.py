import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from src.api import routes
from src.services.egress_failover import (
    EgressFailoverManager,
    _is_hard_tunnel_failure,
    _is_proxy_host_unreachable_error,
)
from src.services.generation_handler import GenerationHandler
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
