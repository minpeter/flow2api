"""Comprehensive unit tests for generation FIFO queue, captcha queue fairness,
pre-submission proxy/captcha failover, soft upload-cache affinity, and /api/queue/status."""

import asyncio
import hashlib
import json
import os
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

with patch.dict(
    os.environ, {"DOCKER_CONTAINER": "1", "ALLOW_DOCKER_HEADED_CAPTCHA": "false"}
):
    from src.services.browser_captcha import (
        BrowserCaptchaQueueTimeout,
        BrowserCaptchaService,
        resolve_captcha_queue_wait_seconds,
    )

from src.api import admin as admin_api
from src.api import routes as api_routes
from src.core.account_tiers import PAYGATE_TIER_TWO
from src.services import generation_handler as gh
from src.services.concurrency_manager import ConcurrencyManager
from src.services.generation_handler import (
    MAX_TRANSPORT_FAILOVER_ATTEMPTS,
    NON_TOKEN_FAULT_MARKERS,
    GenerationHandler,
)
from src.services.generation_queue import (
    GenerationQueueFullError,
    GenerationQueueManager,
    GenerationQueueTimeoutError,
)
from src.services.load_balancer import LoadBalancer


def _make_token(token_id: int, *, project_id: str = "proj-1", credits: int = 100):
    return types.SimpleNamespace(
        id=token_id,
        email=f"user{token_id}@example.com",
        at=f"at-{token_id}",
        st=f"st-{token_id}",
        user_paygate_tier=PAYGATE_TIER_TWO,
        image_enabled=True,
        video_enabled=True,
        image_concurrency=-1,
        video_concurrency=-1,
        credits=credits,
        current_project_id=project_id,
        google_cookies="OSID=dummy",
    )


class GenerationQueueManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_strict_fifo_ordering_and_max_concurrency(self):
        mgr = GenerationQueueManager(
            image_concurrency=1, video_concurrency=1, max_depth=10, wait_timeout_seconds=5.0
        )
        admission_order = []
        queued_events = []
        active_peak = 0
        current_active = 0
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        async def worker(idx: int):
            nonlocal active_peak, current_active

            async def on_queued(pos: int, active: int, max_conc: int):
                queued_events.append((idx, pos, active, max_conc))

            async with mgr.acquire("image", request_id=f"req-{idx}", on_queued=on_queued) as lease:
                current_active += 1
                active_peak = max(active_peak, current_active)
                admission_order.append((idx, lease.initial_position, lease.lane))
                if idx == 0:
                    first_entered.set()
                    await release_first.wait()
                else:
                    await asyncio.sleep(0.01)
                current_active -= 1

        t0 = asyncio.create_task(worker(0))
        await first_entered.wait()

        # Enqueue 1, 2, 3 sequentially so arrival order is strictly deterministic.
        tasks = []
        for idx in (1, 2, 3):
            tasks.append(asyncio.create_task(worker(idx)))
            await asyncio.sleep(0)

        status_mid = mgr.get_status()["image"]
        self.assertEqual(status_mid["active"], 1)
        self.assertEqual(status_mid["queued"], 3)

        release_first.set()
        await asyncio.gather(t0, *tasks)

        self.assertEqual(active_peak, 1)
        self.assertEqual([item[0] for item in admission_order], [0, 1, 2, 3])
        self.assertEqual(admission_order[0][1], 0)
        self.assertEqual([item[1] for item in admission_order[1:]], [1, 2, 3])
        self.assertEqual(queued_events, [(1, 1, 1, 1), (2, 2, 1, 1), (3, 3, 1, 1)])

        status_end = mgr.get_status()["image"]
        self.assertEqual(status_end["active"], 0)
        self.assertEqual(status_end["queued"], 0)
        self.assertEqual(status_end["total_admitted"], 4)
        self.assertEqual(status_end["total_completed"], 4)
        self.assertEqual(status_end["total_timeouts"], 0)
        self.assertEqual(status_end["total_rejected"], 0)
        self.assertEqual(status_end["total_cancelled"], 0)
        self.assertGreaterEqual(status_end["max_wait_ms"], status_end["avg_wait_ms"])

    async def test_video_lane_does_not_block_image_lane(self):
        mgr = GenerationQueueManager(image_concurrency=2, video_concurrency=1)
        video_entered = asyncio.Event()
        release_video = asyncio.Event()

        async def hold_video():
            async with mgr.acquire("video"):
                video_entered.set()
                await release_video.wait()

        v_task = asyncio.create_task(hold_video())
        await video_entered.wait()

        # Image lane must admit immediately with wait_ms == 0 even while video lane is full.
        async with mgr.acquire("image") as lease:
            self.assertEqual(lease.lane, "image")
            self.assertEqual(lease.initial_position, 0)
            self.assertEqual(lease.wait_ms, 0)
            status = mgr.get_status()
            self.assertEqual(status["video"]["active"], 1)
            self.assertEqual(status["image"]["active"], 1)

        release_video.set()
        await v_task
        self.assertEqual(mgr.get_status()["video"]["active"], 0)
        self.assertEqual(mgr.get_status()["image"]["active"], 0)

    async def test_queue_max_depth_rejection(self):
        mgr = GenerationQueueManager(
            image_concurrency=1, max_depth=1, wait_timeout_seconds=5.0
        )
        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with mgr.acquire("image"):
                entered.set()
                await release.wait()

        h = asyncio.create_task(holder())
        await entered.wait()

        waiter = asyncio.create_task(self._hold_briefly(mgr, "image"))
        await asyncio.sleep(0)

        with self.assertRaises(GenerationQueueFullError):
            async with mgr.acquire("image"):
                pass

        release.set()
        await asyncio.gather(h, waiter)
        status = mgr.get_status()["image"]
        self.assertEqual(status["total_rejected"], 1)
        self.assertEqual(status["active"], 0)
        self.assertEqual(status["queued"], 0)

    async def test_queue_wait_timeout(self):
        mgr = GenerationQueueManager(
            image_concurrency=1, max_depth=5, wait_timeout_seconds=0.05
        )
        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with mgr.acquire("image"):
                entered.set()
                await release.wait()

        h = asyncio.create_task(holder())
        await entered.wait()

        with self.assertRaises(GenerationQueueTimeoutError):
            async with mgr.acquire("image"):
                pass

        status_before_release = mgr.get_status()["image"]
        self.assertEqual(status_before_release["total_timeouts"], 1)
        self.assertEqual(status_before_release["queued"], 0)
        self.assertEqual(status_before_release["active"], 1)

        release.set()
        await h
        self.assertEqual(mgr.get_status()["image"]["active"], 0)

    async def test_cancellation_while_queued_and_on_handoff_has_zero_slot_leak(self):
        mgr = GenerationQueueManager(
            image_concurrency=1, max_depth=10, wait_timeout_seconds=5.0
        )
        # Hold the single slot directly so we can release and cancel t1 on the exact same tick.
        holder_ticket = mgr.reserve("image")
        await holder_ticket.wait()

        # Enqueue waiter1 (will be cancelled right after handoff) and waiter2 (must inherit slot)
        w1_admitted = False
        w2_admitted = asyncio.Event()

        async def w1():
            nonlocal w1_admitted
            async with mgr.acquire("image"):
                w1_admitted = True

        async def w2():
            async with mgr.acquire("image"):
                w2_admitted.set()

        t1 = asyncio.create_task(w1())
        await asyncio.sleep(0)
        t2 = asyncio.create_task(w2())
        await asyncio.sleep(0)

        # Enqueue w3 and cancel while still queued
        t3 = asyncio.create_task(self._hold_briefly(mgr, "image"))
        await asyncio.sleep(0)
        t3.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t3

        # Release holder and cancel t1 on the exact same tick so t1 gets granted then cancelled!
        holder_ticket.release()
        t1.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t1

        # Waiter 2 MUST still get the slot (no slot leak!)
        await asyncio.wait_for(w2_admitted.wait(), timeout=1.0)
        await t2

        self.assertFalse(w1_admitted)
        status = mgr.get_status()["image"]
        self.assertEqual(status["active"], 0)
        self.assertEqual(status["queued"], 0)
        self.assertEqual(status["total_cancelled"], 2)
        self.assertEqual(status["total_admitted"], 2)
        self.assertEqual(status["total_completed"], 2)

    async def test_concurrency_zero_disables_queueing_passthrough(self):
        mgr = GenerationQueueManager(
            image_concurrency=0, video_concurrency=0, max_depth=0
        )
        barrier = asyncio.Event()
        started = 0

        async def runner():
            nonlocal started
            async with mgr.acquire("image") as lease:
                self.assertEqual(lease.initial_position, 0)
                self.assertEqual(lease.wait_ms, 0)
                started += 1
                if started == 5:
                    barrier.set()
                await barrier.wait()

        await asyncio.gather(*(runner() for _ in range(5)))
        status = mgr.get_status()["image"]
        self.assertEqual(status["max_concurrency"], 0)
        self.assertEqual(status["active"], 0)
        self.assertEqual(status["total_admitted"], 5)
        self.assertEqual(status["total_completed"], 5)

    def test_env_configuration_and_clamping(self):
        with patch.dict(
            os.environ,
            {
                "FLOW2API_IMAGE_QUEUE_CONCURRENCY": "100",
                "FLOW2API_VIDEO_QUEUE_CONCURRENCY": "-5",
                "FLOW2API_QUEUE_MAX_DEPTH": "12",
                "FLOW2API_QUEUE_WAIT_TIMEOUT_SECONDS": "9999",
            },
            clear=False,
        ):
            mgr = GenerationQueueManager()
            st = mgr.get_status()
            self.assertEqual(st["image"]["max_concurrency"], 64)
            self.assertEqual(st["video"]["max_concurrency"], 0)
            self.assertEqual(st["image"]["max_depth"], 12)
            self.assertEqual(st["image"]["wait_timeout_seconds"], 3600.0)
            self.assertEqual(st["video"]["wait_timeout_seconds"], 3600.0)

    def test_per_lane_default_and_env_wait_timeouts(self):
        with patch.dict(os.environ, {}, clear=False):
            for key in (
                "FLOW2API_QUEUE_WAIT_TIMEOUT_SECONDS",
                "FLOW2API_IMAGE_QUEUE_WAIT_TIMEOUT_SECONDS",
                "FLOW2API_VIDEO_QUEUE_WAIT_TIMEOUT_SECONDS",
            ):
                os.environ.pop(key, None)
            mgr = GenerationQueueManager()
            st = mgr.get_status()
            self.assertEqual(st["image"]["wait_timeout_seconds"], 300.0)
            self.assertEqual(st["video"]["wait_timeout_seconds"], 1200.0)

        with patch.dict(
            os.environ,
            {
                "FLOW2API_QUEUE_WAIT_TIMEOUT_SECONDS": "450",
                "FLOW2API_VIDEO_QUEUE_WAIT_TIMEOUT_SECONDS": "1500",
            },
            clear=False,
        ):
            os.environ.pop("FLOW2API_IMAGE_QUEUE_WAIT_TIMEOUT_SECONDS", None)
            mgr = GenerationQueueManager()
            st = mgr.get_status()
            self.assertEqual(st["image"]["wait_timeout_seconds"], 450.0)
            self.assertEqual(st["video"]["wait_timeout_seconds"], 1500.0)

        mgr_kw = GenerationQueueManager(
            wait_timeout_seconds=60.0, video_wait_timeout_seconds=900.0
        )
        st_kw = mgr_kw.get_status()
        self.assertEqual(st_kw["image"]["wait_timeout_seconds"], 60.0)
        self.assertEqual(st_kw["video"]["wait_timeout_seconds"], 900.0)

    @staticmethod
    async def _hold_briefly(mgr: GenerationQueueManager, lane: str):
        async with mgr.acquire(lane):
            await asyncio.sleep(0.01)


class BrowserCaptchaQueueHardeningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = BrowserCaptchaService()
        self.service._check_available = lambda: None
        self.browser = types.SimpleNamespace(
            _runtime_generation=0,
            _shared_bound_token_id=None,
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            get_last_fingerprint=lambda: {"user_agent": "agent"},
            submit_flow_request=AsyncMock(return_value={"status": 200, "text": "{}"}),
            force_close_pending_browser=AsyncMock(),
            recycle_browser=AsyncMock(),
        )
        self.service._browsers[0] = self.browser

    async def asyncTearDown(self):
        await self.service.close()

    def test_configurable_queue_wait_seconds_default_180_and_clamping(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLOW2API_CAPTCHA_QUEUE_WAIT_SECONDS", None)
            self.assertEqual(BrowserCaptchaService.QUEUE_WAIT_SECONDS, 180.0)
            self.assertEqual(self.service._resolve_queue_wait_seconds(), 180.0)
            self.assertEqual(resolve_captcha_queue_wait_seconds(), 180.0)

        with patch.dict(os.environ, {"FLOW2API_CAPTCHA_QUEUE_WAIT_SECONDS": "240"}):
            self.assertEqual(self.service._resolve_queue_wait_seconds(), 240.0)

        with patch.dict(os.environ, {"FLOW2API_CAPTCHA_QUEUE_WAIT_SECONDS": "1"}):
            self.assertEqual(self.service._resolve_queue_wait_seconds(), 5.0)

        with patch.dict(os.environ, {"FLOW2API_CAPTCHA_QUEUE_WAIT_SECONDS": "9999"}):
            self.assertEqual(self.service._resolve_queue_wait_seconds(), 600.0)

        with patch.dict(os.environ, {"FLOW2API_CAPTCHA_QUEUE_WAIT_SECONDS": "not-a-num"}):
            self.assertEqual(self.service._resolve_queue_wait_seconds(), 180.0)

        stats = self.service.get_stats()
        self.assertEqual(stats["queue_wait_seconds"], 180.0)
        self.assertEqual(stats["waiting_requests"], 0)

    async def test_select_browser_id_enforces_strict_fifo_fairness(self):
        # Occupy the single browser slot
        slot0 = await self.service._select_browser_id("p0", token_id=1)
        self.assertEqual(slot0, 0)

        acquired_order = []

        async def waiter(idx: int):
            slot = await self.service._select_browser_id(
                f"p-{idx}", token_id=idx + 10, timeout_seconds=2.0
            )
            acquired_order.append(idx)
            await asyncio.sleep(0.01)
            await self.service._release_slot_reservation(slot)

        tasks = []
        for idx in range(5):
            tasks.append(asyncio.create_task(waiter(idx)))
            await asyncio.sleep(0)

        self.assertEqual(self.service.get_stats()["waiting_requests"], 5)

        await self.service._release_slot_reservation(slot0)
        await asyncio.gather(*tasks)

        self.assertEqual(acquired_order, [0, 1, 2, 3, 4])
        self.assertEqual(self.service.get_stats()["waiting_requests"], 0)

    async def test_head_timeout_and_cancellation_unblock_next_waiter_cleanly(self):
        slot0 = await self.service._select_browser_id("p0", token_id=1)

        # Head waiter times out quickly
        head_timeout = asyncio.create_task(
            self.service._select_browser_id("p1", token_id=2, timeout_seconds=0.03)
        )
        await asyncio.sleep(0)

        # Second waiter gets cancelled
        mid_cancel = asyncio.create_task(
            self.service._select_browser_id("p2", token_id=3, timeout_seconds=2.0)
        )
        await asyncio.sleep(0)

        # Third waiter stays alive and must win the slot once released
        tail_ok = asyncio.create_task(
            self.service._select_browser_id("p3", token_id=4, timeout_seconds=2.0)
        )
        await asyncio.sleep(0)
        self.assertEqual(self.service.get_stats()["waiting_requests"], 3)

        with self.assertRaises(BrowserCaptchaQueueTimeout):
            await head_timeout

        mid_cancel.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await mid_cancel

        self.assertEqual(self.service.get_stats()["waiting_requests"], 1)

        await self.service._release_slot_reservation(slot0)
        won_slot = await tail_ok
        self.assertEqual(won_slot, 0)
        await self.service._release_slot_reservation(won_slot)
        self.assertEqual(self.service.get_stats()["waiting_requests"], 0)


class GenerationHandlerResilienceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._orig_l1 = dict(gh._UPLOADED_IMAGE_CACHE)
        gh._UPLOADED_IMAGE_CACHE.clear()

    async def asyncTearDown(self):
        gh._UPLOADED_IMAGE_CACHE.clear()
        gh._UPLOADED_IMAGE_CACHE.update(self._orig_l1)

    def _build_handler(
        self,
        tokens,
        *,
        image_side_effect=None,
        generation_queue=None,
        egress_failover_manager=None,
        concurrency_manager=None,
    ):
        token_manager = MagicMock()
        token_manager.get_active_tokens = AsyncMock(return_value=tokens)
        token_manager.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
        token_manager.ensure_project_exists = AsyncMock(
            side_effect=lambda tid: f"proj-{tid}"
        )
        token_manager.needs_at_refresh = MagicMock(return_value=False)
        token_manager.record_error = AsyncMock()
        token_manager.record_usage = AsyncMock()
        token_manager.record_success = AsyncMock()
        token_manager.persist_rotated_cookies = AsyncMock()

        load_balancer = LoadBalancer(token_manager, concurrency_manager)
        load_balancer._check_extension_route = AsyncMock(return_value=(True, ""))

        flow_client = MagicMock()
        flow_client.prefill_remote_browser_pool = AsyncMock()
        flow_client.clear_request_fingerprint = Mock()

        handler = GenerationHandler(
            flow_client,
            token_manager,
            load_balancer,
            db=MagicMock(),
            concurrency_manager=concurrency_manager,
            proxy_manager=None,
            generation_queue=generation_queue,
        )
        handler.egress_failover_manager = egress_failover_manager
        handler._log_request = AsyncMock(return_value=42)
        handler._update_request_log_progress = AsyncMock()

        attempted = []

        async def fake_image(token, *args, generation_result=None, **kwargs):
            attempted.append(token.id)
            if image_side_effect is not None:
                await image_side_effect(token, len(attempted))
            handler._mark_generation_succeeded(generation_result)
            yield handler._create_completion_response("http://img.test/out.png", media_type="image")

        handler._handle_image_generation = fake_image
        return handler, attempted, token_manager

    async def test_proxy_503_triggers_egress_failover_and_switches_to_healthy_token(self):
        t1, t2 = _make_token(1), _make_token(2)
        egress_mgr = types.SimpleNamespace(record_proxy_failure=AsyncMock(return_value="slot-backup"))

        async def fail_token_1(token, _attempt):
            if token.id == 1:
                raise RuntimeError(
                    "Upload failed: curl: (56) CONNECT tunnel failed, response 503"
                )

        handler, attempted, token_manager = self._build_handler(
            [t1, t2],
            image_side_effect=fail_token_1,
            egress_failover_manager=egress_mgr,
        )

        with patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4), patch(
            "src.services.generation_handler.record_generation_result"
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    "nano-banana-3", "a sunset", stream=False
                )
            ]

        self.assertEqual(attempted, [1, 2])
        egress_mgr.record_proxy_failure.assert_awaited_once()
        self.assertEqual(egress_mgr.record_proxy_failure.await_args.args[0], 1)
        self.assertIn("response 503", egress_mgr.record_proxy_failure.await_args.args[1])
        token_manager.record_error.assert_not_awaited()
        token_manager.record_success.assert_awaited_once_with(2)

        final_payload = json.loads(chunks[-1])
        self.assertNotIn("error", final_payload)
        self.assertIn("http://img.test/out.png", json.dumps(final_payload))

        # Request log records 200 with failover trace
        log_args = handler._log_request.await_args.args
        self.assertEqual(log_args[4], 200)
        failovers = log_args[3]["performance"]["token_failovers"]
        self.assertEqual(len(failovers), 1)
        self.assertEqual(failovers[0]["token_id"], 1)
        self.assertEqual(failovers[0]["reason"], "proxy_transport")

    async def test_submission_uncertain_never_retries_or_fails_over(self):
        t1, t2 = _make_token(1), _make_token(2)
        egress_mgr = types.SimpleNamespace(record_proxy_failure=AsyncMock())

        async def fail_uncertain(token, _attempt):
            err = RuntimeError("curl: (56) CONNECT tunnel failed, response 503")
            err.submission_uncertain = True
            raise err

        handler, attempted, token_manager = self._build_handler(
            [t1, t2],
            image_side_effect=fail_uncertain,
            egress_failover_manager=egress_mgr,
        )

        with patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4), patch(
            "src.services.generation_handler.record_generation_result"
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    "nano-banana-3", "a sunset", stream=False
                )
            ]

        self.assertEqual(attempted, [1])
        final_payload = json.loads(chunks[-1])
        self.assertEqual(final_payload["error"]["status_code"], 500)
        token_manager.record_error.assert_not_awaited()
        egress_mgr.record_proxy_failure.assert_awaited_once()

    async def test_captcha_queue_timeout_retries_safely_without_token_error(self):
        self.assertIn("browser captcha queue wait timeout", NON_TOKEN_FAULT_MARKERS)
        t1 = _make_token(1)

        async def fail_first_with_captcha_timeout(_token, attempt_num):
            if attempt_num == 1:
                raise BrowserCaptchaQueueTimeout("Browser captcha queue wait timeout")

        handler, attempted, token_manager = self._build_handler(
            [t1], image_side_effect=fail_first_with_captcha_timeout
        )

        with patch.object(
            GenerationHandler, "_get_captcha_queue_retry_backoff", return_value=0.0
        ), patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                c
                async for c in handler.handle_generation(
                    "nano-banana-3", "a mountain", stream=False
                )
            ]

        self.assertEqual(attempted, [1, 1])
        token_manager.record_error.assert_not_awaited()
        token_manager.record_success.assert_awaited_once_with(1)
        self.assertNotIn("error", json.loads(chunks[-1]))

    async def test_queue_full_and_timeout_return_503_with_retry_after_and_zero_token_errors(
        self,
    ):
        t1 = _make_token(1)
        q = GenerationQueueManager(
            image_concurrency=1, max_depth=0, wait_timeout_seconds=0.05
        )
        handler, attempted, token_manager = self._build_handler([t1], generation_queue=q)

        # Occupy the single image slot
        entered = asyncio.Event()
        release = asyncio.Event()

        async def blocker():
            async with q.acquire("image"):
                entered.set()
                await release.wait()

        b_task = asyncio.create_task(blocker())
        await entered.wait()

        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                c
                async for c in handler.handle_generation(
                    "nano-banana-3", "overflow", stream=False
                )
            ]

        payload = json.loads(chunks[-1])
        self.assertEqual(payload["error"]["status_code"], 503)
        self.assertEqual(payload["error"]["retry_after"], 5)
        token_manager.record_error.assert_not_awaited()
        self.assertEqual(attempted, [])

        # Verify HTTP routes helper attaches Retry-After: 5 header
        openai_resp = api_routes._build_openai_json_response(payload)
        self.assertEqual(openai_resp.status_code, 503)
        self.assertEqual(openai_resp.headers.get("retry-after"), "5")

        gemini_resp = api_routes._build_gemini_error_response_from_handler(payload)
        self.assertEqual(gemini_resp.status_code, 503)
        self.assertEqual(gemini_resp.headers.get("retry-after"), "5")

        release.set()
        await b_task

        # Now test queue wait timeout -> 503 + Retry-After: 5
        q_timeout = GenerationQueueManager(
            image_concurrency=1, max_depth=2, wait_timeout_seconds=0.03
        )
        handler2, _, tm2 = self._build_handler([t1], generation_queue=q_timeout)
        entered2 = asyncio.Event()
        release2 = asyncio.Event()

        async def blocker2():
            async with q_timeout.acquire("image"):
                entered2.set()
                await release2.wait()

        b2 = asyncio.create_task(blocker2())
        await entered2.wait()

        with patch("src.services.generation_handler.record_generation_result"):
            chunks2 = [
                c
                async for c in handler2.handle_generation(
                    "nano-banana-3", "slow", stream=False
                )
            ]

        payload2 = json.loads(chunks2[-1])
        self.assertEqual(payload2["error"]["status_code"], 503)
        self.assertEqual(payload2["error"]["retry_after"], 5)
        tm2.record_error.assert_not_awaited()
        release2.set()
        await b2

    async def test_streaming_queued_request_emits_notice_and_updates_progress(self):
        t1 = _make_token(1)
        q = GenerationQueueManager(
            image_concurrency=1, max_depth=4, wait_timeout_seconds=5.0
        )
        handler, _, _ = self._build_handler([t1], generation_queue=q)

        entered = asyncio.Event()
        release = asyncio.Event()

        async def blocker():
            async with q.acquire("image"):
                entered.set()
                await release.wait()

        b_task = asyncio.create_task(blocker())
        await entered.wait()

        chunks = []

        async def consume():
            with patch("src.services.generation_handler.record_generation_result"):
                async for c in handler.handle_generation(
                    "nano-banana-3", "stream queued", stream=True
                ):
                    chunks.append(c)
                    if "排队中 (第 1 位)" in c:
                        release.set()

        await asyncio.wait_for(consume(), timeout=2.0)
        await b_task

        self.assertTrue(any("排队中 (第 1 位)" in c for c in chunks))
        progress_calls = [
            call.kwargs
            for call in handler._update_request_log_progress.await_args_list
        ]
        self.assertTrue(
            any(
                kw.get("status_text") == "queued (#1)" and kw.get("progress") == 2
                for kw in progress_calls
            )
        )
        perf = handler._log_request.await_args.args[3]["performance"]
        self.assertEqual(perf["queue_position"], 1)
        self.assertGreaterEqual(perf["queue_wait_ms"], 0)


class SoftUploadCacheAffinityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._orig_l1 = dict(gh._UPLOADED_IMAGE_CACHE)
        gh._UPLOADED_IMAGE_CACHE.clear()

    async def asyncTearDown(self):
        gh._UPLOADED_IMAGE_CACHE.clear()
        gh._UPLOADED_IMAGE_CACHE.update(self._orig_l1)

    async def test_preferred_tiebreak_wins_equal_load_but_yields_to_less_loaded_token(
        self,
    ):
        t1, t2, t3 = _make_token(1), _make_token(2), _make_token(3)
        t2.image_concurrency = 1
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[t1, t2, t3])
        tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
        tm.needs_at_refresh = MagicMock(return_value=False)

        cm = ConcurrencyManager()
        await cm.initialize([t1, t2, t3])

        lb = LoadBalancer(tm, cm)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))

        # Equal load (inflight=0 for all): warm token 2 must beat random order [0.01, 0.99, 0.02]
        with patch("src.services.load_balancer.random.random", side_effect=[0.01, 0.99, 0.02]):
            selected = await lb.select_token(
                for_image_generation=True,
                model="nano-banana-3",
                preferred_tiebreak_token_id=2,
            )
        self.assertEqual(selected.id, 2)

        # Now saturate warm token 2 (inflight=1 == image_concurrency=1): less-loaded token 1 MUST win!
        await lb._add_pending(2, for_image_generation=True, for_video_generation=False)
        with patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.01, 0.9]):
            selected2 = await lb.select_token(
                for_image_generation=True,
                model="nano-banana-3",
                preferred_tiebreak_token_id=2,
            )
        self.assertEqual(selected2.id, 1)

        # Release pending on token 2, put token 2 in quota cooldown: non-cooldown token MUST win!
        # With LRU fairness, untouched token 3 beats recently-used token 1 (and never picks cooled-down token 2).
        await lb.release_pending(2, for_image_generation=True)
        lb.mark_quota_cooldown(2, "image")
        with patch("src.services.load_balancer.random.random", side_effect=[0.2, 0.01, 0.8]):
            selected3 = await lb.select_token(
                for_image_generation=True,
                model="nano-banana-3",
                preferred_tiebreak_token_id=2,
            )
        self.assertNotEqual(selected3.id, 2)
        self.assertEqual(selected3.id, 3)

    async def test_handler_selects_warmest_l1_cached_token_as_tiebreak(self):
        img_a = b"ref-image-a"
        img_b = b"ref-image-b"
        sha_a = hashlib.sha256(img_a).hexdigest()
        sha_b = hashlib.sha256(img_b).hexdigest()
        now = time.time()

        # Token 1 has 1 hit, Token 3 has 2 hits, Token 2 has an expired hit
        gh._UPLOADED_IMAGE_CACHE[(1, "proj-1", sha_a)] = ("m1a", now)
        gh._UPLOADED_IMAGE_CACHE[(3, "proj-3", sha_a)] = ("m3a", now)
        gh._UPLOADED_IMAGE_CACHE[(3, "proj-3", sha_b)] = ("m3b", now)
        gh._UPLOADED_IMAGE_CACHE[(2, "proj-2", sha_a)] = ("m2a", now - 200000)

        t1, t2, t3 = _make_token(1), _make_token(2), _make_token(3)
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[t1, t2, t3])
        tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
        tm.ensure_project_exists = AsyncMock(side_effect=lambda tid: f"proj-{tid}")
        tm.needs_at_refresh = MagicMock(return_value=False)
        tm.record_usage = AsyncMock()
        tm.record_success = AsyncMock()
        tm.record_error = AsyncMock()
        tm.persist_rotated_cookies = AsyncMock()

        cm = ConcurrencyManager()
        await cm.initialize([t1, t2, t3])
        lb = LoadBalancer(tm, cm)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))

        flow_client = MagicMock()
        flow_client.prefill_remote_browser_pool = AsyncMock()
        flow_client.clear_request_fingerprint = Mock()

        handler = GenerationHandler(
            flow_client, tm, lb, db=MagicMock(), concurrency_manager=cm, proxy_manager=None
        )
        handler._log_request = AsyncMock(return_value=1)
        handler._update_request_log_progress = AsyncMock()

        picked = []

        async def fake_image(token, *args, generation_result=None, **kwargs):
            picked.append(token.id)
            handler._mark_generation_succeeded(generation_result)
            yield handler._create_completion_response("http://img.test/a.png", media_type="image")

        handler._handle_image_generation = fake_image

        # Even though token 3 gets the worst random value, 2 L1 hits break the tie in its favor!
        with patch("src.services.load_balancer.random.random", side_effect=[0.01, 0.02, 0.99]), patch(
            "src.services.generation_handler.record_generation_result"
        ):
            _ = [
                c
                async for c in handler.handle_generation(
                    "nano-banana-3", "prompt", images=[img_a, img_b], stream=False
                )
            ]

        self.assertEqual(picked, [3])


class AdminQueueStatusEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_queue_status_endpoint_returns_expected_structure(self):
        q = GenerationQueueManager(image_concurrency=4, video_concurrency=2, max_depth=64)
        fake_captcha = BrowserCaptchaService()
        fake_captcha._browser_count = 4
        fake_captcha._queue_timeouts = 2
        fake_captcha._admitted_requests = 4
        fake_captcha._queue_wait_total_seconds = 1.0

        old_q = admin_api.generation_queue_manager
        old_captcha_instance = BrowserCaptchaService._instance
        try:
            admin_api.set_generation_queue_manager(q)
            BrowserCaptchaService._instance = fake_captcha

            resp = await admin_api.get_queue_status(token="admin-test")
            self.assertIn("generation_queue", resp)
            self.assertIn("captcha_queue", resp)

            gen_q = resp["generation_queue"]
            self.assertEqual(set(gen_q.keys()), {"image", "video"})
            for lane in ("image", "video"):
                for key in (
                    "active",
                    "queued",
                    "max_concurrency",
                    "max_depth",
                    "wait_timeout_seconds",
                    "total_admitted",
                    "total_completed",
                    "total_timeouts",
                    "total_rejected",
                    "total_cancelled",
                    "avg_wait_ms",
                    "max_wait_ms",
                ):
                    self.assertIn(key, gen_q[lane])
            self.assertEqual(gen_q["image"]["max_concurrency"], 4)
            self.assertEqual(gen_q["video"]["max_concurrency"], 2)

            cap_q = resp["captcha_queue"]
            self.assertTrue(cap_q["initialized"])
            self.assertEqual(cap_q["queue_wait_seconds"], 180.0)
            self.assertEqual(cap_q["queue_timeout_count"], 2)
            self.assertEqual(cap_q["average_queue_wait_ms"], 250.0)
            self.assertEqual(cap_q["active_waiters"], 0)

            # Also verify clean response when BrowserCaptchaService is not initialized
            BrowserCaptchaService._instance = None
            resp_uninit = await admin_api.get_queue_status(token="admin-test")
            self.assertFalse(resp_uninit["captcha_queue"]["initialized"])
            self.assertEqual(resp_uninit["captcha_queue"]["queue_wait_seconds"], 180.0)
            self.assertEqual(resp_uninit["captcha_queue"]["active_waiters"], 0)
        finally:
            admin_api.set_generation_queue_manager(old_q)
            BrowserCaptchaService._instance = old_captcha_instance
            await fake_captcha.close()

    async def test_shared_browser_rotates_profile_on_proxy_or_token_change(self):
        from types import SimpleNamespace
        from src.services.browser_captcha import TokenBrowser

        for case, setup_proxy, req_proxy, setup_token, req_token, expected_reason in (
            (
                "proxy_change",
                "http://slot-a@egress.internal:3128",
                "http://slot-b@egress.internal:3128",
                1,
                1,
                "proxy_changed",
            ),
            (
                "token_change",
                "http://slot-a@egress.internal:3128",
                "http://slot-a@egress.internal:3128",
                1,
                2,
                "token_binding_changed:1->2",
            ),
        ):
            with self.subTest(case=case):
                tb = TokenBrowser(0, "/tmp/test-browser-0", db=None)
                tb._shared_playwright = object()
                tb._shared_browser = SimpleNamespace(is_connected=lambda: True)
                tb._shared_context = object()
                tb._shared_proxy_url = setup_proxy
                tb._shared_bound_token_id = setup_token

                recycle_calls = []

                async def fake_recycle(reason="unknown", rotate_profile=True):
                    recycle_calls.append((reason, rotate_profile))
                    tb._shared_playwright = None
                    tb._shared_browser = None
                    tb._shared_context = None
                    tb._shared_proxy_url = None
                    tb._shared_bound_token_id = None

                async def fake_create(token_proxy_url=None, manage_slot_pid=True):
                    return object(), SimpleNamespace(is_connected=lambda: True), object()

                tb._recycle_browser_locked = fake_recycle
                tb._create_browser = fake_create
                tb._ensure_shared_keepalive_page = AsyncMock(return_value=None)
                tb._ensure_shared_token_binding = AsyncMock(return_value=True)

                await tb._get_or_create_shared_browser(
                    token_proxy_url=req_proxy,
                    token_id=req_token,
                )
                self.assertEqual(recycle_calls, [(expected_reason, True)])

    async def test_refresh_token_credentials_snapshot_picks_up_mid_upload_rotation(self):
        from types import SimpleNamespace
        handler = GenerationHandler.__new__(GenerationHandler)
        stale = SimpleNamespace(
            id=3,
            is_active=True,
            google_cookies="old-1psidts-cookie",
            at="old-at",
            at_expires="2026-12-18 22:00:00",
        )
        fresh = SimpleNamespace(
            id=3,
            is_active=True,
            google_cookies="new-1psidts-cookie",
            at="new-at",
            at_expires="2026-12-18 22:38:18",
        )

        async def get_token(token_id):
            self.assertEqual(token_id, 3)
            return fresh

        handler.token_manager = SimpleNamespace(get_token=get_token)
        updated = await handler._refresh_token_credentials_snapshot(stale)
        self.assertTrue(updated)
        self.assertEqual(stale.google_cookies, "new-1psidts-cookie")
        self.assertEqual(stale.at, "new-at")
        self.assertEqual(stale.at_expires, "2026-12-18 22:38:18")

        # Inactive/quarantined token in DB must not overwrite in-flight snapshot
        quarantined = SimpleNamespace(
            id=3,
            is_active=False,
            google_cookies="bad-cookie",
            at="bad-at",
            at_expires=None,
        )

        async def get_quarantined(_token_id):
            return quarantined

        handler.token_manager = SimpleNamespace(get_token=get_quarantined)
        updated_q = await handler._refresh_token_credentials_snapshot(stale)
        self.assertFalse(updated_q)
        self.assertEqual(stale.google_cookies, "new-1psidts-cookie")

    async def test_egress_failover_rotates_slot_after_repeated_risk_rejections_with_cooldown(self):
        import json, tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from src.services.egress_failover import EgressFailoverManager

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "risk_failure_threshold": 3,
                        "risk_rotate_cooldown_seconds": 600,
                        "proxy_host": "egress.internal:3128",
                        "proxy_password": "x",
                        "chains": {
                            "u1@example.com": [
                                "slot=jp-tyo-101",
                                "slot=jp-tyo-201",
                                "slot=jp-osa-101",
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            tok = SimpleNamespace(
                id=1,
                email="u1@example.com",
                is_active=True,
                proxy_url="http://slot=jp-tyo-101:x@egress.internal:3128",
            )
            updates = []

            class FakeDB:
                async def get_token(self, token_id):
                    return tok if token_id == 1 else None

                async def get_all_tokens(self):
                    return [tok]

                async def update_token(self, token_id, **kwargs):
                    updates.append((token_id, kwargs))
                    tok.proxy_url = kwargs["proxy_url"]

            mgr = EgressFailoverManager(FakeDB(), config_path=cfg_path, alert_notifier=None)
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            # 1st and 2nd risk rejections do not rotate yet
            self.assertIsNone(await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC"))
            self.assertIsNone(await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC"))
            # A generation success resets the streak
            mgr.record_generation_success(1)
            self.assertIsNone(await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC"))
            self.assertIsNone(await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC"))
            # 3rd consecutive risk rejection promotes clean backup slot jp-tyo-201
            promoted = await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC")
            self.assertEqual(promoted, "slot=jp-tyo-201")
            self.assertEqual(len(updates), 1)
            self.assertIn("slot=jp-tyo-201", tok.proxy_url)

            # Cooldown prevents thrashing on immediate subsequent rejections
            for _ in range(4):
                self.assertIsNone(await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC"))
            self.assertEqual(len(updates), 1)


class GeminiInlineDataAndUnhandledErrorOpsLogTests(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_inline_data_invalid_base64_returns_400_and_data_url_decodes(self):
        import base64
        from fastapi import HTTPException
        from src.api.routes import _extract_prompt_and_images_from_gemini_contents
        from src.core.models import GeminiContent, GeminiInlineData, GeminiPart

        bad_contents = [
            GeminiContent(
                role="user",
                parts=[
                    GeminiPart(text="animate"),
                    GeminiPart(
                        inlineData=GeminiInlineData(
                            mimeType="image/png", data="not-valid-base64!!!"
                        )
                    ),
                ],
            )
        ]
        with self.assertRaises(HTTPException) as ctx:
            await _extract_prompt_and_images_from_gemini_contents(bad_contents)
        self.assertEqual(ctx.exception.status_code, 400)

        raw_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        b64_png = base64.b64encode(raw_png).decode("ascii")
        data_url_contents = [
            GeminiContent(
                role="user",
                parts=[
                    GeminiPart(text="animate"),
                    GeminiPart(
                        inlineData=GeminiInlineData(
                            mimeType="image/png",
                            data=f"data:image/png;base64,{b64_png}",
                        )
                    ),
                ],
            )
        ]
        prompt, imgs = await _extract_prompt_and_images_from_gemini_contents(
            data_url_contents
        )
        self.assertEqual(prompt, "animate")
        self.assertEqual(imgs, [raw_png])

    async def test_gemini_stream_unhandled_500_logs_via_log_ops(self):
        from src.api import routes
        from src.core.models import GeminiContent, GeminiGenerateContentRequest, GeminiPart

        req = GeminiGenerateContentRequest(
            contents=[GeminiContent(role="user", parts=[GeminiPart(text="hello")])]
        )
        raw_req = types.SimpleNamespace(
            headers={}, url=types.SimpleNamespace(scheme="http")
        )
        with patch.object(
            routes,
            "_normalize_gemini_request",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ), patch.object(routes.debug_logger, "log_ops") as mock_log_ops:
            resp = await routes.stream_generate_content(
                model="omni-1.2-flash-fl",
                request=req,
                raw_request=raw_req,
                alt="sse",
                api_key="test-key",
            )
        self.assertEqual(resp.status_code, 500)
        mock_log_ops.assert_called_once()
        self.assertIn("omni-1.2-flash-fl", mock_log_ops.call_args.args[0])
        self.assertEqual(mock_log_ops.call_args.kwargs.get("level"), "error")


if __name__ == "__main__":
    unittest.main()
