"""Unit tests for Track F2 latent audit fixes in generation_handler.py & generation_queue.py.

Covers:
- F-P0-7: probe_token_quota() record_success() call without invalid is_video kwarg
- F-P1-2: aclosing() + GeneratorExit finalization on streaming disconnect (no orphaned 102 / leaked slots)
- F-P1-3: GenerationQueueManager.reserve() None preserves cap, 0 clamps to 1, no cross-model clobbering
- F-P1-4: _upload_images_parallel() cancels & awaits sibling tasks on exception/cancellation
- F-P1-5: _upload_image_cached() / _upload_images_parallel() persist & merge ContextVar rotated cookies
- F-P1-8: _run_generation_attempts() finalizes 102 request_logs before early 503/403 returns
- F-P1-12: _run_generation_attempts() releases _pending and probe lease when ensure_valid_token() returns None
- F-P2-2: _notify_pool_alert() matches AlertNotifier.notify() signature
"""

import asyncio
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.account_tiers import PAYGATE_TIER_NOT_PAID, PAYGATE_TIER_TWO
from src.services import generation_handler as gh
from src.services.alert_notifier import AlertNotifier
from src.services.flow_cookies import FlowCookieJar
from src.services.flow_frontend import FlowFrontendMixin
from src.services.generation_handler import (
    _ACTIVE_PROMPT_TOKENS,
    _ACTIVE_RESPONSE_MODEL,
    GenerationHandler,
)
from src.services.generation_queue import GenerationQueueManager
from src.services.load_balancer import LoadBalancer


def _make_token(
    token_id: int = 1,
    *,
    tier: str = PAYGATE_TIER_TWO,
    google_cookies: str = "SID=orig-sid; SIDCC=orig-sidcc; __Secure-1PSID=orig-1psid",
):
    return types.SimpleNamespace(
        id=token_id,
        email=f"user{token_id}@example.com",
        at=f"at-{token_id}",
        st=f"st-{token_id}",
        user_paygate_tier=tier,
        image_enabled=True,
        video_enabled=True,
        image_concurrency=-1,
        video_concurrency=-1,
        credits=100,
        current_project_id=f"proj-{token_id}",
        google_cookies=google_cookies,
        proxy_url=None,
    )


class _StrictRecordSuccessTokenManager:
    """Mimics real TokenManager.record_success(self, token_id: int) strictly (no is_video kwarg)."""

    def __init__(self, token):
        self.db = types.SimpleNamespace(
            get_token=AsyncMock(return_value=token),
            record_quota_usage_event=AsyncMock(),
            record_quota_event=AsyncMock(return_value={"rolling_24h": 1, "kst_day": 1}),
        )
        self.record_success_calls = []
        self.record_usage = AsyncMock()
        self.persist_rotated_cookies = AsyncMock()
        self.ensure_valid_token = AsyncMock(return_value=token)
        self.ensure_project_exists = AsyncMock(return_value=f"proj-{token.id}")

    async def record_success(self, token_id: int):
        self.record_success_calls.append(token_id)


class TestFP07ProbeTokenQuota(unittest.IsolatedAsyncioTestCase):
    async def test_probe_token_quota_calls_record_success_without_is_video_and_clears_cooldown(self):
        token = _make_token(7)
        tm = _StrictRecordSuccessTokenManager(token)
        lb = LoadBalancer(tm, concurrency_manager=None)
        lb.mark_quota_cooldown(7, "image", seconds=3600, model="nano-banana-3")
        self.assertTrue(lb.is_token_quota_exhausted(7, "image", model="nano-banana-3"))

        flow_client = types.SimpleNamespace(
            clear_request_fingerprint=Mock(),
            generate_image=AsyncMock(return_value=({"media": [{"name": "ok"}]}, "S1", {})),
        )
        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=tm,
            load_balancer=lb,
            db=tm.db,
            concurrency_manager=None,
            proxy_manager=None,
        )
        handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)

        result = await handler.probe_token_quota(7, model="nano-banana-3")

        self.assertTrue(result["success"])
        self.assertTrue(result["recovered"])
        self.assertTrue(result["cooldown_cleared"])
        self.assertEqual(tm.record_success_calls, [7])
        self.assertFalse(lb.is_token_quota_exhausted(7, "image", model="nano-banana-3"))

    async def test_probe_token_quota_returns_clean_error_when_ensure_valid_token_returns_none(self):
        token = _make_token(8)
        tm = _StrictRecordSuccessTokenManager(token)
        tm.ensure_valid_token = AsyncMock(return_value=None)
        handler = GenerationHandler(
            flow_client=types.SimpleNamespace(clear_request_fingerprint=Mock()),
            token_manager=tm,
            load_balancer=LoadBalancer(tm, concurrency_manager=None),
            db=tm.db,
            concurrency_manager=None,
            proxy_manager=None,
        )
        result = await handler.probe_token_quota(8, model="nano-banana-3")
        self.assertFalse(result["success"])
        self.assertFalse(result["recovered"])
        self.assertIn("Token #8", result["error"])


class TestFP12StreamingGeneratorExitAndAclosing(unittest.IsolatedAsyncioTestCase):
    async def test_stream_aclose_at_yield_finalizes_102_to_499_and_releases_resources_immediately(self):
        queue = GenerationQueueManager(image_concurrency=2, video_concurrency=1)
        token = _make_token(5)
        added_logs = []
        updated_logs = []

        async def fake_add_log(log):
            added_logs.append(log)
            return 101

        async def fake_update_log(log_id, **kwargs):
            updated_logs.append((log_id, kwargs))

        db = types.SimpleNamespace(
            add_request_log=AsyncMock(side_effect=fake_add_log),
            update_request_log=AsyncMock(side_effect=fake_update_log),
        )
        tm = types.SimpleNamespace(
            get_active_tokens=AsyncMock(return_value=[token]),
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="proj-5"),
            needs_at_refresh=Mock(return_value=False),
            persist_rotated_cookies=AsyncMock(),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
        )
        lb = LoadBalancer(tm, concurrency_manager=None)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))

        handler = GenerationHandler(
            flow_client=types.SimpleNamespace(
                clear_request_fingerprint=Mock(),
                prefill_remote_browser_pool=AsyncMock(),
            ),
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
            generation_queue=queue,
        )

        with patch("src.services.generation_handler.record_generation_result") as rec_result:
            gen = handler.handle_generation(
                "gemini-3.1-flash-image-landscape",
                "disconnect mid-stream",
                stream=True,
                requested_model="nano-banana-3",
            )
            chunk1 = await gen.__anext__()
            self.assertIn("生成任务已启动", chunk1)
            chunk2 = await gen.__anext__()
            self.assertIn("初始化生成环境", chunk2)
            # Confirm pending and queue slot are actively held before close
            self.assertEqual(queue.get_status()["image"]["active"], 1)
            self.assertEqual(lb._image_pending.get(5, 0), 1)

            # Client disconnects at yield boundary -> aclose() injects GeneratorExit
            await gen.aclose()

            # Immediately after aclose() returns (no GC required):
            self.assertEqual(queue.get_status()["image"]["active"], 0)
            self.assertEqual(lb._image_pending.get(5, 0), 0)
            self.assertEqual(_ACTIVE_RESPONSE_MODEL.get(), "flow2api")
            self.assertEqual(_ACTIVE_PROMPT_TOKENS.get(), 0)
            rec_result.assert_called_once()
            self.assertEqual(rec_result.call_args.args[:2], ("image", "cancelled"))

        # The initial 102 row (id=101) must have been finalized to 499 / cancelled
        self.assertEqual(len(added_logs), 1)
        self.assertEqual(added_logs[0].status_code, 102)
        terminal_updates = [
            kw for lid, kw in updated_logs if lid == 101 and kw.get("status_code") == 499
        ]
        self.assertEqual(len(terminal_updates), 1)
        self.assertEqual(terminal_updates[0]["status_text"], "cancelled")
        self.assertEqual(terminal_updates[0]["failure_category"], "client_cancelled")

    async def test_stream_aclose_while_queued_finalizes_102_to_499_and_aborts_ticket(self):
        queue = GenerationQueueManager(image_concurrency=1, video_concurrency=1, max_depth=8)
        blocker = queue.reserve("image", request_id="blocker")
        await blocker.wait()

        updated_logs = []
        db = types.SimpleNamespace(
            add_request_log=AsyncMock(return_value=202),
            update_request_log=AsyncMock(
                side_effect=lambda log_id, **kw: updated_logs.append((log_id, kw))
            ),
        )
        lb = types.SimpleNamespace(
            count_eligible_tokens=AsyncMock(return_value=1),
            check_pre_queue_fast_fail=AsyncMock(return_value=(None, 0)),
        )
        handler = GenerationHandler(
            flow_client=types.SimpleNamespace(clear_request_fingerprint=Mock()),
            token_manager=types.SimpleNamespace(),
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
            generation_queue=queue,
        )

        try:
            with patch("src.services.generation_handler.record_generation_result") as rec_result:
                gen = handler.handle_generation(
                    "gemini-3.1-flash-image-landscape",
                    "queued disconnect",
                    stream=True,
                )
                c1 = await gen.__anext__()
                self.assertIn("生成任务已启动", c1)
                c2 = await gen.__anext__()
                self.assertIn("排队中 (第 1 位)", c2)
                self.assertEqual(queue.get_status()["image"]["queued"], 1)

                await gen.aclose()

                self.assertEqual(queue.get_status()["image"]["queued"], 0)
                self.assertEqual(queue.get_status()["image"]["total_cancelled"], 1)
                rec_result.assert_called_once()
                self.assertEqual(rec_result.call_args.args[:2], ("image", "cancelled"))
        finally:
            blocker.release()

        terminal_updates = [
            kw for lid, kw in updated_logs if lid == 202 and kw.get("status_code") == 499
        ]
        self.assertEqual(len(terminal_updates), 1)
        self.assertEqual(terminal_updates[0]["status_text"], "cancelled")

    async def test_stream_aclose_after_terminal_error_chunk_does_not_overwrite_with_499(self):
        queue = GenerationQueueManager(image_concurrency=2, video_concurrency=1)
        updated_logs = []
        db = types.SimpleNamespace(
            add_request_log=AsyncMock(return_value=303),
            update_request_log=AsyncMock(
                side_effect=lambda log_id, **kw: updated_logs.append((log_id, kw))
            ),
        )
        lb = types.SimpleNamespace(
            check_pre_queue_fast_fail=AsyncMock(return_value=("All tokens exhausted", 60)),
            get_next_recovery_info=AsyncMock(return_value=(60, "2026-12-21T01:00:00Z")),
        )
        handler = GenerationHandler(
            flow_client=types.SimpleNamespace(clear_request_fingerprint=Mock()),
            token_manager=types.SimpleNamespace(),
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
            generation_queue=queue,
        )

        with patch("src.services.generation_handler.record_generation_result") as rec_result, patch(
            "src.services.generation_handler.record_pool_exhausted"
        ):
            gen = handler.handle_generation(
                "gemini-3.1-flash-image-landscape",
                "already failed",
                stream=True,
            )
            _ = await gen.__anext__()  # started
            err_stream_chunk = await gen.__anext__()  # error text chunk (429 already logged)
            self.assertIn("All tokens exhausted", err_stream_chunk)
            # Consumer breaks early right after seeing the error chunk
            await gen.aclose()

            rec_result.assert_called_once()
            self.assertEqual(rec_result.call_args.args[:2], ("image", "no_token"))

        statuses = [kw.get("status_code") for lid, kw in updated_logs if lid == 303]
        self.assertIn(429, statuses)
        self.assertNotIn(499, statuses)

    async def test_video_generation_aclosing_closes_poll_generator_immediately(self):
        poll_closed = False

        async def fake_poll(*args, **kwargs):
            nonlocal poll_closed
            try:
                yield "progress-1"
                await asyncio.sleep(10)
            finally:
                poll_closed = True

        handler = GenerationHandler.__new__(GenerationHandler)
        handler.db = types.SimpleNamespace(create_task=AsyncMock())
        handler.flow_client = types.SimpleNamespace(
            generate_video_text=AsyncMock(
                return_value={"operations": [{"operation": {"name": "op-1"}}], "scene_id": "sc-1"}
            )
        )
        handler.load_balancer = types.SimpleNamespace()
        handler.token_manager = types.SimpleNamespace()
        handler._update_request_log_progress = AsyncMock()
        handler._create_stream_chunk = lambda text, **kw: text
        handler._poll_video_result = fake_poll

        token = _make_token(1)
        model_config = {
            "type": "video",
            "video_type": "t2v",
            "model_key": "veo_3_1_t2v_fast",
            "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
        }
        gen = handler._handle_video_generation(
            token,
            "proj-1",
            model_config,
            "a flying bird",
            None,
            stream=True,
            perf_trace={},
            generation_result={"success": False},
            response_state={},
            request_log_state={"id": None, "progress": 0},
        )
        # Drain up to the first chunk yielded by _poll_video_result
        seen = []
        async for chunk in gen:
            seen.append(chunk)
            if chunk == "progress-1":
                break
        await gen.aclose()
        self.assertTrue(poll_closed)


class TestFP13QueueReserveConcurrency(unittest.IsolatedAsyncioTestCase):
    async def test_reserve_none_keeps_existing_cap_and_does_not_wake_waiters(self):
        qm = GenerationQueueManager(image_concurrency=6, max_depth=16, wait_timeout_seconds=5.0)
        t1 = qm.reserve("image", request_id="r1", effective_concurrency=1)
        t2 = qm.reserve("image", request_id="r2", effective_concurrency=1)
        w2 = asyncio.create_task(t2.wait())
        await asyncio.sleep(0.01)
        self.assertFalse(w2.done())

        # Passing effective_concurrency=None must KEEP cap=1 (NOT unlock to 6!)
        t3 = qm.reserve("image", request_id="r3", effective_concurrency=None)
        self.assertEqual(t3.initial_position, 2)
        await asyncio.sleep(0.01)
        self.assertFalse(w2.done())
        status = qm.get_status()["image"]
        self.assertEqual(status["effective_concurrency"], 1)
        self.assertEqual(status["active"], 1)
        self.assertEqual(status["queued"], 2)

        # Explicit reset via set_effective_concurrency(lane, None) restores max_concurrency and wakes waiters
        w3 = asyncio.create_task(t3.wait())
        new_limit = qm.set_effective_concurrency("image", None)
        self.assertEqual(new_limit, 6)
        await asyncio.wait_for(w2, timeout=1.0)
        await asyncio.wait_for(w3, timeout=1.0)
        self.assertEqual(qm.get_status()["image"]["active"], 3)

        for t in (t1, t2, t3):
            t.release()
        self.assertEqual(qm.get_status()["image"]["active"], 0)

    async def test_reserve_clamps_zero_to_one_and_handler_clamps_zero_eligible_to_one(self):
        qm = GenerationQueueManager(image_concurrency=6, max_depth=16, wait_timeout_seconds=5.0)
        t1 = qm.reserve("image", request_id="r1", effective_concurrency=0)
        t2 = qm.reserve("image", request_id="r2", effective_concurrency=0)
        self.assertEqual(t1.initial_position, 0)
        self.assertEqual(t2.initial_position, 1)
        self.assertEqual(qm.get_status()["image"]["effective_concurrency"], 1)
        t2.abort(is_cancelled=True)
        t1.release()

        # Verify handler clamps count_eligible_tokens() == 0 to 1 (never None/unlimited)
        qm2 = GenerationQueueManager(image_concurrency=6, max_depth=16, wait_timeout_seconds=5.0)
        observed_reserve_calls = []
        orig_reserve = qm2.reserve

        def spy_reserve(lane, **kwargs):
            observed_reserve_calls.append((lane, dict(kwargs)))
            return orig_reserve(lane, **kwargs)

        qm2.reserve = spy_reserve
        lb = types.SimpleNamespace(
            check_pre_queue_fast_fail=AsyncMock(return_value=(None, 0)),
            count_eligible_tokens=AsyncMock(return_value=0),
            select_token=AsyncMock(return_value=None),
            get_unavailable_reason=AsyncMock(return_value="no token"),
            get_quota_cooldown_retry_after=AsyncMock(return_value=10),
        )
        handler = GenerationHandler(
            flow_client=types.SimpleNamespace(clear_request_fingerprint=Mock()),
            token_manager=types.SimpleNamespace(),
            load_balancer=lb,
            db=types.SimpleNamespace(
                add_request_log=AsyncMock(return_value=1),
                update_request_log=AsyncMock(),
            ),
            concurrency_manager=None,
            proxy_manager=None,
            generation_queue=qm2,
        )
        with patch("src.services.generation_handler.record_generation_result"), patch(
            "src.services.generation_handler.record_pool_exhausted"
        ):
            _ = [
                c
                async for c in handler.handle_generation(
                    "gemini-3.1-flash-image-landscape", "zero eligible", stream=False
                )
            ]
        self.assertEqual(len(observed_reserve_calls), 1)
        _, kwargs = observed_reserve_calls[0]
        self.assertEqual(kwargs["effective_concurrency"], 1)
        self.assertEqual(kwargs["model_concurrency"], 1)

    async def test_cross_model_concurrency_caps_do_not_clobber_each_other(self):
        qm = GenerationQueueManager(video_concurrency=6, max_depth=16, wait_timeout_seconds=5.0)

        # Model A (Ultra-only, 1 eligible token -> cap=1): A1 active, A2 & A3 queued
        a1 = qm.reserve("video", request_id="a1", effective_concurrency=6, model="ultra-v", model_concurrency=1)
        a2 = qm.reserve("video", request_id="a2", effective_concurrency=6, model="ultra-v", model_concurrency=1)
        a3 = qm.reserve("video", request_id="a3", effective_concurrency=6, model="ultra-v", model_concurrency=1)
        self.assertEqual(a1.initial_position, 0)
        self.assertEqual(a2.initial_position, 1)
        self.assertEqual(a3.initial_position, 2)
        wa2 = asyncio.create_task(a2.wait())
        wa3 = asyncio.create_task(a3.wait())
        await asyncio.sleep(0.01)

        # Model B (4 eligible tokens -> cap=4) arrives: MUST admit immediately
        # and MUST NOT wake queued Model A waiters onto Model A's single token!
        b1 = qm.reserve("video", request_id="b1", effective_concurrency=6, model="fast-v", model_concurrency=4)
        b2 = qm.reserve("video", request_id="b2", effective_concurrency=6, model="fast-v", model_concurrency=4)
        self.assertEqual(b1.initial_position, 0)
        self.assertEqual(b2.initial_position, 0)
        await asyncio.sleep(0.01)
        self.assertFalse(wa2.done())
        self.assertFalse(wa3.done())
        self.assertEqual(qm.get_status()["video"]["active"], 3)  # a1, b1, b2
        self.assertEqual(qm.get_status()["video"]["queued"], 2)  # a2, a3

        # Releasing a1 wakes ONLY a2 (strict FIFO, Model A stays capped at 1)
        a1.release()
        await asyncio.wait_for(wa2, timeout=1.0)
        await asyncio.sleep(0.01)
        self.assertFalse(wa3.done())

        # Conversely, fill Model B to cap=2, queue b3, then Model A (cap=1) arrives:
        # Model A must NOT clobber Model B's cap!
        b3 = qm.reserve("video", request_id="b3", effective_concurrency=6, model="fast-v", model_concurrency=2)
        self.assertGreater(b3.initial_position, 0)
        wb3 = asyncio.create_task(b3.wait())
        # Model A arrives again with model_concurrency=1
        a4 = qm.reserve("video", request_id="a4", effective_concurrency=6, model="ultra-v", model_concurrency=1)
        self.assertGreater(a4.initial_position, 0)
        # Releasing b1 must immediately wake b3 (proving Model B cap is still 2, not 1!)
        b1.release()
        await asyncio.wait_for(wb3, timeout=1.0)

        a4.abort(is_cancelled=True)
        a2.release()
        await asyncio.wait_for(wa3, timeout=1.0)
        a3.release()
        b2.release()
        b3.release()
        self.assertEqual(qm.get_status()["video"]["active"], 0)
        self.assertEqual(qm.get_status()["video"]["queued"], 0)


class TestFP14ParallelUploadCancelsSiblings(unittest.IsolatedAsyncioTestCase):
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

    async def test_parallel_upload_cancels_and_awaits_sibling_tasks_on_failure(self):
        cancelled_siblings = []
        started_siblings = asyncio.Event()
        started_count = 0

        async def fake_upload(at, image_bytes, aspect_ratio, **kwargs):
            nonlocal started_count
            if image_bytes == b"fail-img":
                await started_siblings.wait()
                raise RuntimeError("upload boom 401")
            started_count += 1
            if started_count == 2:
                started_siblings.set()
            try:
                await asyncio.sleep(30.0)
                return "never"
            except asyncio.CancelledError:
                cancelled_siblings.append(image_bytes)
                raise

        handler = GenerationHandler.__new__(GenerationHandler)
        handler.db = None
        handler.flow_client = types.SimpleNamespace(upload_image=AsyncMock(side_effect=fake_upload))
        handler.token_manager = types.SimpleNamespace(persist_rotated_cookies=AsyncMock())

        token = _make_token(1)
        with self.assertRaisesRegex(RuntimeError, "upload boom 401"):
            await handler._upload_images_parallel(
                token=token,
                project_id="proj-1",
                images=[b"slow-1", b"slow-2", b"fail-img"],
                aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                concurrency_override=3,
            )

        # Siblings must already be cancelled and finished BEFORE _upload_images_parallel returned!
        self.assertEqual(set(cancelled_siblings), {b"slow-1", b"slow-2"})
        self.assertEqual(len(gh._UPLOADED_IMAGE_INFLIGHT), 0)


class _CookieRotatingFlowClient(FlowFrontendMixin):
    """Real FlowFrontendMixin subclass that simulates Set-Cookie rotations per upload."""

    def __init__(self, rotations_by_image):
        self._rotations = rotations_by_image

    async def upload_image(
        self,
        at,
        image_bytes,
        aspect_ratio,
        *,
        project_id=None,
        token_id=None,
        google_cookies=None,
    ):
        await asyncio.sleep(0.01)
        jar = FlowCookieJar(google_cookies or "")
        rot = self._rotations.get(image_bytes, {})
        if rot:
            jar.add_runtime_cookies(rot, "https://labs.google/")
            # Also update existing cookies in jar for names that already exist
            for cookie in jar:
                if cookie.name in rot:
                    cookie.value = rot[cookie.name]
        self._remember_flow_cookies(google_cookies or "", jar)
        return f"media-{image_bytes.decode()}"


class TestFP15ParallelUploadRotatedCookies(unittest.IsolatedAsyncioTestCase):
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

    async def test_rotated_cookies_from_child_upload_tasks_are_persisted_and_merged_to_parent(self):
        orig_cookies = "SID=stable-sid; SIDCC=old-sidcc; __Secure-1PSIDTS=old-psidts"
        token = _make_token(9, google_cookies=orig_cookies)
        flow_client = _CookieRotatingFlowClient(
            {
                b"img1": {"SIDCC": "rotated-sidcc-1"},
                b"img2": {"__Secure-1PSIDTS": "rotated-psidts-2"},
            }
        )

        persisted_snapshots = []

        async def fake_persist(tok, original_cookies=None):
            base = original_cookies if original_cookies is not None else tok.google_cookies
            latest = flow_client.get_updated_flow_cookies(base)
            persisted_snapshots.append((tok.id, base, latest))
            return latest

        handler = GenerationHandler.__new__(GenerationHandler)
        handler.db = None
        handler.flow_client = flow_client
        handler.token_manager = types.SimpleNamespace(
            persist_rotated_cookies=AsyncMock(side_effect=fake_persist)
        )

        media_ids, hits, misses = await handler._upload_images_parallel(
            token=token,
            project_id="proj-9",
            images=[b"img1", b"img2"],
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            concurrency_override=2,
        )

        self.assertEqual(media_ids, ["media-img1", "media-img2"])
        self.assertEqual((hits, misses), (0, 2))
        # Both child tasks must have persisted their rotations inside their own ContextVar context
        self.assertEqual(len(persisted_snapshots), 2)
        all_persisted = " ".join(snap[2] for snap in persisted_snapshots)
        self.assertIn("rotated-sidcc-1", all_persisted)
        self.assertIn("rotated-psidts-2", all_persisted)

        # Parent task's FlowClient ContextVar must also contain the merged rotations!
        parent_updated = flow_client.get_updated_flow_cookies(orig_cookies)
        self.assertIn("rotated-sidcc-1", parent_updated)
        self.assertIn("rotated-psidts-2", parent_updated)


class TestFP18AndFP112EarlyReturnsAndPendingRelease(unittest.IsolatedAsyncioTestCase):
    async def test_ensure_valid_token_none_finalizes_102_to_503_and_releases_pending_and_probe_lease(self):
        token = _make_token(12)
        updated_logs = []
        db = types.SimpleNamespace(
            add_request_log=AsyncMock(return_value=505),
            update_request_log=AsyncMock(
                side_effect=lambda log_id, **kw: updated_logs.append((log_id, kw))
            ),
        )
        tm = types.SimpleNamespace(
            get_active_tokens=AsyncMock(return_value=[token]),
            # 1st call succeeds inside LoadBalancer.select_token(); 2nd call fails inside _run_generation_attempts()
            ensure_valid_token=AsyncMock(side_effect=[token, None]),
            needs_at_refresh=Mock(return_value=False),
            persist_rotated_cookies=AsyncMock(),
            record_error=AsyncMock(),
        )
        lb = LoadBalancer(tm, concurrency_manager=None)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))
        # Put token 12 in aged quota cooldown so select_token acquires a probe lease owned by this request
        lb.mark_quota_cooldown(12, "image", model="nano-banana-3", seconds=600)
        lb._quota_last_probe[(12, "image:nano-banana-3")] = __import__("time").monotonic() - 3600

        handler = GenerationHandler(
            flow_client=types.SimpleNamespace(clear_request_fingerprint=Mock()),
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
            generation_queue=GenerationQueueManager(image_concurrency=2),
        )

        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                c
                async for c in handler.handle_generation(
                    "nano-banana-3", "at refresh fails", stream=True
                )
            ]

        final_payload = json.loads(chunks[-1])
        self.assertEqual(final_payload["error"]["status_code"], 503)

        # F-P1-8: 102 row (id=505) MUST be finalized to 503/failed with token_id=12
        terminal_503 = [
            kw for lid, kw in updated_logs if lid == 505 and kw.get("status_code") == 503
        ]
        self.assertEqual(len(terminal_503), 1)
        self.assertEqual(terminal_503[0]["status_text"], "failed")
        self.assertEqual(terminal_503[0]["token_id"], 12)

        # F-P1-12: _pending, probe lease, and persist_rotated_cookies MUST all run using token #12!
        self.assertEqual(lb._image_pending.get(12, 0), 0)
        self.assertNotIn((12, "image:nano-banana-3"), lb._quota_probe_inflight)
        tm.persist_rotated_cookies.assert_awaited_once_with(token)

    async def test_unsupported_tier_early_return_finalizes_102_to_403_and_releases_pending(self):
        # Token initially passes selection (mocked) then has tier downgraded after ensure_valid_token
        selected_token = _make_token(15, tier=PAYGATE_TIER_TWO)
        downgraded_token = _make_token(15, tier=PAYGATE_TIER_NOT_PAID)

        updated_logs = []
        db = types.SimpleNamespace(
            add_request_log=AsyncMock(return_value=606),
            update_request_log=AsyncMock(
                side_effect=lambda log_id, **kw: updated_logs.append((log_id, kw))
            ),
        )
        tm = types.SimpleNamespace(
            get_active_tokens=AsyncMock(return_value=[selected_token]),
            ensure_valid_token=AsyncMock(return_value=downgraded_token),
            needs_at_refresh=Mock(return_value=False),
            persist_rotated_cookies=AsyncMock(),
        )
        lb = LoadBalancer(tm, concurrency_manager=None)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))

        handler = GenerationHandler(
            flow_client=types.SimpleNamespace(clear_request_fingerprint=Mock()),
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=None,
            proxy_manager=None,
            generation_queue=GenerationQueueManager(image_concurrency=2, video_concurrency=2),
        )

        # Use a model requiring paid tier (Ultra/Pro video model)
        with patch("src.services.generation_handler.record_generation_result"), patch(
            "src.services.generation_handler.supports_model_for_tier", return_value=False
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    "gemini-3.1-flash-image-landscape", "tier rejected", stream=True
                )
            ]

        final_payload = json.loads(chunks[-1])
        self.assertEqual(final_payload["error"]["status_code"], 403)
        terminal_403 = [
            kw for lid, kw in updated_logs if lid == 606 and kw.get("status_code") == 403
        ]
        self.assertEqual(len(terminal_403), 1)
        self.assertEqual(terminal_403[0]["status_text"], "failed")
        self.assertEqual(lb._image_pending.get(15, 0), 0)


class TestFP22NotifyPoolAlertSignature(unittest.TestCase):
    def test_notify_pool_alert_matches_real_alert_notifier_signature_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "alerts.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "webhook_url": "",
                        "telegram_bot_token": "",
                        "telegram_chat_id": "",
                        "cooldown_seconds": 900,
                    }
                ),
                encoding="utf-8",
            )
            notifier = AlertNotifier(config_path=cfg_path)
            handler = GenerationHandler.__new__(GenerationHandler)
            handler.alert_notifier = notifier

            handler._notify_pool_alert(
                event="pool_exhausted",
                severity="critical",
                message="All eligible tokens exhausted for image model nano-banana-3",
                dedupe_key="pool_exhausted:image:nano-banana-3",
                details={"model": "nano-banana-3", "lane": "image", "retry_after": 60},
            )
            # Duplicate within cooldown should be suppressed cleanly
            handler._notify_pool_alert(
                event="pool_exhausted",
                severity="critical",
                message="Duplicate within cooldown",
                dedupe_key="pool_exhausted:image:nano-banana-3",
                details={"model": "nano-banana-3"},
            )

            alerts = notifier.get_status()["recent_alerts"]
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["event"], "pool_exhausted")
            self.assertEqual(alerts[0]["severity"], "critical")
            self.assertEqual(alerts[0]["dedup_key"], "pool_exhausted:image:nano-banana-3")
            self.assertEqual(alerts[0]["details"]["model"], "nano-banana-3")
            self.assertIn("All eligible tokens exhausted", alerts[0]["message"])


if __name__ == "__main__":
    unittest.main()
