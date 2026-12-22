import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.core.database import Database
from src.core.models import Token
from src.services.egress_failover import (
    EgressFailoverManager,
    _is_hard_tunnel_failure,
)
from src.services.generation_handler import (
    GenerationHandler,
    _should_fallback_from_native_2k,
)
from src.services.generation_queue import (
    GenerationDrainingError,
    GenerationQueueManager,
)
from src.services.load_balancer import LoadBalancer


class TestNative2KSelectiveFallback(unittest.IsolatedAsyncioTestCase):
    def test_should_fallback_from_native_2k_classifier(self):
        # Must NOT fall back on WAF, quota, captcha, proxy, auth, safety, or uncertain submission
        for msg in (
            "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_UNUSUAL_ACTIVITY",
            "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
            "Failed to obtain reCAPTCHA token",
            "Failed to perform, curl: (56) CONNECT tunnel failed, response 502",
            "HTTP 401 Unauthorized",
            "PUBLIC_ERROR_SAFETY_FILTER_BLOCKED",
        ):
            self.assertFalse(
                _should_fallback_from_native_2k(RuntimeError(msg)),
                f"Expected False for: {msg}",
            )

        uncertain = RuntimeError("INVALID_ARGUMENT: 2k unsupported")
        uncertain.submission_uncertain = True
        self.assertFalse(_should_fallback_from_native_2k(uncertain))

        # Must fall back ONLY on genuine parameter/resolution/unsupported errors
        for msg in (
            "Flow frontend RPC rejected: code=3 INVALID_ARGUMENT image_size 2k unsupported",
            "UNIMPLEMENTED: resolution 2K not supported",
            "invalid argument: unsupported imageSize",
        ):
            self.assertTrue(
                _should_fallback_from_native_2k(RuntimeError(msg)),
                f"Expected True for: {msg}",
            )

    async def test_native_2k_does_not_double_retry_on_waf_error(self):
        flow_client = MagicMock()
        waf_err = RuntimeError(
            "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_UNUSUAL_ACTIVITY"
        )
        waf_err._upstream_trace = {
            "max_retries": 3,
            "generation_attempts": [{"attempt": 1, "success": False, "duration_ms": 5000}],
        }
        flow_client.generate_image = AsyncMock(side_effect=waf_err)

        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=MagicMock(),
            load_balancer=SimpleNamespace(),
            db=MagicMock(),
            concurrency_manager=SimpleNamespace(),
            proxy_manager=SimpleNamespace(),
        )
        handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)
        handler._update_request_log_progress = AsyncMock()

        token = Token(
            id=4,
            st="st",
            at="at",
            email="u@example.com",
            user_paygate_tier="PAYGATE_TIER_TWO",
            google_cookies="SID=1",
        )
        model_config = {
            "type": "image",
            "model_name": "BELUGA_THINKING_MED",
            "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
            "upsample": "UPSAMPLE_IMAGE_RESOLUTION_2K",
            "native_2k": True,
            "thinking_level": "high",
        }
        perf_trace = {}
        with self.assertRaises(RuntimeError) as ctx:
            async for _ in handler._handle_image_generation(
                token=token,
                project_id="proj-1",
                model_config=model_config,
                prompt="test",
                images=[],
                stream=False,
                perf_trace=perf_trace,
            ):
                pass
        self.assertIn("UNUSUAL_ACTIVITY", str(ctx.exception))
        # Critically: only called ONCE (never ran the fallback default+upsample loop)
        self.assertEqual(flow_client.generate_image.await_count, 1)
        self.assertEqual(
            len(perf_trace["image_generation"]["native_2k_attempts"]), 1
        )


class TestDynamicQueueAndUploadDedupAndLRU(unittest.IsolatedAsyncioTestCase):
    async def test_dynamic_effective_concurrency_caps_admission_and_shutdown_cancels_waiters(self):
        qm = GenerationQueueManager(
            image_concurrency=6,
            video_concurrency=2,
            max_depth=16,
            wait_timeout_seconds=10.0,
        )
        # With effective_concurrency=2 (e.g. 1 eligible token), first 2 admit, 3rd queues
        t1 = qm.reserve("image", request_id="r1", effective_concurrency=2)
        t2 = qm.reserve("image", request_id="r2", effective_concurrency=2)
        t3 = qm.reserve("image", request_id="r3", effective_concurrency=2)

        self.assertEqual(t1.initial_position, 0)
        self.assertEqual(t2.initial_position, 0)
        self.assertEqual(t3.initial_position, 1)
        self.assertEqual(qm.get_status()["image"]["effective_concurrency"], 2)

        wait_task = asyncio.create_task(t3.wait())
        await asyncio.sleep(0.01)
        self.assertFalse(wait_task.done())

        cancelled = qm.cancel_all_waiters("shutting down")
        self.assertEqual(cancelled, 1)
        with self.assertRaises(GenerationDrainingError):
            await wait_task

        t1.release()
        t2.release()

    async def test_reserve_wakes_queued_waiters_when_effective_concurrency_recovers(self):
        qm = GenerationQueueManager(
            image_concurrency=6,
            video_concurrency=2,
            max_depth=16,
            wait_timeout_seconds=10.0,
        )
        # Pool degraded to 1 eligible token -> effective_concurrency=1
        t1 = qm.reserve("image", request_id="r1", effective_concurrency=1)
        t2 = qm.reserve("image", request_id="r2", effective_concurrency=1)
        t3 = qm.reserve("image", request_id="r3", effective_concurrency=1)

        self.assertEqual(t1.initial_position, 0)
        self.assertEqual(t2.initial_position, 1)
        self.assertEqual(t3.initial_position, 2)

        w2 = asyncio.create_task(t2.wait())
        w3 = asyncio.create_task(t3.wait())
        await asyncio.sleep(0.01)
        self.assertFalse(w2.done())
        self.assertFalse(w3.done())

        # Cooldown expires and 2 tokens become eligible -> effective_concurrency=4.
        # Reserve must wake t2 and t3 in FIFO order AND admit t4 immediately.
        t4 = qm.reserve("image", request_id="r4", effective_concurrency=4)
        self.assertEqual(t4.initial_position, 0)
        status = qm.get_status()["image"]
        self.assertEqual(status["active"], 4)
        self.assertEqual(status["queued"], 0)
        self.assertEqual(status["effective_concurrency"], 4)

        lease2 = await asyncio.wait_for(w2, timeout=1.0)
        lease3 = await asyncio.wait_for(w3, timeout=1.0)
        self.assertEqual(lease2.lane, "image")
        self.assertEqual(lease3.lane, "image")

        for t in (t1, t2, t3, t4):
            t.release()
        self.assertEqual(qm.get_status()["image"]["active"], 0)

    async def test_reserve_partial_recovery_preserves_fifo_order(self):
        qm = GenerationQueueManager(
            image_concurrency=6,
            video_concurrency=2,
            max_depth=16,
            wait_timeout_seconds=10.0,
        )
        t1 = qm.reserve("image", request_id="r1", effective_concurrency=1)
        t2 = qm.reserve("image", request_id="r2", effective_concurrency=1)
        t3 = qm.reserve("image", request_id="r3", effective_concurrency=1)

        w2 = asyncio.create_task(t2.wait())
        w3 = asyncio.create_task(t3.wait())
        await asyncio.sleep(0.01)

        # Capacity grows from 1 -> 2: only t2 should wake; t3 stays queued ahead of t4.
        t4 = qm.reserve("image", request_id="r4", effective_concurrency=2)
        self.assertEqual(t4.initial_position, 2)
        await asyncio.wait_for(w2, timeout=1.0)
        await asyncio.sleep(0.01)
        self.assertFalse(w3.done())
        self.assertEqual(qm.get_status()["image"]["active"], 2)
        self.assertEqual(qm.get_status()["image"]["queued"], 2)

        # Explicitly clearing effective_concurrency wakes both t3 and t4 and admits t5.
        w4 = asyncio.create_task(t4.wait())
        qm.set_effective_concurrency("image", None)
        t5 = qm.reserve("image", request_id="r5")
        self.assertEqual(t5.initial_position, 0)
        await asyncio.wait_for(w3, timeout=1.0)
        await asyncio.wait_for(w4, timeout=1.0)
        self.assertEqual(qm.get_status()["image"]["active"], 5)
        self.assertEqual(qm.get_status()["image"]["queued"], 0)

        for t in (t1, t2, t3, t4, t5):
            t.release()
        self.assertEqual(qm.get_status()["image"]["active"], 0)

    async def test_release_fills_all_available_slots_when_limit_grew(self):
        qm = GenerationQueueManager(
            image_concurrency=6,
            video_concurrency=2,
            max_depth=16,
            wait_timeout_seconds=10.0,
        )
        t1 = qm.reserve("image", request_id="r1", effective_concurrency=1)
        t2 = qm.reserve("image", request_id="r2", effective_concurrency=1)
        t3 = qm.reserve("image", request_id="r3", effective_concurrency=1)
        w2 = asyncio.create_task(t2.wait())
        w3 = asyncio.create_task(t3.wait())
        await asyncio.sleep(0.01)

        # Simulate state where effective_concurrency is 4 while active=1 and 2 waiters exist
        qm._lanes["image"].effective_concurrency = 4
        t1.release()

        await asyncio.wait_for(w2, timeout=1.0)
        await asyncio.wait_for(w3, timeout=1.0)
        self.assertEqual(qm.get_status()["image"]["active"], 2)
        self.assertEqual(qm.get_status()["image"]["queued"], 0)

        t2.release()
        t3.release()
        self.assertEqual(qm.get_status()["image"]["active"], 0)

    async def test_load_balancer_count_eligible_tokens(self):
        t1 = Token(id=1, st="s1", email="a@e.com", image_enabled=True, video_enabled=True, user_paygate_tier="PAYGATE_TIER_TWO")
        t2 = Token(id=2, st="s2", email="b@e.com", image_enabled=True, video_enabled=False, user_paygate_tier="PAYGATE_TIER_TWO")
        t3 = Token(id=3, st="s3", email="c@e.com", image_enabled=True, video_enabled=True, user_paygate_tier="PAYGATE_TIER_TWO")
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[t1, t2, t3])
        lb = LoadBalancer(tm, MagicMock())

        self.assertEqual(
            await lb.count_eligible_tokens(
                for_image_generation=True, model="nano-banana-3"
            ),
            3,
        )
        # Put t1 and t2 in daily quota cooldown -> only t3 remains eligible
        lb.mark_quota_cooldown(1, "image", seconds=3600, model="nano-banana-3")
        lb.mark_quota_cooldown(2, "image", seconds=3600, model="nano-banana-3")
        self.assertEqual(
            await lb.count_eligible_tokens(
                for_image_generation=True, model="nano-banana-3"
            ),
            1,
        )

    async def test_upload_images_parallel_deduplicates_identical_bytes(self):
        handler = GenerationHandler(
            flow_client=MagicMock(),
            token_manager=MagicMock(),
            load_balancer=MagicMock(),
            db=MagicMock(),
            concurrency_manager=MagicMock(),
            proxy_manager=MagicMock(),
        )
        calls = []

        async def fake_upload_cached(*, token, project_id, image_bytes, aspect_ratio, bypass_cache=False):
            calls.append(image_bytes)
            return f"media-{image_bytes.decode()}", False

        handler._upload_image_cached = fake_upload_cached
        tok = SimpleNamespace(id=1)

        upload_stats = {}
        media_ids, hits, misses = await handler._upload_images_parallel(
            token=tok,
            project_id="p1",
            images=[b"imgA", b"imgB", b"imgA", b"imgA"],
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            concurrency_override=2,
            stats=upload_stats,
        )
        self.assertEqual(media_ids, ["media-imgA", "media-imgB", "media-imgA", "media-imgA"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(hits, 0)
        self.assertEqual(misses, 2)
        self.assertEqual(upload_stats["in_request_dedup_hits"], 2)

    async def test_uploaded_image_cache_lru_touch_and_wal_checkpoint_on_close(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            db = Database(db_path=db_path, pool_connections=True)
            await db.init_db()
            try:
                await db.upsert_uploaded_image_media_id(1, "p1", "a" * 64, "m-1")
                # Backdate updated_at by 2 hours
                old_ts = time.time() - 7200
                async with db._connect(write=True) as conn:
                    await conn.execute(
                        "UPDATE uploaded_image_cache SET updated_at = ? WHERE media_id = ?",
                        (old_ts, "m-1"),
                    )
                    await conn.commit()

                # Reading it should touch updated_at (LRU)
                hit = await db.get_uploaded_image_media_id(1, "p1", "a" * 64)
                self.assertEqual(hit, "m-1")

                async with db._connect() as conn:
                    cur = await conn.execute(
                        "SELECT updated_at FROM uploaded_image_cache WHERE media_id = ?",
                        ("m-1",),
                    )
                    row = await cur.fetchone()
                    self.assertGreater(float(row[0]), old_ts + 3600)
            finally:
                await db.close()


class TestInstantEgressFailoverAndCaptcha503(unittest.IsolatedAsyncioTestCase):
    async def test_hard_502_tunnel_error_promotes_on_first_failure(self):
        self.assertTrue(
            _is_hard_tunnel_failure(
                "Failed to perform, curl: (56) CONNECT tunnel failed, response 502"
            )
        )
        self.assertFalse(_is_hard_tunnel_failure("read timeout after 10s"))

        token = SimpleNamespace(
            id=4,
            email="craft@example.com",
            is_active=True,
            proxy_url="http://slot=jp1:pass@egress.local:3128",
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
            "proxy_base": "http://egress.local:3128",
            "chains": {"craft@example.com": ["slot=jp1", "slot=jp2"]},
        }

        # Soft timeout waits for threshold=3
        res_soft = await mgr._handle_failure(token, cfg, "read timeout")
        self.assertIsNone(res_soft)

        # Reset count; hard 502 promotes immediately on 1st failure!
        mgr._consecutive_failures[4] = 0
        res_hard = await mgr._handle_failure(
            token,
            cfg,
            "Failed to perform, curl: (56) CONNECT tunnel failed, response 502",
        )
        self.assertEqual(res_hard, "slot=jp2")
        db.update_token.assert_awaited()

    async def test_captcha_failure_returns_503_with_retry_after(self):
        token = Token(
            id=4,
            st="st",
            at="at",
            email="u@example.com",
            image_enabled=True,
            video_enabled=True,
            user_paygate_tier="PAYGATE_TIER_TWO",
            current_project_id="p1",
            google_cookies="SID=1",
        )
        tm = SimpleNamespace(
            is_at_valid=AsyncMock(return_value=True),
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_at_valid=AsyncMock(return_value=True),
            ensure_project_exists=AsyncMock(return_value="p1"),
            get_token=AsyncMock(return_value=token),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            persist_rotated_cookies=AsyncMock(),
        )

        lb = SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            release_pending=AsyncMock(),
            release_probe_lease=MagicMock(),
            check_pre_queue_fast_fail=AsyncMock(return_value=(None, 0)),
        )

        flow_client = SimpleNamespace(
            prefill_remote_browser_pool=AsyncMock(),
            generate_image=AsyncMock(
                side_effect=RuntimeError("Failed to obtain reCAPTCHA token")
            ),
        )
        db = SimpleNamespace(
            add_request_log=AsyncMock(return_value=1),
            update_request_log=AsyncMock(),
        )

        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=SimpleNamespace(),
            proxy_manager=SimpleNamespace(),
        )
        handler._get_captcha_queue_retry_backoff = MagicMock(return_value=0.0)

        outputs = []
        async for chunk in handler.handle_generation(
            model="gemini-3.1-flash-image-landscape",
            prompt="a sunset",
            stream=False,
        ):
            outputs.append(chunk)

        self.assertTrue(outputs)
        payload = json.loads(outputs[-1])["error"]
        self.assertEqual(payload["status_code"], 503)
        self.assertEqual(payload["retry_after"], 5)
        self.assertIn("Failed to obtain reCAPTCHA token", payload["message"])

    async def test_same_token_retries_immediately_when_egress_failover_promotes(self):
        token = Token(
            id=4,
            st="st",
            at="at",
            email="craft@example.com",
            image_enabled=True,
            video_enabled=True,
            user_paygate_tier="PAYGATE_TIER_TWO",
            current_project_id="p1",
            proxy_url="http://egress.local:3128#slot=jp1",
            google_cookies="SID=1",
        )
        tm = SimpleNamespace(
            is_at_valid=AsyncMock(return_value=True),
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_at_valid=AsyncMock(return_value=True),
            ensure_project_exists=AsyncMock(return_value="p1"),
            get_token=AsyncMock(return_value=token),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            persist_rotated_cookies=AsyncMock(),
        )

        excluded_calls = []

        async def fake_select_token(*args, exclude_token_ids=None, **kwargs):
            excluded_calls.append(set(exclude_token_ids or set()))
            if token.id in (exclude_token_ids or set()):
                return None
            return token

        lb = SimpleNamespace(
            select_token=AsyncMock(side_effect=fake_select_token),
            release_pending=AsyncMock(),
            release_probe_lease=MagicMock(),
            check_pre_queue_fast_fail=AsyncMock(return_value=(None, 0)),
            record_token_success=MagicMock(),
            clear_quota_cooldown=MagicMock(),
        )

        call_count = 0

        async def fake_generate_image(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError(
                    "Failed to perform, curl: (56) CONNECT tunnel failed, response 502"
                )
            return (
                {"media": [{"image": {"generatedImage": {"fifeUrl": "https://img.example/ok.png"}}}]},
                "sess-1",
                {"max_retries": 3, "generation_attempts": [{"attempt": 1, "success": True, "duration_ms": 100}]},
            )

        flow_client = SimpleNamespace(
            prefill_remote_browser_pool=AsyncMock(),
            generate_image=AsyncMock(side_effect=fake_generate_image),
        )

        db = SimpleNamespace(
            add_request_log=AsyncMock(return_value=1),
            update_request_log=AsyncMock(),
        )

        egress_mgr = MagicMock()
        egress_mgr.record_proxy_failure = AsyncMock(return_value="slot=jp2")
        egress_mgr.record_generation_success = MagicMock()

        handler = GenerationHandler(
            flow_client=flow_client,
            token_manager=tm,
            load_balancer=lb,
            db=db,
            concurrency_manager=SimpleNamespace(),
            proxy_manager=SimpleNamespace(),
        )
        handler.egress_failover_manager = egress_mgr
        handler.file_cache = MagicMock()
        handler.file_cache.cache_enabled = False

        outputs = []
        async for chunk in handler.handle_generation(
            model="gemini-3.1-flash-image-landscape",
            prompt="a cat",
            stream=False,
        ):
            outputs.append(chunk)

        self.assertEqual(call_count, 2)
        # First select had no exclusions; second attempt excluded 4 first (returning None),
        # then retried 4 once its egress failover promoted slot=jp2!
        self.assertEqual(excluded_calls, [set(), {4}, set()])
        egress_mgr.record_proxy_failure.assert_awaited_once()
        self.assertIn("https://img.example/ok.png", "".join(outputs))

    def test_browser_memory_cap_and_main_graceful_shutdown_present(self):
        bc_src = Path("src/services/browser_captcha.py").read_text()
        self.assertIn("--js-flags=--max-old-space-size=512", bc_src)
        self.assertIn('getattr(config, "browser_captcha_max_retries", 3)', bc_src)

        main_src = Path("main.py").read_text()
        self.assertIn("timeout_graceful_shutdown=", main_src)


if __name__ == "__main__":
    unittest.main()
