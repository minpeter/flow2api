import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.api.routes import (
    _build_gemini_error_response_from_handler,
    _build_openai_json_response,
)
from src.core.database import Database
from src.core.models import RequestLog, Token
from src.core.monitoring import (
    get_runtime_perf_summary,
    record_browser_warm_tab,
    record_pool_exhausted,
    record_recaptcha_duration,
    record_upload_cache,
    record_waf_retry,
)
from src.services.browser_captcha import BrowserCaptchaService, TokenBrowser
from src.services.generation_handler import GenerationHandler
from src.services.load_balancer import LoadBalancer
from src.services.token_manager import TokenManager


class _FakePage:
    def __init__(self, evaluate_results):
        self._results = list(evaluate_results)
        self.closed = False
        self.evaluate_calls = 0
        self.mouse = SimpleNamespace(move=AsyncMock())
        self.url = "https://flow.google.com/project/proj-1"

    def is_closed(self):
        return self.closed

    async def add_init_script(self, script):
        return None

    async def evaluate(self, script):
        self.evaluate_calls += 1
        if self._results:
            val = self._results.pop(0)
            if isinstance(val, Exception):
                raise val
            return val
        return {"ok": True, "token": "tok-default"}

    async def close(self):
        self.closed = True


class _FakeContext:
    def __init__(self, pages):
        self._pages = list(pages)
        self.new_page_calls = 0

    async def new_page(self):
        self.new_page_calls += 1
        return self._pages.pop(0)


class TestBrowserWarmTabAndWafIsolation(unittest.IsolatedAsyncioTestCase):
    async def test_warm_tab_reused_across_upload_and_generate(self):
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        tb._apply_browser_environment_patch = AsyncMock(return_value=True)
        tb._prepare_flow_runtime_page = AsyncMock(return_value=True)

        p1 = _FakePage([
            {"ok": True, "token": "tok-upload-1"},
            {"ok": True, "token": "tok-gen-2"},
        ])
        ctx = _FakeContext([p1])

        with patch.dict(
            os.environ,
            {
                "FLOW2API_BROWSER_WARM_TAB_ENABLED": "true",
                "FLOW2API_BROWSER_WARM_TAB_MAX_SOLVES": "5",
                "FLOW2API_BROWSER_BURST_JITTER_MS": "0",
            },
        ):
            t1 = await tb._execute_captcha(ctx, "proj-1", "sitekey", "UPLOAD_IMAGE", token_id=7)
            self.assertEqual(t1, "tok-upload-1")
            self.assertEqual(ctx.new_page_calls, 1)
            self.assertEqual(tb._prepare_flow_runtime_page.await_count, 1)
            self.assertIs(tb._warm_page, p1)
            self.assertFalse(p1.closed)

            # Second solve on same project+token reuses warm tab without new_page or prepare
            t2 = await tb._execute_captcha(ctx, "proj-1", "sitekey", "IMAGE_GENERATION", token_id=7)
            self.assertEqual(t2, "tok-gen-2")
            self.assertEqual(ctx.new_page_calls, 1)
            self.assertEqual(tb._prepare_flow_runtime_page.await_count, 1)
            self.assertEqual(tb._warm_tab_hits, 1)
            self.assertEqual(tb._warm_tab_misses, 1)

    async def test_warm_tab_failure_falls_back_to_fresh_page(self):
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        tb._apply_browser_environment_patch = AsyncMock(return_value=True)
        tb._prepare_flow_runtime_page = AsyncMock(return_value=True)

        p1 = _FakePage([
            {"ok": True, "token": "tok-1"},
            RuntimeError("target crashed"),
        ])
        p2 = _FakePage([{"ok": True, "token": "tok-fresh-2"}])
        ctx = _FakeContext([p1, p2])

        with patch.dict(os.environ, {"FLOW2API_BROWSER_BURST_JITTER_MS": "0"}):
            t1 = await tb._execute_captcha(ctx, "proj-1", "sitekey", "UPLOAD_IMAGE", token_id=3)
            self.assertEqual(t1, "tok-1")
            t2 = await tb._execute_captcha(ctx, "proj-1", "sitekey", "IMAGE_GENERATION", token_id=3)
            self.assertEqual(t2, "tok-fresh-2")
            self.assertTrue(p1.closed)
            self.assertIs(tb._warm_page, p2)
            self.assertEqual(ctx.new_page_calls, 2)

    async def test_waf_unusual_activity_triggers_slot_isolation_and_closes_warm_tab(self):
        self.assertTrue(
            BrowserCaptchaService._is_recaptcha_rejection(
                "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_UNUSUAL_ACTIVITY"
            )
        )
        self.assertTrue(
            BrowserCaptchaService._is_recaptcha_rejection(
                "PUBLIC_ERROR_UNUSUAL_ACTIVITY_TOO_MUCH_TRAFFIC"
            )
        )

        svc = BrowserCaptchaService(db=None)
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        warm_page = _FakePage([])
        tb._warm_page = warm_page
        tb._shared_bound_token_id = 1
        svc._browsers[0] = tb
        svc._resume_recovery_locked = MagicMock()

        await svc.report_error(0, error_reason="PUBLIC_ERROR_UNUSUAL_ACTIVITY")
        await asyncio.sleep(0.01)
        state = svc._slot_recovery.get(0)
        self.assertIsNotNone(state)
        self.assertTrue(state.needs_recycle)
        self.assertEqual(state.reason, "waf_unusual_activity")
        self.assertTrue(warm_page.closed)
        self.assertIsNone(tb._warm_page)

    async def test_same_token_cookie_rotation_preserves_warm_tab_while_token_switch_closes_it(self):
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        warm_page = _FakePage([])
        tb._warm_page = warm_page
        tb._shared_bound_token_id = 7
        tb._shared_bound_cookie_signature = "sig-v1"

        ctx = SimpleNamespace(
            clear_cookies=AsyncMock(),
            add_cookies=AsyncMock(),
            new_page=AsyncMock(),
        )
        tb._load_token_session_binding = AsyncMock(
            return_value=(7, "st-7", "SID=rotated-v2", "sig-v2")
        )
        tb._build_google_cookie_targets = MagicMock(
            return_value=[{"name": "SID", "value": "rotated-v2", "domain": ".google.com", "path": "/"}]
        )

        ok = await tb._ensure_shared_token_binding(ctx, 7)
        self.assertTrue(ok)
        # Same token_id rotation MUST preserve warm_page and skip clear_cookies
        ctx.clear_cookies.assert_not_awaited()
        ctx.add_cookies.assert_awaited_once()
        self.assertFalse(warm_page.closed)
        self.assertIs(tb._warm_page, warm_page)
        self.assertEqual(tb._shared_bound_token_id, 7)
        self.assertEqual(tb._shared_bound_cookie_signature, "sig-v2")

        # Switching to a DIFFERENT token_id MUST close warm_page and clear_cookies
        ctx.clear_cookies.reset_mock()
        ctx.add_cookies.reset_mock()
        tb._load_token_session_binding = AsyncMock(
            return_value=(8, "st-8", "SID=other-user", "sig-other")
        )
        tb._build_google_cookie_targets = MagicMock(
            return_value=[{"name": "SID", "value": "other-user", "domain": ".google.com", "path": "/"}]
        )
        ok2 = await tb._ensure_shared_token_binding(ctx, 8)
        self.assertTrue(ok2)
        ctx.clear_cookies.assert_awaited_once()
        ctx.add_cookies.assert_awaited_once()
        self.assertTrue(warm_page.closed)
        self.assertIsNone(tb._warm_page)
        self.assertEqual(tb._shared_bound_token_id, 8)
        self.assertEqual(tb._shared_bound_cookie_signature, "sig-other")


class TestPoolRecoveryHeadersFallbackAndErrors(unittest.IsolatedAsyncioTestCase):
    async def test_next_recovery_headers_emitted_on_openai_and_gemini_responses(self):
        handler = GenerationHandler.__new__(GenerationHandler)
        raw = handler._create_error_response(
            "pool exhausted",
            status_code=503,
            retry_after=60,
            next_recovery_at="2026-12-20T01:30:00Z",
            next_recovery_seconds=1800,
        )
        payload = json.loads(raw)
        resp_oai = _build_openai_json_response(payload)
        self.assertEqual(resp_oai.status_code, 503)
        self.assertEqual(resp_oai.headers.get("retry-after"), "60")
        self.assertEqual(resp_oai.headers.get("x-flow-next-recovery-at"), "2026-12-20T01:30:00Z")
        self.assertEqual(resp_oai.headers.get("x-flow-next-recovery-seconds"), "1800")

        resp_gem = _build_gemini_error_response_from_handler(payload)
        self.assertEqual(resp_gem.status_code, 503)
        self.assertEqual(resp_gem.headers.get("x-flow-next-recovery-at"), "2026-12-20T01:30:00Z")

    async def test_load_balancer_next_recovery_info_and_pre_upload_guard(self):
        t1 = Token(id=1, st="st", email="a@test.com", is_active=True, image_enabled=True, video_enabled=True, credits=500)
        tm = SimpleNamespace(get_active_tokens=AsyncMock(return_value=[t1]))
        lb = LoadBalancer(tm)
        lb.mark_quota_cooldown(1, "image", model="gemini-3.1-flash-image-thinking-medium-square", seconds=1200)

        self.assertTrue(
            lb.is_token_quota_exhausted(1, "image", model="gemini-3.1-flash-image-thinking-medium-square")
        )
        rem_sec, eta_iso = await lb.get_next_recovery_info(
            for_image_generation=True, model="gemini-3.1-flash-image-thinking-medium-square"
        )
        self.assertIsNotNone(rem_sec)
        self.assertGreater(rem_sec, 1000)
        self.assertIsNotNone(eta_iso)
        self.assertTrue(eta_iso.endswith("Z"))

    async def test_pre_upload_quota_guard_skips_expensive_image_upload(self):
        t1 = Token(id=1, st="st", at="at", email="a@test.com", is_active=True, image_enabled=True, credits=100)
        lb = SimpleNamespace(is_token_quota_exhausted=MagicMock(return_value=True))
        handler = GenerationHandler.__new__(GenerationHandler)
        handler.load_balancer = lb
        handler._update_request_log_progress = AsyncMock()
        handler._upload_images_parallel = AsyncMock()

        with self.assertRaises(RuntimeError) as ctx:
            async for _ in handler._handle_image_generation(
                token=t1,
                project_id="proj-1",
                model_config={"aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE", "model_name": "BELUGA_THINKING_MED"},
                prompt="test",
                images=[b"fake-png-bytes"],
                stream=False,
                perf_trace={"model": "gemini-3.1-flash-image-thinking-medium-square"},
            ):
                pass
        self.assertTrue(getattr(ctx.exception, "pre_upload_skip", False))
        handler._upload_images_parallel.assert_not_awaited()

    async def test_validation_400_classification_and_quota_fallback_resolution(self):
        self.assertEqual(
            GenerationHandler._classify_failure_category(400, {"error": "missing edit://"}),
            "invalid_request",
        )
        res = GenerationHandler._create_generation_result(None)
        GenerationHandler._mark_generation_failed(
            None, res, "missing media id", count_token_error=False, status_code=400
        )
        self.assertEqual(res["status_code"], 400)

        with patch.dict(
            os.environ,
            {
                "FLOW2API_QUOTA_MODEL_FALLBACK_MAP": json.dumps(
                    {
                        "gemini-3.1-flash-image-thinking-medium-square": "gemini-3.0-pro-image-square"
                    }
                )
            },
        ):
            self.assertEqual(
                GenerationHandler._resolve_quota_fallback_model(
                    "gemini-3.1-flash-image-thinking-medium-square"
                ),
                "gemini-3.0-pro-image-square",
            )


class TestWalTruncateTokenCacheAndMetrics(unittest.IsolatedAsyncioTestCase):
    async def test_db_close_truncates_wal_and_token_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            db = Database(db_path=db_path, pool_connections=True)
            await db.init_db()

            tm = TokenManager(db=db, flow_client=MagicMock())
            tid = await db.add_token(
                Token(st="st-1", email="u1@example.com", is_active=True, image_enabled=True)
            )
            # First call populates cache; second call within TTL skips DB
            with patch.object(db, "get_active_tokens", wraps=db.get_active_tokens) as spy:
                a1 = await tm.get_active_tokens()
                a2 = await tm.get_active_tokens()
                self.assertEqual(len(a1), 1)
                self.assertEqual(len(a2), 1)
                self.assertEqual(spy.await_count, 1)

                # Direct DB mutation bumps _tokens_revision -> instant cache invalidation
                await db.update_token(tid, is_active=False)
                a3 = await tm.get_active_tokens()
                self.assertEqual(len(a3), 0)
                self.assertEqual(spy.await_count, 2)

            # Prune row cap check
            for idx in range(8):
                await db.add_request_log(
                    RequestLog(
                        token_id=tid,
                        operation="generate_image",
                        request_body="{}",
                        response_body="{}",
                        status_code=200,
                        duration=1.0,
                    )
                )
            deleted = await db.prune_old_records(retention_days=30, max_request_logs=3)
            self.assertGreaterEqual(deleted["request_logs"], 5)

            # Close should close read pool first and TRUNCATE WAL to 0 bytes
            await db.close()
            wal_path = db_path + "-wal"
            if os.path.exists(wal_path):
                self.assertEqual(os.path.getsize(wal_path), 0)

    def test_runtime_perf_metrics_summary(self):
        record_browser_warm_tab(True)
        record_browser_warm_tab(False)
        record_upload_cache(hits=2, misses=1, duration_seconds=1.5)
        record_recaptcha_duration("UPLOAD_IMAGE", 1.2)
        record_waf_retry("image", recovered=True)
        record_pool_exhausted("image")
        summary = get_runtime_perf_summary()
        self.assertGreaterEqual(summary["warm_tab_hits"], 1)
        self.assertGreaterEqual(summary["upload_cache_hits"], 2)
        self.assertIsNotNone(summary["warm_tab_hit_rate"])
        self.assertIsNotNone(summary["upload_cache_hit_rate"])


class TestWarmTabContentionIdleReaperAndAtPrewarm(unittest.IsolatedAsyncioTestCase):
    async def test_warm_tab_reused_across_projects_for_same_token_and_respects_idle_ttl(self):
        import time as _time

        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        tb._apply_browser_environment_patch = AsyncMock(return_value=True)
        tb._prepare_flow_runtime_page = AsyncMock(return_value=True)

        p1 = _FakePage([
            {"ok": True, "token": "tok-proj-a"},
            {"ok": True, "token": "tok-proj-b"},
        ])
        p2 = _FakePage([{"ok": True, "token": "tok-after-idle"}])
        ctx = _FakeContext([p1, p2])

        with patch.dict(
            os.environ,
            {
                "FLOW2API_BROWSER_WARM_TAB_ENABLED": "true",
                "FLOW2API_BROWSER_WARM_TAB_MAX_SOLVES": "5",
                "FLOW2API_BROWSER_WARM_TAB_IDLE_TTL_SECONDS": "60",
                "FLOW2API_BROWSER_BURST_JITTER_MS": "0",
            },
        ):
            t1 = await tb._execute_captcha(ctx, "proj-A", "sitekey", "UPLOAD_IMAGE", token_id=7)
            self.assertEqual(t1, "tok-proj-a")
            self.assertEqual(ctx.new_page_calls, 1)

            # Different project_id for SAME token_id still reuses the warm tab
            t2 = await tb._execute_captcha(ctx, "proj-B", "sitekey", "IMAGE_GENERATION", token_id=7)
            self.assertEqual(t2, "tok-proj-b")
            self.assertEqual(ctx.new_page_calls, 1)
            self.assertEqual(tb._warm_tab_hits, 1)

            # Strict project mode disables cross-project reuse
            with patch.dict(os.environ, {"FLOW2API_BROWSER_WARM_TAB_STRICT_PROJECT": "true"}):
                self.assertFalse(tb._is_warm_page_reusable("proj-C", 7, "IMAGE_GENERATION"))

            # Idle TTL expiry invalidates warm tab reuse
            tb._warm_page_last_used_at = _time.monotonic() - 120.0
            self.assertFalse(tb._is_warm_page_reusable("proj-A", 7, "IMAGE_GENERATION"))
            t3 = await tb._execute_captcha(ctx, "proj-A", "sitekey", "IMAGE_GENERATION", token_id=7)
            self.assertEqual(t3, "tok-after-idle")
            self.assertTrue(p1.closed)
            self.assertEqual(ctx.new_page_calls, 2)

    async def test_idle_reaper_closes_idle_warm_tab_before_full_browser_recycle(self):
        import time as _time

        svc = BrowserCaptchaService(db=None)
        svc.MAINTENANCE_INTERVAL_SECONDS = 0.01
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        warm_page = _FakePage([])
        tb._warm_page = warm_page
        tb._warm_page_created_at = _time.monotonic() - 200.0
        tb._warm_page_last_used_at = _time.monotonic() - 200.0
        tb.has_shared_browser = lambda: True
        tb.idle_seconds = lambda: 200.0
        tb.recycle_browser = AsyncMock()
        svc._browsers[0] = tb

        with patch.dict(os.environ, {"FLOW2API_BROWSER_WARM_TAB_IDLE_TTL_SECONDS": "60"}):
            task = asyncio.create_task(svc._idle_reaper_loop())
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        self.assertTrue(warm_page.closed)
        self.assertIsNone(tb._warm_page)
        # Browser itself is NOT recycled because idle_seconds (200) < browser_idle_ttl (600)
        tb.recycle_browser.assert_not_awaited()

    async def test_select_browser_id_waits_for_own_slot_without_blocking_other_tokens(self):
        import time as _time

        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 2
        now = _time.monotonic()
        b0 = SimpleNamespace(
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            _shared_bound_token_id=1,
            _warm_page=_FakePage([]),
            _warm_page_last_used_at=now,
            has_warm_page=lambda: True,
        )
        b1 = SimpleNamespace(
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            _shared_bound_token_id=2,
            _warm_page=_FakePage([]),
            _warm_page_last_used_at=now,
            has_warm_page=lambda: True,
        )
        svc._browsers = {0: b0, 1: b1}

        # Token 1 reserves slot 0
        slot_t1_first = await svc._select_browser_id("p1", token_id=1)
        self.assertEqual(slot_t1_first, 0)

        with patch.dict(os.environ, {"FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "0.5"}):
            # Second request for Token 1 should wait for slot 0 rather than stealing Token 2's warm slot 1
            t1_second_task = asyncio.create_task(
                svc._select_browser_id("p2", token_id=1, timeout_seconds=2.0)
            )
            await asyncio.sleep(0.02)
            self.assertFalse(t1_second_task.done())

            # Meanwhile Token 2 arrives behind Token 1's affinity waiter and immediately gets its OWN idle slot 1
            slot_t2 = await asyncio.wait_for(
                svc._select_browser_id("p3", token_id=2, timeout_seconds=1.0),
                timeout=0.2,
            )
            self.assertEqual(slot_t2, 1)

            # Release Token 1's slot 0 -> t1_second_task immediately wakes and reuses slot 0
            await svc._release_slot_reservation(0)
            slot_t1_second = await asyncio.wait_for(t1_second_task, timeout=0.2)
            self.assertEqual(slot_t1_second, 0)

            await svc._release_slot_reservation(0)
            await svc._release_slot_reservation(1)

    async def test_select_browser_id_falls_back_to_lru_foreign_warm_slot_after_grace(self):
        import time as _time

        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 3
        now = _time.monotonic()
        svc._browsers = {
            0: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=1,
                _warm_page=_FakePage([]),
                _warm_page_last_used_at=now,
                has_warm_page=lambda: True,
            ),
            1: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=2,
                _warm_page=_FakePage([]),
                _warm_page_last_used_at=now - 10.0,  # newer
                has_warm_page=lambda: True,
            ),
            2: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=3,
                _warm_page=_FakePage([]),
                _warm_page_last_used_at=now - 90.0,  # oldest (LRU)
                has_warm_page=lambda: True,
            ),
        }
        # Occupy slot 0 (Token 1)
        self.assertEqual(await svc._select_browser_id("p1", token_id=1), 0)

        with patch.dict(os.environ, {"FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "0.05"}):
            # After 50ms grace expires, falls back to LRU foreign warm slot (slot 2)
            selected = await svc._select_browser_id("p2", token_id=1, timeout_seconds=1.0)
            self.assertEqual(selected, 2)

        await svc._release_slot_reservation(0)
        await svc._release_slot_reservation(2)

    def test_upload_concurrency_defaults_to_pipelined_parallel_and_project_affinity(self):
        import time as _time
        from src.services import generation_handler as gh

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLOW2API_UPLOAD_CONCURRENCY", None)
            with patch.object(gh.config, "_config", {"captcha": {"captcha_method": "browser"}}):
                with patch.dict(os.environ, {"FLOW2API_BROWSER_WARM_TAB_ENABLED": "true"}):
                    self.assertEqual(gh._get_upload_concurrency(), 6)
                with patch.dict(os.environ, {"FLOW2API_BROWSER_WARM_TAB_ENABLED": "false"}):
                    self.assertEqual(gh._get_upload_concurrency(), 6)
                with patch.dict(os.environ, {"FLOW2API_UPLOAD_CONCURRENCY": "2"}):
                    self.assertEqual(gh._get_upload_concurrency(), 2)
            with patch.object(gh.config, "_config", {"captcha": {"captcha_method": "yescaptcha"}}):
                self.assertEqual(gh._get_upload_concurrency(), 6)

        # Verify L1 project affinity returns the warmest cached project for the chosen token
        gh._UPLOADED_IMAGE_CACHE.clear()
        try:
            now = _time.time()
            gh._UPLOADED_IMAGE_CACHE[(7, "proj-old", "sha-1")] = ("m1", now - 20)
            gh._UPLOADED_IMAGE_CACHE[(7, "proj-hot", "sha-1")] = ("m2", now - 5)
            gh._UPLOADED_IMAGE_CACHE[(7, "proj-hot", "sha-2")] = ("m3", now - 4)
            gh._UPLOADED_IMAGE_CACHE[(8, "proj-other", "sha-1")] = ("m4", now)

            best_proj = GenerationHandler._find_upload_cache_affinity_project_id(
                7, {"sha-1", "sha-2"}
            )
            self.assertEqual(best_proj, "proj-hot")
            self.assertIsNone(
                GenerationHandler._find_upload_cache_affinity_project_id(9, {"sha-1"})
            )
        finally:
            gh._UPLOADED_IMAGE_CACHE.clear()

    async def test_select_browser_id_waits_for_own_busy_slot_even_with_cold_idle_slot(self):
        import time as _time

        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 2
        now = _time.monotonic()
        # Slot 0 is bound to Token 1 with warm tab; Slot 1 is a completely cold/unbound idle slot
        b0 = SimpleNamespace(
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            _shared_bound_token_id=1,
            _warm_page=_FakePage([]),
            _warm_page_last_used_at=now,
            has_warm_page=lambda: True,
        )
        svc._browsers = {0: b0}

        # Token 1 reserves slot 0
        self.assertEqual(await svc._select_browser_id("p1", token_id=1), 0)

        with patch.dict(os.environ, {"FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "0.5"}):
            # Concurrent upload for Token 1 waits for slot 0 rather than cold-launching slot 1
            t1_second = asyncio.create_task(
                svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0)
            )
            await asyncio.sleep(0.02)
            self.assertFalse(t1_second.done())

            # Releasing slot 0 immediately wakes t1_second onto slot 0
            await svc._release_slot_reservation(0)
            self.assertEqual(await asyncio.wait_for(t1_second, timeout=0.2), 0)
            await svc._release_slot_reservation(0)

    async def test_cold_start_pending_token_prevents_single_token_claiming_all_cold_slots(self):
        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 4
        svc._browsers = {}  # Completely cold restart: no browser objects yet

        with patch.dict(os.environ, {"FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "1.0"}):
            # Token 1's first parallel upload claims cold slot 0
            s0 = await svc._select_browser_id("p1", token_id=1)
            self.assertEqual(s0, 0)
            self.assertEqual(svc._slot_bound_token_id(0), 1)

            # Token 1's 2nd, 3rd, 4th parallel uploads MUST wait on slot 0 instead of booting slots 1-3
            t1_w2 = asyncio.create_task(svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0))
            t1_w3 = asyncio.create_task(svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0))
            t1_w4 = asyncio.create_task(svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0))
            await asyncio.sleep(0.03)
            self.assertFalse(t1_w2.done())
            self.assertFalse(t1_w3.done())
            self.assertFalse(t1_w4.done())

            # Meanwhile Token 2 arrives behind ALL 3 Token 1 waiters and IMMEDIATELY claims cold slot 1
            s_tok2 = await asyncio.wait_for(
                svc._select_browser_id("p2", token_id=2, timeout_seconds=1.0),
                timeout=0.2,
            )
            self.assertEqual(s_tok2, 1)
            self.assertEqual(svc._slot_bound_token_id(1), 2)

            # Simulate slot 0 completing boot & binding token 1, then releasing
            svc._browsers[0] = SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=1,
                _warm_page=_FakePage([]),
                _warm_page_last_used_at=1.0,
                has_warm_page=lambda: True,
            )
            await svc._release_slot_reservation(0)

            # All 3 remaining Token 1 uploads drain cleanly through slot 0
            for waiter in (t1_w2, t1_w3, t1_w4):
                got = await asyncio.wait_for(waiter, timeout=0.3)
                self.assertEqual(got, 0)
                await svc._release_slot_reservation(0)
            await svc._release_slot_reservation(1)

    async def test_multiple_same_token_affinity_waiters_do_not_block_other_token_warm_slot(self):
        import time as _time

        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 2
        now = _time.monotonic()
        svc._browsers = {
            0: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=1,
                _warm_page=_FakePage([]),
                _warm_page_last_used_at=now,
                has_warm_page=lambda: True,
            ),
            1: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=2,
                _warm_page=_FakePage([]),
                _warm_page_last_used_at=now,
                has_warm_page=lambda: True,
            ),
        }

        self.assertEqual(await svc._select_browser_id("p1", token_id=1), 0)
        with patch.dict(os.environ, {"FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "1.0"}):
            # Two waiters for Token 1 stack behind slot 0
            w1 = asyncio.create_task(svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0))
            w2 = asyncio.create_task(svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0))
            await asyncio.sleep(0.03)
            self.assertFalse(w1.done())
            self.assertFalse(w2.done())

            # Token 2 arrives behind BOTH Token 1 waiters and IMMEDIATELY gets its own idle warm slot 1
            s2 = await asyncio.wait_for(
                svc._select_browser_id("p2", token_id=2, timeout_seconds=1.0),
                timeout=0.2,
            )
            self.assertEqual(s2, 1)

            await svc._release_slot_reservation(0)
            self.assertEqual(await asyncio.wait_for(w1, timeout=0.2), 0)
            await svc._release_slot_reservation(0)
            self.assertEqual(await asyncio.wait_for(w2, timeout=0.2), 0)
            await svc._release_slot_reservation(0)
            await svc._release_slot_reservation(1)

    async def test_cold_boot_affinity_uses_longer_grace_than_warm_affinity(self):
        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 3
        # Slot 0 is bound to Token 1 with NO warm page (simulating post-idle cold SPA boot);
        # Slot 1 is bound to Token 3 with NO warm page; Slot 2 is completely cold.
        svc._browsers = {
            0: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=1,
                _warm_page=None,
                _warm_page_last_used_at=0.0,
                has_warm_page=lambda: False,
            ),
            1: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=3,
                _warm_page=None,
                _warm_page_last_used_at=0.0,
                has_warm_page=lambda: False,
            ),
        }

        # First upload for Token 1 starts cold boot on Slot 0
        self.assertEqual(await svc._select_browser_id("p1", token_id=1), 0)

        with patch.dict(
            os.environ,
            {
                "FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "0.04",
                "FLOW2API_BROWSER_COLD_AFFINITY_WAIT_SECONDS": "0.35",
            },
        ):
            # Parallel upload for Token 1 MUST keep waiting past the 40ms warm grace
            # while Slot 0 is cold-booting, instead of stampeding onto Slot 1/Slot 2.
            waiter = asyncio.create_task(
                svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0)
            )
            await asyncio.sleep(0.09)
            self.assertFalse(waiter.done())

            # Once Slot 0 completes its cold boot and releases, waiter gets Slot 0
            svc._browsers[0].has_warm_page = lambda: True
            await svc._release_slot_reservation(0)
            self.assertEqual(await asyncio.wait_for(waiter, timeout=0.2), 0)
            await svc._release_slot_reservation(0)

        # Verify explicit cold-boot grace fallback still fires if cold boot stalls
        svc._browsers[0].has_warm_page = lambda: False
        self.assertEqual(await svc._select_browser_id("p1", token_id=1), 0)
        with patch.dict(
            os.environ,
            {
                "FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "0.02",
                "FLOW2API_BROWSER_COLD_AFFINITY_WAIT_SECONDS": "0.06",
            },
        ):
            fallback_slot = await svc._select_browser_id(
                "p1", token_id=1, timeout_seconds=1.0
            )
            self.assertIn(fallback_slot, {1, 2})
            await svc._release_slot_reservation(fallback_slot)
        await svc._release_slot_reservation(0)

    async def test_other_token_claims_idle_foreign_cold_slot_behind_affinity_waiters(self):
        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 2
        # Both slots already exist (e.g. post-prewarm after warm tab idle reaper):
        # Slot 0 bound to Token 1 (cold tab), Slot 1 bound to cooled-down Token 4 (cold tab).
        svc._browsers = {
            0: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=1,
                _warm_page=None,
                _warm_page_last_used_at=0.0,
                has_warm_page=lambda: False,
            ),
            1: SimpleNamespace(
                is_busy=lambda: False,
                has_shared_browser=lambda: True,
                _shared_bound_token_id=4,
                _warm_page=None,
                _warm_page_last_used_at=0.0,
                has_warm_page=lambda: False,
            ),
        }

        self.assertEqual(await svc._select_browser_id("p1", token_id=1), 0)
        with patch.dict(
            os.environ,
            {
                "FLOW2API_BROWSER_AFFINITY_WAIT_SECONDS": "0.5",
                "FLOW2API_BROWSER_COLD_AFFINITY_WAIT_SECONDS": "1.0",
            },
        ):
            t1_waiter = asyncio.create_task(
                svc._select_browser_id("p1", token_id=1, timeout_seconds=2.0)
            )
            await asyncio.sleep(0.03)
            self.assertFalse(t1_waiter.done())

            # Token 2 (no bound slot) arrives behind Token 1's affinity waiter and
            # immediately claims idle cold foreign Slot 1 without waiting on Slot 0.
            s2 = await asyncio.wait_for(
                svc._select_browser_id("p2", token_id=2, timeout_seconds=1.0),
                timeout=0.2,
            )
            self.assertEqual(s2, 1)

            await svc._release_slot_reservation(0)
            self.assertEqual(await asyncio.wait_for(t1_waiter, timeout=0.2), 0)
            await svc._release_slot_reservation(0)
            await svc._release_slot_reservation(1)

    async def test_flow_current_upload_image_releases_browser_slot_before_http_upload(self):
        from src.services.flow_client import FlowClient

        events = []
        client = FlowClient.__new__(FlowClient)
        client.db = None
        client.timeout = 120

        async def _fake_recaptcha(project_id, action, **kwargs):
            events.append("recaptcha_done")
            return ("recap-tok-123", "2:req-abc")

        async def _fake_release(browser_id):
            events.append(f"slot_released:{browser_id}")

        async def _fake_rpc(**kwargs):
            events.append(f"rpc_start:{kwargs.get('rpc_id')}")
            return ["https://flow.google.com/image/11111111-2222-3333-4444-555555555555"]

        client._get_recaptcha_token = _fake_recaptcha
        client._notify_browser_captcha_request_finished = _fake_release
        client._current_rpc = _fake_rpc

        media_id = await client.upload_image(
            at="at",
            image_bytes=b"\x89PNG\r\n\x1a\n" + b"0" * 32,
            aspect_ratio="IMAGE_ASPECT_RATIO_SQUARE",
            project_id="proj-1",
            token_id=7,
            google_cookies="SID=1",
        )
        self.assertEqual(media_id, "11111111-2222-3333-4444-555555555555")
        # Browser slot MUST be released BEFORE maseQ HTTP upload starts, and only once
        self.assertEqual(
            events,
            ["recaptcha_done", "slot_released:2:req-abc", "rpc_start:maseQ"],
        )

    async def test_flow_current_upload_image_reports_waf_error_on_released_slot(self):
        from src.services import flow_current as fc_mod
        from src.services.flow_client import FlowClient

        client = FlowClient.__new__(FlowClient)
        client.db = None
        client.timeout = 120
        client._get_recaptcha_token = AsyncMock(return_value=("recap-tok-123", "1:req-def"))
        client._notify_browser_captcha_request_finished = AsyncMock()
        client._current_rpc = AsyncMock(
            side_effect=RuntimeError("Flow frontend RPC rejected: PUBLIC_ERROR_UNUSUAL_ACTIVITY")
        )

        fake_svc = SimpleNamespace(report_error=AsyncMock())
        with patch.object(fc_mod.config, "_config", {"captcha": {"captcha_method": "browser"}}):
            with patch(
                "src.services.browser_captcha.BrowserCaptchaService.get_instance",
                new=AsyncMock(return_value=fake_svc),
            ):
                with self.assertRaises(RuntimeError):
                    await client.upload_image(
                        at="at",
                        image_bytes=b"\x89PNG\r\n\x1a\n" + b"0" * 32,
                        aspect_ratio="IMAGE_ASPECT_RATIO_SQUARE",
                        project_id="proj-1",
                        token_id=7,
                        google_cookies="SID=1",
                    )
        fake_svc.report_error.assert_awaited_once()
        args, kwargs = fake_svc.report_error.await_args
        self.assertEqual(args[0], 1)
        self.assertIn("PUBLIC_ERROR_UNUSUAL_ACTIVITY", kwargs["error_reason"])

    async def test_at_validation_ttl_and_background_prewarm_preserve_hot_cache(self):
        import time as _time
        from datetime import datetime, timedelta, timezone

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "test.db"))
            await db.init_db()
            try:
                tid = await db.add_token(
                    Token(
                        st="st-1",
                        at="at-valid",
                        at_expires=datetime.now(timezone.utc) + timedelta(hours=2),
                        email="u@example.com",
                        is_active=True,
                        google_cookies="SID=1",
                    )
                )
                flow = MagicMock()
                flow.proxy_manager = None
                tm = TokenManager(db=db, flow_client=flow)
                tm._get_credits_for_token = AsyncMock(
                    return_value={"credits": 500, "userPaygateTier": "PAYGATE_TIER_TWO"}
                )
                tm.persist_rotated_cookies = AsyncMock()

                # Default TTL is 1800s (30 min)
                self.assertEqual(tm._get_at_validation_ttl_seconds(), 1800)

                # Cold pre-warm populates _at_validation_cache
                warmed = await tm.warm_at_validation_cache()
                self.assertEqual(warmed, 1)
                self.assertTrue(tm._has_recent_at_validation(tid))
                self.assertEqual(tm._get_credits_for_token.await_count, 1)

                # Hot-path ensure_valid_token skips upstream call
                tok = await db.get_token(tid)
                await tm.ensure_valid_token(tok)
                self.assertEqual(tm._get_credits_for_token.await_count, 1)

                # Near-expiry pre-warm refreshes in background WITHOUT clearing valid cache first
                tm._at_validation_cache[tid] = _time.monotonic() + 60.0
                saw_valid_during_refresh = False

                async def slow_credits(t, at):
                    nonlocal saw_valid_during_refresh
                    saw_valid_during_refresh = tm._has_recent_at_validation(tid)
                    return {"credits": 500, "userPaygateTier": "PAYGATE_TIER_TWO"}

                tm._get_credits_for_token = AsyncMock(side_effect=slow_credits)
                warmed2 = await tm.warm_at_validation_cache(refresh_margin_seconds=180)
                self.assertEqual(warmed2, 1)
                self.assertTrue(saw_valid_during_refresh)
                self.assertGreater(tm._at_validation_cache[tid], _time.monotonic() + 1000.0)
            finally:
                await db.close()

    async def test_l2_upload_cache_startup_preload_and_l2_affinity_fallback(self):
        from src.services import generation_handler as gh

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "test.db"))
            await db.init_db()
            gh._UPLOADED_IMAGE_CACHE.clear()
            try:
                await db.upsert_uploaded_image_media_id(1, "proj-old", "sha-a", "m-1")
                await db.upsert_uploaded_image_media_id(2, "proj-hot", "sha-a", "m-2")
                await db.upsert_uploaded_image_media_id(2, "proj-hot", "sha-b", "m-3")

                handler = GenerationHandler.__new__(GenerationHandler)
                handler.db = db

                # Startup preload hydrates L1 from SQLite
                loaded = await handler.preload_uploaded_image_cache()
                self.assertEqual(loaded, 3)
                self.assertEqual(
                    GenerationHandler._find_upload_cache_affinity_token_id({"sha-a", "sha-b"}),
                    2,
                )
                self.assertEqual(
                    GenerationHandler._find_upload_cache_affinity_project_id(2, {"sha-a", "sha-b"}),
                    "proj-hot",
                )

                # Clearing L1 still resolves affinity via indexed L2 SQLite fallback
                gh._UPLOADED_IMAGE_CACHE.clear()
                tok_hit = await handler._find_upload_cache_affinity_token_id_async({"sha-a", "sha-b"})
                self.assertEqual(tok_hit, 2)
                proj_hit = await handler._find_upload_cache_affinity_project_id_async(
                    2, {"sha-a", "sha-b"}
                )
                self.assertEqual(proj_hit, "proj-hot")
            finally:
                gh._UPLOADED_IMAGE_CACHE.clear()
                await db.close()

    def test_warm_tab_max_solves_default_and_proxy_dns_fast_fail(self):
        from src.services.flow_client import FlowClient

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLOW2API_BROWSER_WARM_TAB_MAX_SOLVES", None)
            self.assertEqual(TokenBrowser._get_warm_tab_max_solves(), 36)

        client = FlowClient.__new__(FlowClient)
        for err in (
            "Failed to perform, curl: (5) Could not resolve proxy: egress.minpeter.internal",
            "curl: (7) Failed to connect to proxy port 1080",
            "curl: (97) Can't complete SOCKS5 connection",
            "CONNECT tunnel failed, response 502",
        ):
            self.assertIsNone(client._get_retry_reason(err), f"Should fast-fail on: {err}")

    async def test_staggered_warm_tab_prewarm_skips_busy_slots_and_warms_idle(self):
        t1 = Token(id=1, st="st-1", email="a@test.com", is_active=True, current_project_id="proj-1", google_cookies="SID=1")
        t2 = Token(id=2, st="st-2", email="b@test.com", is_active=True, current_project_id="proj-2", google_cookies="SID=2")
        fake_db = SimpleNamespace(get_active_tokens=AsyncMock(return_value=[t1, t2]))
        svc = BrowserCaptchaService(db=fake_db)
        svc._browser_count = 2

        b0 = SimpleNamespace(
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            _shared_bound_token_id=1,
            has_warm_page=lambda: False,
            prewarm_warm_tab=AsyncMock(return_value=True),
        )
        b1 = SimpleNamespace(
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            _shared_bound_token_id=2,
            has_warm_page=lambda: False,
            prewarm_warm_tab=AsyncMock(return_value=True),
        )
        svc._browsers = {0: b0, 1: b1}
        # Occupy slot 0 (token 1) so prewarm MUST skip slot 0 and warm only slot 1
        svc._reserve_slot_locked(0, token_id=1)
        try:
            warmed = await svc._prewarm_warm_tabs_background(stagger_seconds=0.0)
            self.assertEqual(warmed, 1)
            b0.prewarm_warm_tab.assert_not_awaited()
            b1.prewarm_warm_tab.assert_awaited_once()
            self.assertEqual(svc._slot_reservations.get(1, 0), 0)
        finally:
            await svc._release_slot_reservation(0)

    def test_pr217_number_of_images_extraction_and_pr220_pro_image_tier(self):
        from src.api.routes import _extract_request_count_and_seed
        from src.core.account_tiers import PAYGATE_TIER_TWO, get_required_paygate_tier_for_model
        from src.core.models import (
            ChatCompletionRequest,
            GeminiContent,
            GeminiGenerateContentRequest,
            GeminiPart,
            GenerationConfigParam,
            ImageConfig,
        )

        req_oai = ChatCompletionRequest(model="gemini-3.1-flash-image", n=3)
        self.assertEqual(_extract_request_count_and_seed(req_oai)[0], 3)

        req_gem_cand = GeminiGenerateContentRequest(
            contents=[GeminiContent(parts=[GeminiPart(text="hi")])],
            generationConfig=GenerationConfigParam(candidateCount=4),
        )
        self.assertEqual(_extract_request_count_and_seed(req_gem_cand)[0], 4)

        req_gem_imgcfg = GeminiGenerateContentRequest(
            contents=[GeminiContent(parts=[GeminiPart(text="hi")])],
            generationConfig=GenerationConfigParam(
                imageConfig=ImageConfig(numberOfImages=2)
            ),
        )
        self.assertEqual(_extract_request_count_and_seed(req_gem_imgcfg)[0], 2)

        self.assertEqual(
            get_required_paygate_tier_for_model("gemini-3.0-pro-image-landscape"),
            PAYGATE_TIER_TWO,
        )
        self.assertEqual(
            get_required_paygate_tier_for_model("nano-banana-pro"),
            PAYGATE_TIER_TWO,
        )

    async def test_token_browser_prewarm_warm_tab_unpacks_shared_browser_tuple(self):
        tb = TokenBrowser(0, "/tmp/test-prewarm-slot-0", db=None)
        fake_page = SimpleNamespace(
            is_closed=lambda: False,
            add_init_script=AsyncMock(),
            close=AsyncMock(),
        )
        fake_context = SimpleNamespace(new_page=AsyncMock(return_value=fake_page))
        tb._get_or_create_shared_browser = AsyncMock(
            return_value=("pw", "browser", fake_context)
        )
        tb._apply_browser_environment_patch = AsyncMock()
        tb._prepare_flow_runtime_page = AsyncMock(return_value=True)

        ok = await tb.prewarm_warm_tab(
            "proj-1", "site-key", token_id=1, token_proxy_url=None
        )
        self.assertTrue(ok)
        fake_context.new_page.assert_awaited_once()
        self.assertIs(tb._warm_page, fake_page)
        self.assertEqual(tb._warm_page_solve_count, 0)
        self.assertTrue(tb._is_warm_page_reusable("proj-1", 1, "UPLOAD_IMAGE"))

    async def test_token_browser_prewarm_warm_tab_rejects_about_marketing_redirect(self):
        tb = TokenBrowser(2, "/tmp/test-prewarm-slot-2", db=None)
        fake_page = SimpleNamespace(
            url="https://flow.google.com/about",
            is_closed=lambda: False,
            add_init_script=AsyncMock(),
            close=AsyncMock(),
        )
        fake_context = SimpleNamespace(new_page=AsyncMock(return_value=fake_page))
        tb._get_or_create_shared_browser = AsyncMock(
            return_value=("pw", "browser", fake_context)
        )
        tb._apply_browser_environment_patch = AsyncMock()
        tb._prepare_flow_runtime_page = AsyncMock(return_value=True)

        ok = await tb.prewarm_warm_tab(
            "proj-4", "site-key", token_id=4, token_proxy_url=None
        )
        self.assertFalse(ok)
        self.assertIsNone(tb._warm_page)
        fake_page.close.assert_awaited_once()

    def test_warm_tab_ttl_defaults_survive_multi_token_gaps_and_precede_browser_idle_ttl(self):
        from src.core.config import Config

        cfg = Config()
        cfg._config = {}
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLOW2API_BROWSER_WARM_TAB_TTL_SECONDS", None)
            os.environ.pop("FLOW2API_BROWSER_WARM_TAB_IDLE_TTL_SECONDS", None)
            os.environ.pop("FLOW2API_BROWSER_IDLE_TTL_SECONDS", None)
            self.assertEqual(TokenBrowser._get_warm_tab_ttl_seconds(), 2700.0)
            self.assertEqual(TokenBrowser._get_warm_tab_idle_ttl_seconds(), 1500.0)
            self.assertEqual(cfg.browser_idle_ttl_seconds, 3600)
            # Idle warm-tab reaper runs before max warm-tab TTL and full browser recycle
            self.assertLess(
                TokenBrowser._get_warm_tab_idle_ttl_seconds(),
                TokenBrowser._get_warm_tab_ttl_seconds(),
            )
            self.assertLess(
                TokenBrowser._get_warm_tab_ttl_seconds(),
                float(cfg.browser_idle_ttl_seconds),
            )

        with patch.dict(os.environ, {"FLOW2API_BROWSER_IDLE_TTL_SECONDS": "1200"}, clear=False):
            self.assertEqual(cfg.browser_idle_ttl_seconds, 1200)

        with patch.dict(os.environ, {"FLOW2API_BROWSER_IDLE_TTL_SECONDS": "10"}, clear=False):
            self.assertEqual(cfg.browser_idle_ttl_seconds, 60)

    async def test_prewarm_defers_for_live_waiters_then_warms_remaining_slots(self):
        t1 = Token(id=1, st="st-1", email="a@test.com", is_active=True, current_project_id="proj-1", google_cookies="SID=1")
        t2 = Token(id=2, st="st-2", email="b@test.com", is_active=True, current_project_id="proj-2", google_cookies="SID=2")
        fake_db = SimpleNamespace(get_active_tokens=AsyncMock(return_value=[t1, t2]))
        svc = BrowserCaptchaService(db=fake_db)
        svc._browser_count = 2

        b0 = SimpleNamespace(
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            _shared_bound_token_id=1,
            has_warm_page=lambda: True,  # already warmed by live traffic
            prewarm_warm_tab=AsyncMock(return_value=True),
        )
        b1 = SimpleNamespace(
            is_busy=lambda: False,
            has_shared_browser=lambda: True,
            _shared_bound_token_id=2,
            has_warm_page=lambda: False,
            prewarm_warm_tab=AsyncMock(return_value=True),
        )
        svc._browsers = {0: b0, 1: b1}

        # Simulate live traffic holding _slot_waiters briefly when prewarm starts
        async with svc._slot_condition:
            svc._slot_waiters.append(999)

        async def _clear_waiter():
            await asyncio.sleep(0.03)
            async with svc._slot_condition:
                svc._slot_waiters.clear()
                svc._slot_condition.notify_all()

        releaser = asyncio.create_task(_clear_waiter())
        try:
            warmed = await svc._prewarm_warm_tabs_background(
                stagger_seconds=0.0,
                waiter_defer_seconds=2.0,
            )
            await releaser
        finally:
            if not releaser.done():
                releaser.cancel()

        # Token 1 was already warm (not re-warmed); Token 2 deferred and then warmed!
        self.assertEqual(warmed, 1)
        b0.prewarm_warm_tab.assert_not_awaited()
        b1.prewarm_warm_tab.assert_awaited_once()
        self.assertEqual(svc._slot_reservations.get(1, 0), 0)

    async def test_affinity_load_cap_spills_unlimited_concurrency_burst(self):
        from src.services.concurrency_manager import ConcurrencyManager
        from src.services.load_balancer import LoadBalancer

        t1 = Token(
            id=1, st="s1", email="t1@example.com",
            user_paygate_tier="PAYGATE_TIER_TWO", is_active=True,
            image_enabled=True, image_concurrency=-1,
        )
        t2 = Token(
            id=2, st="s2", email="t2@example.com",
            user_paygate_tier="PAYGATE_TIER_TWO", is_active=True,
            image_enabled=True, image_concurrency=-1,
        )
        tm = SimpleNamespace(
            get_active_tokens=AsyncMock(return_value=[t1, t2]),
            ensure_valid_token=AsyncMock(side_effect=lambda t: t),
            needs_at_refresh=MagicMock(return_value=False),
            db=None,
        )
        cm = ConcurrencyManager()
        await cm.initialize([t1, t2])
        lb = LoadBalancer(tm, cm)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))

        with patch("src.services.load_balancer.config") as mock_cfg:
            mock_cfg.call_logic_mode = "default"
            # (0, 0) -> affinity token 1 wins
            s1 = await lb.select_token(
                for_image_generation=True, model="nano-banana-3",
                track_pending=True, preferred_tiebreak_token_id=1,
            )
            self.assertEqual(s1.id, 1)

            # (1, 0) -> 1-level overlap allowed on warm token 1
            s2 = await lb.select_token(
                for_image_generation=True, model="nano-banana-3",
                track_pending=True, preferred_tiebreak_token_id=1,
            )
            self.assertEqual(s2.id, 1)

            # (2, 0) -> MUST spill to idle token 2 instead of piling onto token 1!
            s3 = await lb.select_token(
                for_image_generation=True, model="nano-banana-3",
                track_pending=True, preferred_tiebreak_token_id=1,
            )
            self.assertEqual(s3.id, 2)

            # (2, 1) -> STILL spills to token 2 to balance (2, 2)
            s4 = await lb.select_token(
                for_image_generation=True, model="nano-banana-3",
                track_pending=True, preferred_tiebreak_token_id=1,
            )
            self.assertEqual(s4.id, 2)

            # (2, 2) -> equal load again, affinity tiebreak picks token 1
            s5 = await lb.select_token(
                for_image_generation=True, model="nano-banana-3",
                track_pending=True, preferred_tiebreak_token_id=1,
            )
            self.assertEqual(s5.id, 1)

    async def test_egress_failover_ignores_stale_slot_cascade_failures(self):
        import json
        import tempfile
        from pathlib import Path
        from src.services.egress_failover import EgressFailoverManager

        chain = [
            "city=jp-tyo;sess=flow-t2;ttl=24h;health=flow2api",
            "city=jp-osa;sess=flow-t2-b;ttl=24h;health=flow2api",
            "cc=jp;sess=flow-t2-c;ttl=24h;health=flow2api",
        ]
        state = {
            "proxy_url": f"http://{chain[0]}:x@egress.minpeter.internal:3128",
            "captcha_proxy_url": f"http://{chain[0]}:x@egress.minpeter.internal:3128",
        }

        def _make_tok():
            return Token(
                id=2, st="st-2", email="crit2@example.com", is_active=True,
                proxy_url=state["proxy_url"], captcha_proxy_url=state["captcha_proxy_url"],
            )

        async def _update_token(tid, **kwargs):
            if "proxy_url" in kwargs:
                state["proxy_url"] = kwargs["proxy_url"]
            if "captcha_proxy_url" in kwargs:
                state["captcha_proxy_url"] = kwargs["captcha_proxy_url"]

        fake_db = SimpleNamespace(
            get_token=AsyncMock(side_effect=lambda tid: _make_tok()),
            get_all_tokens=AsyncMock(side_effect=lambda: [_make_tok()]),
            update_token=AsyncMock(side_effect=_update_token),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "failure_threshold": 3,
                        "risk_failure_threshold": 1,
                        "proxy_host": "egress.minpeter.internal:3128",
                        "proxy_password": "x",
                        "chains": {"crit2@example.com": chain},
                    }
                ),
                encoding="utf-8",
            )
            mgr = EgressFailoverManager(fake_db, config_path=cfg_path, alert_notifier=None)
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            old_url = state["proxy_url"]
            # 1) First hard 502 on chain[0] promotes cleanly to chain[1]
            promoted = await mgr.record_proxy_failure(
                2,
                "Failed to perform, curl: (56) CONNECT tunnel failed, response 502",
                failed_proxy_url=old_url,
            )
            self.assertEqual(promoted, chain[1])
            self.assertIn(chain[1], state["proxy_url"])
            self.assertTrue(mgr.is_slot_breaker_open(chain[0]))
            self.assertFalse(mgr.is_slot_breaker_open(chain[1]))

            # 2) Stale parallel 502 arriving later for old_url MUST be ignored (no cascade to chain[2]!)
            stale_promoted = await mgr.record_proxy_failure(
                2,
                "Failed to perform, curl: (56) CONNECT tunnel failed, response 502",
                failed_proxy_url=old_url,
            )
            self.assertIsNone(stale_promoted)
            self.assertIn(chain[1], state["proxy_url"])
            self.assertFalse(mgr.is_slot_breaker_open(chain[1]))

            # 3) Stale risk rejection for old_url MUST also be ignored
            stale_risk = await mgr.record_risk_rejection(
                2, "TOO_MUCH_TRAFFIC", failed_proxy_url=old_url
            )
            self.assertIsNone(stale_risk)
            self.assertIn(chain[1], state["proxy_url"])
            self.assertFalse(mgr.is_slot_breaker_open(chain[1]))

    async def test_credits_reset_at_persistence_dashboard_stats_and_metrics(self):
        import tempfile
        from datetime import datetime, timezone
        from pathlib import Path
        from src.core.database import Database
        from src.core.models import Token
        from src.core.monitoring import TOKEN_CREDITS_RESET_TIMESTAMP, _to_timestamp
        from src.services.token_manager import TokenManager

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=str(Path(tmpdir) / "credits_reset.db"), pool_connections=False)
            await db.init_db()
            try:
                t1_reset = datetime(2027, 1, 1, 2, 49, 2, tzinfo=timezone.utc)
                t2_reset = datetime(2027, 1, 12, 8, 55, 37, tzinfo=timezone.utc)

                tid1 = await db.add_token(
                    Token(
                        st="frontend-test-1",
                        at="frontend-session",
                        email="u1@example.com",
                        login_account="u1@example.com",
                        google_cookies="cookie-1",
                        credits=22762,
                        credits_reset_at=t1_reset,
                        user_paygate_tier="PAYGATE_TIER_TWO",
                        is_active=True,
                    )
                )
                tid2 = await db.add_token(
                    Token(
                        st="frontend-test-2",
                        at="frontend-session",
                        email="u2@example.com",
                        login_account="u2@example.com",
                        google_cookies="cookie-2",
                        credits=16730,
                        credits_reset_at=None,
                        user_paygate_tier="PAYGATE_TIER_TWO",
                        is_active=True,
                    )
                )

                # Verify TokenManager.refresh_credits persists nextRefreshAt
                fake_flow = SimpleNamespace(
                    get_credits=AsyncMock(
                        return_value={
                            "credits": 16500,
                            "userPaygateTier": "PAYGATE_TIER_TWO",
                            "nextRefreshAt": int(t2_reset.timestamp()),
                        }
                    )
                )
                tm = TokenManager(db, fake_flow)
                tm.ensure_valid_token = AsyncMock(side_effect=lambda tok: tok)
                tm.persist_rotated_cookies = AsyncMock()

                refreshed = await tm.refresh_credits(tid2)
                self.assertEqual(refreshed, 16500)
                tok2 = await db.get_token(tid2)
                self.assertIsNotNone(tok2.credits_reset_at)
                self.assertEqual(int(_to_timestamp(tok2.credits_reset_at)), int(t2_reset.timestamp()))

                # Partial response omitting nextRefreshAt must preserve existing credits_reset_at
                fake_flow.get_credits = AsyncMock(
                    return_value={
                        "credits": 16400,
                        "userPaygateTier": "PAYGATE_TIER_TWO",
                        "nextRefreshAt": None,
                    }
                )
                await tm.refresh_credits(tid2)
                tok2_after = await db.get_token(tid2)
                self.assertEqual(tok2_after.credits, 16400)
                self.assertEqual(
                    int(_to_timestamp(tok2_after.credits_reset_at)),
                    int(t2_reset.timestamp()),
                )

                # Dashboard stats include active_credits & earliest_credits_reset_at
                stats = await db.get_dashboard_stats()
                self.assertEqual(stats["active_credits"], 22762 + 16400)
                self.assertEqual(stats["earliest_credits_reset_at"], t1_reset.isoformat())

                # Metric gauge accepts the parsed timestamp cleanly
                TOKEN_CREDITS_RESET_TIMESTAMP.labels(token_id=str(tid1)).set(
                    _to_timestamp(t1_reset)
                )
                self.assertEqual(
                    int(TOKEN_CREDITS_RESET_TIMESTAMP.labels(token_id=str(tid1))._value.get()),
                    int(t1_reset.timestamp()),
                )
            finally:
                await db.close()

    async def test_upsample_image_releases_slot_and_reports_waf_error_and_8k_tier(self):
        from src.core.account_tiers import (
            PAYGATE_TIER_ONE,
            PAYGATE_TIER_TWO,
            supports_model_for_tier,
        )
        from src.services.flow_client import FlowClient

        # -8k must be permitted for Ultra (PAYGATE_TIER_TWO) and blocked for Plus (PAYGATE_TIER_ONE)
        self.assertTrue(
            supports_model_for_tier("gemini-3.1-flash-image-thinking-low-square-8k", PAYGATE_TIER_TWO)
        )
        self.assertFalse(
            supports_model_for_tier("gemini-3.1-flash-image-thinking-low-square-8k", PAYGATE_TIER_ONE)
        )

        # Verify upsample_image releases browser slot before SPrCad and reports WAF error on rejection
        events = []
        fc = FlowClient(proxy_manager=None)
        fc.db = None

        async def _fake_get_recaptcha(*args, **kwargs):
            events.append("get_recaptcha")
            return "tok-abc", 2

        async def _fake_finished(bid, **kwargs):
            events.append(("finished", bid))

        async def _fake_rpc(*args, **kwargs):
            events.append(("rpc", kwargs.get("rpc_id")))
            raise RuntimeError("Flow frontend RPC rejected: rpc=SPrCad, error=PUBLIC_ERROR_UNUSUAL_ACTIVITY")

        fc._get_recaptcha_token = _fake_get_recaptcha
        fc._notify_browser_captcha_request_finished = _fake_finished
        fc._current_rpc = _fake_rpc

        fake_browser_svc = SimpleNamespace(report_error=AsyncMock())
        with patch.object(
            BrowserCaptchaService, "get_instance", new=AsyncMock(return_value=fake_browser_svc)
        ):
            with patch("src.services.flow_current.config._config", {"captcha": {"captcha_method": "browser"}}):
                with self.assertRaises(RuntimeError):
                    await fc.upsample_image(
                        at="frontend",
                        project_id="proj-1",
                        media_id="media-1",
                        target_resolution="UPSAMPLE_IMAGE_RESOLUTION_4K",
                        token_id=4,
                    )

        # Slot released BEFORE SPrCad RPC, and WAF error reported to slot 2
        self.assertEqual(events, ["get_recaptcha", ("finished", 2), ("rpc", "SPrCad")])
        fake_browser_svc.report_error.assert_awaited_once()
        self.assertEqual(fake_browser_svc.report_error.await_args.args[0], 2)

        # Verify decompose_image_layers (b7qELb) and generate_svg_layers (NY6MHc) share the same behavior
        for method_name, expected_rpc, kwargs in [
            ("decompose_image_layers", "b7qELb", {"at": "frontend", "project_id": "proj-1", "media_id": "media-1"}),
            ("generate_svg_layers", "NY6MHc", {"at": "frontend", "project_id": "proj-1", "prompt": "a logo"}),
        ]:
            events.clear()
            fake_browser_svc.report_error.reset_mock()
            with patch.object(
                BrowserCaptchaService, "get_instance", new=AsyncMock(return_value=fake_browser_svc)
            ):
                with patch("src.services.flow_current.config._config", {"captcha": {"captcha_method": "browser"}}):
                    with self.assertRaises(RuntimeError):
                        await getattr(fc, method_name)(**kwargs)
            self.assertEqual(events, ["get_recaptcha", ("finished", 2), ("rpc", expected_rpc)])
            fake_browser_svc.report_error.assert_awaited_once()


class TestBrowserViewportCapping(unittest.TestCase):
    def test_headed_xvfb_screen_caps_candidate_resolutions(self):
        env = {"XVFB_SCREEN": "1440x900x24"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("FLOW2API_BROWSER_MAX_VIEWPORT", None)
            with patch("src.services.browser_captcha.config._config", {"captcha": {"browser_headless": False}}):
                candidates = TokenBrowser._resolve_candidate_resolutions()
                self.assertTrue(candidates)
                for w, h in candidates:
                    self.assertLessEqual(w, 1440)
                    self.assertLessEqual(h, 900)
                self.assertNotIn((2736, 1824), candidates)
                self.assertNotIn((3840, 2160), candidates)

                tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
                for _ in range(30):
                    tb._refresh_browser_profile()
                    self.assertLessEqual(tb._profile_viewport["width"], 1440)
                    self.assertLessEqual(tb._profile_viewport["height"], 900)
                    self.assertGreaterEqual(tb._profile_viewport["height"], 600)

    def test_explicit_max_viewport_override_and_unlimited(self):
        with patch.dict(
            os.environ,
            {"XVFB_SCREEN": "1440x900x24", "FLOW2API_BROWSER_MAX_VIEWPORT": "1920x1080"},
            clear=False,
        ):
            candidates = TokenBrowser._resolve_candidate_resolutions()
            self.assertIn((1920, 1080), candidates)
            self.assertNotIn((2736, 1824), candidates)

        with patch.dict(
            os.environ,
            {"XVFB_SCREEN": "1440x900x24", "FLOW2API_BROWSER_MAX_VIEWPORT": "unlimited"},
            clear=False,
        ):
            candidates = TokenBrowser._resolve_candidate_resolutions()
            self.assertEqual(candidates, list(TokenBrowser.RESOLUTIONS))

        with patch.dict(
            os.environ,
            {"FLOW2API_BROWSER_MAX_VIEWPORT": "900x650"},
            clear=False,
        ):
            candidates = TokenBrowser._resolve_candidate_resolutions()
            self.assertEqual(candidates, [(900, 650)])


class TestMonitoringInflightIncludesLoadBalancerPending(unittest.IsolatedAsyncioTestCase):
    async def test_update_main_runtime_metrics_includes_load_balancer_pending(self):
        from src.core import monitoring
        from src.services.concurrency_manager import ConcurrencyManager
        from src.services.load_balancer import LoadBalancer

        cm = ConcurrencyManager()
        lb = LoadBalancer(token_manager=MagicMock(), concurrency_manager=cm)
        # Simulate track_pending=True (reserve=False) active requests plus 1 reserved slot
        await lb._add_pending(1, True, False)
        await lb._add_pending(1, True, False)
        await lb._add_pending(2, False, True)
        await cm.acquire_image(2)

        fake_db = MagicMock()
        fake_db.get_all_tokens_with_stats = AsyncMock(
            return_value=[
                {"id": 1, "is_active": True, "at": "at1", "credits": 100},
                {"id": 2, "is_active": True, "at": "at2", "credits": 200},
            ]
        )
        fake_db.get_dashboard_stats = AsyncMock(return_value={})
        fake_db.get_quota_telemetry_summary = AsyncMock(return_value={})

        await monitoring.update_main_runtime_metrics(
            fake_db, concurrency_manager=cm, load_balancer=lb
        )

        self.assertEqual(monitoring.IMAGE_INFLIGHT_TOTAL._value.get(), 3.0)
        self.assertEqual(monitoring.VIDEO_INFLIGHT_TOTAL._value.get(), 1.0)
        self.assertEqual(
            monitoring.TOKEN_IMAGE_INFLIGHT.labels(token_id="1")._value.get(), 2.0
        )
        self.assertEqual(
            monitoring.TOKEN_IMAGE_INFLIGHT.labels(token_id="2")._value.get(), 1.0
        )
        self.assertEqual(
            monitoring.TOKEN_VIDEO_INFLIGHT.labels(token_id="2")._value.get(), 1.0
        )

        # Release pending and confirm metrics return cleanly to reserved-only baseline
        await lb.release_pending(1, for_image_generation=True)
        await lb.release_pending(1, for_image_generation=True)
        await lb.release_pending(2, for_video_generation=True)
        await cm.release_image(2)
        await monitoring.update_main_runtime_metrics(
            fake_db, concurrency_manager=cm, load_balancer=lb
        )
        self.assertEqual(monitoring.IMAGE_INFLIGHT_TOTAL._value.get(), 0.0)
        self.assertEqual(monitoring.VIDEO_INFLIGHT_TOTAL._value.get(), 0.0)


class TestCentralizedRecaptchaAndVideoWafMetrics(unittest.IsolatedAsyncioTestCase):
    async def test_get_recaptcha_token_records_duration_for_all_actions_without_double_counting(self):
        from src.services.flow_client import FlowClient

        client = FlowClient(proxy_manager=None)
        with patch.object(
            client,
            "_get_recaptcha_token_impl",
            new=AsyncMock(return_value=("rc-tok", "browser:0:lease-1")),
        ), patch("src.core.monitoring.record_recaptcha_duration") as mock_rec:
            for action in ("IMAGE_GENERATION", "UPLOAD_IMAGE", "VIDEO_GENERATION", "AUDIO_GENERATION"):
                tok, bid = await client._get_recaptcha_token(
                    "proj-1", action=action, token_id=1
                )
                self.assertEqual(tok, "rc-tok")
                self.assertEqual(bid, "browser:0:lease-1")

        self.assertEqual(mock_rec.call_count, 4)
        recorded_actions = [c.args[0] for c in mock_rec.call_args_list]
        self.assertEqual(
            recorded_actions,
            ["IMAGE_GENERATION", "UPLOAD_IMAGE", "VIDEO_GENERATION", "AUDIO_GENERATION"],
        )
        for c in mock_rec.call_args_list:
            self.assertGreaterEqual(c.args[1], 0.0)

        # Calling upsample_image must now record IMAGE_GENERATION duration once
        with patch.object(
            client,
            "_get_recaptcha_token_impl",
            new=AsyncMock(return_value=("rc-tok", None)),
        ), patch.object(
            client, "_frontend_cookie", new=AsyncMock(return_value="cookie=1")
        ), patch.object(
            client,
            "_current_rpc",
            new=AsyncMock(return_value={"media": [{"url": "https://example.com/2k.jpg"}]}),
        ), patch.object(
            client,
            "_find_media_url",
            return_value="https://example.com/2k.jpg",
        ), patch("src.core.monitoring.record_recaptcha_duration") as mock_upsample_rec:
            url = await client.upsample_image(
                at="at-1",
                project_id="proj-1",
                media_id="media-1",
                target_resolution="UPSAMPLE_IMAGE_RESOLUTION_2K",
                token_id=1,
                google_cookies="cookie=1",
            )
        self.assertEqual(url, "https://example.com/2k.jpg")
        mock_upsample_rec.assert_called_once()
        self.assertEqual(mock_upsample_rec.call_args.args[0], "IMAGE_GENERATION")

        # Calling generate_image must record IMAGE_GENERATION exactly once (no double count)
        with patch.object(
            client,
            "_get_recaptcha_token_impl",
            new=AsyncMock(return_value=("rc-tok", None)),
        ), patch.object(
            client, "_frontend_cookie", new=AsyncMock(return_value="cookie=1")
        ), patch.object(
            client,
            "_build_frontend_image_generation_argument",
            return_value=["arg"],
        ), patch.object(
            client, "_current_rpc", new=AsyncMock(return_value={"ok": True})
        ), patch.object(
            client,
            "_resolve_frontend_image_generation_response",
            new=AsyncMock(return_value={"media": []}),
        ), patch("src.core.monitoring.record_recaptcha_duration") as mock_gen_rec:
            await client.generate_image(
                at="at-1",
                project_id="proj-1",
                prompt="hello",
                model_name="GEM_PIX_2",
                aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                token_id=1,
                google_cookies="cookie=1",
            )
        mock_gen_rec.assert_called_once()
        self.assertEqual(mock_gen_rec.call_args.args[0], "IMAGE_GENERATION")

    async def test_video_generation_records_waf_retry_recovery_and_exhaustion(self):
        from src.services.flow_client import FlowClient

        client = FlowClient(proxy_manager=None)
        waf_exc = RuntimeError("PUBLIC_ERROR_UNUSUAL_ACTIVITY")

        # Case 1: WAF on attempt 1, recovers on attempt 2 -> recovered=True
        with patch.object(
            client, "_frontend_cookie", new=AsyncMock(return_value="cookie=1")
        ), patch.object(
            client, "_get_recaptcha_token", new=AsyncMock(return_value=("rc-tok", None))
        ), patch.object(
            client,
            "_build_frontend_video_generation_argument",
            return_value=("rpcId", ["arg"]),
        ), patch.object(
            client,
            "_current_rpc",
            new=AsyncMock(side_effect=[waf_exc, {"ok": True}]),
        ), patch.object(
            client,
            "_normalize_frontend_video_submission",
            return_value={"operations": [{"operation": {"name": "op-1"}}]},
        ), patch.object(
            client, "_handle_retryable_generation_error", new=AsyncMock(return_value=True)
        ), patch("src.core.monitoring.record_waf_retry") as mock_waf:
            res = await client._current_generate_video(
                project_id="proj-v",
                prompt="test",
                model_key="veo_3_1_t2v_fast_ultra",
                aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
                mode="text",
                token_id=1,
                token_video_concurrency=1,
                google_cookies="cookie=1",
            )
        self.assertIn("operations", res)
        mock_waf.assert_called_once_with("video", recovered=True)

        # Case 2: WAF exhausts retries -> recovered=False
        with patch.object(
            client, "_frontend_cookie", new=AsyncMock(return_value="cookie=1")
        ), patch.object(
            client, "_get_recaptcha_token", new=AsyncMock(return_value=("rc-tok", None))
        ), patch.object(
            client,
            "_build_frontend_video_generation_argument",
            return_value=("rpcId", ["arg"]),
        ), patch.object(
            client, "_current_rpc", new=AsyncMock(side_effect=waf_exc)
        ), patch.object(
            client, "_notify_browser_captcha_error", new=AsyncMock()
        ), patch.object(
            client, "_handle_retryable_generation_error", new=AsyncMock(return_value=True)
        ), patch("src.core.monitoring.record_waf_retry") as mock_waf_fail:
            with self.assertRaises(RuntimeError):
                await client._current_generate_video(
                    project_id="proj-v",
                    prompt="test",
                    model_key="veo_3_1_t2v_fast_ultra",
                    aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
                    mode="text",
                    token_id=1,
                    token_video_concurrency=1,
                    google_cookies="cookie=1",
                )
        mock_waf_fail.assert_called_once_with("video", recovered=False)

    async def test_image_generation_records_waf_retry_false_when_handler_stops_retrying(self):
        from src.services.flow_client import FlowClient

        client = FlowClient(proxy_manager=None)
        waf_exc = RuntimeError("PUBLIC_ERROR_UNUSUAL_ACTIVITY")

        with patch.object(
            client, "_frontend_cookie", new=AsyncMock(return_value="cookie=1")
        ), patch.object(
            client, "_get_recaptcha_token", new=AsyncMock(return_value=("rc-tok", None))
        ), patch.object(
            client,
            "_build_frontend_image_generation_argument",
            return_value=["arg"],
        ), patch.object(
            client, "_current_rpc", new=AsyncMock(side_effect=waf_exc)
        ), patch.object(
            client, "_handle_retryable_generation_error", new=AsyncMock(return_value=False)
        ), patch("src.core.monitoring.record_waf_retry") as mock_waf_img:
            with self.assertRaises(RuntimeError):
                await client.generate_image(
                    at="at-1",
                    project_id="proj-i",
                    prompt="test",
                    model_name="GEM_PIX_2",
                    aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                    token_id=1,
                    google_cookies="cookie=1",
                )
        mock_waf_img.assert_called_once_with("image", recovered=False)


class TestBrowserWarmTabRouteAndAboutGuard(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_flow_runtime_page_skips_route_interception_for_non_chat_actions(self):
        tb = TokenBrowser(0, "/tmp/test-no-route-slot-0", db=None)
        fake_page = SimpleNamespace(
            url="https://flow.google.com/project/proj-1",
            route=AsyncMock(),
            goto=AsyncMock(),
            evaluate=AsyncMock(return_value="complete"),
            bring_to_front=AsyncMock(),
            mouse=SimpleNamespace(move=AsyncMock(), wheel=AsyncMock()),
        )
        tb._wait_for_enterprise_ready = AsyncMock(return_value=True)
        tb._capture_page_fingerprint = AsyncMock()

        with patch("src.services.browser_captcha._resolve_flow_page_warmup_seconds", return_value=0.0):
            ready = await tb._prepare_flow_runtime_page(
                fake_page, "proj-1", "site-key", "IMAGE_GENERATION"
            )

        self.assertTrue(ready)
        fake_page.route.assert_not_awaited()

    async def test_prepare_flow_runtime_page_registers_scoped_streamchat_route_for_chat(self):
        tb = TokenBrowser(0, "/tmp/test-chat-route-slot-0", db=None)
        fake_page = SimpleNamespace(
            url="https://flow.google.com/project/proj-1",
            route=AsyncMock(),
            goto=AsyncMock(),
            evaluate=AsyncMock(return_value="complete"),
            bring_to_front=AsyncMock(),
            mouse=SimpleNamespace(move=AsyncMock(), wheel=AsyncMock()),
        )
        tb._wait_for_enterprise_ready = AsyncMock(return_value=True)
        tb._capture_page_fingerprint = AsyncMock()

        with patch("src.services.browser_captcha._resolve_flow_page_warmup_seconds", return_value=0.0):
            ready = await tb._prepare_flow_runtime_page(
                fake_page, "proj-1", "site-key", "CHAT_GENERATION"
            )

        self.assertTrue(ready)
        fake_page.route.assert_awaited_once()
        pattern, handler = fake_page.route.await_args.args
        self.assertIsNotNone(
            pattern.search("https://flow.google.com/_/AiSandboxAngularFrontend/data/StreamChat?foo=1")
        )
        self.assertIsNone(
            pattern.search("https://flow.google.com/static/main.js")
        )

        # Verify POST StreamChat is captured & aborted
        chat_route = SimpleNamespace(
            request=SimpleNamespace(
                method="POST",
                url="https://flow.google.com/_/AiSandboxAngularFrontend/data/StreamChat",
                post_data="f.req=payload",
            ),
            abort=AsyncMock(),
            continue_=AsyncMock(),
        )
        await handler(chat_route)
        self.assertEqual(tb._harvest_streamchat_post, "f.req=payload")
        chat_route.abort.assert_awaited_once()
        chat_route.continue_.assert_not_awaited()

        # Verify errors in closed route are safely swallowed
        closed_route = SimpleNamespace(
            request=SimpleNamespace(
                method="GET",
                url="https://flow.google.com/_/AiSandboxAngularFrontend/data/StreamChat",
                post_data=None,
            ),
            abort=AsyncMock(),
            continue_=AsyncMock(side_effect=RuntimeError("Target closed")),
        )
        await handler(closed_route)

    async def test_execute_captcha_returns_token_but_closes_about_marketing_page(self):
        tb = TokenBrowser(1, "/tmp/test-about-solve-slot-1", db=None)
        fake_page = SimpleNamespace(
            url="https://flow.google.com/about",
            is_closed=lambda: False,
            add_init_script=AsyncMock(),
            evaluate=AsyncMock(return_value={"ok": True, "token": "tok-about-123"}),
            close=AsyncMock(),
        )
        fake_context = SimpleNamespace(new_page=AsyncMock(return_value=fake_page))
        tb._apply_browser_environment_patch = AsyncMock()
        tb._prepare_flow_runtime_page = AsyncMock(return_value=True)

        token = await tb._execute_captcha(
            fake_context,
            "proj-1",
            "site-key",
            "IMAGE_GENERATION",
            token_id=1,
        )

        self.assertEqual(token, "tok-about-123")
        self.assertIsNone(tb._warm_page)
        fake_page.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
