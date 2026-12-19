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
        await asyncio.sleep(0)
        state = svc._slot_recovery.get(0)
        self.assertIsNotNone(state)
        self.assertTrue(state.needs_recycle)
        self.assertEqual(state.reason, "waf_unusual_activity")
        self.assertTrue(warm_page.closed)
        self.assertIsNone(tb._warm_page)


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


if __name__ == "__main__":
    unittest.main()
