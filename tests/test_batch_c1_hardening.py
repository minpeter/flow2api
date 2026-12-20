"""Unit tests for Batch C-1 Flow2API hardening."""

import asyncio
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.config import config
from src.core.database import Database
from src.core.models import Token
from src.services.egress_failover import EgressFailoverManager
from src.services.flow_client import FlowClient
from src.services.generation_handler import GenerationHandler
from src.services.load_balancer import (
    LoadBalancer,
    PACING_GEARS_MS,
    SINGLE_TOKEN_MIN_PACING_GEAR,
    WARMUP_GENERATION_COUNT,
    WARMUP_MIN_PACING_GEAR,
)


class TestConfigDriftAndWalAutocheckpoint(unittest.IsolatedAsyncioTestCase):
    async def test_reload_config_warns_on_db_toml_drift_and_sets_wal_autocheckpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "drift.db")
            db = Database(db_path, pool_connections=False)
            await db.init_db()
            await db.init_config_from_toml(config.get_raw_config(), is_first_startup=True)

            # Verify PRAGMA wal_autocheckpoint = 200 on WAL connection
            async with db._connect(write=True) as conn:
                cur = await conn.execute("PRAGMA wal_autocheckpoint")
                row = await cur.fetchone()
                self.assertEqual(int(row[0]), 200)

            # Induce drift between in-memory setting.toml value and DB
            orig_bc = config.browser_count
            orig_mode = config.call_logic_mode
            try:
                config.set_browser_count(6)
                config.set_call_logic_mode("polling")
                async with db._connect(write=True) as conn:
                    await conn.execute("UPDATE captcha_config SET browser_count = 4 WHERE id = 1")
                    await conn.execute("UPDATE call_logic_config SET call_mode = 'default' WHERE id = 1")
                    await conn.commit()

                with self.assertLogs("src.core.database", level="WARNING") as cm:
                    await db.reload_config_to_memory()

                joined = "\n".join(cm.output)
                self.assertIn("[CONFIG_DRIFT]", joined)
                self.assertIn("captcha.browser_count", joined)
                self.assertIn("call_logic.call_mode", joined)
                self.assertEqual(config.browser_count, 4)
                self.assertEqual(config.call_logic_mode, "default")
            finally:
                config.set_browser_count(orig_bc)
                config.set_call_logic_mode(orig_mode)
                await db.close()


class TestShutdownHardening(unittest.IsolatedAsyncioTestCase):
    async def test_shutdown_step_times_out_cleanly_without_hanging(self):
        from src import main as main_mod

        async def _stuck():
            await asyncio.sleep(5)

        ok = await main_mod._shutdown_step("stuck_test", _stuck(), timeout=0.05)
        self.assertFalse(ok)

    def test_lifespan_wraps_browser_close_with_15s_timeout_and_force_kill(self):
        src_main = Path("src/main.py").read_text(encoding="utf-8")
        self.assertIn("asyncio.wait_for(browser_service.close(), timeout=15.0)", src_main)
        self.assertIn("_force_kill_child_browser_pids()", src_main)


class TestHttpErrorCodesAndCaptchaMs(unittest.IsolatedAsyncioTestCase):
    async def test_per_model_daily_quota_returns_429_and_recaptcha_returns_503_retry_5(self):
        async def _run_case(exc: Exception):
            token = Token(
                id=1,
                st="st",
                at="at",
                email="u1@example.com",
                is_active=True,
                image_enabled=True,
                video_enabled=True,
                credits=1000,
            )
            tm = SimpleNamespace(
                is_at_valid=AsyncMock(return_value=True),
                ensure_valid_token=AsyncMock(return_value=token),
                needs_at_refresh=lambda _t: False,
                ensure_project_exists=AsyncMock(return_value="proj-1"),
                record_error=AsyncMock(),
                record_usage=AsyncMock(),
                get_active_tokens=AsyncMock(return_value=[token]),
                get_token=AsyncMock(return_value=token),
            )
            lb = LoadBalancer(tm)
            handler = GenerationHandler.__new__(GenerationHandler)
            handler.flow_client = SimpleNamespace(prefill_remote_browser_pool=AsyncMock(), set_request_fingerprint=MagicMock(), clear_request_fingerprint=MagicMock())
            handler.token_manager = tm
            handler.load_balancer = lb
            handler.db = SimpleNamespace(
                add_request_log=AsyncMock(return_value=1),
                update_request_log=AsyncMock(),
            )
            handler.concurrency_manager = None
            handler.proxy_manager = None
            handler.generation_queue = None
            handler.egress_failover_manager = None
            handler._log_request = AsyncMock(return_value=1)
            handler._update_request_log_progress = AsyncMock()
            handler._record_quota_telemetry_event = AsyncMock()

            async def _failing_image(*args, **kwargs):
                raise exc
                yield  # pragma: no cover

            handler._handle_image_generation = _failing_image

            with patch("src.services.generation_handler.record_generation_result"):
                chunks = [
                    c
                    async for c in handler.handle_generation(
                        model="gemini-3.1-flash-image-thinking-medium-square",
                        prompt="hello",
                        stream=False,
                    )
                ]
            return json.loads(chunks[-1])["error"], handler._log_request.await_args

        quota_exc = RuntimeError(
            "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"
        )
        quota_exc._upstream_trace = {"generation_attempts": [{"recaptcha_ms": 1420}]}
        quota_err, quota_log = await _run_case(quota_exc)
        q_status = quota_log.kwargs.get("status_code", quota_log.args[4] if len(quota_log.args) > 4 else None)
        q_resp = quota_log.kwargs.get("response_data", quota_log.args[3] if len(quota_log.args) > 3 else {})
        self.assertEqual(quota_err["status_code"], 429)
        self.assertGreater(int(quota_err["retry_after"]), 0)
        self.assertEqual(q_status, 429)
        self.assertEqual(q_resp["performance"].get("captcha_ms"), 1420)

        captcha_exc = RuntimeError("Failed to obtain reCAPTCHA token")
        captcha_exc._upstream_trace = {"generation_attempts": [{"recaptcha_ms": 815}]}
        captcha_err, captcha_log = await _run_case(captcha_exc)
        c_status = captcha_log.kwargs.get("status_code", captcha_log.args[4] if len(captcha_log.args) > 4 else None)
        c_resp = captcha_log.kwargs.get("response_data", captcha_log.args[3] if len(captcha_log.args) > 3 else {})
        self.assertEqual(captcha_err["status_code"], 503)
        self.assertEqual(captcha_err["retry_after"], 5)
        self.assertEqual(c_status, 503)
        self.assertGreaterEqual(int(c_resp["performance"].get("captcha_ms") or 0), 815)

    def test_extract_total_captcha_ms_sums_without_double_counting(self):
        attempts = [{"recaptcha_ms": 500}, {"recaptcha_ms": 700}]
        perf = {
            "image_generation": {
                "upstream_trace": {"generation_attempts": attempts},
                "native_2k_attempts": [{"recaptcha_ms": 300}],
            }
        }
        exc = RuntimeError("boom")
        exc._upstream_trace = {"generation_attempts": attempts}
        self.assertEqual(GenerationHandler._extract_total_captcha_ms(perf, exc=exc), 1500)


class TestProxyFastFailAndBurstGuard(unittest.IsolatedAsyncioTestCase):
    async def test_connect_tunnel_502_503_no_inner_retry_and_trips_slot_breaker(self):
        fc = FlowClient(proxy_manager=None, db=None)
        self.assertIsNone(
            fc._get_retry_reason("Failed to perform, curl: (56) CONNECT tunnel failed, response 502")
        )
        self.assertIsNone(
            fc._get_retry_reason("Failed to perform, curl: (56) CONNECT tunnel failed, response 503")
        )
        self.assertIsNotNone(fc._get_retry_reason("curl: (28) Operation timed out"))

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "failure_threshold": 3,
                        "proxy_host": "egress.internal:3128",
                        "proxy_password": "x",
                        "chains": {
                            "a@example.com": ["slot=jp-1", "slot=jp-2"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            tok = Token(
                id=1,
                st="st",
                email="a@example.com",
                is_active=True,
                proxy_url="http://slot=jp-1:x@egress.internal:3128",
            )
            db = SimpleNamespace(
                get_token=AsyncMock(return_value=tok),
                get_all_tokens=AsyncMock(return_value=[tok]),
                update_token=AsyncMock(),
            )
            mgr = EgressFailoverManager(db, config_path=cfg_path)
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            promoted = await mgr.record_proxy_failure(
                1, "Failed to perform, curl: (56) CONNECT tunnel failed, response 503"
            )
            self.assertEqual(promoted, "slot=jp-2")
            self.assertTrue(mgr.is_slot_breaker_open("slot=jp-1"))

    def test_single_token_and_warmup_pacing_guard(self):
        lb = LoadBalancer(SimpleNamespace(get_active_tokens=AsyncMock(return_value=[])))
        # Cold/new token enforces warmup floor
        self.assertGreaterEqual(lb.get_effective_pacing_gear(10, eligible_tokens=4), WARMUP_MIN_PACING_GEAR)
        self.assertGreaterEqual(PACING_GEARS_MS[lb.get_effective_pacing_gear(10, eligible_tokens=4)], 2000)

        # After WARMUP_GENERATION_COUNT clean generations with multi-token pool, gear relaxes to 0
        for _ in range(WARMUP_GENERATION_COUNT):
            lb.record_generation_success(10, scope="image", model="nano-banana-3")
        self.assertEqual(lb.get_effective_pacing_gear(10, eligible_tokens=4), 0)

        # Single eligible token still enforces conservative SINGLE_TOKEN_MIN_PACING_GEAR
        self.assertGreaterEqual(
            lb.get_effective_pacing_gear(10, eligible_tokens=1),
            SINGLE_TOKEN_MIN_PACING_GEAR,
        )
        self.assertGreaterEqual(
            PACING_GEARS_MS[lb.get_effective_pacing_gear(10, eligible_tokens=1)],
            3500,
        )


if __name__ == "__main__":
    unittest.main()
