"""Regression tests for Track F4 audit fixes across flow_client, flow_frontend,
token_manager, load_balancer, and database."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import aiosqlite

from src.core.config import config
from src.core.database import Database
from src.core.models import RequestLog, Token
from src.services.flow_client import FlowClient
from src.services.load_balancer import LoadBalancer
from src.services.token_manager import TokenManager, is_fatal_session_auth_error


def _make_cookie_jar(sid: str = "sid-1", sidcc: str = "sidcc-1", osid: str = "osid-1", exp: int = 1900000000) -> str:
    return json.dumps(
        [
            {
                "name": "OSID",
                "value": osid,
                "domain": "flow.google.com",
                "hostOnly": True,
                "path": "/",
                "secure": True,
                "httpOnly": True,
                "expirationDate": exp,
            },
            {
                "name": "SID",
                "value": sid,
                "domain": ".google.com",
                "path": "/",
                "secure": True,
                "expirationDate": exp,
            },
            {
                "name": "__Secure-1PSID",
                "value": f"1p-{sid}",
                "domain": ".google.com",
                "path": "/",
                "secure": True,
                "httpOnly": True,
                "expirationDate": exp,
            },
            {
                "name": "SIDCC",
                "value": sidcc,
                "domain": ".google.com",
                "path": "/",
                "secure": True,
                "expirationDate": exp,
            },
        ]
    )


class FlowClientRetryAndRedactionTests(unittest.IsolatedAsyncioTestCase):
    """F-P0-1 & F-P1-13 (flow_client.py)"""

    def setUp(self):
        self.client = FlowClient.__new__(FlowClient)
        self.client.db = None
        self.client.proxy_manager = None
        self.client.timeout = 120
        self.client._default_client_headers = {}

    def test_non_retryable_denylist_returns_none(self):
        non_retryable_errors = [
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED_UPGRADEABLE",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_DAILY_QUOTA_REACHED",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_USER_QUOTA_REACHED",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_USER_REQUESTS_THROTTLED",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_CONCURRENT_LIMIT_REACHED",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_UNSAFE_GENERATION",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_MINOR",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_SOMETHING_UNKNOWN",
            "Flow frontend RPC rejected: error=MODEL_ACCESS_DENIED",
            "HTTP Error 403: Forbidden",
            "HTTP Error 429: Too Many Requests",
            "Flow API request failed: 429",
        ]
        for err in non_retryable_errors:
            with self.subTest(err=err):
                self.assertIsNone(
                    self.client._get_retry_reason(err),
                    f"Expected non-retryable (None) for: {err}",
                )

    def test_genuine_retryable_errors_still_retry(self):
        retryable_errors = [
            "HTTP 403: reCAPTCHA evaluation failed",
            "Flow frontend RPC rejected: rpc=eb1hJf, error=PUBLIC_ERROR_UNUSUAL_ACTIVITY",
            "HTTP Error 500: Internal Server Error",
            "Flow frontend RPC rejected: error=PUBLIC_ERROR_INTERNAL",
            "curl: (28) Operation timed out",
            "ERROR_NO_SLOT_AVAILABLE",
        ]
        for err in retryable_errors:
            with self.subTest(err=err):
                self.assertIsNotNone(
                    self.client._get_retry_reason(err),
                    f"Expected retryable reason for: {err}",
                )

    async def test_handle_retryable_skips_browser_notification_for_terminal_non_captcha_errors(self):
        self.client._notify_browser_captcha_error = AsyncMock()
        terminal_errors = [
            RuntimeError("PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"),
            RuntimeError("PUBLIC_ERROR_USER_REQUESTS_THROTTLED"),
            RuntimeError("PUBLIC_ERROR_UNSAFE_GENERATION"),
            RuntimeError("PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED"),
            RuntimeError("PUBLIC_ERROR_MINOR"),
            RuntimeError("HTTP Error 429: Too Many Requests"),
            RuntimeError("HTTP Error 403: Forbidden"),
        ]
        for exc in terminal_errors:
            self.client._notify_browser_captcha_error.reset_mock()
            should_retry = await self.client._handle_retryable_generation_error(
                exc, 0, 3, "0:lease-1/S", "proj-1", "[TEST] "
            )
            self.assertFalse(should_retry, f"Should not retry {exc}")
            self.client._notify_browser_captcha_error.assert_not_awaited()

    async def test_handle_retryable_notifies_browser_for_recaptcha_and_waf(self):
        self.client._notify_browser_captcha_error = AsyncMock()
        with patch("src.services.flow_client.asyncio.sleep", new=AsyncMock()):
            for exc in (
                RuntimeError("HTTP 403: reCAPTCHA evaluation failed"),
                RuntimeError("Flow frontend RPC rejected: PUBLIC_ERROR_UNUSUAL_ACTIVITY"),
            ):
                self.client._notify_browser_captcha_error.reset_mock()
                should_retry = await self.client._handle_retryable_generation_error(
                    exc, 0, 3, "0:lease-1/S", "proj-1", "[TEST] "
                )
                self.assertTrue(should_retry, f"Should retry {exc}")
                self.client._notify_browser_captcha_error.assert_awaited_once()

    def test_redact_proxy_url_and_text(self):
        self.assertEqual(
            FlowClient._redact_proxy_url("http://alice:s3cr3t@proxy.internal:8080"),
            "http://***:***@proxy.internal:8080",
        )
        self.assertEqual(
            FlowClient._redact_proxy_url("socks5h://slot1:p@ss!@10.0.0.5:1080"),
            "socks5h://***:***@10.0.0.5:1080",
        )
        self.assertEqual(
            FlowClient._redact_proxy_url("http://proxy.internal:8080"),
            "http://proxy.internal:8080",
        )
        self.assertIsNone(FlowClient._redact_proxy_url(None))
        sanitized = FlowClient._redact_proxy_credentials_in_text(
            "curl failed via http://alice:topsecret@10.0.0.5:8080 on https://flow.google.com/p?u=a@b.com"
        )
        self.assertNotIn("topsecret", sanitized)
        self.assertNotIn("alice", sanitized)
        self.assertIn("http://***:***@10.0.0.5:8080", sanitized)
        self.assertIn("https://flow.google.com/p?u=a@b.com", sanitized)

    async def test_make_request_and_text_request_redact_proxy_in_debug_logs(self):
        client = FlowClient(proxy_manager=None)
        client._set_request_fingerprint(
            {
                "proxy_url": "http://secretuser:secretpass@proxy.local:9090",
                "user_agent": "Mozilla/5.0 Chrome/136.0.0.0",
            }
        )
        fake_resp = types.SimpleNamespace(
            status_code=200,
            headers={},
            text='{"ok": true}',
            json=lambda: {"ok": True},
            infos={},
        )
        fake_session = MagicMock()
        fake_session.__aenter__ = AsyncMock(return_value=fake_session)
        fake_session.__aexit__ = AsyncMock(return_value=False)
        fake_session.get = AsyncMock(return_value=fake_resp)

        with (
            patch.object(type(config), "debug_enabled", new_callable=PropertyMock, return_value=True),
            patch("src.services.flow_client.AsyncSession", return_value=fake_session),
            patch("src.services.flow_client.debug_logger") as mock_logger,
        ):
            await client._make_request("GET", "https://example.com/api")
            await client._make_text_request(
                "GET", "https://example.com/text", redact_sensitive_logs=True
            )

        self.assertGreaterEqual(mock_logger.log_info.call_count, 2)
        self.assertEqual(mock_logger.log_request.call_count, 2)
        for call in mock_logger.log_info.call_args_list:
            msg = str(call.args[0])
            self.assertNotIn("secretuser", msg)
            self.assertNotIn("secretpass", msg)
            self.assertIn("http://***:***@proxy.local:9090", msg)
        for call in mock_logger.log_request.call_args_list:
            proxy_kw = str(call.kwargs.get("proxy") or "")
            self.assertNotIn("secretuser", proxy_kw)
            self.assertNotIn("secretpass", proxy_kw)
            self.assertEqual(proxy_kw, "http://***:***@proxy.local:9090")


class FlowFrontendBootstrapAndAuthQuarantineTests(unittest.IsolatedAsyncioTestCase):
    """F-P0-5 & F-P0-6 & F-P2-8 (flow_frontend.py & token_manager.py)"""

    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Database(db_path=str(Path(self.temp.name) / "flow.db"))
        await self.db.init_db()
        self.cookies = _make_cookie_jar()
        self.flow = MagicMock()
        self.flow.FRONTEND_ACCESS_TOKEN = "flow-frontend-cookie"
        self.flow.proxy_manager = None
        self.flow.get_request_fingerprint.return_value = None
        self.flow._is_proxy_connection_error.return_value = False
        self.flow._is_retryable_network_error.return_value = False
        self.flow.get_updated_flow_cookies.side_effect = lambda c: c
        self.flow.st_to_at = AsyncMock()
        self.flow.get_credits = AsyncMock(return_value={"credits": 100})
        self.manager = TokenManager(self.db, self.flow)

    async def asyncTearDown(self):
        await self.db.close()
        self.temp.cleanup()

    async def test_bootstrap_separates_403_and_about_redirect_from_401_and_login_redirect(self):
        client = FlowClient(proxy_manager=None)

        async def run_bootstrap(status_code: int, url: str):
            fake_resp = types.SimpleNamespace(
                status_code=status_code,
                url=url,
                headers={},
                text="<html>blocked</html>",
                infos={},
            )
            fake_session = MagicMock()
            fake_session.__aenter__ = AsyncMock(return_value=fake_session)
            fake_session.__aexit__ = AsyncMock(return_value=False)
            fake_session.curl_options = {}
            fake_session.get = AsyncMock(return_value=fake_resp)
            with patch("src.services.flow_frontend.AsyncSession", return_value=fake_session):
                return await client._load_flow_frontend_bootstrap(
                    "https://flow.google.com/projects",
                    "SID=1; OSID=2",
                    timeout=10,
                )

        # Bare 403 on flow.google.com must NOT be classified as fatal session auth error
        with self.assertRaises(RuntimeError) as ctx_403:
            await run_bootstrap(403, "https://flow.google.com/projects")
        self.assertNotIn("Flow 登录认证失败", str(ctx_403.exception))
        self.assertFalse(is_fatal_session_auth_error(str(ctx_403.exception)))

        # /about redirect must NOT be classified as immediately fatal cookie_expired
        with self.assertRaises(RuntimeError) as ctx_about:
            await run_bootstrap(200, "https://flow.google.com/about")
        self.assertNotIn("Flow 登录认证失败", str(ctx_about.exception))
        self.assertFalse(is_fatal_session_auth_error(str(ctx_about.exception)))

        # 401 on flow.google.com IS fatal session auth error
        with self.assertRaises(RuntimeError) as ctx_401:
            await run_bootstrap(401, "https://flow.google.com/projects")
        self.assertIn("Flow 登录认证失败", str(ctx_401.exception))
        self.assertTrue(is_fatal_session_auth_error(str(ctx_401.exception)))

        # Redirect to accounts.google.com IS fatal session auth error
        with self.assertRaises(RuntimeError) as ctx_redir:
            await run_bootstrap(200, "https://accounts.google.com/v3/signin")
        self.assertIn("Flow 登录认证失败", str(ctx_redir.exception))
        self.assertTrue(is_fatal_session_auth_error(str(ctx_redir.exception)))

    async def test_bare_403_never_quarantines_token(self):
        tid = await self.db.add_token(
            Token(
                st="frontend-403",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) + timedelta(minutes=30),
                email="waf@example.com",
                google_cookies=self.cookies,
                is_active=True,
            )
        )
        self.assertFalse(
            is_fatal_session_auth_error(
                "Flow 登录认证失败：Google Cookie 已失效、不完整，或登录态被重定向 (code=403)"
            )
        )
        self.assertFalse(
            is_fatal_session_auth_error("Flow frontend bootstrap blocked: HTTP 403")
        )
        # Explicit 401 stays fatal
        self.assertTrue(
            is_fatal_session_auth_error(
                "Flow 登录认证失败：Google Cookie 已失效、不完整，或登录态被重定向 (code=401)"
            )
        )

        res = await self.manager.quarantine_expired_token(
            tid, "Flow 登录认证失败：Google Cookie 已失效 (code=403)"
        )
        self.assertFalse(res)
        tok = await self.db.get_token(tid)
        self.assertTrue(tok.is_active)
        self.assertIsNone(tok.ban_reason)

        await self.manager._record_cookie_refresh_failure(
            tok, "Flow frontend bootstrap blocked: HTTP 403"
        )
        tok_after = await self.db.get_token(tid)
        self.assertTrue(tok_after.is_active)
        self.assertIsNone(tok_after.ban_reason)

    async def test_refresh_at_never_disables_on_transient_500_429_grpc_bootstrap_or_stale_db_result(self):
        tid = await self.db.add_token(
            Token(
                st="frontend-transient",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) - timedelta(minutes=5),
                email="transient@example.com",
                google_cookies=self.cookies,
                is_active=True,
                # Historical stale fatal error left in DB from an earlier run!
                last_st_refresh_result="ValueError: Flow 页面未返回已登录账号，请重新同步 Google Cookies",
            )
        )
        transient_errors = [
            RuntimeError("HTTP Error 500: Internal Server Error"),
            RuntimeError("HTTP Error 429: Too Many Requests"),
            RuntimeError("Flow frontend RPC rejected: rpc=nzlxg, code=13"),
            RuntimeError("Flow frontend RPC rejected: rpc=nzlxg, code=14"),
            RuntimeError("Flow frontend RPC rejected: rpc=nzlxg, code=4"),
            RuntimeError("Flow frontend RPC rejected: rpc=nzlxg, code=8"),
            RuntimeError("Flow frontend bootstrap metadata is unavailable"),
            RuntimeError("Flow frontend bootstrap blocked: HTTP 403"),
            RuntimeError("Unclassified glitch without auth signal"),
        ]
        for err in transient_errors:
            with self.subTest(err=str(err)):
                self.flow.st_to_at = AsyncMock(side_effect=err)
                # Simulate _try_refresh_st skipped (returns None without writing error)
                with patch.object(self.manager, "_try_refresh_st", new=AsyncMock(return_value=None)):
                    ok = await self.manager._refresh_at_inner(tid)
                self.assertFalse(ok)
                tok = await self.db.get_token(tid)
                self.assertTrue(
                    tok.is_active,
                    f"Token must stay active on transient/stale error: {err}",
                )

    async def test_refresh_at_still_disables_on_confirmed_current_401(self):
        tid = await self.db.add_token(
            Token(
                st="frontend-401",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) - timedelta(minutes=5),
                email="expired@example.com",
                google_cookies=self.cookies,
                is_active=True,
            )
        )
        self.flow.st_to_at = AsyncMock(
            side_effect=RuntimeError("Flow frontend RPC rejected: rpc=nzlxg, code=401")
        )
        with patch.object(self.manager, "_try_refresh_st", new=AsyncMock(return_value=None)):
            ok = await self.manager._refresh_at_inner(tid)
        self.assertFalse(ok)
        tok = await self.db.get_token(tid)
        self.assertFalse(tok.is_active)

    async def test_do_refresh_at_merges_concurrent_same_session_cookie_rotation(self):
        initial_cookies = _make_cookie_jar(sid="sid-same", sidcc="sidcc-v1", osid="osid-1", exp=1900000100)
        concurrent_db_cookies = _make_cookie_jar(sid="sid-same", sidcc="sidcc-v2-live", osid="osid-1", exp=1900000500)
        refresh_returned_cookies = _make_cookie_jar(sid="sid-same", sidcc="sidcc-v1", osid="osid-2-refreshed", exp=1900000300)

        tid = await self.db.add_token(
            Token(
                st="frontend-cas",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) - timedelta(minutes=1),
                email="cas@example.com",
                login_account="cas@example.com",
                google_cookies=initial_cookies,
                is_active=True,
            )
        )
        stale_token = await self.db.get_token(tid)

        async def fake_st_to_at(*args, **kwargs):
            # While st_to_at is in flight, a concurrent request rotates SIDCC in DB
            await self.db.update_token(tid, google_cookies=concurrent_db_cookies)
            return {
                "access_token": "flow-frontend-cookie",
                "expires": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                "google_cookies": refresh_returned_cookies,
                "credits": 500,
            }

        self.flow.st_to_at = AsyncMock(side_effect=fake_st_to_at)
        self.flow.get_credits = AsyncMock(return_value={"credits": 500})

        ok = await self.manager._do_refresh_at(tid, stale_token.st, stale_token)
        self.assertTrue(ok)

        updated = await self.db.get_token(tid)
        self.assertEqual(updated.credits, 500)
        parsed = {c["name"]: c["value"] for c in json.loads(updated.google_cookies)}
        # Kept newer SIDCC from concurrent live traffic!
        self.assertEqual(parsed["SIDCC"], "sidcc-v2-live")

    async def test_do_refresh_at_rejects_different_session_cookie_overwrite(self):
        initial_cookies = _make_cookie_jar(sid="sid-A", sidcc="sidcc-A", osid="osid-A", exp=1900000100)
        different_session_cookies = _make_cookie_jar(sid="sid-B-different", sidcc="sidcc-B", osid="osid-B", exp=1900000500)

        tid = await self.db.add_token(
            Token(
                st="frontend-diff",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) - timedelta(minutes=1),
                email="diff@example.com",
                login_account="diff@example.com",
                google_cookies=initial_cookies,
                is_active=True,
            )
        )
        stale_token = await self.db.get_token(tid)

        async def fake_st_to_at(*args, **kwargs):
            await self.db.update_token(tid, google_cookies=different_session_cookies)
            return {
                "access_token": "flow-frontend-cookie",
                "expires": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                "google_cookies": initial_cookies,
                "credits": 250,
            }

        self.flow.st_to_at = AsyncMock(side_effect=fake_st_to_at)
        self.flow.get_credits = AsyncMock(return_value={"credits": 250})

        ok = await self.manager._do_refresh_at(tid, stale_token.st, stale_token)
        self.assertFalse(ok)
        # DB keeps the newer different session untouched
        updated = await self.db.get_token(tid)
        parsed = {c["name"]: c["value"] for c in json.loads(updated.google_cookies)}
        self.assertEqual(parsed["SID"], "sid-B-different")


class LoadBalancerAuditFixTests(unittest.IsolatedAsyncioTestCase):
    """F-P1-14 (round-robin, shared eligibility) & F-P2-8 (quota_probe_mode ordering)"""

    def _make_tokens(self, count: int = 4) -> list[Token]:
        return [
            Token(
                id=i,
                st=f"st-{i}",
                email=f"t{i}@example.com",
                is_active=True,
                image_enabled=True,
                video_enabled=True,
                user_paygate_tier="PAYGATE_TIER_ONE",
            )
            for i in range(1, count + 1)
        ]

    async def test_round_robin_does_not_starve_higher_ids_when_last_id_is_absent(self):
        tokens = self._make_tokens(4)
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=tokens)
        lb = LoadBalancer(tm, concurrency_manager=None)

        def items(ids):
            return [{"token": t} for t in tokens if t.id in ids]

        # Simulate audit3.md #7 scenario: last picked token is busy on next request
        picked = []
        s1 = await lb._select_round_robin(items([1, 2, 3, 4]), "image")
        picked.append(s1["token"].id)
        s2 = await lb._select_round_robin(items([2, 3, 4]), "image")
        picked.append(s2["token"].id)
        s3 = await lb._select_round_robin(items([1, 3, 4]), "image")
        picked.append(s3["token"].id)
        s4 = await lb._select_round_robin(items([1, 2, 4]), "image")
        picked.append(s4["token"].id)
        s5 = await lb._select_round_robin(items([1, 2, 3]), "image")
        picked.append(s5["token"].id)

        self.assertEqual(picked, [1, 2, 3, 4, 1])

    async def test_eligibility_consistency_soft_cap_hard_pause(self):
        tokens = self._make_tokens(2)
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=tokens)
        tm.needs_at_refresh = MagicMock(return_value=False)
        lb = LoadBalancer(tm, concurrency_manager=None)

        model = "nano-banana-3"
        norm_family = lb._normalize_model(model)
        now = time.monotonic()
        # Push both tokens well past official daily cap for soft-cap hard pause
        for tok in tokens:
            key = (tok.id, f"image:{norm_family}")
            lb._record_rolling_window_usage(key, weight=500)

        with patch.dict(
            os.environ,
            {
                "FLOW2API_SOFT_CAP_RATIO": "0.8",
                "FLOW2API_SOFT_CAP_HARD_PAUSE": "true",
            },
            clear=False,
        ):
            selected = await lb.select_token(for_image_generation=True, model=model)
            count = await lb.count_eligible_tokens(for_image_generation=True, model=model)
            fast_fail_msg, retry_after = await lb.check_pre_queue_fast_fail(
                for_image_generation=True, model=model
            )

        self.assertIsNone(selected)
        self.assertEqual(count, 0)
        self.assertIsNotNone(fast_fail_msg)
        self.assertGreater(retry_after, 0)

    async def test_eligibility_consistency_disconnected_extension_route(self):
        tokens = self._make_tokens(2)
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=tokens)
        tm.needs_at_refresh = MagicMock(return_value=False)
        lb = LoadBalancer(tm, concurrency_manager=None)
        lb._check_extension_route = AsyncMock(
            return_value=(False, "扩展路由 route-x 未连接（可用路由: none）")
        )

        selected = await lb.select_token(for_image_generation=True, model="nano-banana-3")
        count = await lb.count_eligible_tokens(for_image_generation=True, model="nano-banana-3")
        fast_fail_msg, retry_after = await lb.check_pre_queue_fast_fail(
            for_image_generation=True, model="nano-banana-3"
        )

        self.assertIsNone(selected)
        self.assertEqual(count, 0)
        self.assertIsNotNone(fast_fail_msg)
        self.assertIn("扩展路由", fast_fail_msg)
        self.assertGreater(retry_after, 0)

    async def test_quota_probe_mode_preserves_oldest_probed_ordering(self):
        # Token 1 has better default sort factors (cheaper tier, higher health, 0 usage),
        # but Token 2 was probed MUCH longer ago -> Token 2 MUST be selected first in probe mode.
        t1 = Token(
            id=1,
            st="st-1",
            email="t1@example.com",
            is_active=True,
            image_enabled=True,
            user_paygate_tier="PAYGATE_TIER_ONE",
        )
        t2 = Token(
            id=2,
            st="st-2",
            email="t2@example.com",
            is_active=True,
            image_enabled=True,
            user_paygate_tier="PAYGATE_TIER_TWO",
        )
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[t1, t2])
        tm.needs_at_refresh = MagicMock(side_effect=lambda t: t.id == 2)
        tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
        lb = LoadBalancer(tm, concurrency_manager=None)

        model = "nano-banana-3"
        norm_family = lb._normalize_model(model)
        now = time.monotonic()
        k1 = (1, f"image:{norm_family}")
        k2 = (2, f"image:{norm_family}")
        for k in (k1, k2):
            lb._quota_cooldown[k] = now + 3600.0
            lb._quota_exhausted.add(k)
        # Both past QUOTA_PROBE_INTERVAL_SECONDS (3600s), but k2 is much older!
        lb._quota_last_probe[k1] = now - 4000.0
        lb._quota_last_probe[k2] = now - 8000.0

        # Default mode
        with patch.object(type(config), "call_logic_mode", new_callable=PropertyMock, return_value="default"):
            chosen = await lb.select_token(
                for_image_generation=True,
                model=model,
                skip_quota_exhausted=True,
                allow_quota_probe=True,
            )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.id, 2)

        # Reset probe leases & test polling mode too
        lb._quota_probe_inflight.clear()
        lb._quota_last_probe[k1] = now - 4000.0
        lb._quota_last_probe[k2] = now - 8000.0
        with patch.object(type(config), "call_logic_mode", new_callable=PropertyMock, return_value="polling"):
            chosen_poll = await lb.select_token(
                for_image_generation=True,
                model=model,
                skip_quota_exhausted=True,
                allow_quota_probe=True,
            )
        self.assertIsNotNone(chosen_poll)
        self.assertEqual(chosen_poll.id, 2)

        # Explicit preferred_token_id still overrides in probe mode
        lb._quota_probe_inflight.clear()
        lb._quota_last_probe[k1] = now - 4000.0
        lb._quota_last_probe[k2] = now - 8000.0
        chosen_pref = await lb.select_token(
            for_image_generation=True,
            model=model,
            skip_quota_exhausted=True,
            allow_quota_probe=True,
            preferred_token_id=1,
        )
        self.assertIsNotNone(chosen_pref)
        self.assertEqual(chosen_pref.id, 1)


class DatabaseAuditFixTests(unittest.IsolatedAsyncioTestCase):
    """F-P1-14 (nested connect deadlock, delete_token cleanup) & F-P2-7 (pruning, indexes, request_id lookup)"""

    async def test_get_uploaded_image_media_id_does_not_deadlock_in_memory_db_on_lru_touch(self):
        db = Database(db_path=":memory:")
        await db.init_db()
        try:
            old_ts = time.time() - 7200.0  # > 3600s -> triggers throttled LRU touch
            async with db._connect(write=True) as conn:
                await conn.execute(
                    """
                    INSERT INTO uploaded_image_cache (token_id, project_id, image_sha256, media_id, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (1, "proj-mem", "a" * 64, "media-123", old_ts),
                )
                await conn.commit()

            # Before fix, this deadlocked forever on :memory: DBs!
            hit = await asyncio.wait_for(
                db.get_uploaded_image_media_id(1, "proj-mem", "a" * 64),
                timeout=3.0,
            )
            self.assertEqual(hit, "media-123")

            async with db._connect() as conn:
                cur = await conn.execute(
                    "SELECT updated_at FROM uploaded_image_cache WHERE token_id = 1"
                )
                row = await cur.fetchone()
            self.assertGreater(float(row[0]), old_ts + 1000.0)
        finally:
            await db.close()

    async def test_delete_token_cleans_uploaded_image_cache_quota_usage_and_l1_cache(self):
        from src.services import generation_handler as gh_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "test.db"))
            await db.init_db()
            try:
                t1 = await db.add_token(Token(st="st-del-1", email="d1@example.com"))
                t2 = await db.add_token(Token(st="st-del-2", email="d2@example.com"))

                await db.upsert_uploaded_image_media_id(t1, "p1", "1" * 64, "m-t1")
                await db.upsert_uploaded_image_media_id(t2, "p2", "2" * 64, "m-t2")
                await db.record_quota_usage_event(t1, "image", "nano-banana-3")
                await db.record_quota_usage_event(t2, "image", "nano-banana-3")

                gh_mod._UPLOADED_IMAGE_CACHE[(t1, "p1", "1" * 64)] = ("m-t1", time.time())
                gh_mod._UPLOADED_IMAGE_CACHE[(t2, "p2", "2" * 64)] = ("m-t2", time.time())

                await db.delete_token(t1)

                # DB rows for t1 removed, t2 intact
                self.assertIsNone(await db.get_uploaded_image_media_id(t1, "p1", "1" * 64))
                self.assertEqual(await db.get_uploaded_image_media_id(t2, "p2", "2" * 64), "m-t2")

                async with db._connect() as conn:
                    cur1 = await conn.execute(
                        "SELECT COUNT(*) FROM quota_usage_events WHERE token_id = ?", (t1,)
                    )
                    self.assertEqual((await cur1.fetchone())[0], 0)
                    cur2 = await conn.execute(
                        "SELECT COUNT(*) FROM quota_usage_events WHERE token_id = ?", (t2,)
                    )
                    self.assertEqual((await cur2.fetchone())[0], 1)

                # In-memory L1 cache evicted for t1, kept for t2
                self.assertNotIn((t1, "p1", "1" * 64), gh_mod._UPLOADED_IMAGE_CACHE)
                self.assertIn((t2, "p2", "2" * 64), gh_mod._UPLOADED_IMAGE_CACHE)
                gh_mod._UPLOADED_IMAGE_CACHE.pop((t2, "p2", "2" * 64), None)
            finally:
                await db.close()

    async def test_prune_old_records_cleans_quota_usage_idempotency_and_cooldowns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "prune.db"))
            await db.init_db()
            try:
                old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).strftime("%Y-%m-%d %H:%M:%S")
                fresh_ts = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
                now = time.time()

                await db.record_quota_usage_event(1, "image", "nano-banana-3", created_at=old_ts)
                await db.record_quota_usage_event(1, "image", "nano-banana-3", created_at=fresh_ts)

                async with db._connect(write=True) as conn:
                    await conn.execute(
                        """
                        INSERT INTO idempotency_records
                        (cache_key, scope, idem_key, request_hash, status_code, response_body, created_at, expires_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        ("k-exp", "img", "i-exp", "h", 200, "{}", now - 7200, now - 60),
                    )
                    await conn.execute(
                        """
                        INSERT INTO idempotency_records
                        (cache_key, scope, idem_key, request_hash, status_code, response_body, created_at, expires_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        ("k-live", "img", "i-live", "h", 200, "{}", now, now + 3600),
                    )
                    await conn.execute(
                        """
                        INSERT INTO token_quota_cooldowns
                        (token_id, scope_key, expires_at, credits, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (1, "image:old", now - 10, 0, now - 100),
                    )
                    await conn.execute(
                        """
                        INSERT INTO token_quota_cooldowns
                        (token_id, scope_key, expires_at, credits, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (1, "image:live", now + 3600, 0, now),
                    )
                    await conn.commit()

                deleted = await db.prune_old_records(retention_days=30)
                self.assertEqual(deleted["quota_usage_events"], 1)
                self.assertEqual(deleted["idempotency_records"], 1)
                self.assertEqual(deleted["token_quota_cooldowns"], 1)

                async with db._connect() as conn:
                    for table in ("quota_usage_events", "idempotency_records", "token_quota_cooldowns"):
                        cur = await conn.execute(f"SELECT COUNT(*) FROM {table}")
                        self.assertEqual((await cur.fetchone())[0], 1, f"{table} should keep 1 fresh row")
            finally:
                await db.close()

    async def test_indexes_safe_migration_and_indexed_request_id_lookup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "migrate.db")
            # Create a legacy request_logs table WITHOUT request_id column
            async with aiosqlite.connect(db_path) as raw:
                await raw.execute(
                    """
                    CREATE TABLE request_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        token_id INTEGER,
                        operation TEXT NOT NULL,
                        request_body TEXT,
                        response_body TEXT,
                        status_code INTEGER NOT NULL,
                        duration FLOAT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                await raw.execute(
                    """
                    INSERT INTO request_logs (operation, request_body, response_body, status_code, duration)
                    VALUES ('generate_image', '{}', '{"request_id": "legacy-old-req"}', 200, 1.0)
                    """
                )
                await raw.commit()

            db = Database(db_path=db_path)
            await db.init_db()
            try:
                # Verify new indexes exist
                async with db._connect() as conn:
                    cur = await conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
                    index_names = {row[0] for row in await cur.fetchall()}
                self.assertIn("idx_tasks_created_at", index_names)
                self.assertIn("idx_request_logs_status_code", index_names)
                self.assertIn("idx_request_logs_request_id", index_names)

                # Insert a post-migration row with request_id in response_body, plus update_request_log
                log_id = await db.add_request_log(
                    RequestLog(
                        token_id=None,
                        operation="generate_image",
                        request_body=json.dumps({"model": "nano-banana-3"}),
                        response_body=json.dumps({"request_id": "indexed-req-001"}),
                        status_code=200,
                        duration=0.5,
                    )
                )
                log_id_2 = await db.add_request_log(
                    RequestLog(
                        token_id=None,
                        operation="generate_video",
                        request_body=json.dumps({"model": "veo"}),
                        response_body="",
                        status_code=102,
                        duration=0.0,
                    )
                )
                await db.update_request_log(
                    log_id_2,
                    status_code=200,
                    response_body=json.dumps({"id": "video_req_updated_999"}),
                )

                # Insert 10 filler rows so fallback_scan_limit=3 would miss earlier rows if not indexed
                for idx in range(10):
                    await db.add_request_log(
                        RequestLog(
                            token_id=None,
                            operation="filler",
                            request_body="{}",
                            response_body=json.dumps({"n": idx}),
                            status_code=200,
                            duration=0.1,
                        )
                    )

                # Indexed rows are found even when outside fallback_scan_limit=3
                found_1 = await db.get_request_log_by_request_id(
                    "indexed-req-001", fallback_scan_limit=3
                )
                self.assertIsNotNone(found_1)
                self.assertEqual(found_1["id"], log_id)

                found_2 = await db.get_request_log_by_request_id(
                    "video_req_updated_999", fallback_scan_limit=3
                )
                self.assertIsNotNone(found_2)
                self.assertEqual(found_2["id"], log_id_2)

                # Legacy pre-migration row beyond fallback_scan_limit=3 is bounded (not full-table scanned)
                self.assertIsNone(
                    await db.get_request_log_by_request_id(
                        "legacy-old-req", fallback_scan_limit=3
                    )
                )
                # And found when within fallback_scan_limit
                found_legacy = await db.get_request_log_by_request_id(
                    "legacy-old-req", fallback_scan_limit=50
                )
                self.assertIsNotNone(found_legacy)
                self.assertEqual(found_legacy["operation"], "generate_image")
            finally:
                await db.close()

    async def test_nested_performance_request_id_and_handler_log_request(self):
        from src.services.generation_handler import GenerationHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "nested_rid.db"))
            await db.init_db()
            try:
                handler = GenerationHandler.__new__(GenerationHandler)
                handler.db = db

                # 1. Production generate_image / generate_video non-streaming shape:
                # request_id lives under response_data["performance"]["request_id"]
                log_id_perf = await handler._log_request(
                    token_id=None,
                    operation="generate_video",
                    request_data={"model": "omni-1.2-flash-8s-portrait", "prompt": "test"},
                    response_data={
                        "status": "success",
                        "model": "omni-1.2-flash-8s-portrait",
                        "performance": {"request_id": "gen-1797808207876-nested"},
                    },
                    status_code=200,
                    duration=54.2,
                )
                self.assertIsNotNone(log_id_perf)

                # 1b. Direct Database.add_request_log without RequestLog.request_id still extracts nested performance.request_id
                log_id_db_nested = await db.add_request_log(
                    RequestLog(
                        token_id=None,
                        operation="generate_image",
                        request_body=json.dumps({"model": "nano-banana-3"}),
                        response_body=json.dumps(
                            {
                                "status": "success",
                                "performance": {"request_id": "gen-1797808208888-db-nested"},
                            }
                        ),
                        status_code=200,
                        duration=32.1,
                    )
                )
                self.assertIsNotNone(log_id_db_nested)

                # 2. Early validation failure with explicit request_id kwarg and no performance dict
                log_id_explicit = await handler._log_request(
                    token_id=None,
                    operation="generate_image",
                    request_data={"model": "gemini-3.1-flash-image-thinking-medium-portrait-2k"},
                    response_data={"error": "invalid prompt"},
                    status_code=400,
                    duration=0.05,
                    request_id="gen-1797808209999-explicit",
                )
                self.assertIsNotNone(log_id_explicit)

                # 3. Updating a row with empty request_id must NOT erase its indexed request_id
                await db.update_request_log(
                    log_id_perf,
                    request_id="",
                    status_text="completed",
                )

                # Add filler rows so fallback_scan_limit=1 cannot match without the index
                for idx in range(5):
                    await db.add_request_log(
                        RequestLog(
                            token_id=None,
                            operation="filler",
                            request_body="{}",
                            response_body=json.dumps({"n": idx}),
                            status_code=200,
                            duration=0.1,
                        )
                    )

                found_perf = await db.get_request_log_by_request_id(
                    "gen-1797808207876-nested", fallback_scan_limit=1
                )
                self.assertIsNotNone(found_perf)
                self.assertEqual(found_perf["id"], log_id_perf)
                self.assertEqual(found_perf["request_id"], "gen-1797808207876-nested")

                found_db_nested = await db.get_request_log_by_request_id(
                    "gen-1797808208888-db-nested", fallback_scan_limit=1
                )
                self.assertIsNotNone(found_db_nested)
                self.assertEqual(found_db_nested["id"], log_id_db_nested)
                self.assertEqual(found_db_nested["request_id"], "gen-1797808208888-db-nested")

                found_explicit = await db.get_request_log_by_request_id(
                    "gen-1797808209999-explicit", fallback_scan_limit=1
                )
                self.assertIsNotNone(found_explicit)
                self.assertEqual(found_explicit["id"], log_id_explicit)
                self.assertEqual(found_explicit["request_id"], "gen-1797808209999-explicit")
            finally:
                await db.close()


class TestDatabasePoolThreadTeardown(unittest.TestCase):
    def test_pooled_connections_are_daemon_and_process_exits_without_explicit_close(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "exit_no_close.db")
            script = (
                "import asyncio\n"
                "from src.core.database import Database\n"
                "async def main():\n"
                f"    db = Database(db_path={db_path!r}, pool_connections=True)\n"
                "    await db.init_db()\n"
                "    await db.get_all_tokens()\n"
                "    assert db._write_conn is not None and db._write_conn.daemon is True\n"
                "    assert db._read_pool is not None and not db._read_pool.empty()\n"
                "    reader = db._read_pool.get_nowait()\n"
                "    assert reader.daemon is True\n"
                "    db._read_pool.put_nowait(reader)\n"
                "asyncio.run(main())\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected clean exit without hanging on aiosqlite threads; stderr={proc.stderr}",
            )

    def test_loop_change_and_cross_loop_close_reap_previous_aiosqlite_threads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "multi_loop.db")
            db = Database(db_path=db_path, pool_connections=True)

            async def use_pool():
                await db.init_db()
                await db.get_all_tokens()
                write_conn = db._write_conn
                read_conns = []
                if db._read_pool is not None:
                    while not db._read_pool.empty():
                        read_conns.append(db._read_pool.get_nowait())
                    for conn in read_conns:
                        db._read_pool.put_nowait(conn)
                return write_conn, read_conns

            write_1, reads_1 = asyncio.run(use_pool())
            self.assertIsNotNone(write_1)
            self.assertTrue(write_1.is_alive())
            self.assertTrue(all(c.is_alive() for c in reads_1))

            # Second asyncio.run() switches event loops: previous loop's worker threads must be reaped.
            write_2, reads_2 = asyncio.run(use_pool())
            self.assertFalse(write_1.is_alive())
            for conn in reads_1:
                self.assertFalse(conn.is_alive())
            self.assertIsNotNone(write_2)
            self.assertTrue(write_2.is_alive())

            # Closing from a third loop must still reap write_2 and reads_2 synchronously.
            asyncio.run(db.close())
            self.assertFalse(write_2.is_alive())
            for conn in reads_2:
                self.assertFalse(conn.is_alive())


if __name__ == "__main__":
    unittest.main()
