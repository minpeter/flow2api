"""Regression tests for Track F3 latent audit bug fixes:
- F-P0-2: Warm-tab race in report_error, slot reservation in handle_unusual_activity_for_token,
          _close_browser CancelledError PID cleanup & recycle timeout alignment
- F-P0-3: Concurrent egress failover slot exclusivity TOCTOU
- F-P1-9: BaseException cleanup in _create_browser / _get_or_create_shared_browser,
          always-present --flow2api-browser-slot arg, full process-tree kill & stale matching
- F-P1-10 & F-P1-11: flow_current lease preservation, full-lease report_error, probe-mode exit
- F-P1-13: Full-URL policy normalization, proxy credential redaction (egress_failover & logger),
           DNS blip _consecutive_failures guard
- F-P2-5: _borrow_browser re-borrow race & reservation lock check
- F-P2-6: Stale background health probe reset guard & risk cooldown breaker suppression
"""

import asyncio
import io
import json
import os
import signal
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.config import config
from src.core.logger import DebugLogger, redact_proxy_url
from src.services.browser_captcha import (
    BrowserCaptchaService,
    TokenBrowser,
    _BrowserRequest,
    _SlotRecovery,
)
from src.services.egress_failover import (
    EgressFailoverManager,
    extract_proxy_policy,
)
from src.services.flow_client import FlowClient


class _FakeWarmPage:
    def __init__(self):
        self.closed = False
        self.close_calls = 0

    def is_closed(self):
        return self.closed

    async def close(self):
        self.close_calls += 1
        self.closed = True


class TestFP02WarmTabRaceAndTeardown(unittest.IsolatedAsyncioTestCase):
    async def test_report_error_does_not_close_warm_page_while_active_solver_uses_slot(self):
        svc = BrowserCaptchaService(db=None)
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        warm_page = _FakeWarmPage()
        tb._warm_page = warm_page
        tb._shared_bound_token_id = 7
        tb._runtime_generation = 1
        svc._browsers[0] = tb
        svc._resume_recovery_locked = MagicMock()

        owner = asyncio.current_task()
        # R1 finished solve and released slot for HTTP
        r1 = _BrowserRequest(
            ref="0:lease-r1/s1",
            slot_id=0,
            browser=tb,
            token_id=7,
            generation=1,
            owner=owner,
            http_in_flight=True,
        )
        # R2 is actively solving on slot 0 using warm_page
        r2 = _BrowserRequest(
            ref="0:lease-r2/s2",
            slot_id=0,
            browser=tb,
            token_id=7,
            generation=1,
            owner=owner,
            http_in_flight=False,
        )
        svc._requests[r1.ref] = r1
        svc._requests[r2.ref] = r2
        svc._slot_reservations[0] = 1

        await svc.report_error(r1.ref, error_reason="PUBLIC_ERROR_UNUSUAL_ACTIVITY")
        await asyncio.sleep(0.01)

        # Warm page MUST remain intact for R2; slot is draining and recovery scheduled
        self.assertFalse(warm_page.closed)
        self.assertIs(tb._warm_page, warm_page)
        self.assertEqual(svc._slot_recovery[0].phase, "draining")
        self.assertTrue(svc._slot_recovery[0].needs_recycle)
        svc._resume_recovery_locked.assert_called_with(0)

    async def test_report_error_closes_warm_page_safely_when_slot_is_idle(self):
        svc = BrowserCaptchaService(db=None)
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        warm_page = _FakeWarmPage()
        tb._warm_page = warm_page
        tb._shared_bound_token_id = 7
        tb._runtime_generation = 1
        svc._browsers[0] = tb
        svc._resume_recovery_locked = MagicMock()

        # Verify no untracked create_task is spawned for _close_warm_page
        with patch("src.services.browser_captcha.asyncio.create_task") as create_task_mock:
            await svc.report_error(0, error_reason="PUBLIC_ERROR_UNUSUAL_ACTIVITY")
            create_task_mock.assert_not_called()

        self.assertTrue(warm_page.closed)
        self.assertIsNone(tb._warm_page)
        self.assertEqual(svc._slot_reservations.get(0, 0), 0)
        svc._resume_recovery_locked.assert_called_with(0)

    async def test_handle_unusual_activity_skips_busy_slot_without_mutating_or_counting(self):
        svc = BrowserCaptchaService(db=None)
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        warm_page = _FakeWarmPage()
        tb._warm_page = warm_page
        tb._shared_bound_token_id = 7
        tb._shared_bound_cookie_signature = "sig-active"
        tb._shared_context = SimpleNamespace(clear_cookies=AsyncMock())
        tb._shared_keepalive_page = SimpleNamespace(url="https://labs.google/fx", evaluate=AsyncMock())
        tb.recycle_browser = AsyncMock()
        svc._browsers[0] = tb
        svc._resume_recovery_locked = MagicMock()
        # Mark slot 0 as actively solving
        svc._slot_reservations[0] = 1

        cleaned = await svc.handle_unusual_activity_for_token(7, reason="PUBLIC_ERROR_UNUSUAL_ACTIVITY")

        self.assertEqual(cleaned, 0)
        self.assertFalse(warm_page.closed)
        self.assertIs(tb._warm_page, warm_page)
        tb._shared_context.clear_cookies.assert_not_awaited()
        tb._shared_keepalive_page.evaluate.assert_not_awaited()
        self.assertEqual(tb._shared_bound_cookie_signature, "sig-active")
        tb.recycle_browser.assert_not_awaited()
        # Scheduled for draining recovery once busy solver finishes
        self.assertEqual(svc._slot_recovery[0].phase, "draining")
        self.assertTrue(svc._slot_recovery[0].needs_recycle)

    async def test_handle_unusual_activity_reserves_idle_slot_before_mutation_and_uses_aligned_timeout(self):
        svc = BrowserCaptchaService(db=None)
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        warm_page = _FakeWarmPage()
        tb._warm_page = warm_page
        tb._shared_bound_token_id = 7
        tb._shared_bound_cookie_signature = "sig-idle"
        events = []

        orig_close_warm = tb._close_warm_page

        async def _tracked_close_warm(reason=""):
            events.append(("close_warm", svc._slot_reservations.get(0, 0)))
            await orig_close_warm(reason)

        async def _tracked_clear_cookies(**kwargs):
            events.append(("clear_cookies", svc._slot_reservations.get(0, 0)))

        observed_timeouts = []
        real_wait_for = asyncio.wait_for

        async def _spy_wait_for(coro, timeout):
            observed_timeouts.append(timeout)
            return await real_wait_for(coro, timeout)

        tb._close_warm_page = _tracked_close_warm
        tb._shared_context = SimpleNamespace(clear_cookies=_tracked_clear_cookies)
        tb._shared_keepalive_page = SimpleNamespace(url="about:blank", evaluate=AsyncMock())
        tb.recycle_browser = AsyncMock()
        svc._browsers[0] = tb

        with patch("src.services.browser_captcha.asyncio.wait_for", side_effect=_spy_wait_for):
            cleaned = await svc.handle_unusual_activity_for_token(7, reason="WAF")

        self.assertEqual(cleaned, 1)
        # Slot was reserved (>0) BEFORE closing warm page and clearing cookies
        self.assertEqual(events, [("close_warm", 1), ("clear_cookies", 1)])
        # about:blank keepalive does not run localStorage.clear()
        tb._shared_keepalive_page.evaluate.assert_not_awaited()
        # Reservation released in finally
        self.assertEqual(svc._slot_reservations.get(0, 0), 0)
        # Recycle timeout aligned >= 45s (not 15s)
        self.assertTrue(any(t >= 45.0 for t in observed_timeouts))

    async def test_close_browser_kills_pid_in_finally_on_cancelled_error(self):
        tb = TokenBrowser(token_id=1, user_data_dir=tempfile.mkdtemp())
        tb._write_pid_file(43210)
        tb._is_pid_running = MagicMock(return_value=True)
        tb._kill_pid = MagicMock()
        tb._find_slot_marker_pids = MagicMock(return_value=[])

        async def _slow_close():
            await asyncio.sleep(10)

        fake_context = SimpleNamespace(close=_slow_close)
        fake_browser = SimpleNamespace(close=AsyncMock())
        fake_playwright = SimpleNamespace(stop=AsyncMock())

        task = asyncio.create_task(
            tb._close_browser(
                fake_playwright,
                fake_browser,
                fake_context,
                browser_pid=43210,
                clear_slot_pid=True,
            )
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        tb._kill_pid.assert_called_once_with(43210, reason="close_cancelled")
        self.assertIsNone(tb._read_pid_file())


class TestFP03ConcurrentEgressFailoverExclusivity(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_failover_never_assigns_same_backup_slot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "failure_threshold": 1,
                        "proxy_host": "egress.internal:3128",
                        "proxy_password": "pw",
                        "chains": {
                            "t1@example.com": ["slot=a1", "slot=shared-1", "slot=shared-2"],
                            "t2@example.com": ["slot=a2", "slot=shared-1", "slot=shared-2"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            tokens = {
                1: SimpleNamespace(
                    id=1,
                    email="t1@example.com",
                    is_active=True,
                    proxy_url="http://slot=a1:pw@egress.internal:3128",
                ),
                2: SimpleNamespace(
                    id=2,
                    email="t2@example.com",
                    is_active=True,
                    proxy_url="http://slot=a2:pw@egress.internal:3128",
                ),
            }

            class FakeDB:
                async def get_token(self, token_id):
                    return tokens.get(token_id)

                async def get_all_tokens(self):
                    return list(tokens.values())

                async def update_token(self, token_id, **kwargs):
                    tokens[token_id].proxy_url = kwargs["proxy_url"]

            mgr = EgressFailoverManager(FakeDB(), config_path=cfg_path, alert_notifier=None)

            async def _slow_probe(proxy_url, *, probe_url, timeout):
                await asyncio.sleep(0.05)
                return True, None

            mgr.probe_proxy = _slow_probe

            p1, p2 = await asyncio.gather(
                mgr.record_proxy_failure(1, "CONNECT tunnel failed 502"),
                mgr.record_proxy_failure(2, "CONNECT tunnel failed 502"),
            )
            self.assertIsNotNone(p1)
            self.assertIsNotNone(p2)
            self.assertNotEqual(p1, p2)
            self.assertEqual({p1, p2}, {"slot=shared-1", "slot=shared-2"})
            self.assertEqual(len(mgr._pending_slots), 0)

    async def test_concurrent_failover_with_single_shared_backup_assigns_at_most_one(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "failure_threshold": 1,
                        "proxy_host": "egress.internal:3128",
                        "proxy_password": "pw",
                        "chains": {
                            "t1@example.com": ["slot=a1", "slot=only-1"],
                            "t2@example.com": ["slot=a2", "slot=only-1"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            tokens = {
                1: SimpleNamespace(
                    id=1,
                    email="t1@example.com",
                    is_active=True,
                    proxy_url="http://slot=a1:pw@egress.internal:3128",
                ),
                2: SimpleNamespace(
                    id=2,
                    email="t2@example.com",
                    is_active=True,
                    proxy_url="http://slot=a2:pw@egress.internal:3128",
                ),
            }

            class FakeDB:
                async def get_token(self, token_id):
                    return tokens.get(token_id)

                async def get_all_tokens(self):
                    return list(tokens.values())

                async def update_token(self, token_id, **kwargs):
                    tokens[token_id].proxy_url = kwargs["proxy_url"]

            mgr = EgressFailoverManager(FakeDB(), config_path=cfg_path, alert_notifier=None)

            async def _slow_probe(proxy_url, *, probe_url, timeout):
                await asyncio.sleep(0.05)
                return True, None

            mgr.probe_proxy = _slow_probe

            p1, p2 = await asyncio.gather(
                mgr.record_proxy_failure(1, "CONNECT tunnel failed 502"),
                mgr.record_proxy_failure(2, "CONNECT tunnel failed 502"),
            )
            promoted = [p for p in (p1, p2) if p is not None]
            self.assertEqual(promoted, ["slot=only-1"])
            self.assertNotEqual(
                extract_proxy_policy(tokens[1].proxy_url),
                extract_proxy_policy(tokens[2].proxy_url),
            )
            self.assertEqual(len(mgr._pending_slots), 0)


class TestFP19ProcessLeaksAndTreeCleanup(unittest.IsolatedAsyncioTestCase):
    async def test_create_browser_always_includes_slot_marker_and_cleans_up_on_cancel(self):
        tb = TokenBrowser(token_id=3, user_data_dir=tempfile.mkdtemp())
        tb._cleanup_stale_slot_process = AsyncMock()
        tb._resolve_proxy_runtime_config = AsyncMock(return_value=(None, None, "none"))
        tb._apply_browser_environment_patch = AsyncMock()
        tb._install_rotate_cookies_guard = AsyncMock()

        captured_launch_kwargs = {}
        fake_browser = SimpleNamespace(
            new_context=AsyncMock(side_effect=asyncio.CancelledError()),
            close=AsyncMock(),
        )
        fake_chromium = SimpleNamespace(launch=AsyncMock(return_value=fake_browser))
        fake_pw = SimpleNamespace(chromium=fake_chromium, stop=AsyncMock())

        async def _capture_launch(**kwargs):
            captured_launch_kwargs.update(kwargs)
            return fake_browser

        fake_chromium.launch = _capture_launch

        fake_starter = SimpleNamespace(start=AsyncMock(return_value=fake_pw))
        with patch("src.services.browser_captcha.async_playwright", return_value=fake_starter):
            with patch.object(config, "_config", {"captcha": {"browser_launch_background": False}}):
                with self.assertRaises(asyncio.CancelledError):
                    await tb._create_browser()

        # Slot marker MUST be present even when browser_launch_background=False
        self.assertIn("--flow2api-browser-slot=3", captured_launch_kwargs["args"])
        # Both browser.close() and playwright.stop() must have run on CancelledError
        fake_browser.close.assert_awaited_once()
        fake_pw.stop.assert_awaited_once()

    async def test_get_or_create_shared_browser_closes_on_binding_exception_and_cancel(self):
        for exc_cls in (RuntimeError, asyncio.CancelledError):
            tb = TokenBrowser(token_id=4, user_data_dir=tempfile.mkdtemp())
            tb._resolve_proxy_runtime_config = AsyncMock(return_value=(None, None, "none"))
            fake_pw = SimpleNamespace(stop=AsyncMock())
            fake_browser = SimpleNamespace(close=AsyncMock())
            fake_ctx = SimpleNamespace(close=AsyncMock())
            tb._create_browser = AsyncMock(return_value=(fake_pw, fake_browser, fake_ctx))
            tb._ensure_shared_token_binding = AsyncMock(side_effect=exc_cls("boom"))
            tb._close_browser = AsyncMock()

            with self.assertRaises(exc_cls):
                await tb._get_or_create_shared_browser(token_id=9)

            tb._close_browser.assert_awaited_once()
            self.assertIsNone(tb._shared_browser)

    def test_pid_matches_slot_and_kill_pid_full_tree(self):
        tb = TokenBrowser(token_id=2, user_data_dir=tempfile.mkdtemp())
        cmdlines = {
            1000: "/usr/bin/node /opt/playwright/driver.js",
            1001: "/opt/chromium/chrome --no-sandbox --flow2api-browser-slot=2",
            1002: "/opt/chromium/chrome --type=renderer",
            2000: "/usr/bin/python3 unrelated.py",
        }
        descendants_map = {
            1000: [1002, 1001],
            1001: [1002],
            2000: [],
        }

        with patch.object(sys, "platform", "linux"):
            with patch.object(tb, "_read_proc_cmdline", side_effect=lambda p: cmdlines.get(p, "")):
                with patch.object(tb, "_list_descendant_pids", side_effect=lambda p: descendants_map.get(p, [])):
                    # Driver PID matches via Chromium descendant carrying slot marker
                    self.assertTrue(tb._pid_matches_slot(1000))
                    self.assertTrue(tb._pid_matches_slot(1001))
                    self.assertFalse(tb._pid_matches_slot(2000))

                    killed = []
                    killed_pg = []
                    with patch("src.services.browser_captcha.os.kill", side_effect=lambda p, sig: killed.append((p, sig))):
                        with patch("src.services.browser_captcha.os.getpgid", return_value=1000):
                            with patch("src.services.browser_captcha.os.getpgrp", return_value=99999):
                                with patch("src.services.browser_captcha.os.killpg", side_effect=lambda pg, sig: killed_pg.append((pg, sig))):
                                    tb._kill_pid(1000, reason="test_tree")

                    self.assertEqual(
                        killed,
                        [(1002, signal.SIGKILL), (1001, signal.SIGKILL), (1000, signal.SIGKILL)],
                    )
                    self.assertEqual(killed_pg, [(1000, signal.SIGKILL)])

    async def test_cleanup_stale_slot_process_kills_driver_and_reparented_orphans(self):
        tb = TokenBrowser(token_id=5, user_data_dir=tempfile.mkdtemp())
        tb._write_pid_file(3000)
        killed = []

        with patch.object(sys, "platform", "linux"):
            tb._is_pid_running = MagicMock(return_value=True)
            tb._pid_matches_slot = MagicMock(return_value=True)
            tb._kill_pid = MagicMock(side_effect=lambda pid, reason: killed.append((pid, reason)))
            tb._wait_pid_exit = AsyncMock(return_value=True)
            tb._find_slot_marker_pids = MagicMock(return_value=[3000, 3099])

            await tb._cleanup_stale_slot_process()

        self.assertEqual(
            killed,
            [(3000, "stale_slot_process"), (3099, "stale_slot_orphan_chromium")],
        )
        self.assertIsNone(tb._read_pid_file())


class TestFP110AndFP111FlowCurrentLeasesAndProbeExit(unittest.IsolatedAsyncioTestCase):
    def _make_probe_service(self, token_id: int = 7):
        svc = BrowserCaptchaService(db=None)
        tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        tb._shared_bound_token_id = token_id
        tb._runtime_generation = 1
        svc._browsers[0] = tb
        state = _SlotRecovery(phase="probe", failure_streak=2, needs_recycle=False)
        svc._slot_recovery[0] = state
        ref = "0:lease-probe-1/sess"
        req = _BrowserRequest(
            ref=ref,
            slot_id=0,
            browser=tb,
            token_id=token_id,
            generation=1,
            owner=asyncio.current_task(),
            hold=True,
        )
        svc._requests[ref] = req
        return svc, tb, state, ref

    async def test_upload_upsample_decompose_svg_video_exit_probe_mode_on_success(self):
        cases = [
            (
                "upload_image",
                {
                    "at": "at",
                    "image_bytes": b"\x89PNG\r\n\x1a\n" + b"0" * 32,
                    "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
                    "project_id": "proj-1",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
                ["https://flow.google.com/image/11111111-2222-3333-4444-555555555555"],
            ),
            (
                "upsample_image",
                {
                    "at": "at",
                    "project_id": "proj-1",
                    "media_id": "media-1",
                    "target_resolution": "UPSAMPLE_IMAGE_RESOLUTION_4K",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
                ["https://flow.google.com/image/11111111-2222-3333-4444-555555555555"],
            ),
            (
                "decompose_image_layers",
                {
                    "at": "at",
                    "project_id": "proj-1",
                    "media_id": "media-1",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
                [["layer-1"]],
            ),
            (
                "generate_svg_layers",
                {
                    "at": "at",
                    "project_id": "proj-1",
                    "prompt": "minimal icon",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
                [["svg-1"]],
            ),
            (
                "_current_generate_video",
                {
                    "project_id": "proj-1",
                    "prompt": "ocean waves",
                    "model_key": "veo_3_1_t2v_fast_ultra_relaxed",
                    "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
                    "mode": "text",
                    "token_id": 7,
                    "token_video_concurrency": 1,
                    "google_cookies": "SID=1",
                },
                {"ok": True},
            ),
        ]

        for method_name, kwargs, rpc_result in cases:
            with self.subTest(method=method_name):
                svc, _tb, state, ref = self._make_probe_service(token_id=7)
                events = []

                fc = FlowClient(proxy_manager=None)
                fc.db = None

                async def _get_tok(*a, **kw):
                    events.append("get_recaptcha")
                    return "tok-1", ref

                async def _rel_http(bid):
                    events.append(("release_http", bid))
                    await svc.release_slot_for_http(bid)

                async def _rpc(*a, **kw):
                    events.append(("rpc", kw.get("rpc_id")))
                    return rpc_result

                async def _fin(bid, *, success=None):
                    events.append(("finished", bid, success))
                    await svc.report_request_finished(bid, success=success)

                fc._get_recaptcha_token = _get_tok
                fc._release_browser_captcha_slot_for_http = _rel_http
                fc._current_rpc = _rpc
                fc._notify_browser_captcha_request_finished = _fin
                fc._normalize_frontend_layers_response = MagicMock(return_value={"layers": []})
                fc._normalize_frontend_svg_response = MagicMock(return_value={"svg": "<svg/>"})
                fc._normalize_frontend_video_submission = MagicMock(
                    return_value={"operations": [{"name": "op-1"}]}
                )

                await getattr(fc, method_name)(**kwargs)

                self.assertEqual(events[0], "get_recaptcha")
                self.assertEqual(events[1], ("release_http", ref))
                self.assertEqual(events[2][0], "rpc")
                self.assertEqual(events[3], ("finished", ref, True))
                # Probe phase cleared and failure_streak reset!
                self.assertEqual(state.phase, "ready")
                self.assertEqual(state.failure_streak, 0)

    async def test_full_lease_passed_to_report_error_guards_against_recycled_slot(self):
        cases = [
            (
                "upload_image",
                {
                    "at": "at",
                    "image_bytes": b"\x89PNG\r\n\x1a\n" + b"0" * 32,
                    "aspect_ratio": "IMAGE_ASPECT_RATIO_SQUARE",
                    "project_id": "proj-1",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
            ),
            (
                "upsample_image",
                {
                    "at": "at",
                    "project_id": "proj-1",
                    "media_id": "media-1",
                    "target_resolution": "UPSAMPLE_IMAGE_RESOLUTION_4K",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
            ),
            (
                "decompose_image_layers",
                {
                    "at": "at",
                    "project_id": "proj-1",
                    "media_id": "media-1",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
            ),
            (
                "generate_svg_layers",
                {
                    "at": "at",
                    "project_id": "proj-1",
                    "prompt": "logo",
                    "token_id": 7,
                    "google_cookies": "SID=1",
                },
            ),
        ]

        for method_name, kwargs in cases:
            with self.subTest(method=method_name):
                svc = BrowserCaptchaService(db=None)
                tb = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
                tb._shared_bound_token_id = 7
                tb._runtime_generation = 1
                svc._browsers[0] = tb
                ref = "0:lease-stale-1/sess"
                svc._requests[ref] = _BrowserRequest(
                    ref=ref,
                    slot_id=0,
                    browser=tb,
                    token_id=7,
                    generation=1,
                    owner=asyncio.current_task(),
                    hold=True,
                )

                fc = FlowClient(proxy_manager=None)
                fc.db = None
                fc._get_recaptcha_token = AsyncMock(return_value=("tok-1", ref))
                fc._release_browser_captcha_slot_for_http = AsyncMock(
                    side_effect=svc.release_slot_for_http
                )
                fc._notify_browser_captcha_request_finished = AsyncMock(
                    side_effect=svc.report_request_finished
                )

                async def _rpc_fail_after_slot_reassigned(*a, **kw):
                    # Slot 0 recycled and bound to innocent token 8 during HTTP RPC!
                    tb._runtime_generation = 2
                    tb._shared_bound_token_id = 8
                    raise RuntimeError(
                        "Flow frontend RPC rejected: PUBLIC_ERROR_UNUSUAL_ACTIVITY"
                    )

                fc._current_rpc = _rpc_fail_after_slot_reassigned

                with patch.object(
                    BrowserCaptchaService, "get_instance", new=AsyncMock(return_value=svc)
                ):
                    with patch(
                        "src.services.flow_current.config._config",
                        {"captcha": {"captcha_method": "browser"}},
                    ):
                        with self.assertRaises(RuntimeError):
                            await getattr(fc, method_name)(**kwargs)

                # Because full lease ref was passed, generation/token guard protected slot 0!
                self.assertNotIn(0, svc._slot_recovery)
                # Lease cleaned up in finally
                self.assertNotIn(ref, svc._requests)


class TestFP113NormalizationRedactionAndDNSGuard(unittest.IsolatedAsyncioTestCase):
    async def test_full_url_chain_skips_current_respects_breaker_and_exclusivity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            url1 = "http://slot=jp1:sec1@gw-a.internal:3128"
            url2 = "http://slot=jp2:sec2@gw-b.internal:3128"
            url3 = "http://slot=jp3:sec3@gw-c.internal:3128"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "failure_threshold": 1,
                        "chains": {"t1@example.com": [url1, url2, url3]},
                    }
                ),
                encoding="utf-8",
            )
            t1 = SimpleNamespace(id=1, email="t1@example.com", is_active=True, proxy_url=url1)
            t2 = SimpleNamespace(id=2, email="t2@example.com", is_active=True, proxy_url=url2)

            db = SimpleNamespace(
                get_token=AsyncMock(return_value=t1),
                get_all_tokens=AsyncMock(return_value=[t1, t2]),
                update_token=AsyncMock(),
            )
            mgr = EgressFailoverManager(db=db, config_path=cfg_path, alert_notifier=None)
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            # Skip current (url1) and in-use exclusive slot (url2) -> promote url3
            promoted = await mgr.record_proxy_failure(1, "CONNECT tunnel failed 502")
            self.assertEqual(promoted, url3)
            # Breaker was tripped on slot=jp1, so BOTH policy and full URL show open
            self.assertTrue(mgr.is_slot_breaker_open("slot=jp1"))
            self.assertTrue(mgr.is_slot_breaker_open(url1))

            # Plain-username full URLs on different hosts have distinct keys and match consistently
            p_a = "http://alice:pw1@proxy-a.example.com:8080"
            p_a_newpw = "http://alice:pw_rot@proxy-a.example.com:8080"
            p_b = "http://alice:pw2@proxy-b.example.com:8080"
            mgr.trip_slot_breaker(p_a, "timeout")
            self.assertTrue(mgr.is_slot_breaker_open(p_a))
            self.assertTrue(mgr.is_slot_breaker_open(p_a_newpw))
            self.assertFalse(mgr.is_slot_breaker_open(p_b))

    async def test_proxy_credentials_redacted_across_egress_failover_and_logger(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            url1 = "http://secretuser1:supersecretpw1@gw-a.internal:3128"
            url2 = "http://secretuser2:supersecretpw2@gw-b.internal:3128"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "failure_threshold": 1,
                        "chains": {"t1@example.com": [url1, url2]},
                    }
                ),
                encoding="utf-8",
            )
            tok = SimpleNamespace(id=1, email="t1@example.com", is_active=True, proxy_url=url1)
            notifier = MagicMock()
            db = SimpleNamespace(
                get_token=AsyncMock(return_value=tok),
                get_all_tokens=AsyncMock(return_value=[tok]),
                update_token=AsyncMock(),
            )
            mgr = EgressFailoverManager(db=db, config_path=cfg_path, alert_notifier=notifier)
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                promoted = await mgr.record_proxy_failure(
                    1, f"CONNECT tunnel failed 502 via {url1}"
                )
            self.assertEqual(promoted, url2)

            status = await mgr.get_status()
            combined = json.dumps(
                {
                    "stdout": stdout_buf.getvalue(),
                    "status": status,
                    "notify_calls": [str(c) for c in notifier.notify.call_args_list],
                    "recovered_calls": [str(c) for c in notifier.mark_recovered.call_args_list],
                }
            )
            for secret in ("supersecretpw1", "supersecretpw2", "secretuser1", "secretuser2"):
                self.assertNotIn(secret, combined)

        # Also test redact_proxy_url and DebugLogger.log_request directly
        self.assertEqual(
            redact_proxy_url("http://myuser:mypass@10.0.0.1:3128"),
            "http://***@10.0.0.1:3128",
        )
        self.assertEqual(
            redact_proxy_url("socks5h://u:p@ss@proxy.local:1080"),
            "socks5h://***@proxy.local:1080",
        )
        self.assertEqual(
            redact_proxy_url("http://example.com/user@domain"),
            "http://example.com/user@domain",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            dl = DebugLogger.__new__(DebugLogger)
            dl.log_file = Path(tmpdir) / "debug.log"
            dl._setup_logger()
            try:
                with patch.object(
                    config,
                    "_config",
                    {
                        "debug": {
                            "enabled": True,
                            "log_requests": True,
                            "mask_token": True,
                        }
                    },
                ):
                    dl.log_request(
                        method="POST",
                        url="https://flow.google.com/rpc",
                        headers={
                            "Authorization": "Bearer abcdef1234567890ghijkl",
                            "Cookie": "__Secure-next-auth.session-token=sess1234567890abcdef",
                        },
                        proxy="http://proxyuser:proxysecret99@egress.internal:3128",
                    )
                text = dl.log_file.read_text(encoding="utf-8")
            finally:
                for h in list(dl.logger.handlers):
                    h.close()
                dl.logger.handlers.clear()
            self.assertNotIn("proxysecret99", text)
            self.assertNotIn("proxyuser", text)
            self.assertIn("http://***@egress.internal:3128", text)
            # Existing Authorization/Cookie redactions preserved
            self.assertNotIn("abcdef1234567890ghijkl", text)
            self.assertNotIn("sess1234567890abcdef", text)

    async def test_dns_blip_does_not_accumulate_consecutive_failures_for_same_host_chain(self):
        token = SimpleNamespace(
            id=4,
            email="craft@example.com",
            is_active=True,
            proxy_url="http://slot=jp1:x@egress.internal:3128",
        )
        db = SimpleNamespace(
            get_token=AsyncMock(return_value=token),
            get_all_tokens=AsyncMock(return_value=[token]),
            update_token=AsyncMock(),
        )
        mgr = EgressFailoverManager(db=db, alert_notifier=None)
        mgr.probe_proxy = AsyncMock(return_value=(True, None))
        cfg = {
            "enabled": True,
            "failure_threshold": 3,
            "proxy_host": "egress.internal:3128",
            "proxy_password": "x",
            "chains": {"craft@example.com": ["slot=jp1", "slot=jp2"]},
        }

        # 5 DNS blips on same host must NOT accumulate _consecutive_failures
        for _ in range(5):
            promoted = await mgr._handle_failure(
                token, cfg, "Failed to perform, curl: (5) Could not resolve proxy: egress.internal"
            )
            self.assertIsNone(promoted)
        self.assertEqual(mgr._consecutive_failures.get(4, 0), 0)

        # After DNS recovers, a SINGLE transient timeout must NOT trip threshold=3 failover
        promoted = await mgr._handle_failure(
            token, cfg, "Failed to perform, curl: (28) Operation timed out"
        )
        self.assertIsNone(promoted)
        self.assertEqual(mgr._consecutive_failures.get(4), 1)
        self.assertFalse(mgr.is_slot_breaker_open("slot=jp1"))
        db.update_token.assert_not_awaited()


class TestFP25BorrowBrowserRace(unittest.IsolatedAsyncioTestCase):
    async def test_borrow_browser_blocks_concurrent_reborrow_without_false_already_submitting(self):
        svc = BrowserCaptchaService(db=None)
        svc._browser_count = 2
        svc._resolve_token_affinity_wait_seconds = MagicMock(return_value=0.01)
        svc._resolve_cold_boot_affinity_wait_seconds = MagicMock(return_value=0.01)
        tb0 = TokenBrowser(token_id=0, user_data_dir=tempfile.mkdtemp())
        tb1 = TokenBrowser(token_id=1, user_data_dir=tempfile.mkdtemp())
        tb0._shared_bound_token_id = 7
        tb0._runtime_generation = 1
        tb1._runtime_generation = 1
        svc._browsers[0] = tb0
        svc._browsers[1] = tb1

        owner = asyncio.current_task()

        # Case 1: Another request R2 holds _slot_reservations[0] == 1 while R1 is http_in_flight
        r1 = _BrowserRequest(
            ref="0:lease-r1/s1",
            slot_id=0,
            browser=tb0,
            token_id=7,
            generation=1,
            owner=owner,
            borrower=None,
            http_in_flight=True,
        )
        r2 = _BrowserRequest(
            ref="0:lease-r2/s2",
            slot_id=0,
            browser=tb0,
            token_id=7,
            generation=1,
            owner=owner,
            borrower=None,
            http_in_flight=False,
        )
        svc._requests[r1.ref] = r1
        svc._requests[r2.ref] = r2
        svc._slot_reservations[0] = 1

        # R1 re-borrowing must NOT raise "already submitting", must NOT share slot 0, and allocates slot 1
        async with svc._borrow_browser(token_id=7, browser_ref=r1.ref) as borrowed:
            self.assertEqual(borrowed.slot_id, 1)

        # Case 2: _slot_reservations[0] == 0, but R2 still owns slot 0 (not http_in_flight)
        svc._slot_reservations.pop(0, None)
        r1b = _BrowserRequest(
            ref="0:lease-r1b/s1",
            slot_id=0,
            browser=tb0,
            token_id=7,
            generation=1,
            owner=owner,
            borrower=None,
            http_in_flight=True,
        )
        svc._requests[r1b.ref] = r1b
        async with svc._borrow_browser(token_id=7, browser_ref=r1b.ref) as borrowed:
            self.assertEqual(borrowed.slot_id, 1)

        # Case 3: No other request on slot 0, but browser.is_busy() is True
        svc._requests.pop(r2.ref, None)
        tb0._solve_inflight = 1
        r1c = _BrowserRequest(
            ref="0:lease-r1c/s1",
            slot_id=0,
            browser=tb0,
            token_id=7,
            generation=1,
            owner=owner,
            borrower=None,
            http_in_flight=True,
        )
        svc._requests[r1c.ref] = r1c
        async with svc._borrow_browser(token_id=7, browser_ref=r1c.ref) as borrowed:
            self.assertEqual(borrowed.slot_id, 1)
        tb0._solve_inflight = 0

        # Case 4: candidate.borrower IS set -> raises "Browser captcha request is already submitting"
        r_active = _BrowserRequest(
            ref="0:lease-active/s1",
            slot_id=0,
            browser=tb0,
            token_id=7,
            generation=1,
            owner=owner,
            borrower=owner,
            http_in_flight=False,
        )
        svc._requests[r_active.ref] = r_active
        with self.assertRaisesRegex(RuntimeError, "already submitting"):
            async with svc._borrow_browser(token_id=7, browser_ref=r_active.ref):
                pass


class TestFP26StaleProbeAndRiskCooldownBreaker(unittest.IsolatedAsyncioTestCase):
    async def test_check_all_active_tokens_does_not_wipe_failures_after_proxy_rotation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "proxy_host": "egress.internal:3128",
                        "proxy_password": "x",
                        "chains": {"u1@example.com": ["slot=jp1", "slot=jp2"]},
                    }
                ),
                encoding="utf-8",
            )
            old_tok = SimpleNamespace(
                id=1,
                email="u1@example.com",
                is_active=True,
                proxy_url="http://slot=jp1:x@egress.internal:3128",
            )
            rotated_tok = SimpleNamespace(
                id=1,
                email="u1@example.com",
                is_active=True,
                proxy_url="http://slot=jp2:x@egress.internal:3128",
            )
            current_db_tok = {"tok": old_tok}

            class FakeDB:
                async def get_all_tokens(self):
                    return [current_db_tok["tok"]]

                async def get_token(self, tid):
                    return current_db_tok["tok"] if tid == 1 else None

            mgr = EgressFailoverManager(FakeDB(), config_path=cfg_path, alert_notifier=None)

            async def _probe_with_mid_rotation(proxy_url, *, probe_url, timeout):
                # Mid-probe, live traffic rotated token 1 to slot=jp2 and recorded 2 failures
                current_db_tok["tok"] = rotated_tok
                mgr._consecutive_failures[1] = 2
                return True, None

            mgr.probe_proxy = _probe_with_mid_rotation
            await mgr.check_all_active_tokens()

            # Stale OK from old proxy MUST NOT wipe failures accumulated on newly rotated proxy
            self.assertEqual(mgr._consecutive_failures[1], 2)

    async def test_risk_rejection_does_not_escalate_breaker_during_cooldown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "risk_failure_threshold": 2,
                        "risk_rotate_cooldown_seconds": 600,
                        "proxy_host": "egress.internal:3128",
                        "proxy_password": "x",
                        "chains": {
                            "u1@example.com": ["slot=jp1", "slot=jp2", "slot=jp3"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            tok = SimpleNamespace(
                id=1,
                email="u1@example.com",
                is_active=True,
                proxy_url="http://slot=jp1:x@egress.internal:3128",
            )

            class FakeDB:
                async def get_token(self, tid):
                    return tok if tid == 1 else None

                async def get_all_tokens(self):
                    return [tok]

                async def update_token(self, tid, **kwargs):
                    tok.proxy_url = kwargs["proxy_url"]

            mgr = EgressFailoverManager(FakeDB(), config_path=cfg_path, alert_notifier=None)
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            # Trigger initial risk rotation from slot=jp1 -> slot=jp2
            self.assertIsNone(await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC"))
            promoted = await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC")
            self.assertEqual(promoted, "slot=jp2")

            # During 600s cooldown, repeated risk rejections must NOT escalate slot=jp2 breaker
            for _ in range(5):
                self.assertIsNone(await mgr.record_risk_rejection(1, "TOO_MUCH_TRAFFIC"))
            self.assertFalse(mgr.is_slot_breaker_open("slot=jp2"))
            self.assertNotIn("slot=jp2", mgr._slot_breaker)


if __name__ == "__main__":
    unittest.main()
