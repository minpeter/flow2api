"""Comprehensive unit tests for the 4-pillar self-healing resilience architecture."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from src.api import admin as admin_api
from src.core.database import Database
from src.core.models import Token
from src.services.alert_notifier import AlertNotifier
from src.services.egress_failover import EgressFailoverManager
from src.services.generation_handler import GenerationHandler, MODEL_CONFIG
from src.services.model_catalog_sync import (
    ModelCatalogSyncManager,
    parse_htrjv_payload,
)
from src.services.token_manager import (
    DBSC_REJECT_ERROR_MESSAGE,
    TokenManager,
    is_fatal_session_auth_error,
    is_reject_dbsc_cookies_enabled,
)

NON_DBSC_COOKIES = json.dumps(
    [
        {
            "name": "OSID",
            "value": "flow-osid-clean",
            "domain": "flow.google.com",
            "hostOnly": True,
            "path": "/",
            "secure": True,
            "httpOnly": True,
        },
        {
            "name": "SID",
            "value": "google-sid-clean",
            "domain": ".google.com",
            "path": "/",
            "secure": True,
        },
        {
            "name": "__Secure-1PSID",
            "value": "google-1psid-clean",
            "domain": ".google.com",
            "path": "/",
            "secure": True,
            "httpOnly": True,
        },
        {
            "name": "__Secure-1PSIDTS",
            "value": "google-1psidts-clean",
            "domain": ".google.com",
            "path": "/",
            "secure": True,
            "httpOnly": True,
        },
    ]
)

DBSC_SECRET_VALUE = "super-secret-dbsc-cookie-value-999"
DBSC_COOKIES = json.dumps(
    [
        {
            "name": "OSID",
            "value": "flow-osid-dbsc",
            "domain": "flow.google.com",
            "hostOnly": True,
            "path": "/",
            "secure": True,
            "httpOnly": True,
        },
        {
            "name": "SID",
            "value": "google-sid-dbsc",
            "domain": ".google.com",
            "path": "/",
            "secure": True,
        },
        {
            "name": "__Secure-1PSIDRTS",
            "value": DBSC_SECRET_VALUE,
            "domain": ".google.com",
            "path": "/",
            "secure": True,
            "httpOnly": True,
        },
    ]
)


def _build_realistic_htrjv_payload(
    *,
    include_veo_lite: bool = True,
    include_gem_pix_2: bool = True,
    sunset_date: list[int] | None = None,
    extra_unmapped_key: str = "macaron_cookie_pro_t2v_20s",
):
    video_families = [
        [
            "Omni 1.2 Flash",
            [
                ["macaron_cookie_t2v_4s"],
                ["macaron_cookie_t2v_8s"],
                ["macaron_cookie_r2v_8s"],
                ["macaron_cookie_extend_6s"],
                [extra_unmapped_key],
            ],
            None,
            "macaron_cookie",
            ["omni-1.2-flash"],
            False,
            None,
        ],
    ]
    if include_veo_lite:
        video_families.append(
            [
                "Veo 3.1 Lite",
                [
                    ["veo_3_1_t2v_lite"],
                    ["veo_3_1_t2v_lite_4s"],
                    ["veo_3_1_i2v_s_lite_4s_fl"],
                ],
                None,
                "veo_3_1_lite",
                ["veo-3.1-lite"],
                False,
                sunset_date,
            ]
        )

    image_families = [
        [
            "Nano Banana 3",
            [["BELUGA_THINKING_MED"], ["BELUGA"]],
            None,
            "beluga",
            ["nano-banana-3"],
            False,
            None,
        ],
        [
            "Nano Banana 2 Lite",
            [["HARBOR_SEAL"]],
            None,
            "harbor_seal",
            ["gemini-3.1-flash-lite-image"],
            False,
            None,
        ],
    ]
    if include_gem_pix_2:
        image_families.append(
            [
                "Nano Banana Pro",
                [["GEM_PIX_2"]],
                None,
                "gem_pix_2",
                ["gemini-3.0-pro-image"],
                False,
                None,
            ]
        )

    extra_families = [
        [
            "Future Upsampler",
            [["veo_3_1_upsampler_8k_beta"]],
            None,
            "upsampler_8k",
            [],
            False,
            None,
        ]
    ]
    root = [None, None, None, None, video_families, image_families, None, extra_families]
    return [root]


class Pillar1SessionAutoQuarantineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Database(db_path=str(Path(self.temp.name) / "flow.db"))
        await self.db.init_db()
        self.notifier = AlertNotifier(
            config_path=Path(self.temp.name) / "alerts.json"
        )
        self.flow = SimpleNamespace(
            FRONTEND_ACCESS_TOKEN="flow-frontend-cookie",
            get_request_fingerprint=MagicMock(return_value=None),
            _set_request_fingerprint=MagicMock(),
            get_updated_flow_cookies=MagicMock(side_effect=lambda c: c),
            st_to_at=AsyncMock(
                return_value={
                    "access_token": "flow-frontend-cookie",
                    "expires": (
                        datetime.now(timezone.utc) + timedelta(minutes=55)
                    ).isoformat(),
                    "user": {"email": "acct1@example.com"},
                    "google_cookies": NON_DBSC_COOKIES,
                }
            ),
            get_credits=AsyncMock(return_value={"credits": 1000}),
            create_project=AsyncMock(side_effect=[f"proj-{i}" for i in range(1, 20)]),
            prefill_remote_browser_pool=AsyncMock(),
            _get_retry_reason=MagicMock(return_value=None),
            proxy_manager=None,
        )
        self.manager = TokenManager(
            self.db, self.flow, alert_notifier=self.notifier
        )

    async def asyncTearDown(self):
        await self.notifier.flush()
        await self.db.close()
        self.temp.cleanup()

    def test_is_fatal_session_auth_error_matches_expected_markers(self):
        fatal_cases = [
            "ValueError: Flow 页面未返回已登录账号，请重新同步 Google Cookies",
            "Flow 登录认证失败",
            "Google Cookie 已失效",
            "Flow Cookie 已失效",
            "Flow Cookie 验证失败: HTTP 401",
            "cookie_expired",
        ]
        for case in fatal_cases:
            with self.subTest(case=case):
                self.assertTrue(is_fatal_session_auth_error(case))

        non_fatal_cases = [
            "",
            None,
            "RPC failed: UNAUTHENTICATED",
            "rpc=nzlxg, code=401",
            "HTTP Error 401: Unauthorized",
            "请重新同步 Google Cookies",
            "curl: (56) CONNECT tunnel failed, response 503",
            "TimeoutError: read timed out",
            "HTTP Error 500: Internal Server Error",
        ]
        for case in non_fatal_cases:
            with self.subTest(case=case):
                self.assertFalse(is_fatal_session_auth_error(case))

    async def test_fatal_cookie_refresh_failure_quarantines_and_alerts_pool_low(self):
        t1_id = await self.db.add_token(
            Token(
                st="frontend-1",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) + timedelta(minutes=31),
                email="acct1@example.com",
                google_cookies=NON_DBSC_COOKIES,
                is_active=True,
                video_enabled=True,
            )
        )
        await self.db.add_token(
            Token(
                st="frontend-2",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) + timedelta(minutes=45),
                email="acct2@example.com",
                google_cookies=NON_DBSC_COOKIES,
                is_active=True,
                video_enabled=True,
            )
        )
        self.manager._mark_at_valid(t1_id)
        self.assertTrue(self.manager._has_recent_at_validation(t1_id))

        token1 = await self.db.get_token(t1_id)
        await self.manager._record_cookie_refresh_failure(
            token1, "ValueError: Flow 页面未返回已登录账号，请重新同步 Google Cookies"
        )

        refreshed = await self.db.get_token(t1_id)
        self.assertFalse(refreshed.is_active)
        self.assertIsNone(refreshed.at_expires)
        self.assertEqual(refreshed.ban_reason, "cookie_expired")
        self.assertIsNotNone(refreshed.banned_at)
        self.assertIn("Flow 页面未返回已登录账号", refreshed.last_st_refresh_result)
        self.assertFalse(self.manager._has_recent_at_validation(t1_id))

        events = [item["event"] for item in self.notifier.get_status()["recent_alerts"]]
        self.assertIn("token_quarantined", events)
        self.assertIn("video_pool_low", events)

    async def test_update_token_clears_cookie_expired_ban_and_resets_error_counters(self):
        token_id = await self.db.add_token(
            Token(
                st="frontend-expired",
                at="flow-frontend-cookie",
                at_expires=None,
                email="expired@example.com",
                google_cookies=NON_DBSC_COOKIES,
                is_active=False,
                ban_reason="cookie_expired",
                banned_at=datetime.now(timezone.utc),
            )
        )
        await self.db.increment_error_count(token_id)
        await self.db.increment_error_count(token_id)
        stats_before = await self.db.get_token_stats(token_id)
        self.assertEqual(stats_before.error_count, 2)
        self.assertEqual(stats_before.consecutive_error_count, 2)

        fresh_cookies = NON_DBSC_COOKIES.replace("flow-osid-clean", "flow-osid-fresh")
        await self.manager.update_token(
            token_id=token_id,
            google_cookies=fresh_cookies,
            at="flow-frontend-cookie",
            at_expires=datetime.now(timezone.utc) + timedelta(minutes=55),
        )

        updated = await self.db.get_token(token_id)
        self.assertTrue(updated.is_active)
        self.assertIsNone(updated.ban_reason)
        self.assertIsNone(updated.banned_at)

        stats_after = await self.db.get_token_stats(token_id)
        self.assertEqual(stats_after.error_count, 2)
        self.assertEqual(stats_after.consecutive_error_count, 0)

    async def test_generation_handler_quarantines_token_on_live_fatal_auth_error(self):
        token_id = await self.db.add_token(
            Token(
                st="frontend-live",
                at="flow-frontend-cookie",
                at_expires=datetime.now(timezone.utc) + timedelta(minutes=40),
                email="live@example.com",
                google_cookies=NON_DBSC_COOKIES,
                is_active=True,
                video_enabled=True,
                current_project_id="proj-live",
            )
        )
        token = await self.db.get_token(token_id)

        self.manager.ensure_valid_token = AsyncMock(return_value=token)
        self.manager.ensure_project_exists = AsyncMock(return_value="proj-live")
        self.manager.persist_rotated_cookies = AsyncMock(return_value=None)
        self.manager.record_error = AsyncMock()

        load_balancer = SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            release_pending=AsyncMock(),
            clear_quota_cooldown=MagicMock(),
        )
        concurrency_manager = SimpleNamespace(
            acquire_image=AsyncMock(return_value=True),
            release_image=AsyncMock(),
            acquire_video=AsyncMock(return_value=True),
            release_video=AsyncMock(),
        )
        handler = GenerationHandler(
            self.flow,
            self.manager,
            load_balancer,
            self.db,
            concurrency_manager,
            proxy_manager=None,
        )
        handler._log_request = AsyncMock(return_value=1)
        handler._update_request_log_progress = AsyncMock()

        async def _raise_fatal_session(*args, **kwargs):
            if False:
                yield ""
            raise RuntimeError("Flow 登录认证失败: Google Cookie 已失效")

        handler._handle_image_generation = _raise_fatal_session

        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                "nano-banana-3", "a ceramic mug", stream=False
            )
        ]
        self.assertEqual(len(chunks), 1)
        self.manager.record_error.assert_not_awaited()

        after = await self.db.get_token(token_id)
        self.assertFalse(after.is_active)
        self.assertIsNone(after.at_expires)
        self.assertEqual(after.ban_reason, "cookie_expired")
        events = [item["event"] for item in self.notifier.get_status()["recent_alerts"]]
        self.assertIn("token_quarantined", events)


class Pillar2ModelCatalogSyncTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.notifier = AlertNotifier(
            config_path=Path(self.temp.name) / "alerts.json"
        )
        self.catalog_copy = copy.deepcopy(MODEL_CONFIG)

    def tearDown(self):
        self.temp.cleanup()

    def test_parse_and_apply_live_catalog_deprecates_missing_detects_sunset_and_unmapped(self):
        today = date(2026, 12, 19)
        payload = _build_realistic_htrjv_payload(
            include_veo_lite=False,
            include_gem_pix_2=False,
            extra_unmapped_key="macaron_cookie_pro_t2v_20s",
        )
        parsed = parse_htrjv_payload(payload, today=today)
        self.assertGreaterEqual(len(parsed["live_video_keys"]), 5)
        self.assertGreaterEqual(len(parsed["live_image_keys"]), 2)
        self.assertIn("macaron_cookie_t2v_8s", parsed["live_video_keys"])
        self.assertIn("BELUGA_THINKING_MED", parsed["live_image_keys"])
        self.assertIn("veo_3_1_upsampler_8k_beta", parsed["live_extra_keys"])

        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=self.notifier,
            model_config=self.catalog_copy,
        )
        result = sync_mgr.apply_live_catalog(payload, today=today)
        self.assertTrue(result["applied"])

        # Veo 3.1 Lite removed from live payload -> auto-deprecated & unlisted
        self.assertTrue(self.catalog_copy["veo-3.1-lite-8s-landscape"]["deprecated"])
        self.assertFalse(self.catalog_copy["veo-3.1-lite-8s-landscape"]["listed"])
        self.assertEqual(
            self.catalog_copy["veo-3.1-lite-8s-landscape"]["replacement"],
            "omni-1.2-flash",
        )

        # GEM_PIX_2 removed from live image keys -> auto-deprecated & unlisted
        self.assertTrue(self.catalog_copy["gemini-3.0-pro-image"]["deprecated"])
        self.assertFalse(self.catalog_copy["gemini-3.0-pro-image"]["listed"])
        self.assertEqual(
            self.catalog_copy["gemini-3.0-pro-image"]["replacement"],
            "nano-banana-3",
        )

        # Active models remain active, and Flow pseudo-tool models are untouched
        self.assertFalse(self.catalog_copy["omni-1.2-flash-8s-landscape"].get("deprecated", False))
        self.assertFalse(self.catalog_copy["nano-banana-3"].get("deprecated", False))
        self.assertFalse(self.catalog_copy["gemini-flow-svg"].get("deprecated", False))
        self.assertFalse(self.catalog_copy["gemini-flow-layers"].get("deprecated", False))
        self.assertFalse(self.catalog_copy["gemini-flow-segments"].get("deprecated", False))

        # Unmapped live keys captured
        self.assertIn("macaron_cookie_pro_t2v_20s", result["unmapped_live_keys"])
        self.assertIn("veo_3_1_upsampler_8k_beta", result["unmapped_live_keys"])

        events = [item["event"] for item in self.notifier.get_status()["recent_alerts"]]
        self.assertIn("model_deprecated", events)

    def test_sunset_within_seven_days_triggers_alert(self):
        today = date(2026, 12, 19)
        payload = _build_realistic_htrjv_payload(
            include_veo_lite=True,
            include_gem_pix_2=True,
            sunset_date=[2026, 12, 23],  # 4 days away
        )
        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=self.notifier,
            model_config=self.catalog_copy,
        )
        result = sync_mgr.apply_live_catalog(payload, today=today)
        self.assertTrue(result["applied"])
        self.assertEqual(len(result["upcoming_sunsets"]), 1)
        self.assertEqual(result["upcoming_sunsets"][0]["days_remaining"], 4)
        self.assertEqual(result["upcoming_sunsets"][0]["sunset_date"], "2026-12-23")

        events = [item["event"] for item in self.notifier.get_status()["recent_alerts"]]
        self.assertIn("model_sunset_soon", events)

    def test_overdue_sunset_while_still_active_remains_surfaced_and_alerts(self):
        today = date(2026, 12, 23)
        payload = _build_realistic_htrjv_payload(
            include_veo_lite=True,
            include_gem_pix_2=True,
            sunset_date=[2026, 12, 22],  # 1 day overdue while still live
        )
        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=self.notifier,
            model_config=self.catalog_copy,
        )
        result = sync_mgr.apply_live_catalog(payload, today=today)
        self.assertTrue(result["applied"])
        self.assertEqual(len(result["upcoming_sunsets"]), 1)
        self.assertEqual(result["upcoming_sunsets"][0]["days_remaining"], -1)
        self.assertTrue(result["upcoming_sunsets"][0]["overdue"])
        self.assertEqual(result["upcoming_sunsets"][0]["sunset_date"], "2026-12-22")

        events = [item["event"] for item in self.notifier.get_status()["recent_alerts"]]
        self.assertIn("model_sunset_overdue", events)

    def test_overdue_sunset_ignored_once_model_auto_deprecated(self):
        today = date(2026, 12, 23)
        payload = _build_realistic_htrjv_payload(
            include_veo_lite=False,  # dropped from live catalog -> auto-deprecated
            include_gem_pix_2=True,
            sunset_date=[2026, 12, 22],
        )
        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=self.notifier,
            model_config=self.catalog_copy,
        )
        result = sync_mgr.apply_live_catalog(payload, today=today)
        self.assertTrue(result["applied"])
        self.assertEqual(result["upcoming_sunsets"], [])
        events = [item["event"] for item in self.notifier.get_status()["recent_alerts"]]
        self.assertNotIn("model_sunset_overdue", events)

    def test_safety_guard_ignores_empty_or_malformed_payload(self):
        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=self.notifier,
            model_config=self.catalog_copy,
        )
        for bad_payload in (None, [], [[]], [[None, None, None, None, [["One", [["k1"]]]], [["Img", [["i1"]]]]]]):
            with self.subTest(bad_payload=bad_payload):
                res = sync_mgr.apply_live_catalog(bad_payload)
                self.assertFalse(res["applied"])
                self.assertFalse(self.catalog_copy["nano-banana-3"].get("deprecated", False))
                self.assertFalse(
                    self.catalog_copy["omni-1.2-flash-8s-landscape"].get("deprecated", False)
                )

    def test_mark_model_key_deprecated_runtime_flips_catalog_immediately(self):
        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=self.notifier,
            model_config=self.catalog_copy,
        )
        affected = sync_mgr.mark_model_key_deprecated_runtime(
            "veo_3_1_t2v_lite", source_model_id="veo-3.1-lite-8s-landscape"
        )
        self.assertIn("veo-3.1-lite-8s-landscape", affected)
        self.assertTrue(self.catalog_copy["veo-3.1-lite-8s-landscape"]["deprecated"])
        self.assertFalse(self.catalog_copy["veo-3.1-lite-8s-landscape"]["listed"])
        self.assertIn("veo_3_1_t2v_lite", sync_mgr.get_status()["runtime_deprecated_keys"])

        events = [item["event"] for item in self.notifier.get_status()["recent_alerts"]]
        self.assertIn("model_deprecated", events)

    async def test_sync_once_binds_and_restores_token_proxy_fingerprint(self):
        db = Database(db_path=str(Path(self.temp.name) / "sync.db"))
        await db.init_db()
        try:
            await db.add_token(
                Token(
                    st="frontend-proxy",
                    at="flow-frontend-cookie",
                    email="proxied@example.com",
                    google_cookies=NON_DBSC_COOKIES,
                    proxy_url="http://slot=jp-tyo-101:x@127.0.0.1:3128",
                    is_active=True,
                )
            )
            observed_fingerprints = []
            current_fp = {"user_agent": "Chrome/136"}

            def get_fp():
                return dict(current_fp) if current_fp else None

            def set_fp(fp):
                nonlocal current_fp
                current_fp = dict(fp) if fp else None

            async def fake_current_rpc(**kwargs):
                observed_fingerprints.append(get_fp())
                return _build_realistic_htrjv_payload()

            flow_client = SimpleNamespace(
                proxy_manager=None,
                get_request_fingerprint=get_fp,
                _set_request_fingerprint=set_fp,
                _current_rpc=AsyncMock(side_effect=fake_current_rpc),
            )
            sync_mgr = ModelCatalogSyncManager(
                db=db,
                flow_client=flow_client,
                alert_notifier=self.notifier,
                model_config=self.catalog_copy,
            )
            res = await sync_mgr.sync_once()
            self.assertTrue(res["success"])
            self.assertEqual(len(observed_fingerprints), 1)
            self.assertEqual(
                observed_fingerprints[0]["proxy_url"],
                "http://slot=jp-tyo-101:x@127.0.0.1:3128",
            )
            # Restored cleanly after RPC
            self.assertEqual(current_fp, {"user_agent": "Chrome/136"})
            flow_client._current_rpc.assert_awaited_once()
        finally:
            await db.close()

    async def test_generation_handler_runtime_deprecates_on_deprecated_model_key_error(self):
        token = SimpleNamespace(
            id=1,
            email="acct@example.com",
            at="at-token",
            st="st-token",
            google_cookies=NON_DBSC_COOKIES,
            current_project_id="proj-1",
            user_paygate_tier="PAYGATE_TIER_TWO",
            image_concurrency=-1,
            video_concurrency=-1,
        )
        flow_client = SimpleNamespace(
            _get_retry_reason=MagicMock(return_value=None),
            prefill_remote_browser_pool=AsyncMock(),
        )
        token_manager = SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="proj-1"),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            record_error=AsyncMock(),
        )
        load_balancer = SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            release_pending=AsyncMock(),
            clear_quota_cooldown=MagicMock(),
        )
        db = SimpleNamespace(
            update_token=AsyncMock(),
            get_token=AsyncMock(return_value=token),
            create_task=AsyncMock(),
            update_task=AsyncMock(),
        )
        concurrency_manager = SimpleNamespace(
            acquire_image=AsyncMock(return_value=True),
            release_image=AsyncMock(),
            acquire_video=AsyncMock(return_value=True),
            release_video=AsyncMock(),
        )
        handler = GenerationHandler(
            flow_client,
            token_manager,
            load_balancer,
            db,
            concurrency_manager,
            proxy_manager=None,
        )
        handler._log_request = AsyncMock(return_value=1)
        handler._update_request_log_progress = AsyncMock()

        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=self.notifier,
            model_config=self.catalog_copy,
        )
        handler.model_catalog_sync = sync_mgr

        async def _raise_deprecated(*args, **kwargs):
            if False:
                yield ""
            raise RuntimeError("Upstream error: DEPRECATED_MODEL_KEY")

        handler._handle_video_generation = _raise_deprecated

        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                "veo-3.1-lite-8s-landscape", "sunset waves", stream=False
            )
        ]
        self.assertEqual(len(chunks), 1)
        self.assertTrue(self.catalog_copy["veo-3.1-lite-8s-landscape"]["deprecated"])
        self.assertIn("veo_3_1_t2v_lite", sync_mgr.runtime_deprecated_keys)
        token_manager.record_error.assert_not_awaited()


class Pillar3StrictDbscGuardTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Database(db_path=str(Path(self.temp.name) / "dbsc.db"))
        await self.db.init_db()
        self.notifier = AlertNotifier(
            config_path=Path(self.temp.name) / "alerts.json"
        )
        self.flow = SimpleNamespace(
            FRONTEND_ACCESS_TOKEN="flow-frontend-cookie",
            get_request_fingerprint=MagicMock(return_value=None),
            _set_request_fingerprint=MagicMock(),
            get_updated_flow_cookies=MagicMock(side_effect=lambda c: c),
            st_to_at=AsyncMock(
                return_value={
                    "access_token": "flow-frontend-cookie",
                    "expires": (
                        datetime.now(timezone.utc) + timedelta(minutes=55)
                    ).isoformat(),
                    "user": {"email": "dbsc@example.com"},
                    "google_cookies": DBSC_COOKIES,
                }
            ),
            get_credits=AsyncMock(return_value={"credits": 500}),
            create_project=AsyncMock(side_effect=[f"proj-dbsc-{i}" for i in range(1, 20)]),
            proxy_manager=None,
        )
        self.manager = TokenManager(
            self.db, self.flow, alert_notifier=self.notifier
        )

    async def asyncTearDown(self):
        await self.notifier.flush()
        await self.db.close()
        self.temp.cleanup()

    async def test_reject_dbsc_enabled_blocks_add_and_update_before_db_write(self):
        with patch.dict(os.environ, {"FLOW2API_REJECT_DBSC_COOKIES": "1"}):
            self.assertTrue(is_reject_dbsc_cookies_enabled())
            with self.assertRaises(ValueError) as ctx:
                await self.manager.add_token(
                    st="",
                    google_cookies=DBSC_COOKIES,
                    login_account="dbsc@example.com",
                )
            self.assertEqual(str(ctx.exception), DBSC_REJECT_ERROR_MESSAGE)
            self.assertEqual(await self.db.get_all_tokens(), [])

            # Add clean token first, then try to overwrite with DBSC cookies
            token_id = await self.db.add_token(
                Token(
                    st="frontend-clean",
                    at="flow-frontend-cookie",
                    email="clean@example.com",
                    google_cookies=NON_DBSC_COOKIES,
                    is_active=True,
                )
            )
            with self.assertRaises(ValueError) as ctx2:
                await self.manager.update_token(
                    token_id=token_id,
                    google_cookies=DBSC_COOKIES,
                )
            self.assertEqual(str(ctx2.exception), DBSC_REJECT_ERROR_MESSAGE)
            stored = await self.db.get_token(token_id)
            self.assertEqual(stored.google_cookies, NON_DBSC_COOKIES)

        alerts = self.notifier.get_status()["recent_alerts"]
        self.assertTrue(any(a["event"] == "dbsc_detected" for a in alerts))
        # Ensure raw cookie value is never leaked into alerts
        self.assertNotIn(DBSC_SECRET_VALUE, json.dumps(alerts))

    async def test_reject_dbsc_disabled_warns_and_allows_write(self):
        with patch.dict(os.environ, {"FLOW2API_REJECT_DBSC_COOKIES": "0"}):
            self.assertFalse(is_reject_dbsc_cookies_enabled())
            created = await self.manager.add_token(
                st="",
                google_cookies=DBSC_COOKIES,
                login_account="dbsc@example.com",
                project_id="proj-1",
            )
            self.assertIsNotNone(created.id)
            stored = await self.db.get_token(created.id)
            self.assertEqual(stored.google_cookies, DBSC_COOKIES)

        alerts = self.notifier.get_status()["recent_alerts"]
        self.assertTrue(any(a["event"] == "dbsc_detected" for a in alerts))
        self.assertNotIn(DBSC_SECRET_VALUE, json.dumps(alerts))

    async def test_admin_tokens_endpoint_exposes_has_dbsc_cookies_flag(self):
        await self.db.add_token(
            Token(
                st="frontend-clean",
                at="at-1",
                email="clean@example.com",
                google_cookies=NON_DBSC_COOKIES,
                is_active=True,
            )
        )
        await self.db.add_token(
            Token(
                st="frontend-dbsc",
                at="at-2",
                email="dbsc@example.com",
                google_cookies=DBSC_COOKIES,
                is_active=True,
            )
        )
        old_db = admin_api.db
        try:
            admin_api.db = self.db
            rows = await admin_api.get_tokens(token="admin-test")
            by_email = {row["email"]: row for row in rows}
            self.assertFalse(by_email["clean@example.com"]["has_dbsc_cookies"])
            self.assertTrue(by_email["dbsc@example.com"]["has_dbsc_cookies"])
        finally:
            admin_api.db = old_db


class Pillar4AlertNotifierAndAdminEndpointsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp.name) / "alerts.json"

    def tearDown(self):
        self.temp.cleanup()

    async def test_ring_buffer_cooldown_and_webhook_telegram_delivery_without_secret_leak(self):
        self.config_path.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "webhook_url": "https://hooks.example.test/webhook/secret-path",
                    "telegram_bot_token": "123456:ABC-DEF-secret-bot-token",
                    "telegram_chat_id": "-100999888",
                    "cooldown_seconds": 900,
                    "min_video_tokens": 2,
                }
            ),
            encoding="utf-8",
        )
        notifier = AlertNotifier(config_path=self.config_path, max_recent=50)
        posted_calls = []

        async def fake_post_json(url, payload, *, timeout=10):
            posted_calls.append((url, payload))
            return True, "HTTP 200"

        notifier._post_json = AsyncMock(side_effect=fake_post_json)

        first = await notifier.notify_async(
            "token_quarantined",
            title="Token quarantined",
            message=f"Cookie failed: __Secure-1PSIDRTS={DBSC_SECRET_VALUE}",
            severity="error",
            dedup_key="token:1",
            details={
                "token_id": 1,
                "google_cookies": DBSC_COOKIES,
            },
        )
        self.assertIsNotNone(first)
        # Cooldown suppresses duplicate within window
        duplicate = await notifier.notify_async(
            "token_quarantined",
            title="Token quarantined",
            message="Duplicate alert",
            severity="error",
            dedup_key="token:1",
        )
        self.assertIsNone(duplicate)

        # Different dedup_key is allowed
        other = await notifier.notify_async(
            "token_quarantined",
            title="Token 2 quarantined",
            message="Another token",
            severity="error",
            dedup_key="token:2",
        )
        self.assertIsNotNone(other)

        # Verify both webhook and Telegram deliveries occurred for the 2 accepted alerts
        self.assertEqual(len(posted_calls), 4)
        webhook_urls = [u for u, _ in posted_calls if "hooks.example.test" in u]
        tg_urls = [u for u, _ in posted_calls if "api.telegram.org" in u]
        self.assertEqual(len(webhook_urls), 2)
        self.assertEqual(len(tg_urls), 2)

        # Verify status redacts secrets and does not expose webhook/bot token
        status = notifier.get_status()
        self.assertTrue(status["webhook_configured"])
        self.assertTrue(status["telegram_configured"])
        self.assertEqual(status["recent_count"], 2)
        serialized = json.dumps(status)
        self.assertNotIn(DBSC_SECRET_VALUE, serialized)
        self.assertNotIn("ABC-DEF-secret-bot-token", serialized)
        self.assertNotIn("hooks.example.test", serialized)
        self.assertEqual(status["recent_alerts"][0]["details"]["google_cookies"], "[REDACTED]")

    async def test_egress_failover_emits_alert_on_slot_promotion(self):
        db = Database(db_path=str(Path(self.temp.name) / "egress.db"))
        await db.init_db()
        try:
            token_id = await db.add_token(
                Token(
                    st="frontend-egress",
                    at="at-1",
                    email="egress@example.com",
                    google_cookies=NON_DBSC_COOKIES,
                    proxy_url="http://slot=jp-tyo-101:x@127.0.0.1:3128",
                    is_active=True,
                )
            )
            egress_cfg = Path(self.temp.name) / "egress_failover.json"
            egress_cfg.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "failure_threshold": 1,
                        "proxy_host": "127.0.0.1:3128",
                        "proxy_password": "x",
                        "chains": {
                            "egress@example.com": [
                                "slot=jp-tyo-101",
                                "slot=jp-tyo-201",
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            notifier = AlertNotifier(config_path=self.config_path)
            mgr = EgressFailoverManager(
                db, config_path=egress_cfg, alert_notifier=notifier
            )
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            promoted = await mgr.record_proxy_failure(
                token_id, "curl: (56) CONNECT tunnel failed, response 503"
            )
            self.assertEqual(promoted, "slot=jp-tyo-201")
            alerts = notifier.get_status()["recent_alerts"]
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["event"], "egress_failover")
            self.assertEqual(alerts[0]["details"]["from"], "slot=jp-tyo-101")
            self.assertEqual(alerts[0]["details"]["to"], "slot=jp-tyo-201")
        finally:
            await db.close()

    async def test_admin_model_catalog_and_alerts_endpoints(self):
        notifier = AlertNotifier(config_path=self.config_path)
        sync_mgr = ModelCatalogSyncManager(
            alert_notifier=notifier,
            model_config=copy.deepcopy(MODEL_CONFIG),
        )
        sync_mgr.sync_once = AsyncMock(
            return_value={"success": True, "status": sync_mgr.get_status()}
        )

        old_sync = admin_api.model_catalog_sync_manager
        old_notifier = admin_api.alert_notifier
        try:
            admin_api.set_model_catalog_sync_manager(sync_mgr)
            admin_api.set_alert_notifier(notifier)

            cat_status = await admin_api.get_model_catalog_status(token="admin-test")
            self.assertIn("deprecated_model_count", cat_status)
            self.assertIn("runtime_deprecated_keys", cat_status)

            sync_resp = await admin_api.trigger_model_catalog_sync(token="admin-test")
            self.assertTrue(sync_resp["success"])
            sync_mgr.sync_once.assert_awaited_once()

            alert_resp = await admin_api.trigger_test_alert(
                request=admin_api.AlertTestRequest(message="hello resilience"),
                token="admin-test",
            )
            self.assertTrue(alert_resp["success"])
            self.assertEqual(alert_resp["alert"]["event"], "test_alert")

            alert_status = await admin_api.get_alerts_status(token="admin-test")
            self.assertEqual(alert_status["recent_count"], 1)
            self.assertEqual(
                alert_status["recent_alerts"][0]["message"], "hello resilience"
            )
        finally:
            admin_api.set_model_catalog_sync_manager(old_sync)
            admin_api.set_alert_notifier(old_notifier)


if __name__ == "__main__":
    unittest.main()
