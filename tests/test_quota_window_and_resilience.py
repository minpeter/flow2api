import asyncio
import hashlib
import hmac
import json
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.account_tiers import get_required_paygate_tier_for_model
from src.core.database import Database
from src.core.models import RequestLog, Token
from src.core.quota_models import (
    classify_request_media_type,
    compute_chaining_24h_window,
    compute_rolling_24h_quota_predictor,
    extract_model_resolution,
    get_official_daily_cap,
    get_quota_unit_weight,
    parse_upstream_reset_seconds,
)
from src.services.alert_notifier import AlertNotifier
from src.services.browser_cookie_utils import parse_browser_cookie_payload
from src.services.egress_failover import EgressFailoverManager
from src.services.flow_cookies import FlowCookieJar
from src.services.flow_current import ImageResultError, _extract_nzlxg_next_refresh_at
from src.services.load_balancer import (
    QUOTA_PROBE_INTERVAL_SECONDS,
    RISK_COOLDOWN_SECONDS,
    LoadBalancer,
)


class TestQuotaModelsAndChainingWindow(unittest.TestCase):
    def test_classify_request_media_type_variants(self):
        nb3_1k = classify_request_media_type(
            operation="generate_image",
            model="nano-banana-3-landscape",
        )
        self.assertEqual(nb3_1k["model_family"], "nano-banana-3")
        self.assertEqual(nb3_1k["image_type"], "NB3 · 1K")
        self.assertEqual(nb3_1k["resolution"], "1K")
        self.assertEqual(nb3_1k["quota_scope"], "image:nano-banana-3")

        nb3_2k = classify_request_media_type(
            operation="generate_image",
            model="gemini-3.1-flash-image-thinking-landscape-2k",
        )
        self.assertEqual(nb3_2k["model_family"], "nano-banana-3")
        self.assertEqual(nb3_2k["image_type"], "NB3 · 2K")
        self.assertEqual(nb3_2k["resolution"], "2K")

        nb3_native_2k = classify_request_media_type(
            operation="generate_image",
            model="nano-banana-3-landscape-2k",
            native_2k=True,
        )
        self.assertEqual(nb3_native_2k["image_type"], "NB3 · 2K*")

        nb21_json_4k = classify_request_media_type(
            operation="gemini_generate_content",
            request_body=json.dumps(
                {
                    "model": "gemini-3.1-flash-image",
                    "generationConfig": {"imageConfig": {"imageSize": "4K"}},
                }
            ),
        )
        self.assertEqual(nb21_json_4k["model_family"], "nano-banana-2.1")
        self.assertEqual(nb21_json_4k["image_type"], "NB2.1 · 4K")
        self.assertEqual(nb21_json_4k["resolution"], "4K")

        nb_pro = classify_request_media_type(
            operation="generate_image",
            model="gemini-3.0-pro-image-landscape",
        )
        self.assertEqual(nb_pro["model_family"], "nano-banana-pro")
        self.assertEqual(nb_pro["image_type"], "NB Pro · 1K")

        veo = classify_request_media_type(
            operation="generate_video",
            model="veo_3_1_t2v_fast_landscape",
        )
        self.assertEqual(veo["quota_scope"], "video:veo-fast")
        self.assertIn("Veo 3.1", veo["image_type"])

    def test_extract_model_resolution_and_official_caps(self):
        self.assertEqual(extract_model_resolution("nano-banana-3-2k"), "2K")
        self.assertEqual(extract_model_resolution("nano-banana-3-4k"), "4K")
        self.assertEqual(extract_model_resolution("nano-banana-3"), "1K")

        self.assertEqual(
            get_official_daily_cap("nano-banana-3", "PAYGATE_TIER_TWO", resolution="1K"),
            600,
        )
        self.assertEqual(
            get_official_daily_cap("nano-banana-3", "PAYGATE_TIER_TWO", resolution="2K"),
            300,
        )
        self.assertEqual(
            get_official_daily_cap("nano-banana-2.1", "PAYGATE_TIER_TWO", resolution="1K"),
            1000,
        )
        self.assertEqual(
            get_official_daily_cap("nano-banana-pro", "PAYGATE_TIER_TWO", resolution="1K"),
            500,
        )

    def test_nb_pro_requires_paid_tier(self):
        self.assertEqual(
            get_required_paygate_tier_for_model("gemini-3.0-pro-image-landscape"),
            "PAYGATE_TIER_TWO",
        )
        self.assertEqual(
            get_required_paygate_tier_for_model("nano-banana-pro"),
            "PAYGATE_TIER_TWO",
        )
        self.assertEqual(
            get_required_paygate_tier_for_model("gemini-3.0-pro-image-landscape-4k"),
            "PAYGATE_TIER_TWO",
        )

    def test_compute_chaining_24h_window(self):
        now = 1_800_000_000.0
        empty = compute_chaining_24h_window([], now_ts=now)
        self.assertFalse(empty["active"])
        self.assertEqual(empty["window_used"], 0)

        # Single active window starting 2 hours ago
        t0 = now - 7200
        single = compute_chaining_24h_window([t0, t0 + 60, t0 + 300], now_ts=now)
        self.assertTrue(single["active"])
        self.assertEqual(single["window_used"], 3)
        self.assertAlmostEqual(single["seconds_until_reset"], 86400 - 7200, delta=2)

        # Two chained windows: first at now-30h (expired at now-6h), second anchored at now-3h
        w1_a = now - 30 * 3600
        w1_b = now - 28 * 3600
        w2_a = now - 3 * 3600
        w2_b = now - 1 * 3600
        chained = compute_chaining_24h_window([w1_a, w1_b, w2_a, w2_b], now_ts=now)
        self.assertTrue(chained["active"])
        self.assertEqual(chained["window_used"], 2)
        self.assertAlmostEqual(chained["seconds_until_reset"], 21 * 3600, delta=2)

        # Fully expired window
        expired = compute_chaining_24h_window([now - 26 * 3600], now_ts=now)
        self.assertFalse(expired["active"])
        self.assertEqual(expired["window_used"], 0)

    def test_get_quota_unit_weight_and_rolling_predictor(self):
        self.assertEqual(get_quota_unit_weight("nano-banana-3", "1K"), 1)
        self.assertEqual(get_quota_unit_weight("nano-banana-3", "2K"), 2)
        self.assertEqual(get_quota_unit_weight("nano-banana-3", "4K"), 2)
        self.assertEqual(
            get_quota_unit_weight("nano-banana-3", model="nano-banana-3-landscape-2k"),
            2,
        )
        self.assertEqual(get_quota_unit_weight("nano-banana-2.1", "2K"), 1)
        self.assertEqual(get_quota_unit_weight("omni", "2K"), 1)

        now = 1_800_000_000.0
        # Empty events
        empty = compute_rolling_24h_quota_predictor([], ceiling=600, now_ts=now)
        self.assertFalse(empty["active"])
        self.assertEqual(empty["window_used_units"], 0)
        self.assertEqual(empty["remaining_units"], 600)

        # Mixed 1K (1u) and 2K (2u) under cap
        events = [(now - 20 * 3600, 2), (now - 10 * 3600, 1), (now - 1 * 3600, 2)]
        under = compute_rolling_24h_quota_predictor(events, ceiling=10, now_ts=now)
        self.assertTrue(under["active"])
        self.assertEqual(under["window_used_raw"], 3)
        self.assertEqual(under["window_used_units"], 5)
        self.assertEqual(under["remaining_units"], 5)
        self.assertEqual(under["utilization_pct"], 50.0)
        self.assertEqual(under["next_slot_in_seconds"], 0)
        self.assertAlmostEqual(under["oldest_ageout_seconds"], 4 * 3600, delta=2)
        self.assertAlmostEqual(under["full_reset_seconds"], 23 * 3600, delta=2)

        # At/over cap: oldest event at now-22h (ages out in 2h) frees 2u -> drops below cap=6
        # Next event at now-18h (ages out in 6h) frees another 2u -> drops below 92% headroom (<=5)
        at_cap_events = [
            (now - 22 * 3600, 2),
            (now - 18 * 3600, 2),
            (now - 2 * 3600, 2),
        ]
        at_cap = compute_rolling_24h_quota_predictor(at_cap_events, ceiling=6, now_ts=now)
        self.assertEqual(at_cap["window_used_units"], 6)
        self.assertEqual(at_cap["utilization_pct"], 100.0)
        self.assertEqual(at_cap["remaining_units"], 0)
        self.assertAlmostEqual(at_cap["next_slot_in_seconds"], 2 * 3600, delta=2)
        self.assertAlmostEqual(at_cap["predicted_recovery_in_seconds"], 2 * 3600, delta=2)

        # Active upstream quota cooldown below nominal cap: never falsely resets to 0
        # or reports 1-slot ageout (4 min) as recovery ETA while locked for hours
        cd_pred = compute_rolling_24h_quota_predictor(
            events, ceiling=10, now_ts=now, cooldown_remaining_seconds=7200
        )
        self.assertTrue(cd_pred["active"])
        self.assertEqual(cd_pred["window_used_units"], 5)
        self.assertEqual(cd_pred["remaining_units"], 0)
        self.assertEqual(cd_pred["predicted_recovery_in_seconds"], 7200)

        cd_long = compute_rolling_24h_quota_predictor(
            [(now - (86400 - 240), 1)], ceiling=600, now_ts=now, cooldown_remaining_seconds=14400
        )
        self.assertEqual(cd_long["next_slot_in_seconds"], 240)
        self.assertEqual(cd_long["predicted_recovery_in_seconds"], 14400)

    def test_parse_upstream_reset_seconds(self):
        now = 1_800_000_000.0
        future_iso = datetime.fromtimestamp(now + 1800, tz=timezone.utc).isoformat()
        payload = json.dumps(
            {"error": {"details": [{"metadata": {"quotaResetTimeStamp": future_iso}}]}}
        )
        parsed = parse_upstream_reset_seconds(payload, now_ts=now)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed, 1800, delta=2)

        delay_payload = json.dumps({"quotaResetDelay": "1h30m15s"})
        self.assertEqual(
            parse_upstream_reset_seconds(delay_payload, now_ts=now),
            5415.0,
        )

        self.assertEqual(
            parse_upstream_reset_seconds("HTTP 429 Retry-After: 45", now_ts=now),
            45.0,
        )
        self.assertIsNone(parse_upstream_reset_seconds("no reset hint", now_ts=now))


class TestDatabaseMigrationsAndTelemetry(unittest.IsolatedAsyncioTestCase):
    async def test_request_logs_migration_backfill_and_telemetry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            # Create a legacy request_logs table without the 4 new columns
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    token_id INTEGER,
                    operation TEXT NOT NULL,
                    request_body TEXT,
                    response_body TEXT,
                    status_code INTEGER NOT NULL,
                    duration REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                INSERT INTO request_logs (token_id, operation, request_body, response_body, status_code, duration)
                VALUES (1, 'generate_image', ?, '{"ok":true}', 200, 3.2)
                """,
                (json.dumps({"model": "nano-banana-3-landscape-2k"}),),
            )
            conn.commit()
            conn.close()

            db = Database(db_path=db_path)
            await db.init_db()

            logs = await db.get_logs(limit=10)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["model_name"], "nano-banana-3-landscape-2k")
            self.assertEqual(logs[0]["image_type"], "NB3 · 2K")
            self.assertEqual(logs[0]["quota_scope"], "image:nano-banana-3")

            # Insert new log with explicit failure_category and verify get_log_detail
            log_id = await db.add_request_log(
                RequestLog(
                    token_id=1,
                    operation="generate_image",
                    request_body=json.dumps({"model": "nano-banana-3-landscape"}),
                    response_body=json.dumps({"error": "USER_REQUESTS_THROTTLED"}),
                    status_code=429,
                    duration=1.1,
                    model_name="nano-banana-3-landscape",
                    image_type="NB3 · 1K",
                    quota_scope="image:nano-banana-3",
                    failure_category="soft_throttle",
                )
            )
            detail = await db.get_log_detail(log_id)
            self.assertEqual(detail["image_type"], "NB3 · 1K")
            self.assertEqual(detail["failure_category"], "soft_throttle")

            # Verify CAS preserve_active on upsert_token_quota_cooldown
            now_wall = time.time()
            first_until = now_wall + 7200
            second_until = now_wall + 21600
            await db.upsert_token_quota_cooldown(
                token_id=1,
                scope_key="image:nano-banana-3",
                expires_at=first_until,
                credits=100,
                preserve_active=True,
            )
            await db.upsert_token_quota_cooldown(
                token_id=1,
                scope_key="image:nano-banana-3",
                expires_at=second_until,
                credits=99,
                preserve_active=True,
            )
            active_rows = await db.get_active_token_quota_cooldowns()
            self.assertEqual(len(active_rows), 1)
            self.assertAlmostEqual(active_rows[0]["expires_at"], first_until, delta=2)

            # Record usage events and verify chaining window in telemetry summary
            await db.add_token(
                Token(
                    st="st-1",
                    email="u1@example.com",
                    user_paygate_tier="PAYGATE_TIER_TWO",
                    is_active=True,
                )
            )
            await db.record_quota_usage_event(
                token_id=1,
                scope="image",
                model="nano-banana-3-landscape-2k",
                image_type="NB3 · 2K",
                resolution="2K",
            )
            await db.record_quota_event(
                token_id=1,
                scope="image",
                model="nano-banana-3-landscape",
                event_type="soft_throttle",
                detail="USER_REQUESTS_THROTTLED",
            )

            summary = await db.get_quota_telemetry_summary(
                token_runtime_health={
                    1: {"health_score": 0.88, "pacing_gear": 2, "pacing_gap_ms": 1200, "is_warm": True}
                }
            )
            rows = summary["per_account_models"]
            nb3_row = next(
                r for r in rows if r["token_id"] == 1 and r["model_family"] == "nano-banana-3"
            )
            self.assertTrue(nb3_row["window_active"])
            self.assertEqual(nb3_row["window_used"], 2)
            self.assertEqual(nb3_row["window_used_raw"], 1)
            self.assertTrue(nb3_row["window_weighted"])
            self.assertEqual(nb3_row["soft_throttle_hits_7d"], 1)
            self.assertEqual(nb3_row["image_types_24h"].get("NB3 · 2K"), 1)
            self.assertAlmostEqual(nb3_row["health_score"], 0.88, places=2)
            self.assertEqual(nb3_row["pacing_gear"], 2)

            # Verify weighted rolling predictor query directly
            pred = await db.get_rolling_quota_predictor_for_token(
                1, "image", "nano-banana-3", ceiling=600
            )
            self.assertTrue(pred["active"])
            self.assertEqual(pred["window_used_raw"], 1)
            self.assertEqual(pred["window_used_units"], 2)
            self.assertEqual(pred["remaining_units"], 598)

    async def test_weighted_ceiling_filters_partial_history_outlier(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test_ceiling.db")
            db = Database(db_path=db_path)
            await db.init_db()
            await db.add_token(
                Token(
                    st="st-c",
                    email="ultra@example.com",
                    user_paygate_tier="PAYGATE_TIER_TWO",
                    is_active=True,
                )
            )
            # Insert one partial-history hit (246) and two full-window hits (598, 604)
            now_dt = datetime.now(timezone.utc)
            async with db._connect(write=True) as conn:
                for offset_h, r24 in ((10, 246), (4, 598), (1, 604)):
                    ts_str = datetime.fromtimestamp(
                        now_dt.timestamp() - offset_h * 3600, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M:%S")
                    await conn.execute(
                        """
                        INSERT INTO quota_events (
                            created_at, token_id, scope, model, model_family,
                            event_type, rolling_1h, rolling_24h, utc_day, kst_day
                        ) VALUES (?, 1, 'image', 'nano-banana-3-landscape', 'nano-banana-3',
                                  'per_model_daily_quota', 10, ?, 10, 10)
                        """,
                        (ts_str, r24),
                    )
                await conn.commit()

            summary = await db.get_quota_telemetry_summary()
            row = next(
                r
                for r in summary["per_account_models"]
                if r["token_id"] == 1 and r["model_family"] == "nano-banana-3"
            )
            # Partial-history 246 (< 55% of official cap 600 = 330) is excluded
            self.assertEqual(row["observed_24h_ceiling"]["min"], 598)
            self.assertEqual(row["observed_24h_ceiling"]["max"], 604)
            self.assertEqual(row["observed_24h_ceiling"]["samples"], 2)
            self.assertEqual(row["effective_ceiling"], 601)


class TestLoadBalancerResilience(unittest.IsolatedAsyncioTestCase):
    def _make_lb(self, tokens):
        tm = AsyncMock()
        tm.get_active_tokens = AsyncMock(return_value=tokens)
        tm.ensure_valid_token = AsyncMock(side_effect=lambda tok, **kwargs: tok)
        tm.needs_at_refresh = MagicMock(return_value=False)
        tm.db = AsyncMock()
        tm.db.upsert_token_quota_cooldown = AsyncMock()
        tm.db.delete_token_quota_cooldown = AsyncMock()
        tm.db.get_active_token_quota_cooldowns = AsyncMock(return_value=[])
        tm.db.get_active_window_usage_map = AsyncMock(return_value={})
        cm = AsyncMock()
        cm.is_image_available = AsyncMock(return_value=True)
        cm.is_video_available = AsyncMock(return_value=True)
        cm.get_image_inflight = AsyncMock(return_value=0)
        cm.get_image_remaining = AsyncMock(return_value=2)
        cm.get_video_inflight = AsyncMock(return_value=0)
        cm.get_video_remaining = AsyncMock(return_value=1)
        return LoadBalancer(tm, cm)

    async def test_single_flight_probe_lease_prevents_herd(self):
        token = Token(id=1, st="st", email="a@example.com", is_active=True, image_enabled=True)
        lb = self._make_lb([token])
        lb.mark_quota_cooldown(1, "image", seconds=3600, model="nano-banana-3")
        # Age last_probe_at past probe interval
        key = (1, "image:nano-banana-3")
        lb._quota_last_probe[key] = time.monotonic() - (QUOTA_PROBE_INTERVAL_SECONDS + 10)

        first = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3-landscape",
            skip_quota_exhausted=True,
            allow_quota_probe=True,
        )
        self.assertIsNotNone(first)
        self.assertEqual(first.id, 1)

        # Concurrent second call while probe lease is held must NOT probe the same token again
        second = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3-landscape",
            skip_quota_exhausted=True,
            allow_quota_probe=True,
        )
        self.assertIsNone(second)

        # Releasing probe lease clears inflight lock
        lb.release_probe_lease(1, "image", model="nano-banana-3")
        self.assertNotIn(key, lb._quota_probe_inflight)

    async def test_cas_cooldown_does_not_extend_active_lock(self):
        lb = self._make_lb([])
        lb.mark_quota_cooldown(1, "image", seconds=1200, model="nano-banana-3")
        key = (1, "image:nano-banana-3")
        first_until = lb._quota_cooldown[key]

        lb.mark_quota_cooldown(1, "image", seconds=7200, model="nano-banana-3")
        after_until = lb._quota_cooldown[key]
        self.assertEqual(first_until, after_until)

    async def test_soft_throttle_vs_hard_risk_and_penalty_memory(self):
        lb = self._make_lb([])
        lb.mark_soft_throttle(1, "image", seconds=35, model="nano-banana-3")
        self.assertEqual(lb._pacing_gear[1], 2)
        self.assertAlmostEqual(lb.get_token_health(1), 0.88, places=2)
        self.assertNotIn((1, "image"), lb._risk_streak)

        # Hard risk escalates even after natural expiry within 30m penalty memory
        first_dur = lb.mark_risk_cooldown(1, "image")
        self.assertEqual(first_dur, RISK_COOLDOWN_SECONDS)
        # Simulate natural expiry via _expire_key -> escalates from 300s to 900s via 30m penalty memory
        lb._expire_key((1, "image"))
        second_dur = lb.mark_risk_cooldown(1, "image")
        self.assertGreater(second_dur, RISK_COOLDOWN_SECONDS)
        self.assertEqual(second_dur, 900)

        # Explicit clear resets streak & penalty memory
        lb.clear_quota_cooldown(1, "image")
        third_dur = lb.mark_risk_cooldown(1, "image")
        self.assertEqual(third_dur, RISK_COOLDOWN_SECONDS)

    async def test_soft_cap_deprioritizes_near_limit_token(self):
        t1 = Token(id=1, st="s1", email="t1@example.com", user_paygate_tier="PAYGATE_TIER_TWO", is_active=True, image_enabled=True)
        t2 = Token(id=2, st="s2", email="t2@example.com", user_paygate_tier="PAYGATE_TIER_TWO", is_active=True, image_enabled=True)
        lb = self._make_lb([t1, t2])
        # Mark t1 at 550/600 (> 90% soft cap), t2 at 10/600
        lb._window_usage_counts[(1, "image:nano-banana-3")] = 550
        lb._window_usage_counts[(2, "image:nano-banana-3")] = 10

        selected = await lb.select_token(for_image_generation=True, model="nano-banana-3-landscape")
        self.assertEqual(selected.id, 2)

    async def test_record_generation_success_applies_resolution_weight(self):
        lb = self._make_lb([])
        lb.record_generation_success(1, scope="image", model="nano-banana-3-landscape")
        self.assertEqual(lb._window_usage_counts[(1, "image:nano-banana-3")], 1)
        lb.record_generation_success(1, scope="image", model="nano-banana-3-landscape-2k")
        self.assertEqual(lb._window_usage_counts[(1, "image:nano-banana-3")], 3)
        lb.record_generation_success(1, scope="image", model="gemini-3.1-flash-image-2k")
        self.assertEqual(lb._window_usage_counts[(1, "image:nano-banana-2.1")], 1)

    async def test_adaptive_quota_cooldown_ladder_and_reset(self):
        lb = self._make_lb([])
        # 1st hit -> 2h, 2nd consecutive hit -> 3h, 3rd+ -> 4h cap
        self.assertEqual(
            lb.get_adaptive_quota_cooldown_seconds(1, "image", model="nano-banana-3"),
            2 * 3600,
        )
        lb.mark_quota_cooldown(1, "image", seconds=2 * 3600, model="nano-banana-3")
        # Concurrent hit while already active does NOT advance streak
        lb.mark_quota_cooldown(1, "image", seconds=2 * 3600, model="nano-banana-3")
        self.assertEqual(
            lb.get_adaptive_quota_cooldown_seconds(1, "image", model="nano-banana-3"),
            3 * 3600,
        )
        # Forced probe re-hit advances streak to 4h cap
        lb.mark_quota_cooldown(
            1, "image", seconds=3 * 3600, model="nano-banana-3", force_update=True
        )
        self.assertEqual(
            lb.get_adaptive_quota_cooldown_seconds(1, "image", model="nano-banana-3"),
            4 * 3600,
        )
        # Success resets streak back to 2h
        lb.record_generation_success(1, scope="image", model="nano-banana-3")
        self.assertEqual(
            lb.get_adaptive_quota_cooldown_seconds(1, "image", model="nano-banana-3"),
            2 * 3600,
        )

    async def test_warmup_gate_serializes_cold_token_until_first_success(self):
        lb = self._make_lb([])
        order = []

        async def worker(idx):
            async with lb.warmup_gate(42):
                order.append(f"enter-{idx}")
                await asyncio.sleep(0.03)
                order.append(f"exit-{idx}")

        await asyncio.gather(worker(1), worker(2))
        self.assertEqual(order[0][:5], "enter")
        self.assertEqual(order[1][:4], "exit")

        lb.record_generation_success(42, scope="image", model="nano-banana-3")
        self.assertIn(42, lb._warm_tokens)


class TestCookiesFlowClientEgressAndAlerts(unittest.IsolatedAsyncioTestCase):
    def test_grecaptcha_cookie_is_stripped_everywhere(self):
        raw_header = "__Secure-next-auth.session-token=tok123; _GRECAPTCHA=poisoned_token; SID=abc"
        parsed = parse_browser_cookie_payload(raw_header)
        names = {item["name"].lower() for item in parsed}
        self.assertNotIn("_grecaptcha", names)
        self.assertIn("sid", names)

        jar = FlowCookieJar(raw_header)
        exported = json.loads(jar.export_storage())
        exported_names = {item["name"].lower() for item in exported}
        self.assertNotIn("_grecaptcha", exported_names)
        self.assertIn("sid", exported_names)

    def test_image_result_error_and_nzlxg_next_refresh_at(self):
        err = ImageResultError("post-acceptance parse failure")
        self.assertTrue(err.outcome_unknown)

        values = [None, None, None, None, None, None, [1_800_000_000]]
        self.assertEqual(_extract_nzlxg_next_refresh_at(values), 1_800_000_000)
        self.assertIsNone(_extract_nzlxg_next_refresh_at([]))

    async def test_egress_slot_circuit_breaker_skips_poisoned_slot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "egress_failover.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "proxy_scheme": "socks5",
                        "proxy_host": "10.0.0.1",
                        "proxy_port": 1080,
                        "proxy_password": "pw",
                        "risk_failure_threshold": 2,
                        "chains": {
                            "t1@example.com": ["slot=kr1", "slot=kr2", "slot=kr3"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            token = Token(
                id=1,
                st="st",
                email="t1@example.com",
                is_active=True,
                proxy_url="socks5://slot=kr1:pw@10.0.0.1:1080",
            )
            db = AsyncMock()
            db.get_token = AsyncMock(return_value=token)
            db.get_all_tokens = AsyncMock(return_value=[token])
            db.update_token = AsyncMock()

            mgr = EgressFailoverManager(db=db, config_path=cfg_path)
            mgr.probe_proxy = AsyncMock(return_value=(True, None))

            # Trip circuit breaker on slot=kr2
            mgr.trip_slot_breaker("slot=kr2", "previous risk strike")
            self.assertTrue(mgr.is_slot_breaker_open("slot=kr2"))

            # 2 risk rejections on slot=kr1 -> should skip open slot=kr2 and promote slot=kr3
            await mgr.record_risk_rejection(token_id=1, reason="risk1")
            promoted = await mgr.record_risk_rejection(token_id=1, reason="risk2")
            self.assertEqual(promoted, "slot=kr3")
            self.assertTrue(mgr.is_slot_breaker_open("slot=kr1"))

            # Success on slot=kr2 resets its breaker
            mgr.record_generation_success(
                token_id=1,
                proxy_url="socks5://slot=kr2:pw@10.0.0.1:1080",
            )
            self.assertFalse(mgr.is_slot_breaker_open("slot=kr2"))

    async def test_alert_notifier_grace_cancel_recovery_and_hmac(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "alerts.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "webhook_url": "http://example.invalid/hook",
                        "webhook_secret": "super-secret",
                        "cooldown_seconds": 0,
                    }
                ),
                encoding="utf-8",
            )
            notifier = AlertNotifier(config_path=cfg_path)
            sent = []

            async def fake_post(url, data=None, headers=None, **kwargs):
                sent.append((url, data, headers))

                class _Resp:
                    status_code = 200

                return _Resp()

            with patch("src.services.alert_notifier.AsyncSession") as mock_session_cls:
                mock_session = AsyncMock()
                mock_session.__aenter__ = AsyncMock(return_value=mock_session)
                mock_session.__aexit__ = AsyncMock(return_value=None)
                mock_session.post = AsyncMock(side_effect=fake_post)
                mock_session_cls.return_value = mock_session

                # 1. Grace window cancels before firing when recovered quickly
                notifier.notify_delayed(
                    "egress_down",
                    title="Down",
                    message="Down",
                    dedup_key="slot1",
                    grace_seconds=0.5,
                )
                await asyncio.sleep(0.05)
                notifier.mark_recovered("egress_down", dedup_key="slot1", message="Back up")
                await asyncio.sleep(0.1)
                await notifier.flush()
                self.assertEqual(len(sent), 0)

                # 2. Grace window fires after delay, then recovery sends edge-triggered notice + HMAC header
                notifier.notify_delayed(
                    "pool_down",
                    title="Pool Down",
                    message="All accounts down",
                    dedup_key="pool",
                    grace_seconds=0.05,
                )
                await asyncio.sleep(0.12)
                await notifier.flush()
                self.assertEqual(len(sent), 1)
                _, raw_body, headers = sent[0]
                payload = json.loads(raw_body.decode("utf-8"))
                self.assertEqual(payload["event"], "pool_down")
                self.assertIn("X-Webhook-Signature", headers)
                expected_sig = "sha256=" + hmac.new(
                    b"super-secret",
                    raw_body,
                    hashlib.sha256,
                ).hexdigest()
                self.assertEqual(headers["X-Webhook-Signature"], expected_sig)

                notifier.mark_recovered("pool_down", dedup_key="pool", message="Pool healthy again")
                await notifier.flush()
                self.assertEqual(len(sent), 2)
                rec_payload = json.loads(sent[1][1].decode("utf-8"))
                self.assertEqual(rec_payload["event"], "pool_down_recovered")


class TestProductionHardeningAndOpenAIImages(unittest.IsolatedAsyncioTestCase):
    def _make_lb_with_slots(self, tokens, inflight_map, remaining_map):
        tm = AsyncMock()
        tm.get_active_tokens = AsyncMock(return_value=tokens)
        tm.ensure_valid_token = AsyncMock(side_effect=lambda tok, **kwargs: tok)
        tm.needs_at_refresh = MagicMock(return_value=False)
        tm.db = AsyncMock()
        tm.db.upsert_token_quota_cooldown = AsyncMock()
        tm.db.delete_token_quota_cooldown = AsyncMock()
        tm.db.get_active_token_quota_cooldowns = AsyncMock(return_value=[])
        tm.db.get_active_window_usage_map = AsyncMock(return_value={})
        cm = AsyncMock()
        cm.is_image_available = AsyncMock(side_effect=lambda tid: remaining_map.get(tid, 2) > 0)
        cm.is_video_available = AsyncMock(return_value=True)
        cm.get_image_inflight = AsyncMock(side_effect=lambda tid: inflight_map.get(tid, 0))
        cm.get_image_remaining = AsyncMock(side_effect=lambda tid: remaining_map.get(tid, 2))
        cm.get_video_inflight = AsyncMock(return_value=0)
        cm.get_video_remaining = AsyncMock(return_value=1)
        return LoadBalancer(tm, cm)

    async def test_upload_cache_affinity_prefers_warm_free_slot_and_spills_when_full(self):
        t1 = Token(id=1, st="s1", email="t1@example.com", user_paygate_tier="PAYGATE_TIER_TWO", is_active=True, image_enabled=True)
        t2 = Token(id=2, st="s2", email="t2@example.com", user_paygate_tier="PAYGATE_TIER_TWO", is_active=True, image_enabled=True)
        # t1 has inflight=1, remaining=1 (free slot!), t2 is idle (inflight=0, remaining=2)
        lb = self._make_lb_with_slots([t1, t2], {1: 1, 2: 0}, {1: 1, 2: 2})
        with patch("src.services.load_balancer.config") as mock_cfg:
            mock_cfg.call_logic_mode = "default"
            selected = await lb.select_token(
                for_image_generation=True,
                model="nano-banana-3-landscape",
                preferred_tiebreak_token_id=1,
            )
            self.assertEqual(selected.id, 1)

            # When warm token t1 is FULL (remaining=0), spill to idle t2
            lb_full = self._make_lb_with_slots([t1, t2], {1: 2, 2: 0}, {1: 0, 2: 2})
            selected_spill = await lb_full.select_token(
                for_image_generation=True,
                model="nano-banana-3-landscape",
                enforce_concurrency_filter=False,
                preferred_tiebreak_token_id=1,
            )
            self.assertEqual(selected_spill.id, 2)

    async def test_pre_queue_fast_fail_only_when_all_blocked(self):
        t1 = Token(id=1, st="s1", email="t1@example.com", user_paygate_tier="PAYGATE_TIER_TWO", is_active=True, image_enabled=True)
        t2 = Token(id=2, st="s2", email="t2@example.com", user_paygate_tier="PAYGATE_TIER_TWO", is_active=True, image_enabled=True)
        lb = self._make_lb_with_slots([t1, t2], {1: 0, 2: 0}, {1: 2, 2: 2})

        # Both healthy -> no fast-fail
        msg, _ = await lb.check_pre_queue_fast_fail(for_image_generation=True, model="nano-banana-3")
        self.assertIsNone(msg)

        # One in quota cooldown, one healthy -> no fast-fail
        lb.mark_quota_cooldown(1, "image", seconds=7200, model="nano-banana-3")
        msg, _ = await lb.check_pre_queue_fast_fail(for_image_generation=True, model="nano-banana-3")
        self.assertIsNone(msg)

        # Second also in risk cooldown -> fast-fail!
        lb.mark_risk_cooldown(2, "image", seconds=300)
        msg, retry = await lb.check_pre_queue_fast_fail(for_image_generation=True, model="nano-banana-3")
        self.assertIsNotNone(msg)
        self.assertGreaterEqual(retry, 15)

        # If #1 becomes eligible for recovery probe -> allow through (no fast-fail)
        lb._quota_last_probe[(1, "image:nano-banana-3")] = (
            time.monotonic() - QUOTA_PROBE_INTERVAL_SECONDS - 10
        )
        msg, _ = await lb.check_pre_queue_fast_fail(for_image_generation=True, model="nano-banana-3")
        self.assertIsNone(msg)

    async def test_browser_captcha_waf_cleanup_hook(self):
        from src.services.browser_captcha import BrowserCaptchaService

        svc = BrowserCaptchaService(db=None)
        fake_ctx = AsyncMock()
        fake_ctx.clear_cookies = AsyncMock()
        fake_page = AsyncMock()
        fake_page.evaluate = AsyncMock()

        b1 = MagicMock()
        b1._shared_bound_token_id = "4"
        b1._shared_bound_cookie_signature = "sig-4"
        b1._shared_context = fake_ctx
        b1._shared_keepalive_page = fake_page
        b1.is_busy = MagicMock(return_value=False)
        b1.recycle_browser = AsyncMock()

        b2 = MagicMock()
        b2._shared_bound_token_id = "1"
        b2._shared_bound_cookie_signature = "sig-1"
        b2._shared_context = AsyncMock()
        b2.is_busy = MagicMock(return_value=False)
        b2.recycle_browser = AsyncMock()

        svc._browsers = {0: b1, 1: b2}
        cleaned = await svc.handle_unusual_activity_for_token(4, reason="PUBLIC_ERROR_UNUSUAL_ACTIVITY")
        self.assertEqual(cleaned, 1)
        fake_ctx.clear_cookies.assert_awaited_once_with(name="_GRECAPTCHA")
        fake_page.evaluate.assert_awaited_once()
        b1.recycle_browser.assert_awaited_once()
        self.assertIsNone(b1._shared_bound_cookie_signature)
        # Unrelated browser slot untouched
        b2.recycle_browser.assert_not_awaited()
        self.assertEqual(b2._shared_bound_cookie_signature, "sig-1")

    def test_failure_category_taxonomy_and_omni_upsample_models(self):
        from src.services.generation_handler import GenerationHandler, MODEL_CONFIG

        self.assertEqual(
            GenerationHandler._classify_failure_category(
                503, {"error": "Generation queue 'image' wait timeout after 300.0s"}
            ),
            "queue_timeout",
        )
        self.assertEqual(
            GenerationHandler._classify_failure_category(
                503, {"error": "当前所有可用账号在模型 nb3 上均处于配额/每日限额冷却期"}
            ),
            "pool_exhausted",
        )
        self.assertEqual(
            GenerationHandler._classify_failure_category(
                500, {"error": "生成失败: Failed to obtain reCAPTCHA token"}
            ),
            "captcha_error",
        )
        self.assertEqual(
            GenerationHandler._classify_failure_category(
                503, {"error": "curl: (56) CONNECT tunnel failed, response 502"}
            ),
            "proxy_transport",
        )
        self.assertEqual(
            GenerationHandler._classify_failure_category(
                500, {"error": "Flow 登录认证失败：Google Cookie 已失效 (rpc=as29s, code=401)"}
            ),
            "auth_expired",
        )

        # Omni 1.2 Flash 1080p & 4K upsample models registered
        self.assertIn("omni-1.2-flash-1080p", MODEL_CONFIG)
        self.assertIn("omni-1.2-flash-4k", MODEL_CONFIG)
        self.assertIn("omni-1.2-flash-8s-portrait-1080p", MODEL_CONFIG)
        self.assertIn("omni-1.2-flash-8s-landscape-4k", MODEL_CONFIG)
        self.assertEqual(
            MODEL_CONFIG["omni-1.2-flash-8s-portrait-1080p"]["upsample"]["resolution"],
            "VIDEO_RESOLUTION_1080P",
        )
        self.assertEqual(
            MODEL_CONFIG["omni-1.2-flash-8s-landscape-4k"]["upsample"]["resolution"],
            "VIDEO_RESOLUTION_4K",
        )

    async def test_openai_images_generations_endpoint(self):
        from src.api.routes import OpenAIImageGenerationRequest, create_image_generation

        fake_raw_request = MagicMock()
        fake_raw_request.headers = {}
        fake_raw_request.url = MagicMock(scheme="http", netloc="localhost:8000")

        fake_payload = json.dumps(
            {
                "choices": [
                    {"message": {"content": "![img](https://cdn.example.com/gen1.png)"}}
                ]
            }
        )
        with patch("src.api.routes._check_generation_drain", return_value=None), patch(
            "src.api.routes._collect_non_stream_result",
            new=AsyncMock(return_value=fake_payload),
        ) as mock_collect:
            resp = await create_image_generation(
                OpenAIImageGenerationRequest(
                    prompt="minimalist ceramic sphere",
                    model="nano-banana-3",
                    size="1792x1024",
                    quality="hd",
                    n=1,
                    response_format="url",
                ),
                fake_raw_request,
                api_key="k",
            )
            self.assertEqual(resp.status_code, 200)
            body = json.loads(resp.body.decode("utf-8"))
            self.assertEqual(len(body["data"]), 1)
            self.assertEqual(body["data"][0]["url"], "https://cdn.example.com/gen1.png")
            # Verified size -> landscape aspect ratio & quality="hd" -> -2k upgrade
            called_model = mock_collect.await_args.args[0]
            self.assertTrue(called_model.endswith("-2k"))
            self.assertEqual(
                mock_collect.await_args.kwargs["aspect_ratio_override"],
                "IMAGE_ASPECT_RATIO_LANDSCAPE",
            )


if __name__ == "__main__":
    unittest.main()
