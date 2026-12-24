"""Regression tests for proactive credit-aware routing, low-credit protection,
zero-failure credit-exhaustion failover, optimistic deduction, and reset auto-recovery."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from src.core.config import config
from src.core.database import Database
from src.core.models import Token
from src.core.quota_models import (
    clear_live_model_credit_costs,
    estimate_model_credit_cost,
    update_live_model_credit_costs,
)
from src.services.generation_handler import GenerationHandler, MODEL_CONFIG
from src.services.load_balancer import LoadBalancer
from src.services.model_catalog_sync import ModelCatalogSyncManager, parse_htrjv_payload
from src.services.token_manager import TokenManager


def _make_token(
    token_id: int,
    *,
    credits: int = 20000,
    tier: str = "PAYGATE_TIER_TWO",
    credits_reset_at=None,
    image_enabled: bool = True,
    video_enabled: bool = True,
):
    return SimpleNamespace(
        id=token_id,
        email=f"user{token_id}@example.com",
        login_account=f"user{token_id}@example.com",
        is_active=True,
        user_paygate_tier=tier,
        image_enabled=image_enabled,
        video_enabled=video_enabled,
        credits=credits,
        credits_reset_at=credits_reset_at,
        image_concurrency=-1,
        video_concurrency=-1,
        google_cookies="SID=abc; __Secure-1PSID=xyz",
    )


class CreditCostEstimationTests(unittest.TestCase):
    def tearDown(self):
        clear_live_model_credit_costs()

    def test_builtin_credit_costs_match_flow_pricing(self):
        # Image & TTS models cost 0 credits
        self.assertEqual(
            estimate_model_credit_cost(
                "gemini-3.1-flash-image-square",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_image_generation=True,
            ),
            0,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "nano-banana-3",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_image_generation=True,
            ),
            0,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "gemini-tts",
                user_paygate_tier="PAYGATE_TIER_TWO",
            ),
            0,
        )
        # Omni 1.2 Flash 720p & 360p durations
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_t2v_4s",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            12,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_t2v_8s",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            24,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_t2v_15s",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            60,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_t2v_8s_360p",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            8,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_t2v_15s_360p",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            20,
        )
        # Veo 3.1 Lite tier-differentiated pricing
        self.assertEqual(
            estimate_model_credit_cost(
                "veo-3.1-lite-i2v-6s-landscape",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            5,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "veo-3.1-lite-i2v-6s-landscape",
                user_paygate_tier="PAYGATE_TIER_ONE",
                for_video_generation=True,
            ),
            10,
        )
        # 4K video upsampler costs 50; 1080p/360p cost 0
        self.assertEqual(
            estimate_model_credit_cost(
                "veo_3_1_upsampler_4k",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            50,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "veo_3_1_upsampler_1080p",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            0,
        )

    def test_htrjv_catalog_sync_populates_live_credit_costs(self):
        payload = [
            None,
            None,
            [],
            [],
            [
                [
                    "Omni 1.2 Flash",
                    [
                        [
                            "macaron_cookie_t2v_8s",
                            None,
                            None,
                            None,
                            [[1, [[None, 33]]], [2, [[None, 33]]], [3, [[None, 29]]]],
                        ],
                        ["macaron_cookie_t2v_4s", None, None, None, [[3, [[None, 12]]]]],
                        ["macaron_cookie_t2v_6s", None, None, None, [[3, [[None, 18]]]]],
                        ["macaron_cookie_t2v_10s", None, None, None, [[3, [[None, 30]]]]],
                        ["veo_3_1_t2v_lite", None, None, None, [[1, [[None, 10]]], [3, [[None, 5]]]]],
                    ],
                    None,
                    "macaron_cookie",
                ]
            ],
            [
                [
                    "Nano Banana",
                    [
                        ["BELUGA_THINKING_MED", None, None, None, [[1, [[None, 0]]], [3, [[None, 0]]]]],
                        ["BELUGA", None, None, None, [[1, [[None, 0]]], [3, [[None, 0]]]]],
                    ],
                    None,
                    "paper_volcano",
                ]
            ],
            None,
            [],
        ]
        parsed = parse_htrjv_payload(payload)
        self.assertEqual(parsed["key_costs"]["macaron_cookie_t2v_8s"][3], 29)
        self.assertEqual(parsed["key_costs"]["BELUGA_THINKING_MED"][3], 0)

        mgr = ModelCatalogSyncManager(model_config={})
        res = mgr.apply_live_catalog(payload)
        self.assertTrue(res["applied"])
        self.assertGreaterEqual(res["credit_cost_keys_count"], 5)
        # Live synced cost overrides built-in 24 -> 29 for Ultra
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_t2v_8s",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            29,
        )


class ProactiveCreditRoutingTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        clear_live_model_credit_costs()

    def _build_lb(self, tokens, *, refresh_credits=None):
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=tokens)
        tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
        tm.needs_at_refresh = MagicMock(return_value=False)
        if refresh_credits is not None:
            tm.refresh_credits = AsyncMock(side_effect=refresh_credits)
        lb = LoadBalancer(tm)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))
        return lb, tm

    async def test_hard_excludes_insufficient_credit_token_for_video_but_allows_image(self):
        t_depleted = _make_token(1, credits=10)
        t_rich = _make_token(2, credits=20000)
        lb, _ = self._build_lb([t_depleted, t_rich])

        # Omni 8s costs 24 credits -> token 1 (10 credits) must be excluded proactively
        for _ in range(5):
            selected = await lb.select_token(
                for_video_generation=True,
                model="macaron_cookie_t2v_8s",
            )
            self.assertIsNotNone(selected)
            self.assertEqual(selected.id, 2)

        # Eligible count for 24-credit video must be 1, while for 0-credit image it is 2
        self.assertEqual(
            await lb.count_eligible_tokens(
                for_video_generation=True, model="macaron_cookie_t2v_8s"
            ),
            1,
        )
        self.assertEqual(
            await lb.count_eligible_tokens(
                for_image_generation=True, model="nano-banana-3"
            ),
            2,
        )

        # Even at 0 credits, image generation still allows token 1!
        t_depleted.credits = 0
        selected_img = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            exclude_token_ids={2},
        )
        self.assertIsNotNone(selected_img)
        self.assertEqual(selected_img.id, 1)

    async def test_low_credit_token_is_deprioritized_in_default_and_polling_modes(self):
        t_low = _make_token(2, credits=717)
        t_rich1 = _make_token(1, credits=19589)
        t_rich3 = _make_token(3, credits=22326)
        lb, _ = self._build_lb([t_rich1, t_low, t_rich3])

        # Default mode: even with upload-cache affinity on t_low, rich accounts win
        picked_ids = set()
        for _ in range(6):
            sel = await lb.select_token(
                for_video_generation=True,
                model="macaron_cookie_t2v_8s",
                preferred_tiebreak_token_id=2,
            )
            self.assertIsNotNone(sel)
            picked_ids.add(sel.id)
        self.assertEqual(picked_ids, {1, 3})

        # Polling mode: also avoids low-credit token while rich accounts are healthy
        with patch.object(
            type(config),
            "call_logic_mode",
            new_callable=PropertyMock,
            return_value="polling",
        ):
            polling_ids = set()
            for _ in range(6):
                sel = await lb.select_token(
                    for_video_generation=True,
                    model="macaron_cookie_t2v_8s",
                )
                self.assertIsNotNone(sel)
                polling_ids.add(sel.id)
            self.assertEqual(polling_ids, {1, 3})

        # Last-resort fallback: if rich accounts are excluded/cooled, t_low (717 >= 24) still serves
        fallback = await lb.select_token(
            for_video_generation=True,
            model="macaron_cookie_t2v_8s",
            exclude_token_ids={1, 3},
        )
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback.id, 2)

        # For 0-credit images, t_low (717) is NOT deprioritized and participates normally
        img_ids = set()
        for _ in range(6):
            sel = await lb.select_token(
                for_image_generation=True,
                model="nano-banana-3",
            )
            self.assertIsNotNone(sel)
            img_ids.add(sel.id)
        self.assertIn(2, img_ids)

    async def test_reserve_floor_env_excludes_below_cost_plus_floor(self):
        t_border = _make_token(1, credits=60)
        t_rich = _make_token(2, credits=5000)
        lb, _ = self._build_lb([t_border, t_rich])
        with patch.dict(os.environ, {"FLOW2API_CREDIT_RESERVE_FLOOR": "50"}):
            # 24 + 50 = 74 > 60 -> token 1 excluded
            sel = await lb.select_token(
                for_video_generation=True,
                model="macaron_cookie_t2v_8s",
                exclude_token_ids={2},
            )
            self.assertIsNone(sel)

    async def test_pre_queue_fast_fail_and_recovery_eta_when_all_depleted(self):
        reset1 = datetime.now(timezone.utc) + timedelta(hours=10)
        reset2 = datetime.now(timezone.utc) + timedelta(hours=4)
        t1 = _make_token(1, credits=0, credits_reset_at=reset1)
        t2 = _make_token(2, credits=4, credits_reset_at=reset2)
        lb, _ = self._build_lb([t1, t2])

        msg, retry_after = await lb.check_pre_queue_fast_fail(
            for_video_generation=True, model="macaron_cookie_t2v_8s"
        )
        self.assertIsNotNone(msg)
        self.assertIn("剩余积分不足", msg)
        self.assertGreater(retry_after, 0)

        reason = await lb.get_unavailable_reason(
            for_video_generation=True, model="macaron_cookie_t2v_8s"
        )
        self.assertIsNotNone(reason)
        self.assertIn("剩余积分不足", reason)

        rem_sec, eta_iso = await lb.get_next_recovery_info(
            for_video_generation=True, model="macaron_cookie_t2v_8s"
        )
        self.assertIsNotNone(rem_sec)
        self.assertIsNotNone(eta_iso)
        # Earliest reset is ~4 hours (14400s)
        self.assertAlmostEqual(rem_sec, 4 * 3600, delta=120)

    async def test_post_reset_on_demand_refresh_auto_recovers_token(self):
        past_reset = datetime.now(timezone.utc) - timedelta(minutes=2)
        t1 = _make_token(1, credits=0, credits_reset_at=past_reset)

        async def _fake_refresh(tid: int):
            t1.credits = 25000
            t1.credits_reset_at = datetime.now(timezone.utc) + timedelta(days=30)
            return 25000

        lb, tm = self._build_lb([t1], refresh_credits=_fake_refresh)
        lb.mark_quota_cooldown(1, "video", seconds=36000, credits=0)

        # Pre-queue fast fail should allow through because reset_at already passed
        ff_msg, _ = await lb.check_pre_queue_fast_fail(
            for_video_generation=True, model="macaron_cookie_t2v_8s"
        )
        self.assertIsNone(ff_msg)

        # select_token triggers on-demand refresh, clears cooldown, and picks token 1
        selected = await lb.select_token(
            for_video_generation=True,
            model="macaron_cookie_t2v_8s",
            skip_quota_exhausted=True,
        )
        self.assertIsNotNone(selected)
        self.assertEqual(selected.id, 1)
        self.assertEqual(selected.credits, 25000)
        tm.refresh_credits.assert_awaited_once_with(1)
        self.assertFalse(lb._in_quota_cooldown(1, "video", 25000))


class CreditExhaustionFailoverAndRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_insufficient_credits_error_fails_over_and_aligns_cooldown_to_reset(self):
        future_reset = datetime.now(timezone.utc) + timedelta(days=10)
        t1 = _make_token(1, credits=2000, credits_reset_at=future_reset)
        t2 = _make_token(2, credits=20000, credits_reset_at=future_reset)

        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[t1, t2])
        tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
        tm.ensure_project_exists = AsyncMock(return_value="proj-1")
        tm.needs_at_refresh = MagicMock(return_value=False)
        tm.record_error = AsyncMock()
        tm.record_usage = AsyncMock()
        tm.record_success = AsyncMock()
        tm.refresh_credits = AsyncMock(return_value=0)
        tm.get_token = AsyncMock(
            return_value=_make_token(1, credits=0, credits_reset_at=future_reset)
        )
        tm.deduct_credits = AsyncMock(return_value=19995)

        lb = LoadBalancer(tm)
        lb._check_extension_route = AsyncMock(return_value=(True, ""))

        handler = GenerationHandler.__new__(GenerationHandler)
        handler.token_manager = tm
        handler.load_balancer = lb
        handler.flow_client = MagicMock()
        handler.flow_client.prefill_remote_browser_pool = AsyncMock()
        handler._log_request = AsyncMock(return_value=1)
        handler._update_request_log_progress = AsyncMock()

        attempted = []

        async def fake_video(token, *args, generation_result=None, **kwargs):
            attempted.append(token.id)
            if token.id == 1:
                raise RuntimeError(
                    "Flow frontend RPC rejected: rpc=eb1hJf, error=PUBLIC_ERROR_INSUFFICIENT_CREDITS"
                )
            handler._mark_generation_succeeded(generation_result)
            yield handler._create_completion_response("http://video", media_type="video")

        handler._handle_video_generation = fake_video

        with (
            patch("src.services.generation_handler.record_generation_result"),
            patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4),
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    "veo-3.1-lite-i2v-6s-landscape",
                    "prompt",
                    images=[b"frame"],
                )
            ]

        self.assertEqual(attempted, [1, 2])
        self.assertIn("http://video", chunks[-1])
        self.assertNotIn("error", json.loads(chunks[-1]))
        # Must NOT count as token fault/error
        tm.record_error.assert_not_awaited()
        # Cooldown aligned to ~10 days (credits_reset_at) instead of short 2h
        exp = lb._quota_cooldown.get((1, "video"))
        self.assertIsNotNone(exp)
        self.assertGreater(exp - time.monotonic(), 9 * 86400)
        # Optimistic credit deduction ran on token 2 (cost=5 for Ultra Veo Lite)
        tm.deduct_credits.assert_awaited_once_with(2, 5)
        self.assertEqual(t2.credits, 19995)

    async def test_db_deduct_credits_and_reset_recovery_callback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(
                db_path=str(Path(tmpdir) / "credits_routing.db"),
                pool_connections=False,
            )
            await db.init_db()
            past_reset = datetime.now(timezone.utc) - timedelta(minutes=1)
            tok_id = await db.add_token(
                Token(
                    st="frontend-test-1",
                    at="at-1",
                    email="id2@example.com",
                    is_active=True,
                    credits=30,
                    credits_reset_at=past_reset,
                    user_paygate_tier="PAYGATE_TIER_TWO",
                    google_cookies="SID=abc; __Secure-1PSID=xyz",
                    auto_refresh_enabled=True,
                    refresh_interval_minutes=15,
                    last_st_refresh_at=datetime.now(timezone.utc) - timedelta(minutes=2),
                )
            )

            # Atomic deduction clamps at 0
            after1 = await db.deduct_token_credits(tok_id, 24)
            self.assertEqual(after1, 6)
            after2 = await db.deduct_token_credits(tok_id, 24)
            self.assertEqual(after2, 0)

            # Wire TokenManager + LoadBalancer recovery callback
            fake_flow = MagicMock()
            fake_flow.get_credits = AsyncMock(
                return_value={
                    "credits": 25000,
                    "userPaygateTier": "PAYGATE_TIER_TWO",
                    "nextRefreshAt": int(
                        (datetime.now(timezone.utc) + timedelta(days=30)).timestamp()
                    ),
                }
            )
            tm = TokenManager(db, fake_flow)
            lb = LoadBalancer(tm)
            tm.register_credits_recovered_callback(lb.notify_credits_recovered)

            # Put token in both credit/video cooldown AND an unrelated image per-model cooldown
            lb.mark_quota_cooldown(tok_id, "video", seconds=86400, credits=0)
            lb.mark_quota_cooldown(
                tok_id, "image", seconds=7200, model="nano-banana-3"
            )
            await db.upsert_token_quota_cooldown(
                tok_id, "video", time.time() + 86400, credits=0
            )

            # run_protocol_refresh_once must trigger immediately because credits_reset_at <= now
            # even though last_st_refresh_at was only 2 minutes ago (< 15m interval)!
            refreshed_ids = []

            async def _spy_refresh(token, now):
                refreshed_ids.append(token.id)
                await tm.refresh_credits(token.id)

            tm._refresh_protocol_token = _spy_refresh
            tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
            await tm.run_protocol_refresh_once()
            # Give scheduled DB delete task a tick to flush
            await asyncio.sleep(0.05)

            self.assertEqual(refreshed_ids, [tok_id])
            # Scope-level video credit cooldown cleared automatically in memory & DB
            self.assertFalse(lb._in_quota_cooldown(tok_id, "video", 25000))
            persisted = await db.get_active_token_quota_cooldowns()
            self.assertFalse(
                any(
                    r["token_id"] == tok_id and r["scope_key"] == "video"
                    for r in persisted
                )
            )
            # Unrelated per-model daily image quota cooldown remains intact
            self.assertTrue(
                lb._in_quota_cooldown(tok_id, "image", 25000, model="nano-banana-3")
            )


if __name__ == "__main__":
    unittest.main()
