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


class VariablePricingAndDirectVideoToolsTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        clear_live_model_credit_costs()

    def _build_htrjv_variable_payload(self):
        slot25_edit = [
            [
                [[2, 3, 1], [None, 9]],
                [[3, 3, 1], [None, 9]],
                [[2, 4, 1], [None, 12]],
                [[3, 4, 1], [None, 12]],
                [[2, 8, 1], [None, 24]],
                [[3, 8, 1], [None, 24]],
                [[2, 15, 1], [None, 60]],
                [[3, 15, 1], [None, 60]],
                [[2, 4, 4], [None, 4]],
                [[3, 4, 4], [None, 4]],
                [[2, 8, 4], [None, 8]],
                [[3, 8, 4], [None, 8]],
                [[2, 15, 4], [None, 20]],
                [[3, 15, 4], [None, 20]],
            ]
        ]
        slot25_up1080 = [
            [
                [[2, 8, 2], [None, 0]],
                [[3, 8, 2], [None, 0]],
                [[2, 12, 2], [None, 2]],
                [[3, 12, 2], [None, 2]],
            ]
        ]
        slot25_up4k = [
            [
                [[3, 8, 3], [None, 50]],
                [[3, 12, 3], [None, 60]],
            ]
        ]
        return [
            None,
            None,
            [],
            [],
            [
                [
                    "Omni 1.2 Flash",
                    [
                        [
                            "macaron_cookie_edit",
                            None, None, None,
                            [[1, [None, []]], [2, [[None, 0]]], [3, [[None, 0]]]],
                            None, None, None, None, None, None, None, None, None,
                            None, None, None, None, None, None, None, None, None,
                            [[1]],
                            None,
                            slot25_edit,
                        ],
                        [
                            "macaron_cookie_edit_360p",
                            None, None, None,
                            [[1, [None, []]], [2, [[None, 0]]], [3, [[None, 0]]]],
                            None, None, None, None, None, None, None, None, None,
                            None, None, None, None, None, None, None, None, None,
                            [[4]],
                            None,
                            slot25_edit,
                        ],
                        [
                            "veo_3_1_upsampler_1080p",
                            None, None, None,
                            [[1, [None, []]], [2, [[None, 0]]], [3, [[None, 0]]]],
                            None, None, None, None, None, None, None, None, None,
                            None, None, None, None, None, None, None, None, None,
                            [[2]],
                            None,
                            slot25_up1080,
                        ],
                        [
                            "veo_3_1_upsampler_4k",
                            None, None, None,
                            [[3, [[None, 50]]]],
                            None, None, None, None, None, None, None, None, None,
                            None, None, None, None, None, None, None, None, None,
                            [[3]],
                            None,
                            slot25_up4k,
                        ],
                    ],
                ]
            ],
            [],
            [],
            [],
        ]

    async def test_htrjv_slot25_variable_costs_and_low_credit_protection_for_edit(self):
        # Built-in fallback before HTrJv sync: macaron_cookie_edit is NOT 0 credits
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_edit",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            24,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_edit",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
                duration_seconds=4.0,
            ),
            12,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_edit_360p",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
                duration_seconds=4.0,
            ),
            4,
        )

        # Parse live HTrJv payload where slot[4] is 0 and slot[25] has variable pricing
        parsed = parse_htrjv_payload(self._build_htrjv_variable_payload())
        self.assertEqual(parsed["key_costs"]["macaron_cookie_edit"], {2: 24, 3: 24})
        self.assertEqual(parsed["key_costs"]["macaron_cookie_edit_360p"], {2: 8, 3: 8})
        self.assertEqual(parsed["key_costs"]["veo_3_1_upsampler_1080p"], {2: 0, 3: 0})
        self.assertEqual(parsed["key_costs"]["veo_3_1_upsampler_4k"], {3: 50})

        update_live_model_credit_costs(
            parsed["key_costs"],
            duration_key_costs=parsed["duration_key_costs"],
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_edit",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
                duration_seconds=4.0,
            ),
            12,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "macaron_cookie_edit",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
                duration_seconds=15.0,
            ),
            60,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "veo_3_1_upsampler_1080p",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
            ),
            0,
        )
        self.assertEqual(
            estimate_model_credit_cost(
                "veo_3_1_upsampler_4k",
                user_paygate_tier="PAYGATE_TIER_TWO",
                for_video_generation=True,
                duration_seconds=12.0,
            ),
            60,
        )

        # LoadBalancer must deprioritize low-credit token (id=2, 647 credits) for macaron_cookie_edit
        low_tok = _make_token(2, credits=647)
        high_tok = _make_token(3, credits=22264)
        tm = SimpleNamespace(
            get_active_tokens=AsyncMock(return_value=[low_tok, high_tok]),
            needs_at_refresh=MagicMock(return_value=False),
            ensure_valid_token=AsyncMock(side_effect=lambda t: t),
            db=None,
        )
        lb = LoadBalancer(tm)
        with patch.object(
            type(config),
            "call_logic_mode",
            new_callable=PropertyMock,
            return_value="default",
        ):
            for _ in range(5):
                picked = await lb.select_token(
                    for_video_generation=True,
                    model="macaron_cookie_edit",
                    reserve=False,
                    enforce_concurrency_filter=False,
                    track_pending=False,
                )
                self.assertIsNotNone(picked)
                self.assertEqual(picked.id, 3)

    async def test_flow_edit_video_logs_deducts_credits_caches_refs_and_trims_memory(self):
        import base64
        from src.api import homelab_flow_tools_routes as flow_tools
        from src.api import routes as api_routes

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(
                db_path=str(Path(tmpdir) / "flow_tools_test.db"),
                pool_connections=False,
            )
            await db.init_db()
            tok_id = await db.add_token(
                Token(
                    st="st-edit-1",
                    at="at-edit-1",
                    email="edit1@example.com",
                    is_active=True,
                    credits=1000,
                    user_paygate_tier="PAYGATE_TIER_TWO",
                    google_cookies="SID=abc; __Secure-1PSID=xyz",
                )
            )
            token = await db.get_token(tok_id)
            tm = TokenManager(db, MagicMock())
            tm.ensure_valid_token = AsyncMock(return_value=token)
            tm.ensure_project_exists = AsyncMock(return_value="proj-edit-1")
            tm.persist_rotated_cookies = AsyncMock()

            lb = LoadBalancer(tm)
            lb.select_token = AsyncMock(return_value=token)

            flow_client = SimpleNamespace(
                clear_request_fingerprint=MagicMock(),
                get_updated_flow_cookies=MagicMock(side_effect=lambda c: c),
                upload_video=AsyncMock(
                    return_value={"mediaId": "vid-src-1", "durationSeconds": 4.0}
                ),
                upload_image=AsyncMock(return_value="ref-media-1"),
                generate_video_edit=AsyncMock(
                    return_value={
                        "direct_media": True,
                        "video_url": "https://flow-content.google/video/edited-1?sig=ok",
                        "media_id": "vid-edited-1",
                    }
                ),
                upsample_video=AsyncMock(
                    return_value={
                        "direct_media": True,
                        "video_url": "https://flow-content.google/video/up4k-1?sig=ok",
                        "media_id": "vid-up4k-1",
                    }
                ),
            )
            handler = GenerationHandler(
                flow_client=flow_client,
                token_manager=tm,
                load_balancer=lb,
                db=db,
                concurrency_manager=SimpleNamespace(),
                proxy_manager=None,
            )
            handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)

            raw_video = b"0" * 16
            raw_png = b"\x89PNG\r\n\x1a\n" + b"abcd"
            video_b64 = "data:video/mp4;base64," + base64.b64encode(raw_video).decode("ascii")
            img_b64 = "data:image/png;base64," + base64.b64encode(raw_png).decode("ascii")

            orig_handler = api_routes.generation_handler
            api_routes.set_generation_handler(handler)
            try:
                with patch.object(
                    flow_tools, "LARGE_BINARY_PAYLOAD_TRIM_THRESHOLD_BYTES", 8
                ), patch.object(
                    flow_tools, "maybe_trim_process_memory"
                ) as trim_mock:
                    # Two edits sharing the same reference image: second call must hit uploaded_image_cache!
                    req1 = api_routes.FlowVideoEditRequest(
                        prompt="cinematic rain",
                        video=video_b64,
                        images=[img_b64],
                        aspectRatio="16:9",
                        resolution="720p",
                    )
                    res1 = await api_routes.flow_edit_video(req1, api_key="k")
                    self.assertEqual(res1["mediaId"], "vid-edited-1")
                    self.assertIsNone(req1.video)
                    self.assertIsNone(req1.images)
                    trim_mock.assert_called_once()

                    req2 = api_routes.FlowVideoEditRequest(
                        prompt="sunset glow",
                        video=video_b64,
                        images=[img_b64],
                        aspectRatio="16:9",
                        resolution="720p",
                    )
                    res2 = await api_routes.flow_edit_video(req2, api_key="k")
                    self.assertEqual(res2["mediaId"], "vid-edited-1")

                    # Reference image uploaded ONCE across both calls (2nd hit uploaded_image_cache)
                    self.assertEqual(flow_client.upload_image.await_count, 1)

                    # Two 4s 720p edits => 2 * 12 = 24 credits deducted optimistically (1000 -> 976)
                    updated_tok = await db.get_token(tok_id)
                    self.assertEqual(updated_tok.credits, 976)

                    # 4K upsample deducts 50 credits (976 -> 926) and writes request_logs
                    up_req = api_routes.FlowVideoUpsampleRequest(
                        mediaId="vid-edited-1",
                        resolution="4k",
                        aspectRatio="16:9",
                    )
                    up_res = await api_routes.flow_upsample_video(up_req, api_key="k")
                    self.assertEqual(up_res["mediaId"], "vid-up4k-1")
                    updated_tok2 = await db.get_token(tok_id)
                    self.assertEqual(updated_tok2.credits, 926)

                    # Verify request_logs recorded both edit_video and upsample_video with model metadata
                    logs = await db.get_logs(limit=10)
                    ops = [row["operation"] for row in logs]
                    self.assertEqual(ops.count("edit_video"), 2)
                    self.assertEqual(ops.count("upsample_video"), 1)
                    self.assertTrue(all(row["status_code"] == 200 for row in logs))
                    edit_logs = [row for row in logs if row["operation"] == "edit_video"]
                    up_logs = [row for row in logs if row["operation"] == "upsample_video"]
                    self.assertTrue(
                        all(row["model_name"] == "macaron_cookie_edit" for row in edit_logs)
                    )
                    self.assertTrue(
                        all(row["quota_scope"] == "video:omni-1.2" for row in edit_logs)
                    )
                    self.assertEqual(up_logs[0]["model_name"], "veo_3_1_upsampler_4k")
                    self.assertEqual(up_logs[0]["quota_scope"], "video:veo-quality")
            finally:
                api_routes.set_generation_handler(orig_handler)

    async def test_flow_edit_video_upload_cache_project_and_inflight_affinity_across_round_robin_projects(self):
        import base64
        import hashlib
        from src.api import routes as api_routes
        from src.services import generation_handler as gh_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(
                db_path=str(Path(tmpdir) / "flow_edit_affinity_test.db"),
                pool_connections=False,
            )
            await db.init_db()
            tok_id = await db.add_token(
                Token(
                    st="st-aff-1",
                    at="at-aff-1",
                    email="aff1@example.com",
                    is_active=True,
                    credits=20000,
                    user_paygate_tier="PAYGATE_TIER_TWO",
                    google_cookies="SID=abc; __Secure-1PSID=xyz",
                )
            )
            token = await db.get_token(tok_id)
            tm = TokenManager(db, MagicMock())
            tm.ensure_valid_token = AsyncMock(return_value=token)
            # Simulate a 4-project round-robin pool (P1 -> P2 -> P3 -> P4)
            rr_projects = ["proj-rr-1", "proj-rr-2", "proj-rr-3", "proj-rr-4"]
            rr_idx = {"i": 0}

            async def _rr_project(_tid):
                pid = rr_projects[rr_idx["i"] % len(rr_projects)]
                rr_idx["i"] += 1
                return pid

            tm.ensure_project_exists = AsyncMock(side_effect=_rr_project)
            tm.persist_rotated_cookies = AsyncMock()

            lb = LoadBalancer(tm)
            lb.select_token = AsyncMock(wraps=lb.select_token)
            used_projects: list[str] = []

            async def _upload_video(*args, **kwargs):
                used_projects.append(kwargs.get("project_id"))
                return {"mediaId": f"vid-src-{len(used_projects)}", "durationSeconds": 4.0}

            flow_client = SimpleNamespace(
                clear_request_fingerprint=MagicMock(),
                get_updated_flow_cookies=MagicMock(side_effect=lambda c: c),
                upload_video=AsyncMock(side_effect=_upload_video),
                upload_image=AsyncMock(side_effect=["ref-m-1", "ref-m-2", "ref-m-3"]),
                generate_video_edit=AsyncMock(
                    return_value={
                        "direct_media": True,
                        "video_url": "https://flow-content.google/video/aff-out?sig=ok",
                        "media_id": "vid-aff-out",
                    }
                ),
            )
            handler = GenerationHandler(
                flow_client=flow_client,
                token_manager=tm,
                load_balancer=lb,
                db=db,
                concurrency_manager=SimpleNamespace(),
                proxy_manager=None,
            )
            handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)

            raw_video = b"1" * 16
            raw_png_a = b"\x89PNG\r\n\x1a\n" + b"unique-aff-a"
            raw_png_b = b"\x89PNG\r\n\x1a\n" + b"unique-aff-b"
            video_b64 = "data:video/mp4;base64," + base64.b64encode(raw_video).decode("ascii")
            img_a_b64 = "data:image/png;base64," + base64.b64encode(raw_png_a).decode("ascii")
            img_b_b64 = "data:image/png;base64," + base64.b64encode(raw_png_b).decode("ascii")

            orig_handler = api_routes.generation_handler
            api_routes.set_generation_handler(handler)
            gh_mod.evict_uploaded_image_cache_for_token(tok_id)
            try:
                with patch.object(
                    type(config),
                    "call_logic_mode",
                    new_callable=PropertyMock,
                    return_value="default",
                ):
                    await api_routes.flow_edit_video(
                        api_routes.FlowVideoEditRequest(
                            prompt="shot 1",
                            video=video_b64,
                            images=[img_a_b64, img_b_b64],
                            aspectRatio="16:9",
                            resolution="720p",
                        ),
                        api_key="k",
                    )
                    # Second call with same reference images must reuse proj-rr-1 via affinity
                    # instead of round-robining to proj-rr-2, yielding 100% upload cache hits!
                    await api_routes.flow_edit_video(
                        api_routes.FlowVideoEditRequest(
                            prompt="shot 2",
                            video=video_b64,
                            images=[img_a_b64, img_b_b64],
                            aspectRatio="16:9",
                            resolution="720p",
                        ),
                        api_key="k",
                    )

                self.assertEqual(used_projects, ["proj-rr-1", "proj-rr-1"])
                self.assertEqual(flow_client.upload_image.await_count, 2)
                # Pending video slot must be cleanly released back to 0
                self.assertEqual(lb._video_pending.get(tok_id, 0), 0)

                # Also verify active _UPLOADED_IMAGE_INFLIGHT provides token + project affinity
                sha_inflight = hashlib.sha256(b"inflight-brand-new-ref").hexdigest()
                loop = asyncio.get_running_loop()
                fut = loop.create_future()
                inflight_key = (tok_id, "proj-inflight-7", sha_inflight)
                gh_mod._UPLOADED_IMAGE_INFLIGHT[inflight_key] = fut
                try:
                    self.assertEqual(
                        GenerationHandler._find_upload_cache_affinity_token_id([sha_inflight]),
                        tok_id,
                    )
                    self.assertEqual(
                        GenerationHandler._find_upload_cache_affinity_project_id(
                            tok_id, [sha_inflight]
                        ),
                        "proj-inflight-7",
                    )
                finally:
                    gh_mod._UPLOADED_IMAGE_INFLIGHT.pop(inflight_key, None)
                    fut.cancel()
            finally:
                gh_mod.evict_uploaded_image_cache_for_token(tok_id)
                api_routes.set_generation_handler(orig_handler)

    async def test_flow_edit_video_marks_quota_cooldown_and_fails_over_on_credit_exhaustion(self):
        import base64
        from src.api import routes as api_routes

        tok_low = _make_token(2, credits=5)
        tok_low.at = "at-2"
        tok_high = _make_token(3, credits=20000)
        tok_high.at = "at-3"

        async def _select_token(**kwargs):
            excluded = kwargs.get("exclude_token_ids") or set()
            for t in (tok_low, tok_high):
                if t.id not in excluded:
                    return t
            return None

        tm = SimpleNamespace(
            ensure_valid_token=AsyncMock(side_effect=lambda t: t),
            ensure_project_exists=AsyncMock(side_effect=lambda tid: f"proj-{tid}"),
            persist_rotated_cookies=AsyncMock(),
            deduct_credits=AsyncMock(return_value=19988),
        )
        lb = LoadBalancer(tm)
        lb.select_token = AsyncMock(side_effect=_select_token)
        lb.mark_quota_cooldown = MagicMock(wraps=lb.mark_quota_cooldown)

        async def _gen_edit(*args, **kwargs):
            if kwargs.get("token_id") == 2:
                raise RuntimeError(
                    "Flow frontend RPC rejected: rpc=jIps6, error=PUBLIC_ERROR_INSUFFICIENT_CREDITS"
                )
            return {"operations": [{"name": "op-3"}]}

        handler = SimpleNamespace(
            generation_queue=None,
            load_balancer=lb,
            token_manager=tm,
            db=None,
            _refresh_token_credits=AsyncMock(return_value=0),
            flow_client=SimpleNamespace(
                clear_request_fingerprint=MagicMock(),
                upload_video=AsyncMock(
                    side_effect=[
                        {"mediaId": "up-2", "durationSeconds": 4.0},
                        {"mediaId": "up-3", "durationSeconds": 4.0},
                    ]
                ),
                generate_video_edit=AsyncMock(side_effect=_gen_edit),
            ),
            poll_video_operation_result=AsyncMock(
                return_value={
                    "media_id": "edited-3",
                    "video_url": "https://flow-content.google/video/edited-3?sig=ok",
                }
            ),
        )
        video_b64 = "data:video/mp4;base64," + base64.b64encode(b"fake-mp4").decode("ascii")
        orig_handler = api_routes.generation_handler
        api_routes.set_generation_handler(handler)
        try:
            res = await api_routes.flow_edit_video(
                api_routes.FlowVideoEditRequest(
                    prompt="cyberpunk neon",
                    video=video_b64,
                    aspectRatio="16:9",
                    resolution="720p",
                ),
                api_key="k",
            )
            self.assertEqual(res["mediaId"], "edited-3")
            # Token 2 must be placed in quota cooldown with refreshed credits=0
            lb.mark_quota_cooldown.assert_called_once_with(
                2, "video", credits=0, model=None
            )
            self.assertTrue(lb._in_quota_cooldown(2, "video", 0))
            # Token 3 gets optimistic 12-credit deduction (4s 720p edit)
            tm.deduct_credits.assert_awaited_once_with(3, 12)
        finally:
            api_routes.set_generation_handler(orig_handler)

    async def test_direct_flow_tools_record_quota_telemetry_upload_cache_and_generation_metrics(self):
        import base64
        from src.api import homelab_flow_tools_routes as flow_tools
        from src.api import routes as api_routes
        from src.core.monitoring import (
            GENERATION_REQUESTS_TOTAL,
            get_runtime_perf_summary,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(
                db_path=str(Path(tmpdir) / "flow_direct_telemetry_test.db"),
                pool_connections=False,
            )
            await db.init_db()
            tok_id = await db.add_token(
                Token(
                    st="st-tel-1",
                    at="at-tel-1",
                    email="tel1@example.com",
                    is_active=True,
                    credits=2000,
                    user_paygate_tier="PAYGATE_TIER_TWO",
                    google_cookies="SID=abc; __Secure-1PSID=xyz",
                )
            )
            token = await db.get_token(tok_id)
            tm = TokenManager(db, MagicMock())
            tm.ensure_valid_token = AsyncMock(return_value=token)
            tm.ensure_project_exists = AsyncMock(return_value="proj-tel-1")
            tm.persist_rotated_cookies = AsyncMock()

            lb = LoadBalancer(tm)
            lb.select_token = AsyncMock(return_value=token)

            flow_client = SimpleNamespace(
                clear_request_fingerprint=MagicMock(),
                get_updated_flow_cookies=MagicMock(side_effect=lambda c: c),
                upload_video=AsyncMock(
                    return_value={"mediaId": "vid-src-tel", "durationSeconds": 4.0}
                ),
                upload_image=AsyncMock(return_value="ref-media-tel"),
                generate_video_edit=AsyncMock(
                    return_value={
                        "direct_media": True,
                        "video_url": "https://flow-content.google/video/edited-tel?sig=ok",
                        "media_id": "vid-edited-tel",
                    }
                ),
                upsample_video=AsyncMock(
                    return_value={
                        "direct_media": True,
                        "video_url": "https://flow-content.google/video/up4k-tel?sig=ok",
                        "media_id": "vid-up4k-tel",
                    }
                ),
            )
            handler = GenerationHandler(
                flow_client=flow_client,
                token_manager=tm,
                load_balancer=lb,
                db=db,
                concurrency_manager=SimpleNamespace(),
                proxy_manager=None,
            )
            handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)

            raw_video = b"1" * 16
            raw_png = b"\x89PNG\r\n\x1a\n" + b"tel-img"
            video_b64 = "data:video/mp4;base64," + base64.b64encode(raw_video).decode("ascii")
            img_b64 = "data:image/png;base64," + base64.b64encode(raw_png).decode("ascii")

            before_perf = get_runtime_perf_summary()
            before_vid_ok = GENERATION_REQUESTS_TOTAL.labels(
                generation_type="video", result="success"
            )._value.get()
            before_img_ok = GENERATION_REQUESTS_TOTAL.labels(
                generation_type="image", result="success"
            )._value.get()

            orig_handler = api_routes.generation_handler
            api_routes.set_generation_handler(handler)
            try:
                # 1st edit_video -> upload cache miss; 2nd edit_video -> upload cache hit
                for prompt_text in ("first pass", "second pass"):
                    await api_routes.flow_edit_video(
                        api_routes.FlowVideoEditRequest(
                            prompt=prompt_text,
                            video=video_b64,
                            images=[img_b64],
                            aspectRatio="16:9",
                            resolution="720p",
                        ),
                        api_key="k",
                    )

                # 4K upsample_video
                await api_routes.flow_upsample_video(
                    api_routes.FlowVideoUpsampleRequest(
                        mediaId="vid-edited-tel",
                        resolution="4k",
                        aspectRatio="16:9",
                    ),
                    api_key="k",
                )

                # Image tool via _execute_flow_image_tool_with_retry
                await flow_tools._execute_flow_image_tool_with_retry(
                    operation="segment_image",
                    model_for_tier="gemini-flow-segments",
                    media_id="img-src-tel",
                    request_summary={"mediaId": "img-src-tel"},
                    execute_fn=AsyncMock(return_value={"segments": []}),
                )

                after_perf = get_runtime_perf_summary()
                self.assertGreaterEqual(
                    after_perf["upload_cache_misses"] - before_perf["upload_cache_misses"],
                    1,
                )
                self.assertGreaterEqual(
                    after_perf["upload_cache_hits"] - before_perf["upload_cache_hits"],
                    1,
                )
                after_vid_ok = GENERATION_REQUESTS_TOTAL.labels(
                    generation_type="video", result="success"
                )._value.get()
                after_img_ok = GENERATION_REQUESTS_TOTAL.labels(
                    generation_type="image", result="success"
                )._value.get()
                self.assertEqual(after_vid_ok - before_vid_ok, 3.0)
                self.assertEqual(after_img_ok - before_img_ok, 1.0)

                summary = await db.get_quota_telemetry_summary()
                by_family = {
                    (row["token_id"], row["model_family"]): row
                    for row in summary["per_account_models"]
                }
                self.assertEqual(by_family[(tok_id, "omni-1.2")]["last_1h_ok"], 2)
                self.assertEqual(by_family[(tok_id, "veo-quality")]["last_1h_ok"], 1)
                self.assertEqual(by_family[(tok_id, "flow-segments")]["last_1h_ok"], 1)

                logs = await db.get_logs(limit=10)
                seg_logs = [row for row in logs if row["operation"] == "segment_image"]
                self.assertEqual(len(seg_logs), 1)
                self.assertEqual(seg_logs[0]["model_name"], "gemini-flow-segments")
                self.assertEqual(seg_logs[0]["quota_scope"], "image:flow-segments")
            finally:
                api_routes.set_generation_handler(orig_handler)

    async def test_direct_flow_soft_throttle_failover_and_quota_event_telemetry(self):
        import base64
        from src.api import homelab_flow_tools_routes as flow_tools
        from src.api import routes as api_routes

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(
                db_path=str(Path(tmpdir) / "flow_direct_events_test.db"),
                pool_connections=False,
            )
            await db.init_db()
            t1_id = await db.add_token(
                Token(
                    st="st-ev-1",
                    at="at-ev-1",
                    email="ev1@example.com",
                    is_active=True,
                    credits=1000,
                    user_paygate_tier="PAYGATE_TIER_TWO",
                )
            )
            t2_id = await db.add_token(
                Token(
                    st="st-ev-2",
                    at="at-ev-2",
                    email="ev2@example.com",
                    is_active=True,
                    credits=1000,
                    user_paygate_tier="PAYGATE_TIER_TWO",
                )
            )
            tok1 = await db.get_token(t1_id)
            tok2 = await db.get_token(t2_id)
            tm = TokenManager(db, MagicMock())
            tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
            tm.ensure_project_exists = AsyncMock(return_value="proj-ev")
            tm.persist_rotated_cookies = AsyncMock()
            lb = LoadBalancer(tm)

            async def _gen_edit(*args, **kwargs):
                if kwargs.get("token_id") == t1_id:
                    raise RuntimeError(
                        "Flow frontend RPC rejected: rpc=jIps6, error=PUBLIC_ERROR_USER_REQUESTS_THROTTLED"
                    )
                return {
                    "direct_media": True,
                    "video_url": "https://flow-content.google/video/ev-ok?sig=ok",
                    "media_id": "vid-ev-ok",
                }

            flow_client = SimpleNamespace(
                clear_request_fingerprint=MagicMock(),
                get_updated_flow_cookies=MagicMock(side_effect=lambda c: c),
                upload_video=AsyncMock(
                    side_effect=[
                        {"mediaId": "up-ev-1", "durationSeconds": 4.0},
                        {"mediaId": "up-ev-2", "durationSeconds": 4.0},
                    ]
                ),
                generate_video_edit=AsyncMock(side_effect=_gen_edit),
            )
            handler = GenerationHandler(
                flow_client=flow_client,
                token_manager=tm,
                load_balancer=lb,
                db=db,
                concurrency_manager=SimpleNamespace(),
                proxy_manager=None,
            )
            handler._refresh_token_credentials_snapshot = AsyncMock(return_value=True)

            # Force select_token to return tok1 first, then tok2 when tok1 is excluded
            async def _select_tok(**kwargs):
                excluded = set(kwargs.get("exclude_token_ids") or ())
                return tok2 if t1_id in excluded else tok1

            lb.select_token = AsyncMock(side_effect=_select_tok)
            video_b64 = "data:video/mp4;base64," + base64.b64encode(b"fake-mp4").decode("ascii")

            orig_handler = api_routes.generation_handler
            api_routes.set_generation_handler(handler)
            try:
                res = await api_routes.flow_edit_video(
                    api_routes.FlowVideoEditRequest(
                        prompt="neon skyline",
                        video=video_b64,
                        aspectRatio="16:9",
                        resolution="720p",
                    ),
                    api_key="k",
                )
                self.assertEqual(res["mediaId"], "vid-ev-ok")
                # tok1 should have a soft_throttle event and pacing gear downshift
                self.assertGreater(lb._pacing_gear.get(t1_id, 0), 0)

                # Also verify daily quota -> recovery event telemetry via _finalize_direct_flow_call
                await flow_tools._finalize_direct_flow_call(
                    handler,
                    tok1,
                    is_video=True,
                    model="macaron_cookie_edit",
                    exc=RuntimeError("PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"),
                )
                await flow_tools._finalize_direct_flow_call(
                    handler,
                    tok1,
                    is_video=True,
                    model="macaron_cookie_edit",
                    exc=None,
                )

                summary = await db.get_quota_telemetry_summary()
                event_types = [ev["event_type"] for ev in summary["recent_events"]]
                self.assertIn("soft_throttle", event_types)
                self.assertIn("per_model_daily_quota", event_types)
                self.assertIn("recovered", event_types)
            finally:
                api_routes.set_generation_handler(orig_handler)


if __name__ == "__main__":
    unittest.main()
