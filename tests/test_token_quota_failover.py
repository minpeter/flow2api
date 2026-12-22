import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from src.core.config import config
from src.services.flow_client import FlowClient

from src.services.generation_handler import (
    _VIDEO_MEDIA_ORIGINS,
    MAX_RISK_FAILOVER_ATTEMPTS,
    MAX_TOKEN_FAILOVER_ATTEMPTS,
    GenerationHandler,
)
from src.services.load_balancer import (
    QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS,
    QUOTA_PROBE_INTERVAL_SECONDS,
    RISK_COOLDOWN_MAX_SECONDS,
    RISK_COOLDOWN_SECONDS,
    LoadBalancer,
)
from src.core.database import Database
from src.core.models import Token
from src.services.token_manager import TokenManager


MODEL = "veo-3.1-lite-i2v-6s-landscape"
QUOTA_ERROR = "Flow frontend RPC rejected: rpc=eb1hJf, error=PUBLIC_ERROR_USER_QUOTA_REACHED"
UNUSUAL_ERROR = "Flow frontend RPC rejected: rpc=eb1hJf, error=PUBLIC_ERROR_UNUSUAL_ACTIVITY"


def _token(token_id):
    return SimpleNamespace(
        id=token_id,
        email=f"user{token_id}@example.com",
        user_paygate_tier="PAYGATE_TIER_TWO",
        image_enabled=True,
        video_enabled=True,
        credits=100,
        image_concurrency=-1,
        video_concurrency=-1,
    )


def _build_handler(tokens, quota_token_ids, error=QUOTA_ERROR, errors_by_token=None):
    token_manager = MagicMock()
    token_manager.get_active_tokens = AsyncMock(return_value=tokens)
    token_manager.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
    token_manager.ensure_project_exists = AsyncMock(return_value="project-1")
    token_manager.needs_at_refresh = MagicMock(return_value=False)
    token_manager.record_error = AsyncMock()
    token_manager.record_usage = AsyncMock()
    token_manager.record_success = AsyncMock()
    token_manager.refresh_credits = AsyncMock(return_value=10)

    load_balancer = LoadBalancer(token_manager)
    load_balancer._check_extension_route = AsyncMock(return_value=(True, ""))

    handler = GenerationHandler.__new__(GenerationHandler)
    handler.token_manager = token_manager
    handler.load_balancer = load_balancer
    handler.flow_client = MagicMock()
    handler.flow_client.prefill_remote_browser_pool = AsyncMock()
    handler._log_request = AsyncMock(return_value=1)
    handler._update_request_log_progress = AsyncMock()

    attempted = []

    async def fake_video(token, *args, generation_result=None, **kwargs):
        attempted.append(token.id)
        if errors_by_token and token.id in errors_by_token:
            raise Exception(errors_by_token[token.id])
        if token.id in quota_token_ids:
            raise error() if callable(error) else Exception(error)
        handler._mark_generation_succeeded(generation_result)
        yield handler._create_completion_response("http://video", media_type="video")

    handler._handle_video_generation = fake_video
    return handler, attempted


async def _collect(handler):
    with patch("src.services.generation_handler.record_generation_result"):
        return [
            chunk
            async for chunk in handler.handle_generation(
                MODEL, "prompt", images=[b"fake-i2v-frame"]
            )
        ]


class TokenQuotaFailoverTests(unittest.IsolatedAsyncioTestCase):
    async def test_project_owner_is_required_even_on_quota_error(self):
        handler, attempted = _build_handler([_token(1), _token(2)], {2})
        manager = handler.token_manager
        manager.find_generation_project = AsyncMock(
            return_value=SimpleNamespace(project_id="campaign", token_id=2)
        )
        manager.resolve_or_create_project = AsyncMock(return_value=("campaign", "Brand", False))
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [chunk async for chunk in handler.handle_generation(
                MODEL, "prompt", images=[b"fake-i2v-frame"], project_name_override="Brand"
            )]
        self.assertEqual(attempted, [2])
        self.assertIn("PUBLIC_ERROR_USER_QUOTA_REACHED", chunks[-1])
        manager.resolve_or_create_project.assert_awaited_once_with(
            2, project_id="campaign", project_name="Brand"
        )

    async def test_unavailable_project_owner_blocks_other_accounts(self):
        handler, attempted = _build_handler([_token(1)], set())
        handler.token_manager.find_generation_project = AsyncMock(
            return_value=SimpleNamespace(project_id="campaign", token_id=2)
        )
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [chunk async for chunk in handler.handle_generation(
                "gemini-3.1-flash-image", "prompt", project_id_override="campaign"
            )]
        self.assertEqual(json.loads(chunks[-1])["error"]["status_code"], 503)
        handler.token_manager.ensure_valid_token.assert_not_awaited()
        self.assertEqual(attempted, [])

    async def test_extend_conflict_rejected_before_project_mutation(self):
        model = "omni-1.2-flash-extend"
        handler, attempted = _build_handler([_token(1), _token(2)], set())
        manager = handler.token_manager
        manager.resolve_or_create_project = AsyncMock()
        handler.db = SimpleNamespace(get_video_media_origin=AsyncMock(return_value=(1, "original")))
        with patch.dict(_VIDEO_MEDIA_ORIGINS, clear=True):
            for project_id, owner in (("other", 1), ("original", 2)):
                manager.find_generation_project = AsyncMock(
                    return_value=SimpleNamespace(project_id=project_id, token_id=owner)
                )
                chunks = [chunk async for chunk in handler.handle_generation(
                    model, "prompt", video_media_id="clip", project_id_override=project_id
                )]
                self.assertEqual(json.loads(chunks[-1])["error"]["status_code"], 400)
        manager.get_active_tokens.assert_not_awaited()
        manager.resolve_or_create_project.assert_not_awaited()
        self.assertEqual(attempted, [])

    async def test_switches_to_another_token_on_quota_error(self):
        handler, attempted = _build_handler([_token(1), _token(2)], {1})

        # 固定随机打散顺序，让 token 1 先被选中
        with patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4):
            chunks = await _collect(handler)

        self.assertEqual(attempted, [1, 2])
        self.assertIn("http://video", chunks[-1])
        self.assertNotIn("error", json.loads(chunks[-1]))
        # quota errors must not push the account toward auto-disable
        handler.token_manager.record_error.assert_not_awaited()
        self.assertTrue(handler.load_balancer._in_quota_cooldown(1, "video"))
        self.assertFalse(handler.load_balancer._in_quota_cooldown(2, "video"))

    async def test_gives_up_after_max_attempts(self):
        tokens = [_token(i) for i in range(1, MAX_TOKEN_FAILOVER_ATTEMPTS + 3)]
        handler, attempted = _build_handler(tokens, {t.id for t in tokens})

        chunks = await _collect(handler)

        self.assertEqual(len(attempted), MAX_TOKEN_FAILOVER_ATTEMPTS)
        self.assertEqual(len(set(attempted)), MAX_TOKEN_FAILOVER_ATTEMPTS)
        error = json.loads(chunks[-1])["error"]
        self.assertIn("PUBLIC_ERROR_USER_QUOTA_REACHED", error["message"])
        self.assertIn(f"已尝试 {MAX_TOKEN_FAILOVER_ATTEMPTS} 个账号均失败", error["message"])
        self.assertEqual(error["status_code"], 429)
        self.assertEqual(error["retry_after"], 30)
        self.assertEqual(handler._log_request.await_args.args[4], 429)
        # 最后一个失败账号也要记录在性能追踪里
        perf = handler._log_request.await_args.args[3]["performance"]
        self.assertEqual(len(perf["token_failovers"]), MAX_TOKEN_FAILOVER_ATTEMPTS)

    async def test_quota_error_records_refreshed_credits(self):
        handler, _ = _build_handler([_token(1), _token(2)], {1})

        with patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4):
            await _collect(handler)

        handler.token_manager.refresh_credits.assert_awaited_once_with(
            1, raise_on_error=True
        )
        lb = handler.load_balancer
        self.assertTrue(lb._in_quota_cooldown(1, "video", 10))
        # 余额回升（充值/额度刷新）后提前解除冷却
        self.assertFalse(lb._in_quota_cooldown(1, "video", 500))

    async def test_reports_quota_error_when_no_token_left(self):
        handler, attempted = _build_handler([_token(1), _token(2)], {1, 2})

        chunks = await _collect(handler)

        self.assertEqual(sorted(attempted), [1, 2])
        error = json.loads(chunks[-1])["error"]
        self.assertIn("PUBLIC_ERROR_USER_QUOTA_REACHED", error["message"])
        self.assertIn("已尝试 2 个账号", error["message"])

    async def test_cooled_down_token_is_tried_last(self):
        handler, attempted = _build_handler([_token(1), _token(2)], set())
        handler.load_balancer.mark_quota_cooldown(1, "video")

        with patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4):
            await _collect(handler)

        self.assertEqual(attempted, [2])


class TokenUnusualActivityFailoverTests(unittest.IsolatedAsyncioTestCase):
    async def test_switches_to_another_token_on_unusual_activity(self):
        handler, attempted = _build_handler([_token(1), _token(2)], {1}, UNUSUAL_ERROR)

        with patch("src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4):
            chunks = await _collect(handler)

        self.assertEqual(attempted, [1, 2])
        self.assertNotIn("error", json.loads(chunks[-1]))
        handler.token_manager.record_error.assert_not_awaited()
        # 风控冷却较短，且同样让该 token 排到后面
        self.assertTrue(handler.load_balancer._in_quota_cooldown(1, "video"))

    async def test_risk_cooldown_does_not_shorten_quota_cooldown(self):
        handler, _ = _build_handler([_token(1)], set())
        lb = handler.load_balancer
        lb.mark_quota_cooldown(1, "video")
        quota_expiry = lb._quota_cooldown[(1, "video")]
        lb.mark_risk_cooldown(1, "video")
        self.assertEqual(lb._quota_cooldown[(1, "video")], quota_expiry)

    async def test_risk_failures_have_their_own_budget(self):
        tokens = [_token(i) for i in range(1, 7)]
        handler, attempted = _build_handler(
            tokens, set(), errors_by_token={t.id: UNUSUAL_ERROR for t in tokens}
        )

        chunks = await _collect(handler)

        self.assertEqual(len(attempted), MAX_RISK_FAILOVER_ATTEMPTS)
        error = json.loads(chunks[-1])["error"]["message"]
        self.assertIn("PUBLIC_ERROR_UNUSUAL_ACTIVITY", error)
        self.assertIn("触发风控", error)

    async def test_quota_failures_do_not_use_risk_budget(self):
        # 复现线上请求：两个账号风控、一个账号额度不足，第四个账号可用
        errors = {7: UNUSUAL_ERROR, 9: UNUSUAL_ERROR, 1: QUOTA_ERROR}
        tokens = [_token(i) for i in (7, 9, 1, 5)]
        handler, attempted = _build_handler(tokens, set(), errors_by_token=errors)

        # 固定打散顺序为 7 -> 9 -> 1 -> 5（每轮只对未排除的候选取随机数）
        order = [0.1, 0.2, 0.3, 0.9, 0.2, 0.3, 0.9, 0.3, 0.9, 0.9]
        with patch("src.services.load_balancer.random.random", side_effect=order):
            chunks = await _collect(handler)

        self.assertEqual(attempted, [7, 9, 1, 5])
        self.assertNotIn("error", json.loads(chunks[-1]))

    async def test_failure_summary_lists_each_account(self):
        errors = {7: UNUSUAL_ERROR, 1: QUOTA_ERROR}
        handler, _ = _build_handler(
            [_token(7), _token(1)], set(), errors_by_token=errors
        )

        chunks = await _collect(handler)

        error = json.loads(chunks[-1])["error"]["message"]
        self.assertIn("已尝试 2 个账号均失败", error)
        self.assertIn("#7 触发风控", error)
        self.assertIn("#1 配额耗尽", error)

    async def test_risk_cooldown_escalates_and_resets_on_success(self):
        handler, _ = _build_handler([_token(1)], set())
        lb = handler.load_balancer
        durations = [lb.mark_risk_cooldown(1, "video") for _ in range(5)]
        self.assertEqual(durations[0], RISK_COOLDOWN_SECONDS)
        self.assertGreater(durations[1], durations[0])
        self.assertEqual(durations[-1], RISK_COOLDOWN_MAX_SECONDS)

        lb.clear_quota_cooldown(1, "video")
        self.assertFalse(lb._in_quota_cooldown(1, "video"))
        self.assertEqual(lb.mark_risk_cooldown(1, "video"), RISK_COOLDOWN_SECONDS)

    async def test_uncertain_submission_is_not_failed_over(self):
        def uncertain():
            error = Exception(UNUSUAL_ERROR)
            error.submission_uncertain = True
            return error

        handler, attempted = _build_handler([_token(1), _token(2)], {1, 2}, uncertain)

        chunks = await _collect(handler)

        self.assertEqual(len(attempted), 1)
        self.assertIn("PUBLIC_ERROR_UNUSUAL_ACTIVITY", json.loads(chunks[-1])["error"]["message"])


class TokenFailoverIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_next_account_prepares_project_without_previous_fingerprint(self):
        for error in (QUOTA_ERROR, UNUSUAL_ERROR):
            with self.subTest(error=error):
                handler, attempted = _build_handler(
                    [_token(1), _token(2)], {1}, error
                )
                flow_client = FlowClient(proxy_manager=None)
                flow_client.prefill_remote_browser_pool = AsyncMock()
                handler.flow_client = flow_client
                project_fingerprints = {}

                async def prepare_project(token_id):
                    project_fingerprints[token_id] = (
                        flow_client.get_request_fingerprint()
                    )
                    return f"project-{token_id}"

                generate_video = handler._handle_video_generation

                async def video_with_fingerprint(token, *args, **kwargs):
                    flow_client._set_request_fingerprint(
                        {
                            "session_cookies": {"OSID": f"session-{token.id}"},
                            "proxy_url": f"http://proxy-{token.id}:8080",
                        }
                    )
                    async for chunk in generate_video(token, *args, **kwargs):
                        yield chunk

                handler.token_manager.ensure_project_exists = AsyncMock(
                    side_effect=prepare_project
                )
                handler._handle_video_generation = video_with_fingerprint
                with patch(
                    "src.services.load_balancer.random.random",
                    side_effect=[0.1, 0.9] * 4,
                ):
                    chunks = await _collect(handler)

                self.assertEqual(attempted, [1, 2])
                self.assertNotIn("error", json.loads(chunks[-1]))
                self.assertEqual(project_fingerprints, {1: None, 2: None})


class TokenCreditRefreshTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.token = _token(1)
        self.token.at = "unused"
        self.token.google_cookies = ""
        self.manager = TokenManager.__new__(TokenManager)
        self.manager.db = MagicMock()
        self.manager.db.get_token = AsyncMock(return_value=self.token)
        self.manager.db.update_token_if_cookie_matches = AsyncMock(return_value=True)
        self.manager.ensure_valid_token = AsyncMock(return_value=self.token)
        self.manager.flow_client = MagicMock()
        self.manager.flow_client.get_credits = AsyncMock()
        self.handler = GenerationHandler.__new__(GenerationHandler)
        self.handler.token_manager = self.manager

    async def test_refresh_failure_keeps_cooldown_with_cached_balance(self):
        self.manager.flow_client.get_credits.side_effect = OSError("connection failed")

        credits = await self.handler._refresh_token_credits(self.token)
        lb = LoadBalancer(self.manager)
        lb.mark_quota_cooldown(self.token.id, "video", credits=credits)

        self.assertEqual(credits, self.token.credits)
        self.manager.db.update_token_if_cookie_matches.assert_not_awaited()
        self.assertTrue(
            lb._in_quota_cooldown(self.token.id, "video", self.token.credits)
        )

    async def test_successful_refresh_preserves_real_zero_balance(self):
        self.manager.flow_client.get_credits.return_value = {
            "credits": 0,
            "userPaygateTier": "PAYGATE_TIER_ONE",
        }

        credits = await self.handler._refresh_token_credits(self.token)

        self.assertEqual(credits, 0)
        self.manager.db.update_token_if_cookie_matches.assert_awaited_once_with(
            self.token.id, "", credits=0, user_paygate_tier="PAYGATE_TIER_ONE",
            preserve_confirmed_paygate_tier=True,
            expected_email=self.token.email, expected_login_account=None,
        )

    async def test_default_refresh_keeps_existing_failure_contract(self):
        self.manager.flow_client.get_credits.side_effect = OSError("connection failed")

        self.assertEqual(await self.manager.refresh_credits(self.token.id), 0)
        self.manager.db.update_token_if_cookie_matches.assert_not_awaited()


class TokenCooldownPollingTests(unittest.IsolatedAsyncioTestCase):
    async def test_polling_rotates_between_accounts_outside_cooldown(self):
        for cooldown_method in ("mark_quota_cooldown", "mark_risk_cooldown"):
            with self.subTest(cooldown_method=cooldown_method):
                handler, _ = _build_handler([_token(i) for i in range(1, 5)], set())
                lb = handler.load_balancer
                for token_id in (2, 3):
                    getattr(lb, cooldown_method)(token_id, "video")
                lb._round_robin_state["video"] = 1

                with patch.object(
                    type(config),
                    "call_logic_mode",
                    new_callable=PropertyMock,
                    return_value="polling",
                ):
                    selected = [
                        (await lb.select_token(for_video_generation=True)).id
                        for _ in range(4)
                    ]

                self.assertEqual(selected, [4, 1, 4, 1])

    async def test_polling_keeps_cooled_accounts_as_fallback(self):
        handler, _ = _build_handler([_token(1), _token(2)], set())
        lb = handler.load_balancer
        for token_id in (1, 2):
            lb.mark_quota_cooldown(token_id, "video")

        with patch.object(
            type(config),
            "call_logic_mode",
            new_callable=PropertyMock,
            return_value="polling",
        ):
            selected = [
                (await lb.select_token(for_video_generation=True)).id
                for _ in range(4)
            ]

        self.assertEqual(selected, [1, 2, 1, 2])

    async def test_all_cooled_tokens_prefer_lower_risk_streak_over_heavily_throttled(self):
        handler, _ = _build_handler([_token(1), _token(2), _token(3)], set())
        lb = handler.load_balancer
        # Token 1 repeatedly hit risk limit (streak=4), while tokens 2 & 3 hit once (streak=1)
        for _ in range(4):
            lb.mark_risk_cooldown(1, "image")
        lb.mark_risk_cooldown(2, "image")
        lb.mark_risk_cooldown(3, "image")

        for _ in range(10):
            picked = await lb.select_token(for_image_generation=True)
            self.assertIn(picked.id, (2, 3))

        # Polling mode also avoids high-streak token 1 while lower-streak tokens 2 & 3 exist
        with patch.object(
            type(config),
            "call_logic_mode",
            new_callable=PropertyMock,
            return_value="polling",
        ):
            polled = [
                (await lb.select_token(for_image_generation=True)).id
                for _ in range(4)
            ]
        self.assertEqual(polled, [2, 3, 2, 3])

    async def test_per_model_daily_quota_fails_over_cools_down_and_never_bans_token(self):
        handler, _ = _build_handler([_token(1), _token(2)], set())
        seen_tokens = []

        async def fake_image(self_handler, token, *args, generation_result=None, **kwargs):
            seen_tokens.append(token.id)
            if len(seen_tokens) == 1:
                raise RuntimeError(
                    "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"
                )
            self_handler._mark_generation_succeeded(generation_result)
            yield f"ok-from-token-{token.id}"

        handler._handle_image_generation = fake_image.__get__(handler, GenerationHandler)
        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                model="nano-banana-3",
                prompt="hello",
                stream=False,
            )
        ]
        self.assertEqual(len(seen_tokens), 2)
        self.assertEqual(set(seen_tokens), {1, 2})
        first_token_id, second_token_id = seen_tokens
        self.assertIn(f"ok-from-token-{second_token_id}", chunks)
        handler.token_manager.record_error.assert_not_awaited()
        self.assertTrue(
            handler.load_balancer._in_quota_cooldown(first_token_id, "image", credits=16730)
        )
        self.assertFalse(
            handler._should_count_token_error(
                "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"
            )
        )

    async def test_select_token_ranks_non_cooled_then_risk_streak_then_quota_exhausted(
        self,
    ):
        for mode in ("random", "polling"):
            with self.subTest(mode=mode):
                tokens = [_token(i) for i in range(1, 6)]
                handler, _ = _build_handler(tokens, set())
                lb = handler.load_balancer

                lb.mark_risk_cooldown(2, "image")
                for _ in range(3):
                    lb.mark_risk_cooldown(3, "image")
                lb.mark_quota_cooldown(4, "image", credits=100)
                lb.mark_quota_cooldown(5, "image", credits=None)

                with patch.object(
                    type(config),
                    "call_logic_mode",
                    new_callable=PropertyMock,
                    return_value=mode,
                ):
                    for _ in range(5):
                        picked = await lb.select_token(for_image_generation=True)
                        self.assertEqual(picked.id, 1)

                    for _ in range(5):
                        picked = await lb.select_token(
                            for_image_generation=True, exclude_token_ids={1}
                        )
                        self.assertEqual(picked.id, 2)

                    for _ in range(5):
                        picked = await lb.select_token(
                            for_image_generation=True, exclude_token_ids={1, 2}
                        )
                        self.assertEqual(picked.id, 3)

                    for _ in range(5):
                        picked = await lb.select_token(
                            for_image_generation=True, exclude_token_ids={1, 2, 3}
                        )
                        self.assertIn(picked.id, (4, 5))


class ModelScopedQuotaFailFastAndStatsTests(unittest.IsolatedAsyncioTestCase):
    async def test_per_model_daily_quota_only_cools_that_model_not_other_models(self):
        handler, _ = _build_handler([_token(1), _token(2)], set())
        lb = handler.load_balancer

        lb.mark_quota_cooldown(1, "image", credits=None, model="nano-banana-3")

        self.assertTrue(lb._in_quota_cooldown(1, "image", credits=16730, model="nano-banana-3"))
        self.assertTrue(lb._in_quota_cooldown(1, "image", credits=16730))
        self.assertFalse(
            lb._in_quota_cooldown(
                1, "image", credits=16730, model="gemini-3.0-pro-image-landscape"
            )
        )

        # Other image models can still pick token 1 even with skip_quota_exhausted=True
        picked_other = await lb.select_token(
            for_image_generation=True,
            model="gemini-3.0-pro-image-landscape",
            exclude_token_ids={2},
            skip_quota_exhausted=True,
        )
        self.assertIsNotNone(picked_other)
        self.assertEqual(picked_other.id, 1)

        # nano-banana-3 skips token 1 and returns None when token 2 is excluded
        picked_same = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            exclude_token_ids={2},
            skip_quota_exhausted=True,
            allow_quota_probe=False,
        )
        self.assertIsNone(picked_same)

    async def test_all_exhausted_fails_fast_with_503_retry_after_and_probes_after_interval(self):
        handler, _ = _build_handler([_token(1), _token(2)], set())
        seen_tokens = []
        fail_all = True

        async def fake_image(self_handler, token, *args, generation_result=None, **kwargs):
            seen_tokens.append(token.id)
            if fail_all:
                raise RuntimeError(
                    "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"
                )
            self_handler._mark_generation_succeeded(generation_result)
            yield f"ok-from-token-{token.id}"

        handler._handle_image_generation = fake_image.__get__(handler, GenerationHandler)

        with patch("src.services.generation_handler.record_generation_result"):
            # Request 1 discovers both tokens are exhausted on nano-banana-3
            chunks1 = [
                c
                async for c in handler.handle_generation(
                    model="nano-banana-3", prompt="first", stream=False
                )
            ]
        self.assertEqual(set(seen_tokens), {1, 2})
        err1 = json.loads(chunks1[-1])["error"]
        self.assertEqual(err1["status_code"], 429)
        self.assertEqual(err1["retry_after"], QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS)

        # Request 2 immediately fails fast without touching either token
        seen_tokens.clear()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks2 = [
                c
                async for c in handler.handle_generation(
                    model="nano-banana-3", prompt="second", stream=False
                )
            ]
        self.assertEqual(seen_tokens, [])
        err2 = json.loads(chunks2[-1])["error"]
        self.assertEqual(err2["status_code"], 429)
        self.assertEqual(err2["retry_after"], QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS)
        self.assertIn("nano-banana-3", err2["message"])

        # Another model on the same tokens is NOT blocked by nano-banana-3 daily quota
        fail_all = False
        seen_tokens.clear()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks_other = [
                c
                async for c in handler.handle_generation(
                    model="gemini-3.0-pro-image-landscape", prompt="other", stream=False
                )
            ]
        self.assertEqual(len(seen_tokens), 1)
        self.assertTrue(chunks_other[-1].startswith("ok-from-token-"))

        # After QUOTA_PROBE_INTERVAL_SECONDS elapses, nano-banana-3 allows a recovery probe
        for key in list(handler.load_balancer._quota_last_probe):
            handler.load_balancer._quota_last_probe[key] -= (
                QUOTA_PROBE_INTERVAL_SECONDS + 5
            )
        seen_tokens.clear()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks3 = [
                c
                async for c in handler.handle_generation(
                    model="nano-banana-3", prompt="probe", stream=False
                )
            ]
        self.assertEqual(len(seen_tokens), 1)
        self.assertTrue(chunks3[-1].startswith("ok-from-token-"))
        self.assertFalse(
            handler.load_balancer._in_quota_cooldown(
                seen_tokens[0], "image", credits=16730, model="nano-banana-3"
            )
        )

    async def test_risk_failover_exhaustion_returns_503_with_retry_after_not_500(self):
        tokens = [_token(i) for i in range(1, 7)]
        handler, attempted = _build_handler(
            tokens, set(), errors_by_token={t.id: UNUSUAL_ERROR for t in tokens}
        )

        chunks = await _collect(handler)

        self.assertEqual(len(attempted), MAX_RISK_FAILOVER_ATTEMPTS)
        err = json.loads(chunks[-1])["error"]
        self.assertEqual(err["status_code"], 503)
        self.assertEqual(err["retry_after"], 10)
        self.assertEqual(handler._log_request.await_args.args[4], 503)

    async def test_record_token_success_increments_success_count_and_timestamps(self):
        db = Database(":memory:")
        await db.init_db()
        try:
            token_id = await db.add_token(
                Token(
                    st="st-test",
                    at="at-test",
                    email="stats@example.com",
                    name="stats",
                )
            )
            tm = TokenManager.__new__(TokenManager)
            tm.db = db

            await db.increment_error_count(token_id)
            stats_err = await db.get_token_stats(token_id)
            self.assertEqual(stats_err.consecutive_error_count, 1)
            self.assertEqual(stats_err.error_count, 1)
            self.assertEqual(stats_err.success_count, 0)

            await tm.record_success(token_id)
            stats = await db.get_token_stats(token_id)
            self.assertIsNotNone(stats)
            self.assertEqual(stats.success_count, 1)
            self.assertEqual(stats.consecutive_error_count, 0)
            self.assertEqual(stats.error_count, 1)
            self.assertIsNotNone(stats.last_success_at)

            # Even if token_stats row were missing for an existing token, record_success recreates it
            async with db._connect(write=True) as conn:
                await conn.execute("DELETE FROM token_stats WHERE token_id = ?", (token_id,))
                await conn.commit()

            await tm.record_success(token_id)
            stats2 = await db.get_token_stats(token_id)
            self.assertIsNotNone(stats2)
            self.assertEqual(stats2.success_count, 1)
            self.assertEqual(stats2.consecutive_error_count, 0)
            self.assertIsNotNone(stats2.last_success_at)
        finally:
            await db.close()

    async def test_per_model_cooldown_groups_all_variants_of_same_upstream_family(self):
        self.assertGreaterEqual(QUOTA_PROBE_INTERVAL_SECONDS, 3600)
        handler, _ = _build_handler([_token(1), _token(2)], set())
        seen_tokens = []

        async def fake_image(self_handler, token, *args, generation_result=None, **kwargs):
            seen_tokens.append(token.id)
            raise RuntimeError(
                "Flow frontend RPC rejected: rpc=ogiZ0b, error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"
            )
            yield ""  # pragma: no cover

        handler._handle_image_generation = fake_image.__get__(handler, GenerationHandler)

        with patch("src.services.generation_handler.record_generation_result"):
            # Exhaust both tokens using one Nano Banana 3 variant
            chunks1 = [
                c
                async for c in handler.handle_generation(
                    model="gemini-3.1-flash-image-thinking-medium-square",
                    prompt="first",
                    stream=False,
                )
            ]
        self.assertEqual(set(seen_tokens), {1, 2})
        self.assertEqual(json.loads(chunks1[-1])["error"]["status_code"], 429)

        lb = handler.load_balancer
        for same_family_variant in (
            "nano-banana-3",
            "gemini-3.1-flash-image-thinking-low-portrait",
            "gemini-3.1-flash-image-thinking-high-four-five-2k",
        ):
            self.assertTrue(
                lb._in_quota_cooldown(1, "image", credits=16730, model=same_family_variant),
                same_family_variant,
            )

        for other_family_model in (
            "gemini-3.1-flash-image-square",
            "gemini-3.1-flash-lite-image-square",
            "gemini-3.0-pro-image-landscape",
        ):
            self.assertFalse(
                lb._in_quota_cooldown(1, "image", credits=16730, model=other_family_model),
                other_family_model,
            )

        # Follow-up request with a DIFFERENT Nano Banana 3 variant must fail fast without hitting upstream!
        seen_tokens.clear()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks2 = [
                c
                async for c in handler.handle_generation(
                    model="gemini-3.1-flash-image-thinking-low-portrait",
                    prompt="second-variant",
                    stream=False,
                )
            ]
        self.assertEqual(seen_tokens, [])
        err2 = json.loads(chunks2[-1])["error"]
        self.assertEqual(err2["status_code"], 429)
        self.assertEqual(err2["retry_after"], QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS)

    async def test_quota_cooldown_persists_across_load_balancer_restart(self):
        import asyncio
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "flow_persist.db")
            db1 = Database(db_path)
            await db1.init_db()
            try:
                token_id = await db1.add_token(
                    Token(
                        st="st-persist",
                        at="at-persist",
                        email="persist@example.com",
                        name="persist",
                    )
                )
                tm1 = MagicMock()
                tm1.db = db1
                lb1 = LoadBalancer(tm1)
                lb1.mark_quota_cooldown(
                    token_id,
                    "image",
                    credits=None,
                    model="gemini-3.1-flash-image-thinking-medium-square",
                )
                # Let scheduled SQLite upsert task complete
                await asyncio.sleep(0.05)
            finally:
                await db1.close()

            # Simulate process restart with fresh Database + LoadBalancer
            db2 = Database(db_path)
            await db2.init_db()
            try:
                tm2 = MagicMock()
                tm2.db = db2
                lb2 = LoadBalancer(tm2)
                restored = await lb2.load_persisted_cooldowns()
                self.assertEqual(restored, 1)
                self.assertTrue(
                    lb2._in_quota_cooldown(
                        token_id,
                        "image",
                        credits=16730,
                        model="gemini-3.1-flash-image-thinking-low-portrait",
                    )
                )
                snapshot = lb2.get_active_cooldowns_snapshot()
                self.assertEqual(len(snapshot), 1)
                self.assertEqual(snapshot[0]["token_id"], token_id)
                self.assertEqual(snapshot[0]["scope_key"], "image:nano-banana-3")
                self.assertTrue(snapshot[0]["is_quota"])
                self.assertGreater(snapshot[0]["remaining_seconds"], 0)

                cleared = lb2.clear_quota_cooldown(
                    token_id, "image", model="nano-banana-3"
                )
                self.assertTrue(cleared)
                await asyncio.sleep(0.05)
                remaining_rows = await db2.get_active_token_quota_cooldowns()
                self.assertEqual(remaining_rows, [])
            finally:
                await db2.close()

    async def test_quota_telemetry_events_summary_and_backfill(self):
        db = Database(":memory:")
        await db.init_db()
        try:
            token_id = await db.add_token(
                Token(
                    st="st-tel",
                    at="at-tel",
                    email="tel@example.com",
                    name="tel",
                    credits=16730,
                )
            )
            # Seed request_logs to verify one-time backfill
            async with db._connect(write=True) as conn:
                await conn.execute(
                    """
                    INSERT INTO request_logs (
                        operation, request_body, response_body, status_code, duration,
                        created_at, token_id
                    ) VALUES
                        ('generate_image', ?, '{}', 200, 5.0, datetime('now', '-30 minutes'), ?),
                        ('generate_image', ?, '{}', 200, 5.0, datetime('now', '-2 hours'), ?),
                        ('generate_image', ?, 'PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED', 503, 1.0, datetime('now', '-10 minutes'), ?)
                    """,
                    (
                        json.dumps({"model": "gemini-3.1-flash-image-thinking-medium-square"}),
                        token_id,
                        json.dumps({"model": "gemini-3.1-flash-image-thinking-low-portrait"}),
                        token_id,
                        json.dumps({"model": "nano-banana-3"}),
                        token_id,
                    ),
                )
                await conn.commit()

            backfilled = await db.backfill_quota_telemetry_from_request_logs()
            self.assertEqual(backfilled, 2)
            # Idempotent second run
            self.assertEqual(await db.backfill_quota_telemetry_from_request_logs(), 0)

            # Live usage + quota hit event
            await db.record_quota_usage_event(
                token_id, "image", "gemini-3.1-flash-image-thinking-high-portrait"
            )
            await db.record_quota_event(
                token_id,
                "image",
                "gemini-3.1-flash-image-thinking-high-portrait",
                "per_model_daily_quota",
                credits=16730,
                detail="PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
            )

            summary = await db.get_quota_telemetry_summary(
                active_cooldowns=[
                    {
                        "token_id": token_id,
                        "scope_key": "image:nano-banana-3",
                        "remaining_seconds": 3600,
                        "next_probe_seconds": 3500,
                        "is_quota": True,
                        "risk_streak": 0,
                    }
                ]
            )
            self.assertEqual(len(summary["per_account_models"]), 1)
            row = summary["per_account_models"][0]
            self.assertEqual(row["token_id"], token_id)
            self.assertEqual(row["model_family"], "nano-banana-3")
            self.assertEqual(row["last_1h_ok"], 2)
            self.assertEqual(row["last_24h_ok"], 3)
            self.assertEqual(row["observed_24h_ceiling"]["samples"], 2)
            self.assertEqual(row["observed_24h_ceiling"]["max"], 3)
            self.assertEqual(row["quota_hits_7d"], 2)
            self.assertTrue(row["cooldown"]["active"])
            self.assertEqual(row["cooldown"]["remaining_seconds"], 3600)
            self.assertGreaterEqual(len(summary["recent_events"]), 2)
        finally:
            await db.close()


if __name__ == "__main__":
    unittest.main()
