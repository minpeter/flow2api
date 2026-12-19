"""Load balancing module for Flow2API"""

import asyncio
import random
import time
from typing import Optional, Dict, Iterable
from ..core.models import Token
from ..core.config import config
from ..core.account_tiers import (
    get_paygate_tier_label,
    get_required_paygate_tier_for_model,
    normalize_user_paygate_tier,
    supports_model_for_tier,
)
from ..core.quota_models import normalize_quota_model_family
from .concurrency_manager import ConcurrencyManager
from ..core.logger import debug_logger

# 配额耗尽 (PUBLIC_ERROR_USER_QUOTA_REACHED / PER_MODEL_DAILY_QUOTA_REACHED) 后冷却时长；
# 期间余额回升（充值/额度刷新）会提前解除
QUOTA_COOLDOWN_SECONDS = 6 * 3600
# 全员配额耗尽后，单个账号允许再次做一次恢复探测的最小间隔（秒），
# 调高至 60 分钟，避免反复撞每日模型限额导致额外风控/封号风险
QUOTA_PROBE_INTERVAL_SECONDS = 3600
# 全员配额冷却时返回给上游的建议 Retry-After（秒）
QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS = 60
# 风控拒绝 (PUBLIC_ERROR_UNUSUAL_ACTIVITY) 后降低该 token 优先级的时长：
# 连续被拒按倍数递增 (5m -> 15m -> 45m -> 60m)，成功一次即重置
RISK_COOLDOWN_SECONDS = 300
RISK_COOLDOWN_MULTIPLIER = 3
RISK_COOLDOWN_MAX_SECONDS = 3600


class LoadBalancer:
    """Token load balancer with load-aware selection"""

    def __init__(
        self, token_manager, concurrency_manager: Optional[ConcurrencyManager] = None
    ):
        self.token_manager = token_manager
        self.concurrency_manager = concurrency_manager
        self._image_pending: Dict[int, int] = {}
        self._video_pending: Dict[int, int] = {}
        self._pending_lock = asyncio.Lock()
        self._round_robin_state: Dict[str, Optional[int]] = {
            "image": None,
            "video": None,
            "default": None,
        }
        self._rr_lock = asyncio.Lock()
        # (token_id, "image"/"video" 或 "image:<model>"/"video:<model>") -> monotonic expiry
        self._quota_cooldown: Dict[tuple[int, str], float] = {}
        # 配额耗尽时记录的余额；余额高于该值说明已充值，解除冷却
        self._quota_credits: Dict[tuple[int, str], int] = {}
        # 显式标记配额/每日限额耗尽（包含 credits=None 的每日模型限额冷却）
        self._quota_exhausted: set[tuple[int, str]] = set()
        # 配额耗尽 key 最近一次标记/探测的 monotonic 时间戳，用于限频恢复探测
        self._quota_last_probe: Dict[tuple[int, str], float] = {}
        # 连续风控次数，用于递增风控冷却
        self._risk_streak: Dict[tuple[int, str], int] = {}

    @staticmethod
    def _scope(for_image_generation: bool, for_video_generation: bool) -> Optional[str]:
        if for_image_generation:
            return "image"
        if for_video_generation:
            return "video"
        return None

    @staticmethod
    def _normalize_model(model: Optional[str]) -> Optional[str]:
        return normalize_quota_model_family(model)

    def _get_db(self):
        return getattr(self.token_manager, "db", None)

    @staticmethod
    def _schedule_db_task(coro) -> None:
        if not asyncio.iscoroutine(coro):
            return
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(coro)

            def _swallow_exc(done_task: asyncio.Task) -> None:
                try:
                    exc = done_task.exception()
                    if exc is not None:
                        debug_logger.log_warning(
                            f"[LOAD_BALANCER] quota cooldown DB sync failed: {exc}"
                        )
                except Exception:
                    pass

            task.add_done_callback(_swallow_exc)
        except RuntimeError:
            coro.close()

    async def load_persisted_cooldowns(self) -> int:
        """Restore active quota cooldowns from SQLite after service restart/deploy."""
        db = self._get_db()
        if db is None or not hasattr(db, "get_active_token_quota_cooldowns"):
            return 0
        try:
            rows = await db.get_active_token_quota_cooldowns()
        except Exception as exc:
            debug_logger.log_warning(
                f"[LOAD_BALANCER] failed to load persisted quota cooldowns: {exc}"
            )
            return 0
        wall_now = time.time()
        mono_now = time.monotonic()
        loaded = 0
        for row in rows:
            remaining = float(row.get("expires_at") or 0) - wall_now
            if remaining <= 0:
                continue
            key = (int(row["token_id"]), str(row["scope_key"]))
            self._quota_cooldown[key] = mono_now + remaining
            self._quota_exhausted.add(key)
            # Treat restored cooldown as freshly probed so restarts never trigger an immediate probe burst
            self._quota_last_probe[key] = mono_now
            credits = row.get("credits")
            if credits is not None:
                self._quota_credits[key] = int(credits)
            loaded += 1
        if loaded:
            debug_logger.log_info(
                f"[LOAD_BALANCER] Restored {loaded} persisted quota cooldown(s) from SQLite"
            )
        return loaded

    def get_active_cooldowns_snapshot(self) -> list[dict]:
        """Return active quota & risk cooldowns for monitoring API and Prometheus."""
        mono_now = time.monotonic()
        snapshot = []
        for key, expires_at in list(self._quota_cooldown.items()):
            remaining = expires_at - mono_now
            if remaining <= 0:
                self._quota_cooldown.pop(key, None)
                self._quota_credits.pop(key, None)
                self._quota_last_probe.pop(key, None)
                self._quota_exhausted.discard(key)
                continue
            token_id, scope_key = key
            is_quota = (
                key in self._quota_exhausted
                or key in self._quota_credits
                or ":" in scope_key
            )
            last_probe = self._quota_last_probe.get(key)
            next_probe = (
                max(0.0, QUOTA_PROBE_INTERVAL_SECONDS - (mono_now - last_probe))
                if (is_quota and last_probe is not None)
                else 0.0
            )
            snapshot.append(
                {
                    "token_id": token_id,
                    "scope_key": scope_key,
                    "remaining_seconds": int(remaining),
                    "next_probe_seconds": int(next_probe),
                    "is_quota": is_quota,
                    "risk_streak": int(self._risk_streak.get(key, 0)),
                }
            )
        snapshot.sort(key=lambda item: (item["token_id"], item["scope_key"]))
        return snapshot

    @classmethod
    def _quota_scope_key(
        cls, token_id: int, scope: str, model: Optional[str] = None
    ) -> tuple[int, str]:
        norm_model = cls._normalize_model(model)
        if norm_model:
            return (token_id, f"{scope}:{norm_model}")
        return (token_id, scope)

    def _matching_cooldown_keys(
        self, token_id: int, scope: Optional[str], model: Optional[str] = None
    ) -> list[tuple[int, str]]:
        if scope is None:
            return []
        norm_model = self._normalize_model(model)
        if norm_model:
            return [(token_id, scope), (token_id, f"{scope}:{norm_model}")]
        prefix = f"{scope}:"
        keys = [(token_id, scope)]
        for key in list(self._quota_cooldown):
            if key[0] == token_id and key[1].startswith(prefix):
                keys.append(key)
        return keys

    def _is_key_in_cooldown(
        self, key: tuple[int, str], credits: Optional[int] = None
    ) -> bool:
        expires_at = self._quota_cooldown.get(key)
        if expires_at is None:
            return False
        if time.monotonic() >= expires_at:
            self._quota_cooldown.pop(key, None)
            self._quota_credits.pop(key, None)
            self._quota_last_probe.pop(key, None)
            self._quota_exhausted.discard(key)
            return False
        exhausted_credits = self._quota_credits.get(key)
        if (
            exhausted_credits is not None
            and credits is not None
            and credits > exhausted_credits
        ):
            # 余额比耗尽时高，说明已充值或额度已刷新
            self._quota_cooldown.pop(key, None)
            self._quota_credits.pop(key, None)
            self._quota_last_probe.pop(key, None)
            self._quota_exhausted.discard(key)
            return False
        return True

    def mark_quota_cooldown(
        self,
        token_id: int,
        scope: str,
        seconds: float = QUOTA_COOLDOWN_SECONDS,
        credits: Optional[int] = None,
        model: Optional[str] = None,
    ):
        """配额耗尽后标记该 token 冷却。

        - 普通积分配额耗尽（model=None）冷却整个 scope，余额回升即提前解除。
        - 每日模型限额（传入 model）仅冷却 (token_id, scope:model)，不影响同账号其他模型。
        """
        key = self._quota_scope_key(token_id, scope, model=model)
        now = time.monotonic()
        self._quota_cooldown[key] = now + seconds
        self._quota_exhausted.add(key)
        self._quota_last_probe[key] = now
        if credits is None:
            self._quota_credits.pop(key, None)
        else:
            self._quota_credits[key] = credits
        db = self._get_db()
        if db is not None and hasattr(db, "upsert_token_quota_cooldown"):
            self._schedule_db_task(
                db.upsert_token_quota_cooldown(
                    token_id, key[1], time.time() + seconds, credits=credits
                )
            )
        target_label = f"{scope}:{self._normalize_model(model)}" if self._normalize_model(model) else scope
        debug_logger.log_warning(
            f"[LOAD_BALANCER] Token {token_id} {target_label} 配额耗尽 (余额: {credits})，"
            f"冷却 {int(seconds)}s 内优先使用其他账号"
        )

    def mark_risk_cooldown(
        self, token_id: int, scope: str, seconds: Optional[float] = None
    ) -> float:
        """风控拒绝后让该 token 排在候选末尾，连续被拒时冷却递增；不会缩短已有的配额冷却。"""
        key = (token_id, scope)
        streak = self._risk_streak.get(key, 0) + 1
        self._risk_streak[key] = streak
        if seconds is None:
            seconds = min(
                RISK_COOLDOWN_MAX_SECONDS,
                RISK_COOLDOWN_SECONDS * RISK_COOLDOWN_MULTIPLIER ** (streak - 1),
            )
        expires_at = time.monotonic() + seconds
        if self._quota_cooldown.get(key, 0) < expires_at:
            self._quota_cooldown[key] = expires_at
        debug_logger.log_warning(
            f"[LOAD_BALANCER] Token {token_id} {scope} 连续第 {streak} 次触发风控，"
            f"冷却 {int(seconds)}s 内优先使用其他账号"
        )
        return seconds

    def clear_quota_cooldown(
        self,
        token_id: int,
        scope: Optional[str] = None,
        model: Optional[str] = None,
    ) -> bool:
        norm_model = self._normalize_model(model)

        def _matches(key: tuple[int, str]) -> bool:
            if key[0] != token_id:
                return False
            if scope is None:
                return True
            if norm_model:
                return key[1] == scope or key[1] == f"{scope}:{norm_model}"
            return key[1] == scope or key[1].startswith(f"{scope}:")

        cleared_quota = False
        for key in list(self._quota_exhausted):
            if _matches(key):
                cleared_quota = True
                self._quota_exhausted.discard(key)

        for state in (
            self._quota_cooldown,
            self._quota_credits,
            self._risk_streak,
            self._quota_last_probe,
        ):
            for key in list(state):
                if _matches(key):
                    state.pop(key, None)

        db = self._get_db()
        if db is not None and hasattr(db, "delete_token_quota_cooldown"):
            if scope is None:
                self._schedule_db_task(db.delete_token_quota_cooldown(token_id))
            elif norm_model:
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(token_id, scope_key=scope)
                )
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(
                        token_id, scope_key=f"{scope}:{norm_model}"
                    )
                )
            else:
                self._schedule_db_task(
                    db.delete_token_quota_cooldown(token_id, scope_prefix=scope)
                )
        return cleared_quota

    def _in_quota_cooldown(
        self,
        token_id: int,
        scope: Optional[str],
        credits: Optional[int] = None,
        model: Optional[str] = None,
    ) -> bool:
        if scope is None:
            return False
        for key in self._matching_cooldown_keys(token_id, scope, model=model):
            if self._is_key_in_cooldown(key, credits=credits):
                return True
        return False

    def _get_active_quota_exhausted_keys(
        self,
        token_id: int,
        scope: Optional[str],
        credits: Optional[int] = None,
        model: Optional[str] = None,
    ) -> list[tuple[int, str]]:
        if scope is None:
            return []
        active_keys = [
            key
            for key in self._matching_cooldown_keys(token_id, scope, model=model)
            if self._is_key_in_cooldown(key, credits=credits)
        ]
        scope_key = (token_id, scope)
        risk_streak = (
            self._risk_streak.get(scope_key, 0) if scope_key in active_keys else 0
        )
        return [
            key
            for key in active_keys
            if (
                key in self._quota_exhausted
                or key in self._quota_credits
                or (key == scope_key and risk_streak == 0)
            )
        ]

    async def _get_pending_count(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ) -> int:
        async with self._pending_lock:
            if for_image_generation:
                return max(0, int(self._image_pending.get(token_id, 0)))
            if for_video_generation:
                return max(0, int(self._video_pending.get(token_id, 0)))
            return 0

    async def _add_pending(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ):
        async with self._pending_lock:
            if for_image_generation:
                self._image_pending[token_id] = (
                    max(0, int(self._image_pending.get(token_id, 0))) + 1
                )
            elif for_video_generation:
                self._video_pending[token_id] = (
                    max(0, int(self._video_pending.get(token_id, 0))) + 1
                )

    async def release_pending(
        self,
        token_id: int,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
    ):
        async with self._pending_lock:
            if for_image_generation:
                current = max(0, int(self._image_pending.get(token_id, 0)))
                if current <= 1:
                    self._image_pending.pop(token_id, None)
                else:
                    self._image_pending[token_id] = current - 1
            elif for_video_generation:
                current = max(0, int(self._video_pending.get(token_id, 0)))
                if current <= 1:
                    self._video_pending.pop(token_id, None)
                else:
                    self._video_pending[token_id] = current - 1

    async def _get_token_load(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ) -> tuple[int, Optional[int]]:
        """获取 token 当前负载。

        Returns:
            (inflight, remaining)
            remaining 为 None 表示无限制
        """
        if not self.concurrency_manager:
            return 0, None

        if for_image_generation:
            inflight = await self.concurrency_manager.get_image_inflight(token_id)
            remaining = await self.concurrency_manager.get_image_remaining(token_id)
            pending = await self._get_pending_count(token_id, True, False)
            effective_inflight = inflight + pending
            if remaining is not None:
                remaining = max(0, remaining - pending)
            return effective_inflight, remaining

        if for_video_generation:
            inflight = await self.concurrency_manager.get_video_inflight(token_id)
            remaining = await self.concurrency_manager.get_video_remaining(token_id)
            pending = await self._get_pending_count(token_id, False, True)
            effective_inflight = inflight + pending
            if remaining is not None:
                remaining = max(0, remaining - pending)
            return effective_inflight, remaining

        return 0, None

    async def _reserve_slot(
        self, token_id: int, for_image_generation: bool, for_video_generation: bool
    ) -> bool:
        """尝试为当前 token 预占一个生成槽位。"""
        if not self.concurrency_manager:
            return True

        if for_image_generation:
            return await self.concurrency_manager.acquire_image(token_id)

        if for_video_generation:
            return await self.concurrency_manager.acquire_video(token_id)

        return True

    async def _select_round_robin(
        self, tokens: list[dict], scenario: str
    ) -> Optional[dict]:
        """Select candidate in round-robin order for the given scenario."""
        if not tokens:
            return None

        tokens_sorted = sorted(tokens, key=lambda item: item["token"].id or 0)
        async with self._rr_lock:
            last_id = self._round_robin_state.get(scenario)
            start_idx = 0
            if last_id is not None:
                for idx, item in enumerate(tokens_sorted):
                    if item["token"].id == last_id:
                        start_idx = (idx + 1) % len(tokens_sorted)
                        break
            selected = tokens_sorted[start_idx]
            self._round_robin_state[scenario] = selected["token"].id
        return selected

    async def _check_extension_route(self, token: Token) -> tuple[bool, str]:
        """Ensure extension captcha requests are routed to the selected account."""
        if config.captcha_method != "extension":
            return True, ""

        try:
            from .browser_captcha_extension import ExtensionCaptchaService

            service = await ExtensionCaptchaService.get_instance(
                getattr(self.token_manager, "db", None)
            )
            has_connection, route_key = await service.has_connection_for_token(token.id)
            if has_connection:
                return True, ""

            available = service.describe_routes() or "none"
            if route_key:
                return False, f"扩展路由 {route_key} 未连接（可用路由: {available}）"
            return False, f"扩展路由未配置或匿名插件未连接（可用路由: {available}）"
        except Exception as exc:
            return False, f"扩展路由检查失败: {exc}"

    async def select_token(
        self,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
        reserve: bool = False,
        enforce_concurrency_filter: bool = True,
        track_pending: bool = False,
        exclude_token_ids: Optional[Iterable[int]] = None,
        preferred_token_id: Optional[int] = None,
        preferred_tiebreak_token_id: Optional[int] = None,
        skip_quota_exhausted: bool = False,
        allow_quota_probe: bool = False,
    ) -> Optional[Token]:
        """
        Select a token using load-aware balancing

        Args:
            for_image_generation: If True, only select tokens with image_enabled=True
            for_video_generation: If True, only select tokens with video_enabled=True
            model: Model name (used to filter tokens for specific models)
            reserve: Whether to atomically reserve one concurrency slot for the selected token
            enforce_concurrency_filter:
                Whether to pre-filter tokens by current inflight/remaining capacity.
                For reserve=False generation paths, this should usually be False so
                requests can enter the downstream wait queue instead of failing fast.
            track_pending:
                Whether to count the selected token as a queued request immediately.
                This smooths burst distribution before the hard concurrency slot is acquired.
            exclude_token_ids: Tokens to skip (e.g. ones that already failed this request).

        Returns:
            Selected token or None if no available tokens
        """
        debug_logger.log_info(
            f"[LOAD_BALANCER] 开始选择Token (图片生成={for_image_generation}, "
            f"视频生成={for_video_generation}, 模型={model}, 预占槽位={reserve})"
        )

        active_tokens = await self.token_manager.get_active_tokens()
        debug_logger.log_info(
            f"[LOAD_BALANCER] 获取到 {len(active_tokens)} 个活跃Token"
        )

        if not active_tokens:
            debug_logger.log_info(f"[LOAD_BALANCER] ❌ 没有活跃的Token")
            return None

        available_tokens = []
        filtered_reasons = {}
        required_tier = get_required_paygate_tier_for_model(model)
        excluded = set(exclude_token_ids or ())
        scope = self._scope(for_image_generation, for_video_generation)

        for token in active_tokens:
            if token.id in excluded:
                filtered_reasons[token.id] = "本次请求已失败过"
                continue
            normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)
            if model and not supports_model_for_tier(model, normalized_tier):
                filtered_reasons[token.id] = (
                    "账号等级不足，需要 " + get_paygate_tier_label(required_tier)
                )
                continue
            if for_image_generation:
                if not token.image_enabled:
                    filtered_reasons[token.id] = "图片生成已禁用"
                    continue

                route_ok, route_reason = await self._check_extension_route(token)
                if not route_ok:
                    filtered_reasons[token.id] = route_reason
                    continue

                if (
                    enforce_concurrency_filter
                    and self.concurrency_manager
                    and not await self.concurrency_manager.can_use_image(token.id)
                ):
                    filtered_reasons[token.id] = "图片并发已满"
                    continue

            if for_video_generation:
                if not token.video_enabled:
                    filtered_reasons[token.id] = "视频生成已禁用"
                    continue

                route_ok, route_reason = await self._check_extension_route(token)
                if not route_ok:
                    filtered_reasons[token.id] = route_reason
                    continue

                if (
                    enforce_concurrency_filter
                    and self.concurrency_manager
                    and not await self.concurrency_manager.can_use_video(token.id)
                ):
                    filtered_reasons[token.id] = "视频并发已满"
                    continue

            inflight, remaining = await self._get_token_load(
                token.id,
                for_image_generation=for_image_generation,
                for_video_generation=for_video_generation,
            )
            active_cooldown_keys = [
                k
                for k in self._matching_cooldown_keys(token.id, scope, model=model)
                if self._is_key_in_cooldown(k, getattr(token, "credits", None))
            ]
            in_cooldown = bool(active_cooldown_keys)
            scope_key = (token.id, scope) if scope is not None else None
            risk_streak = (
                self._risk_streak.get(scope_key, 0)
                if (in_cooldown and scope_key is not None and scope_key in active_cooldown_keys)
                else 0
            )
            quota_exhausted_keys = [
                k
                for k in active_cooldown_keys
                if (
                    k in self._quota_exhausted
                    or k in self._quota_credits
                    or (k == scope_key and risk_streak == 0)
                )
            ]
            quota_exhausted = bool(quota_exhausted_keys)
            cooldown_rank = (
                (1, 1 if quota_exhausted else 0, risk_streak)
                if in_cooldown
                else (0, 0, 0)
            )
            available_tokens.append(
                {
                    "token": token,
                    "inflight": inflight,
                    "remaining": remaining,
                    "needs_refresh": self.token_manager.needs_at_refresh(token),
                    "quota_cooldown": in_cooldown,
                    "quota_exhausted": quota_exhausted,
                    "quota_exhausted_keys": quota_exhausted_keys,
                    "risk_streak": risk_streak,
                    "cooldown_rank": cooldown_rank,
                    "random": random.random(),
                }
            )

        if filtered_reasons:
            debug_logger.log_info(f"[LOAD_BALANCER] 已过滤Token:")
            for token_id, reason in filtered_reasons.items():
                debug_logger.log_info(f"[LOAD_BALANCER]   - Token {token_id}: {reason}")

        if not available_tokens:
            debug_logger.log_info(
                f"[LOAD_BALANCER] ❌ 没有可用的Token (图片生成={for_image_generation}, 视频生成={for_video_generation})"
            )
            return None

        quota_probe_mode = False
        if skip_quota_exhausted:
            non_exhausted = [
                item for item in available_tokens if not item["quota_exhausted"]
            ]
            if non_exhausted:
                available_tokens = non_exhausted
            elif allow_quota_probe:
                now = time.monotonic()
                eligible_probes = []
                for item in available_tokens:
                    last_probe = max(
                        (
                            self._quota_last_probe.get(k, 0.0)
                            for k in item["quota_exhausted_keys"]
                        ),
                        default=0.0,
                    )
                    if now - last_probe >= QUOTA_PROBE_INTERVAL_SECONDS:
                        eligible_probes.append((last_probe, item))
                if not eligible_probes:
                    debug_logger.log_info(
                        f"[LOAD_BALANCER] ❌ 所有候选Token均处于配额/每日限额冷却期且未到探测间隔"
                        f" (model={model}, scope={scope})"
                    )
                    return None
                eligible_probes.sort(key=lambda pair: (pair[0], pair[1]["token"].id or 0))
                available_tokens = [pair[1] for pair in eligible_probes]
                quota_probe_mode = True
                debug_logger.log_info(
                    f"[LOAD_BALANCER] 🔎 所有候选Token均处于配额冷却期，放行 {len(available_tokens)} 个到期探测候选"
                    f" (model={model}, scope={scope})"
                )
            else:
                debug_logger.log_info(
                    f"[LOAD_BALANCER] ❌ 剩余候选Token均处于配额/每日限额冷却期，跳过无效重试"
                    f" (model={model}, scope={scope})"
                )
                return None

        # 最低 in-flight 优先；有并发上限时，剩余槽位更多的 token 优先；最后随机打散
        call_mode = config.call_logic_mode
        if call_mode == "polling":
            scenario = "default"
            if for_image_generation:
                scenario = "image"
            elif for_video_generation:
                scenario = "video"

            ordered_candidates = []
            min_cooldown_rank = min(item["cooldown_rank"] for item in available_tokens)
            round_robin_candidates = [
                item
                for item in available_tokens
                if item["cooldown_rank"] == min_cooldown_rank
            ] or available_tokens
            first_candidate = await self._select_round_robin(
                round_robin_candidates, scenario
            )
            if first_candidate is not None:
                ordered_candidates.append(first_candidate)
                ordered_candidates.extend(
                    item
                    for item in sorted(
                        available_tokens, key=lambda item: item["token"].id or 0
                    )
                    if item["token"].id != first_candidate["token"].id
                )
            available_tokens = ordered_candidates
        else:
            available_tokens.sort(
                key=lambda item: (
                    1 if item["needs_refresh"] else 0,
                    item["inflight"],
                    0 if item["remaining"] is None else 1,
                    -(item["remaining"] or 0),
                    0
                    if (
                        preferred_tiebreak_token_id is not None
                        and item["token"].id == preferred_tiebreak_token_id
                    )
                    else 1,
                    item["random"],
                )
            )

        ready_candidates = [
            item for item in available_tokens if not item["needs_refresh"]
        ]
        refresh_candidates = [
            item for item in available_tokens if item["needs_refresh"]
        ]
        if ready_candidates and refresh_candidates:
            available_tokens = ready_candidates + refresh_candidates

        # 配额/风控冷却中的 token 排到最后；全员冷却时按连续风控次数从低到高排序，避免反复撞最受限账号
        available_tokens.sort(key=lambda item: item["cooldown_rank"])
        if preferred_token_id is not None:
            available_tokens.sort(
                key=lambda item: 0 if item["token"].id == preferred_token_id else 1
            )

        debug_logger.log_info("[LOAD_BALANCER] 候选Token负载:")
        for item in available_tokens:
            token = item["token"]
            remaining = "unlimited" if item["remaining"] is None else item["remaining"]
            debug_logger.log_info(
                f"[LOAD_BALANCER]   - Token {token.id} ({token.email}) "
                f"inflight={item['inflight']}, remaining={remaining}, "
                f"needs_refresh={item['needs_refresh']}, "
                f"quota_cooldown={item['quota_cooldown']}, credits={token.credits}"
            )

        # 只为候选列表中真正尝试到的 token 做 AT 校验，避免每次请求把所有 token 全扫一遍
        for item in available_tokens:
            token = item["token"]
            token_id = token.id

            token = await self.token_manager.ensure_valid_token(token)
            if not token:
                debug_logger.log_info(
                    f"[LOAD_BALANCER] 跳过 Token {token_id}: AT无效或已过期"
                )
                continue

            if reserve and not await self._reserve_slot(
                token.id, for_image_generation, for_video_generation
            ):
                debug_logger.log_info(
                    f"[LOAD_BALANCER] 跳过 Token {token.id}: 预占槽位失败"
                )
                continue

            if track_pending:
                await self._add_pending(
                    token.id, for_image_generation, for_video_generation
                )

            if quota_probe_mode and item.get("quota_exhausted_keys"):
                probe_now = time.monotonic()
                for qkey in item["quota_exhausted_keys"]:
                    self._quota_last_probe[qkey] = probe_now

            debug_logger.log_info(
                f"[LOAD_BALANCER] ✅ 已选择Token {token.id} ({token.email}) - "
                f"余额: {token.credits}, inflight={item['inflight']}"
            )
            return token

        debug_logger.log_info(
            f"[LOAD_BALANCER] ❌ 候选Token均不可用 (图片生成={for_image_generation}, 视频生成={for_video_generation})"
        )
        return None

    async def get_quota_cooldown_retry_after(
        self,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
    ) -> Optional[int]:
        """当所有符合能力的账号都处于配额/每日限额冷却期时，返回建议的 Retry-After 秒数。"""
        scope = self._scope(for_image_generation, for_video_generation)
        if scope is None:
            return None
        active_tokens = await self.token_manager.get_active_tokens()
        if not active_tokens:
            return None

        capability_tokens = []
        for token in active_tokens:
            normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)
            if model and not supports_model_for_tier(model, normalized_tier):
                continue
            if for_image_generation and not token.image_enabled:
                continue
            if for_video_generation and not token.video_enabled:
                continue
            capability_tokens.append(token)

        if not capability_tokens:
            return None

        now = time.monotonic()
        min_remaining: Optional[float] = None
        for token in capability_tokens:
            exhausted_keys = self._get_active_quota_exhausted_keys(
                token.id, scope, getattr(token, "credits", None), model=model
            )
            if not exhausted_keys:
                return None
            token_wait = max(
                max(0.0, self._quota_cooldown.get(k, now) - now)
                for k in exhausted_keys
            )
            if min_remaining is None or token_wait < min_remaining:
                min_remaining = token_wait

        if min_remaining is None:
            return None
        return max(5, min(QUOTA_EXHAUSTED_RETRY_AFTER_SECONDS, int(min_remaining) or 5))

    async def get_unavailable_reason(
        self,
        *,
        for_image_generation: bool = False,
        for_video_generation: bool = False,
        model: Optional[str] = None,
    ) -> Optional[str]:
        """给出更明确的“无可用账号”原因，优先用于分辨率/tier 档位与配额冷却提示。"""
        active_tokens = await self.token_manager.get_active_tokens()
        if not active_tokens:
            return None

        required_tier = get_required_paygate_tier_for_model(model)
        supported_tokens = []
        for token in active_tokens:
            normalized_tier = normalize_user_paygate_tier(token.user_paygate_tier)
            if model and not supports_model_for_tier(model, normalized_tier):
                continue
            supported_tokens.append(token)

        if model and not supported_tokens:
            tier_label = get_paygate_tier_label(required_tier)
            return f"当前模型需要 {tier_label} 账号，但没有可用的 {tier_label} 账号: {model}"

        capability_tokens = []
        for token in supported_tokens:
            if for_image_generation and not token.image_enabled:
                continue
            if for_video_generation and not token.video_enabled:
                continue
            capability_tokens.append(token)

        if supported_tokens and not capability_tokens:
            if for_image_generation:
                return "当前有符合档位的账号，但图片生成功能已全部禁用。"
            if for_video_generation:
                return "当前有符合档位的账号，但视频生成功能已全部禁用。"

        scope = self._scope(for_image_generation, for_video_generation)
        if capability_tokens and scope is not None:
            all_exhausted = all(
                bool(
                    self._get_active_quota_exhausted_keys(
                        token.id, scope, getattr(token, "credits", None), model=model
                    )
                )
                for token in capability_tokens
            )
            if all_exhausted:
                if model:
                    return (
                        f"当前所有可用账号在模型 {model} 上均处于配额/每日限额冷却期，请稍后重试。"
                    )
                return "当前所有可用账号均处于配额冷却期，请稍后重试。"

        return None
