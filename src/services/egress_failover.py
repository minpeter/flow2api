"""Same-region egress slot health monitoring and automatic failover."""

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from curl_cffi.requests import AsyncSession

from ..core.database import Database
from ..core.logger import debug_logger
from .alert_notifier import AlertNotifier, alert_notifier as default_alert_notifier

DEFAULT_CONFIG_PATH = Path("config/egress_failover.json")

PROXY_TRANSPORT_ERROR_MARKERS = (
    "connect tunnel failed",
    "could not resolve proxy",
    "failed to connect to proxy",
    "curl: (5)",
    "curl: (56)",
    "curl: (7)",
    "curl: (28)",
    "curl: (35)",
    "curl: (52)",
    "curl: (97)",
    "proxyerror",
    "proxy connect",
    "failed to connect to egress",
)


def is_proxy_transport_error(error: Any) -> bool:
    text = str(error or "").strip().lower()
    if not text:
        return False
    return any(marker in text for marker in PROXY_TRANSPORT_ERROR_MARKERS)


def extract_proxy_policy(proxy_url: Optional[str]) -> str:
    raw = str(proxy_url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if parsed.username:
            return parsed.username
    except Exception:
        pass
    return raw


PROXY_HOST_UNREACHABLE_MARKERS = (
    "could not resolve proxy",
    "failed to connect to proxy",
    "curl: (5)",
    "curl: (7)",
)


def _is_proxy_host_unreachable_error(reason: Optional[str]) -> bool:
    """Return True when the error occurred before reaching the proxy gateway itself
    (DNS resolution or TCP connect failure to proxy_host), rather than a per-slot
    upstream exit error returned by the proxy."""
    text = str(reason or "").lower()
    if not text:
        return False
    return any(marker in text for marker in PROXY_HOST_UNREACHABLE_MARKERS)


def _extract_proxy_host_port(proxy_url: Optional[str]) -> Optional[Tuple[str, Optional[int]]]:
    raw = str(proxy_url or "").strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
        if parsed.hostname:
            return (parsed.hostname.lower(), parsed.port)
    except Exception:
        pass
    return None


def _is_hard_tunnel_failure(reason: Optional[str]) -> bool:
    """Return True for deterministic per-slot proxy tunnel 502/503/504/407 or proxy
    handshake errors that warrant immediate egress failover without waiting for
    failure_threshold. Proxy-host DNS/TCP blips (curl 5/7) are intentionally excluded
    so transient local gateway hiccups do not rotate healthy sticky slots."""
    text = str(reason or "").lower()
    if not text:
        return False
    if "connect tunnel failed" in text and any(
        code in text for code in ("502", "503", "504", "407")
    ):
        return True
    if "curl: (56)" in text and any(
        marker in text
        for marker in ("response 502", "response 503", "response 504", "response 407")
    ):
        return True
    if "curl: (97)" in text:
        return True
    return False


class EgressFailoverManager:
    """Monitors active tokens' pinned egress slots and promotes a healthy same-region backup on sustained outage."""

    def __init__(
        self,
        db: Database,
        config_path: Path = DEFAULT_CONFIG_PATH,
        alert_notifier: Optional[AlertNotifier] = None,
    ):
        self.db = db
        self.config_path = Path(config_path)
        self.alert_notifier = alert_notifier or default_alert_notifier
        self._task: Optional[asyncio.Task] = None
        self._locks: Dict[int, asyncio.Lock] = {}
        self._consecutive_failures: Dict[int, int] = {}
        self._consecutive_risk_rejections: Dict[int, int] = {}
        self._last_risk_rotation_mono: Dict[int, float] = {}
        # Per-egress-slot circuit breaker: policy -> {"level": int, "open_until": float, "reason": str}
        self._slot_breaker: Dict[str, Dict[str, Any]] = {}
        self._last_check_at: Dict[int, str] = {}
        self._last_status: Dict[int, str] = {}
        self._last_failover: Dict[int, Dict[str, Any]] = {}

    def is_slot_breaker_open(self, policy: str) -> bool:
        entry = self._slot_breaker.get(str(policy or "").strip())
        if not entry:
            return False
        if time.monotonic() >= float(entry.get("open_until") or 0.0):
            return False
        return True

    def trip_slot_breaker(self, policy: str, reason: str) -> float:
        """Open/escalate per-slot exponential circuit breaker (2m -> 4m -> 8m -> 16m -> 30m)."""
        key = str(policy or "").strip()
        if not key:
            return 0.0
        now = time.monotonic()
        prev = self._slot_breaker.get(key) or {}
        prev_level = int(prev.get("level") or 0)
        # If previous breaker expired over 30m ago, start fresh at level 1
        prev_open_until = float(prev.get("open_until") or 0.0)
        if prev_open_until > 0 and (now - prev_open_until) > 1800:
            prev_level = 0
        level = min(5, prev_level + 1)
        cooldown_s = min(1800.0, 120.0 * (2 ** (level - 1)))
        self._slot_breaker[key] = {
            "level": level,
            "open_until": now + cooldown_s,
            "tripped_at": datetime.now(timezone.utc).isoformat(),
            "reason": str(reason or "")[:180],
        }
        debug_logger.log_warning(
            f"[EGRESS_BREAKER] Slot {key} circuit breaker OPEN level={level} "
            f"for {int(cooldown_s)}s (reason={str(reason)[:140]})"
        )
        return cooldown_s

    def reset_slot_breaker(self, policy: str) -> None:
        key = str(policy or "").strip()
        if key:
            self._slot_breaker.pop(key, None)

    def get_open_slot_breakers(self) -> List[Dict[str, Any]]:
        now = time.monotonic()
        active: List[Dict[str, Any]] = []
        for policy, entry in sorted(self._slot_breaker.items()):
            rem = float(entry.get("open_until") or 0.0) - now
            if rem > 0:
                active.append(
                    {
                        "policy": policy,
                        "level": int(entry.get("level") or 1),
                        "remaining_seconds": int(rem),
                        "tripped_at": entry.get("tripped_at"),
                        "reason": entry.get("reason") or "",
                    }
                )
        return active

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return {"enabled": False, "chains": {}}
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as e:
            debug_logger.log_warning(f"[EGRESS_FAILOVER] Failed reading {self.config_path}: {e}")
            return {"enabled": False, "chains": {}}

    def _get_lock(self, token_id: int) -> asyncio.Lock:
        lock = self._locks.get(token_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[token_id] = lock
        return lock

    def _build_proxy_url(self, policy: str, cfg: Dict[str, Any]) -> str:
        policy = policy.strip()
        if "://" in policy:
            return policy
        host = str(cfg.get("proxy_host") or "127.0.0.1:3128").strip()
        pw = str(cfg.get("proxy_password") or "x").strip()
        return f"http://{policy}:{pw}@{host}"

    def _get_chain_for_token(self, token: Any, cfg: Dict[str, Any]) -> List[str]:
        chains = cfg.get("chains") or {}
        email = str(getattr(token, "email", "") or "").strip().lower()
        tok_id = str(getattr(token, "id", ""))
        for key, val in chains.items():
            if str(key).strip().lower() in (email, tok_id) and isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
        return []

    async def probe_proxy(
        self, proxy_url: str, *, probe_url: str, timeout: int
    ) -> Tuple[bool, Optional[str]]:
        try:
            async with AsyncSession(trust_env=False) as session:
                resp = await session.get(
                    probe_url,
                    proxy=proxy_url,
                    timeout=timeout,
                    impersonate="chrome",
                )
                if resp.status_code < 500:
                    return True, None
                return False, f"HTTP {resp.status_code}"
        except Exception as e:
            return False, str(e)[:180]

    async def _promote_backup_locked(
        self,
        token: Any,
        cfg: Dict[str, Any],
        reason: str,
        *,
        proxy_host_error: bool = False,
    ) -> Optional[str]:
        chain = self._get_chain_for_token(token, cfg)
        if not chain:
            return None

        current_proxy_url = getattr(token, "proxy_url", None)
        current_policy = extract_proxy_policy(current_proxy_url)
        current_host_port = _extract_proxy_host_port(current_proxy_url)
        all_tokens = await self.db.get_all_tokens()
        other_in_use = {
            extract_proxy_policy(t.proxy_url)
            for t in all_tokens
            if t.id != token.id and t.proxy_url
        }

        # Order candidates starting after current policy, wrapping around, skipping current & other tokens' active slots
        if current_policy in chain:
            idx = chain.index(current_policy)
            ordered = chain[idx + 1 :] + chain[:idx]
        else:
            ordered = list(chain)

        probe_url = str(cfg.get("probe_url") or "https://flow.google.com/robots.txt")
        probe_timeout = int(cfg.get("probe_timeout_seconds") or 10)

        for candidate in ordered:
            if candidate == current_policy:
                continue
            if candidate.startswith("slot=") and candidate in other_in_use:
                continue
            if self.is_slot_breaker_open(candidate):
                debug_logger.log_info(
                    f"[EGRESS_FAILOVER] Skipping candidate {candidate} for token {token.id}: "
                    f"slot risk circuit breaker is OPEN"
                )
                continue
            cand_url = self._build_proxy_url(candidate, cfg)
            if (
                proxy_host_error
                and current_host_port is not None
                and _extract_proxy_host_port(cand_url) == current_host_port
            ):
                debug_logger.log_info(
                    f"[EGRESS_FAILOVER] Skipping same-host candidate {candidate} for token {token.id} "
                    f"on proxy-host unreachable error ({current_host_port[0]}:{current_host_port[1]})"
                )
                continue
            ok, err = await self.probe_proxy(
                cand_url, probe_url=probe_url, timeout=probe_timeout
            )
            if ok:
                await self.db.update_token(
                    token.id,
                    proxy_url=cand_url,
                    captcha_proxy_url=cand_url,
                )
                self._consecutive_failures[token.id] = 0
                self._consecutive_risk_rejections[token.id] = 0
                now_iso = datetime.now(timezone.utc).isoformat()
                event = {
                    "at": now_iso,
                    "from": current_policy,
                    "to": candidate,
                    "reason": str(reason)[:180],
                }
                self._last_failover[token.id] = event
                self._last_status[token.id] = f"failed_over_to:{candidate}"
                msg = (
                    f"[EGRESS_FAILOVER] Token {token.id} ({token.email}) promoted "
                    f"{current_policy} -> {candidate} (reason={event['reason']})"
                )
                print(msg, flush=True)
                debug_logger.log_warning(msg)
                if self.alert_notifier is not None:
                    if hasattr(self.alert_notifier, "mark_recovered"):
                        self.alert_notifier.mark_recovered(
                            "egress_degraded",
                            dedup_key=f"token:{token.id}:{current_policy or 'default'}",
                            title=f"Egress recovered via failover for token #{token.id}",
                            message=(
                                f"Token {token.id} ({token.email}) failed over from "
                                f"{current_policy} to {candidate}."
                            ),
                            details={
                                "token_id": token.id,
                                "from": current_policy,
                                "to": candidate,
                            },
                        )
                    self.alert_notifier.notify(
                        "egress_failover",
                        title=f"Egress failover for token #{token.id}",
                        message=(
                            f"Token {token.id} ({token.email}) switched egress "
                            f"{current_policy} -> {candidate} (reason={event['reason']})"
                        ),
                        severity="warning",
                        dedup_key=f"token:{token.id}:{candidate}",
                        details={
                            "token_id": token.id,
                            "email": token.email,
                            "from": current_policy,
                            "to": candidate,
                            "reason": event["reason"],
                        },
                    )
                return candidate
            debug_logger.log_warning(
                f"[EGRESS_FAILOVER] Candidate {candidate} unhealthy for token {token.id}: {err}"
            )
        return None

    async def _handle_failure(
        self,
        token: Any,
        cfg: Dict[str, Any],
        reason: str,
        *,
        failed_proxy_url: Optional[str] = None,
    ) -> Optional[str]:
        threshold = max(1, int(cfg.get("failure_threshold") or 3))
        failed_policy = (
            extract_proxy_policy(failed_proxy_url) if failed_proxy_url else ""
        )
        async with self._get_lock(token.id):
            fresh = await self.db.get_token(token.id)
            if not fresh or not fresh.is_active:
                return None
            current_policy = extract_proxy_policy(getattr(fresh, "proxy_url", None))
            if failed_policy and current_policy and failed_policy != current_policy:
                debug_logger.log_info(
                    f"[EGRESS_FAILOVER] Ignoring stale proxy failure for token {token.id}: "
                    f"failed_policy={failed_policy} != current_policy={current_policy}"
                )
                return None
            count = self._consecutive_failures.get(token.id, 0) + 1
            self._consecutive_failures[token.id] = count
            self._last_status[token.id] = f"error({count}/{threshold}): {str(reason)[:100]}"
            self._last_check_at[token.id] = datetime.now(timezone.utc).isoformat()
            if self.alert_notifier is not None and hasattr(
                self.alert_notifier, "notify_delayed"
            ):
                self.alert_notifier.notify_delayed(
                    "egress_degraded",
                    title=f"Egress proxy degraded for token #{token.id}",
                    message=(
                        f"Token {token.id} ({fresh.email}) egress {current_policy or 'default'} "
                        f"failed health check ({count}/{threshold}): {str(reason)[:180]}"
                    ),
                    severity="warning",
                    dedup_key=f"token:{token.id}:{current_policy or 'default'}",
                    details={
                        "token_id": token.id,
                        "email": fresh.email,
                        "policy": current_policy or "default",
                        "consecutive_failures": count,
                        "threshold": threshold,
                        "reason": str(reason)[:180],
                    },
                )
            host_unreachable = _is_proxy_host_unreachable_error(reason)
            if count >= threshold or _is_hard_tunnel_failure(reason):
                if current_policy and not host_unreachable:
                    self.trip_slot_breaker(current_policy, reason)
                return await self._promote_backup_locked(
                    fresh, cfg, reason, proxy_host_error=host_unreachable
                )
            return None

    async def record_proxy_failure(
        self,
        token_id: int,
        reason: str,
        *,
        failed_proxy_url: Optional[str] = None,
    ) -> Optional[str]:
        cfg = self._load_config()
        if not cfg.get("enabled"):
            return None
        token = await self.db.get_token(token_id)
        if not token or not token.is_active:
            return None
        return await self._handle_failure(
            token, cfg, reason, failed_proxy_url=failed_proxy_url
        )

    def record_generation_success(
        self, token_id: int, *, proxy_url: Optional[str] = None
    ) -> None:
        """Reset consecutive risk-rejection streak and close egress slot breaker on clean success."""
        self._consecutive_risk_rejections[token_id] = 0
        self._consecutive_failures[token_id] = 0
        policy = extract_proxy_policy(proxy_url) if proxy_url else None
        if policy:
            self.reset_slot_breaker(policy)
        if self.alert_notifier is not None and hasattr(
            self.alert_notifier, "mark_recovered"
        ):
            self.alert_notifier.mark_recovered(
                "egress_degraded",
                dedup_key=f"token:{token_id}:{policy or 'default'}",
                title=f"Egress recovered for token #{token_id}",
                message=f"Token {token_id} completed a clean generation on {policy or 'default'}.",
                details={"token_id": token_id, "policy": policy or "default"},
            )

    async def record_risk_rejection(
        self,
        token_id: int,
        reason: str,
        *,
        failed_proxy_url: Optional[str] = None,
    ) -> Optional[str]:
        """Rotate to a clean same-region egress slot after repeated risk/TOO_MUCH_TRAFFIC rejections."""
        cfg = self._load_config()
        if not cfg.get("enabled"):
            return None
        threshold = max(1, int(cfg.get("risk_failure_threshold") or 3))
        cooldown = max(60.0, float(cfg.get("risk_rotate_cooldown_seconds") or 600))
        failed_policy = (
            extract_proxy_policy(failed_proxy_url) if failed_proxy_url else ""
        )
        async with self._get_lock(token_id):
            fresh = await self.db.get_token(token_id)
            if not fresh or not fresh.is_active:
                return None
            current_policy = extract_proxy_policy(getattr(fresh, "proxy_url", None))
            if failed_policy and current_policy and failed_policy != current_policy:
                debug_logger.log_info(
                    f"[EGRESS_FAILOVER] Ignoring stale risk rejection for token {token_id}: "
                    f"failed_policy={failed_policy} != current_policy={current_policy}"
                )
                return None
            count = self._consecutive_risk_rejections.get(token_id, 0) + 1
            self._consecutive_risk_rejections[token_id] = count
            is_too_much_traffic = "too_much_traffic" in str(reason or "").lower()
            if current_policy and (count >= threshold or is_too_much_traffic):
                self.trip_slot_breaker(current_policy, reason)
            if count < threshold:
                return None
            now_mono = time.monotonic()
            last_rot = self._last_risk_rotation_mono.get(token_id)
            if last_rot is not None and (now_mono - last_rot) < cooldown:
                return None
            promoted = await self._promote_backup_locked(
                fresh, cfg, f"risk_rejection({count}): {str(reason)[:140]}"
            )
            if promoted:
                self._last_risk_rotation_mono[token_id] = now_mono
            return promoted

    async def check_all_active_tokens(self) -> Dict[str, Any]:
        cfg = self._load_config()
        if not cfg.get("enabled"):
            return {"enabled": False, "checked": 0}
        probe_url = str(cfg.get("probe_url") or "https://flow.google.com/robots.txt")
        probe_timeout = int(cfg.get("probe_timeout_seconds") or 10)
        tokens = await self.db.get_all_tokens()
        checked = 0
        failovers = []
        for token in tokens:
            if not token.is_active or not token.proxy_url:
                continue
            chain = self._get_chain_for_token(token, cfg)
            if not chain:
                continue
            checked += 1
            ok, err = await self.probe_proxy(
                token.proxy_url, probe_url=probe_url, timeout=probe_timeout
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            if ok:
                self._consecutive_failures[token.id] = 0
                self._last_check_at[token.id] = now_iso
                self._last_status[token.id] = "ok"
                if self.alert_notifier is not None and hasattr(
                    self.alert_notifier, "mark_recovered"
                ):
                    current_policy = extract_proxy_policy(getattr(token, "proxy_url", None))
                    self.alert_notifier.mark_recovered(
                        "egress_degraded",
                        dedup_key=f"token:{token.id}:{current_policy or 'default'}",
                        title=f"Egress health restored for token #{token.id}",
                        message=(
                            f"Token {token.id} ({token.email}) egress {current_policy or 'default'} "
                            f"passed probe."
                        ),
                        details={
                            "token_id": token.id,
                            "policy": current_policy or "default",
                        },
                    )
            else:
                promoted = await self._handle_failure(
                    token,
                    cfg,
                    err or "probe_failed",
                    failed_proxy_url=token.proxy_url,
                )
                if promoted:
                    failovers.append({"token_id": token.id, "promoted": promoted})
        return {"enabled": True, "checked": checked, "failovers": failovers}

    async def _loop(self) -> None:
        while True:
            cfg = self._load_config()
            interval = max(30, int(cfg.get("check_interval_seconds") or 120))
            await asyncio.sleep(interval)
            try:
                await self.check_all_active_tokens()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                debug_logger.log_error(f"[EGRESS_FAILOVER] Loop error: {e}")

    def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if not task or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def get_status(self) -> Dict[str, Any]:
        cfg = self._load_config()
        tokens = await self.db.get_all_tokens()
        items = []
        for t in tokens:
            items.append(
                {
                    "id": t.id,
                    "email": t.email,
                    "is_active": bool(t.is_active),
                    "current_policy": extract_proxy_policy(t.proxy_url),
                    "chain": self._get_chain_for_token(t, cfg),
                    "consecutive_failures": self._consecutive_failures.get(t.id, 0),
                    "consecutive_risk_rejections": self._consecutive_risk_rejections.get(t.id, 0),
                    "last_check_at": self._last_check_at.get(t.id),
                    "last_status": self._last_status.get(t.id),
                    "last_failover": self._last_failover.get(t.id),
                }
            )
        return {
            "enabled": bool(cfg.get("enabled")),
            "check_interval_seconds": int(cfg.get("check_interval_seconds") or 120),
            "failure_threshold": int(cfg.get("failure_threshold") or 3),
            "open_slot_breakers": self.get_open_slot_breakers(),
            "tokens": items,
        }
