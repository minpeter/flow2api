"""Same-region egress slot health monitoring and automatic failover."""

import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from curl_cffi.requests import AsyncSession

from ..core.database import Database
from ..core.logger import debug_logger, redact_proxy_url as _redact_proxy_url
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
    if "://" not in raw:
        return raw
    try:
        parsed = urlparse(raw)
        if parsed.username:
            if "=" in parsed.username:
                return parsed.username
            scheme = (parsed.scheme or "http").lower()
            host = (parsed.hostname or "").lower()
            port = f":{parsed.port}" if parsed.port else ""
            user_hash = hashlib.sha256(parsed.username.encode("utf-8")).hexdigest()[:10]
            return f"{scheme}://{host}{port}#u={user_hash}"
        if parsed.scheme and parsed.hostname:
            scheme = parsed.scheme.lower()
            host = parsed.hostname.lower()
            port = f":{parsed.port}" if parsed.port else ""
            frag = f"#{parsed.fragment}" if parsed.fragment else ""
            return f"{scheme}://{host}{port}{frag}"
    except Exception:
        pass
    return _redact_proxy_url(raw)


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
        self._promotion_lock = asyncio.Lock()
        self._pending_slots: Set[str] = set()
        self._consecutive_failures: Dict[int, int] = {}
        self._consecutive_host_failures: Dict[int, int] = {}
        self._consecutive_risk_rejections: Dict[int, int] = {}
        self._last_risk_rotation_mono: Dict[int, float] = {}
        # Per-egress-slot circuit breaker: policy -> {"level": int, "open_until": float, "reason": str}
        self._slot_breaker: Dict[str, Dict[str, Any]] = {}
        self._last_check_at: Dict[int, str] = {}
        self._last_status: Dict[int, str] = {}
        self._last_failover: Dict[int, Dict[str, Any]] = {}

    def _normalize_breaker_key(self, policy: Optional[str]) -> str:
        return extract_proxy_policy(policy)

    def is_slot_breaker_open(self, policy: str) -> bool:
        key = self._normalize_breaker_key(policy)
        if not key:
            return False
        entry = self._slot_breaker.get(key)
        if not entry:
            return False
        if time.monotonic() >= float(entry.get("open_until") or 0.0):
            return False
        return True

    def trip_slot_breaker(self, policy: str, reason: str) -> float:
        """Open/escalate per-slot exponential circuit breaker (2m -> 4m -> 8m -> 16m -> 30m)."""
        key = self._normalize_breaker_key(policy)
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
        safe_reason = _redact_proxy_url(str(reason or ""))[:180]
        self._slot_breaker[key] = {
            "level": level,
            "open_until": now + cooldown_s,
            "tripped_at": datetime.now(timezone.utc).isoformat(),
            "reason": safe_reason,
        }
        debug_logger.log_warning(
            f"[EGRESS_BREAKER] Slot {_redact_proxy_url(key)} circuit breaker OPEN level={level} "
            f"for {int(cooldown_s)}s (reason={safe_reason[:140]})"
        )
        return cooldown_s

    def reset_slot_breaker(self, policy: str) -> None:
        key = self._normalize_breaker_key(policy)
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
                        "policy": _redact_proxy_url(policy),
                        "level": int(entry.get("level") or 1),
                        "remaining_seconds": int(rem),
                        "tripped_at": entry.get("tripped_at"),
                        "reason": _redact_proxy_url(entry.get("reason") or ""),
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

    def _has_alternate_host_candidate(self, token: Any, cfg: Dict[str, Any]) -> bool:
        current_host_port = _extract_proxy_host_port(getattr(token, "proxy_url", None))
        if current_host_port is None:
            return False
        for candidate in self._get_chain_for_token(token, cfg):
            cand_url = self._build_proxy_url(candidate, cfg)
            cand_host_port = _extract_proxy_host_port(cand_url)
            if cand_host_port is not None and cand_host_port != current_host_port:
                return True
        return False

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
        resolved_chain = [
            (cand, self._build_proxy_url(cand, cfg)) for cand in chain
        ]
        resolved_entries = [
            (cand, cand_url, extract_proxy_policy(cand_url))
            for cand, cand_url in resolved_chain
        ]

        # Order candidates starting after current policy, wrapping around, skipping current & other tokens' active slots
        current_idx: Optional[int] = None
        for idx, (cand, _cand_url, cand_policy) in enumerate(resolved_entries):
            if cand_policy == current_policy or cand == current_policy:
                current_idx = idx
                break
        if current_idx is not None:
            ordered = resolved_entries[current_idx + 1 :] + resolved_entries[:current_idx]
        else:
            ordered = list(resolved_entries)

        probe_url = str(cfg.get("probe_url") or "https://flow.google.com/robots.txt")
        probe_timeout = int(cfg.get("probe_timeout_seconds") or 10)
        safe_from = _redact_proxy_url(current_policy)

        for candidate, cand_url, cand_policy in ordered:
            if cand_policy == current_policy or candidate == current_policy:
                continue
            safe_cand = _redact_proxy_url(candidate)
            if self.is_slot_breaker_open(cand_policy) or self.is_slot_breaker_open(candidate):
                debug_logger.log_info(
                    f"[EGRESS_FAILOVER] Skipping candidate {safe_cand} for token {token.id}: "
                    f"slot risk circuit breaker is OPEN"
                )
                continue
            if (
                proxy_host_error
                and current_host_port is not None
                and _extract_proxy_host_port(cand_url) == current_host_port
            ):
                debug_logger.log_info(
                    f"[EGRESS_FAILOVER] Skipping same-host candidate {safe_cand} for token {token.id} "
                    f"on proxy-host unreachable error ({current_host_port[0]}:{current_host_port[1]})"
                )
                continue

            is_exclusive_slot = cand_policy.startswith("slot=") or candidate.startswith("slot=")
            reserved_slot: Optional[str] = None
            async with self._promotion_lock:
                if is_exclusive_slot:
                    all_tokens = await self.db.get_all_tokens()
                    other_in_use = {
                        extract_proxy_policy(t.proxy_url)
                        for t in all_tokens
                        if t.id != token.id and t.proxy_url
                    }
                    if cand_policy in other_in_use or cand_policy in self._pending_slots:
                        continue
                    self._pending_slots.add(cand_policy)
                    reserved_slot = cand_policy

            try:
                ok, err = await self.probe_proxy(
                    cand_url, probe_url=probe_url, timeout=probe_timeout
                )
                if ok:
                    promoted_ok = True
                    async with self._promotion_lock:
                        if is_exclusive_slot:
                            all_tokens = await self.db.get_all_tokens()
                            other_in_use = {
                                extract_proxy_policy(t.proxy_url)
                                for t in all_tokens
                                if t.id != token.id and t.proxy_url
                            }
                            if cand_policy in other_in_use:
                                promoted_ok = False
                        if promoted_ok:
                            await self.db.update_token(
                                token.id,
                                proxy_url=cand_url,
                                captcha_proxy_url=cand_url,
                            )
                            if reserved_slot is not None:
                                self._pending_slots.discard(reserved_slot)
                                reserved_slot = None
                    if not promoted_ok:
                        continue
                    self._consecutive_failures[token.id] = 0
                    self._consecutive_host_failures[token.id] = 0
                    self._consecutive_risk_rejections[token.id] = 0
                    now_iso = datetime.now(timezone.utc).isoformat()
                    safe_reason = _redact_proxy_url(str(reason))[:180]
                    event = {
                        "at": now_iso,
                        "from": safe_from,
                        "to": safe_cand,
                        "reason": safe_reason,
                    }
                    self._last_failover[token.id] = event
                    self._last_status[token.id] = f"failed_over_to:{safe_cand}"
                    msg = (
                        f"[EGRESS_FAILOVER] Token {token.id} ({token.email}) promoted "
                        f"{safe_from} -> {safe_cand} (reason={event['reason']})"
                    )
                    print(msg, flush=True)
                    debug_logger.log_warning(msg)
                    if self.alert_notifier is not None:
                        if hasattr(self.alert_notifier, "mark_recovered"):
                            self.alert_notifier.mark_recovered(
                                "egress_degraded",
                                dedup_key=f"token:{token.id}:{safe_from or 'default'}",
                                title=f"Egress recovered via failover for token #{token.id}",
                                message=(
                                    f"Token {token.id} ({token.email}) failed over from "
                                    f"{safe_from} to {safe_cand}."
                                ),
                                details={
                                    "token_id": token.id,
                                    "from": safe_from,
                                    "to": safe_cand,
                                },
                            )
                        self.alert_notifier.notify(
                            "egress_failover",
                            title=f"Egress failover for token #{token.id}",
                            message=(
                                f"Token {token.id} ({token.email}) switched egress "
                                f"{safe_from} -> {safe_cand} (reason={event['reason']})"
                            ),
                            severity="warning",
                            dedup_key=f"token:{token.id}:{safe_cand}",
                            details={
                                "token_id": token.id,
                                "email": token.email,
                                "from": safe_from,
                                "to": safe_cand,
                                "reason": event["reason"],
                            },
                        )
                    return candidate
                debug_logger.log_warning(
                    f"[EGRESS_FAILOVER] Candidate {safe_cand} unhealthy for token {token.id}: "
                    f"{_redact_proxy_url(str(err))}"
                )
            finally:
                if reserved_slot is not None:
                    async with self._promotion_lock:
                        self._pending_slots.discard(reserved_slot)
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
        safe_reason = _redact_proxy_url(str(reason))
        async with self._get_lock(token.id):
            fresh = await self.db.get_token(token.id)
            if not fresh or not fresh.is_active:
                return None
            current_policy = extract_proxy_policy(getattr(fresh, "proxy_url", None))
            if failed_policy and current_policy and failed_policy != current_policy:
                debug_logger.log_info(
                    f"[EGRESS_FAILOVER] Ignoring stale proxy failure for token {token.id}: "
                    f"failed_policy={_redact_proxy_url(failed_policy)} != current_policy={_redact_proxy_url(current_policy)}"
                )
                return None
            safe_policy = _redact_proxy_url(current_policy) or "default"
            host_unreachable = _is_proxy_host_unreachable_error(reason)
            now_iso = datetime.now(timezone.utc).isoformat()
            self._last_check_at[token.id] = now_iso

            if host_unreachable:
                has_alt_host = self._has_alternate_host_candidate(fresh, cfg)
                if not has_alt_host:
                    # Same-host DNS/TCP blip: do NOT accumulate _consecutive_failures
                    # so recovery followed by a single transient error won't trip failover.
                    self._last_status[token.id] = (
                        f"proxy_host_unreachable: {safe_reason[:100]}"
                    )
                    if self.alert_notifier is not None and hasattr(
                        self.alert_notifier, "notify_delayed"
                    ):
                        self.alert_notifier.notify_delayed(
                            "egress_degraded",
                            title=f"Egress proxy host unreachable for token #{token.id}",
                            message=(
                                f"Token {token.id} ({fresh.email}) egress {safe_policy} "
                                f"gateway unreachable (same-host chain, skipping rotation): "
                                f"{safe_reason[:180]}"
                            ),
                            severity="warning",
                            dedup_key=f"token:{token.id}:{safe_policy}",
                            details={
                                "token_id": token.id,
                                "email": fresh.email,
                                "policy": safe_policy,
                                "consecutive_failures": self._consecutive_failures.get(token.id, 0),
                                "threshold": threshold,
                                "reason": safe_reason[:180],
                            },
                        )
                    return None
                host_count = self._consecutive_host_failures.get(token.id, 0) + 1
                self._consecutive_host_failures[token.id] = host_count
                self._last_status[token.id] = (
                    f"host_error({host_count}/{threshold}): {safe_reason[:100]}"
                )
                if self.alert_notifier is not None and hasattr(
                    self.alert_notifier, "notify_delayed"
                ):
                    self.alert_notifier.notify_delayed(
                        "egress_degraded",
                        title=f"Egress proxy degraded for token #{token.id}",
                        message=(
                            f"Token {token.id} ({fresh.email}) egress {safe_policy} "
                            f"failed host health check ({host_count}/{threshold}): {safe_reason[:180]}"
                        ),
                        severity="warning",
                        dedup_key=f"token:{token.id}:{safe_policy}",
                        details={
                            "token_id": token.id,
                            "email": fresh.email,
                            "policy": safe_policy,
                            "consecutive_failures": host_count,
                            "threshold": threshold,
                            "reason": safe_reason[:180],
                        },
                    )
                if host_count >= threshold:
                    return await self._promote_backup_locked(
                        fresh, cfg, reason, proxy_host_error=True
                    )
                return None

            self._consecutive_host_failures[token.id] = 0
            count = self._consecutive_failures.get(token.id, 0) + 1
            self._consecutive_failures[token.id] = count
            self._last_status[token.id] = f"error({count}/{threshold}): {safe_reason[:100]}"
            if self.alert_notifier is not None and hasattr(
                self.alert_notifier, "notify_delayed"
            ):
                self.alert_notifier.notify_delayed(
                    "egress_degraded",
                    title=f"Egress proxy degraded for token #{token.id}",
                    message=(
                        f"Token {token.id} ({fresh.email}) egress {safe_policy} "
                        f"failed health check ({count}/{threshold}): {safe_reason[:180]}"
                    ),
                    severity="warning",
                    dedup_key=f"token:{token.id}:{safe_policy}",
                    details={
                        "token_id": token.id,
                        "email": fresh.email,
                        "policy": safe_policy,
                        "consecutive_failures": count,
                        "threshold": threshold,
                        "reason": safe_reason[:180],
                    },
                )
            if count >= threshold or _is_hard_tunnel_failure(reason):
                if current_policy:
                    self.trip_slot_breaker(current_policy, reason)
                return await self._promote_backup_locked(
                    fresh, cfg, reason, proxy_host_error=False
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
        self._consecutive_host_failures[token_id] = 0
        policy = extract_proxy_policy(proxy_url) if proxy_url else None
        if policy:
            self.reset_slot_breaker(policy)
        safe_policy = _redact_proxy_url(policy) if policy else "default"
        if self.alert_notifier is not None and hasattr(
            self.alert_notifier, "mark_recovered"
        ):
            self.alert_notifier.mark_recovered(
                "egress_degraded",
                dedup_key=f"token:{token_id}:{safe_policy}",
                title=f"Egress recovered for token #{token_id}",
                message=f"Token {token_id} completed a clean generation on {safe_policy}.",
                details={"token_id": token_id, "policy": safe_policy},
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
                    f"failed_policy={_redact_proxy_url(failed_policy)} != current_policy={_redact_proxy_url(current_policy)}"
                )
                return None
            count = self._consecutive_risk_rejections.get(token_id, 0) + 1
            self._consecutive_risk_rejections[token_id] = count
            now_mono = time.monotonic()
            last_rot = self._last_risk_rotation_mono.get(token_id)
            in_cooldown = last_rot is not None and (now_mono - last_rot) < cooldown
            is_too_much_traffic = "too_much_traffic" in str(reason or "").lower()
            if (
                current_policy
                and not in_cooldown
                and (count >= threshold or is_too_much_traffic)
            ):
                self.trip_slot_breaker(current_policy, reason)
            if count < threshold:
                return None
            if in_cooldown:
                return None
            promoted = await self._promote_backup_locked(
                fresh,
                cfg,
                f"risk_rejection({count}): {_redact_proxy_url(str(reason))[:140]}",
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
                async with self._get_lock(token.id):
                    fresh = await self.db.get_token(token.id)
                    if (
                        not fresh
                        or not fresh.is_active
                        or getattr(fresh, "proxy_url", None) != token.proxy_url
                    ):
                        debug_logger.log_info(
                            f"[EGRESS_FAILOVER] Ignoring stale health probe OK for token {token.id}: "
                            f"proxy changed during probe"
                        )
                        continue
                    self._consecutive_failures[token.id] = 0
                    self._consecutive_host_failures[token.id] = 0
                    self._last_check_at[token.id] = now_iso
                    self._last_status[token.id] = "ok"
                    if self.alert_notifier is not None and hasattr(
                        self.alert_notifier, "mark_recovered"
                    ):
                        current_policy = extract_proxy_policy(
                            getattr(fresh, "proxy_url", None)
                        )
                        safe_policy = _redact_proxy_url(current_policy) or "default"
                        self.alert_notifier.mark_recovered(
                            "egress_degraded",
                            dedup_key=f"token:{token.id}:{safe_policy}",
                            title=f"Egress health restored for token #{token.id}",
                            message=(
                                f"Token {token.id} ({fresh.email}) egress {safe_policy} "
                                f"passed probe."
                            ),
                            details={
                                "token_id": token.id,
                                "policy": safe_policy,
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
                    failovers.append({"token_id": token.id, "promoted": _redact_proxy_url(promoted)})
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
            last_failover = self._last_failover.get(t.id)
            if isinstance(last_failover, dict):
                safe_failover = {
                    **last_failover,
                    "from": _redact_proxy_url(last_failover.get("from")),
                    "to": _redact_proxy_url(last_failover.get("to")),
                    "reason": _redact_proxy_url(last_failover.get("reason")),
                }
            else:
                safe_failover = last_failover
            last_status = self._last_status.get(t.id)
            items.append(
                {
                    "id": t.id,
                    "email": t.email,
                    "is_active": bool(t.is_active),
                    "current_policy": _redact_proxy_url(extract_proxy_policy(t.proxy_url)),
                    "chain": [_redact_proxy_url(c) for c in self._get_chain_for_token(t, cfg)],
                    "consecutive_failures": self._consecutive_failures.get(t.id, 0),
                    "consecutive_risk_rejections": self._consecutive_risk_rejections.get(t.id, 0),
                    "last_check_at": self._last_check_at.get(t.id),
                    "last_status": _redact_proxy_url(last_status) if last_status is not None else None,
                    "last_failover": safe_failover,
                }
            )
        return {
            "enabled": bool(cfg.get("enabled")),
            "check_interval_seconds": int(cfg.get("check_interval_seconds") or 120),
            "failure_threshold": int(cfg.get("failure_threshold") or 3),
            "open_slot_breakers": self.get_open_slot_breakers(),
            "tokens": items,
        }
