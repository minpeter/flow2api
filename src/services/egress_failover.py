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
    "curl: (56)",
    "curl: (7)",
    "curl: (28)",
    "curl: (35)",
    "curl: (52)",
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
        self._last_check_at: Dict[int, str] = {}
        self._last_status: Dict[int, str] = {}
        self._last_failover: Dict[int, Dict[str, Any]] = {}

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
        self, token: Any, cfg: Dict[str, Any], reason: str
    ) -> Optional[str]:
        chain = self._get_chain_for_token(token, cfg)
        if not chain:
            return None

        current_policy = extract_proxy_policy(getattr(token, "proxy_url", None))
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
            cand_url = self._build_proxy_url(candidate, cfg)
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
        self, token: Any, cfg: Dict[str, Any], reason: str
    ) -> Optional[str]:
        threshold = max(1, int(cfg.get("failure_threshold") or 3))
        async with self._get_lock(token.id):
            fresh = await self.db.get_token(token.id)
            if not fresh or not fresh.is_active:
                return None
            count = self._consecutive_failures.get(token.id, 0) + 1
            self._consecutive_failures[token.id] = count
            self._last_status[token.id] = f"error({count}/{threshold}): {str(reason)[:100]}"
            self._last_check_at[token.id] = datetime.now(timezone.utc).isoformat()
            if count >= threshold:
                return await self._promote_backup_locked(fresh, cfg, reason)
            return None

    async def record_proxy_failure(self, token_id: int, reason: str) -> Optional[str]:
        cfg = self._load_config()
        if not cfg.get("enabled"):
            return None
        token = await self.db.get_token(token_id)
        if not token or not token.is_active:
            return None
        return await self._handle_failure(token, cfg, reason)

    def record_generation_success(self, token_id: int) -> None:
        """Reset consecutive risk-rejection streak once a generation succeeds on this egress."""
        self._consecutive_risk_rejections[token_id] = 0

    async def record_risk_rejection(self, token_id: int, reason: str) -> Optional[str]:
        """Rotate to a clean same-region egress slot after repeated risk/TOO_MUCH_TRAFFIC rejections."""
        cfg = self._load_config()
        if not cfg.get("enabled"):
            return None
        threshold = max(1, int(cfg.get("risk_failure_threshold") or 3))
        cooldown = max(60.0, float(cfg.get("risk_rotate_cooldown_seconds") or 600))
        async with self._get_lock(token_id):
            fresh = await self.db.get_token(token_id)
            if not fresh or not fresh.is_active:
                return None
            count = self._consecutive_risk_rejections.get(token_id, 0) + 1
            self._consecutive_risk_rejections[token_id] = count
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
            else:
                promoted = await self._handle_failure(token, cfg, err or "probe_failed")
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
            "tokens": items,
        }
