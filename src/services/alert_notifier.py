"""Real-time alert notification hook with cooldown deduplication and ring buffer."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from curl_cffi.requests import AsyncSession

from ..core.logger import debug_logger

DEFAULT_ALERTS_CONFIG_PATH = Path("config/alerts.json")
DEFAULT_COOLDOWN_SECONDS = 900
DEFAULT_GRACE_SECONDS = 2100
DEFAULT_MIN_VIDEO_TOKENS = 2
RECENT_ALERTS_MAXLEN = 50

_SENSITIVE_KEY_MARKERS = (
    "cookie",
    "password",
    "secret",
    "bot_token",
    "authorization",
    "api_key",
    "webhook_url",
)

_COOKIE_VALUE_PATTERNS = (
    re.compile(
        r"(__Secure-[A-Za-z0-9_.-]+|SID|HSID|SSID|APISID|SAPISID|OSID|SIDCC)\s*=\s*[^;\s,'\"]+",
        re.IGNORECASE,
    ),
    re.compile(r"(bot\d+:[A-Za-z0-9_-]{20,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]{12,})", re.IGNORECASE),
)


def _redact_sensitive_text(value: Any, limit: int = 600) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    for pattern in _COOKIE_VALUE_PATTERNS:
        text = pattern.sub(lambda m: f"{m.group(1).split('=')[0]}=[REDACTED]" if "=" in m.group(0) else "[REDACTED]", text)
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _sanitize_details(details: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(details, dict):
        return {}
    sanitized: Dict[str, Any] = {}
    for key, value in details.items():
        key_str = str(key)
        lowered = key_str.lower()
        if any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS):
            # Allow safe boolean/list-of-cookie-names fields explicitly
            if key_str in {"dbsc_cookie_names", "has_dbsc_cookies"}:
                sanitized[key_str] = value
            else:
                sanitized[key_str] = "[REDACTED]"
            continue
        if isinstance(value, str):
            sanitized[key_str] = _redact_sensitive_text(value, limit=300)
        elif isinstance(value, (int, float, bool)) or value is None:
            sanitized[key_str] = value
        elif isinstance(value, list):
            sanitized[key_str] = [
                _redact_sensitive_text(item, limit=120) if isinstance(item, str) else item
                for item in value[:20]
            ]
        elif isinstance(value, dict):
            sanitized[key_str] = _sanitize_details(value)
        else:
            sanitized[key_str] = _redact_sensitive_text(value, limit=200)
    return sanitized


class AlertNotifier:
    """Best-effort real-time alert dispatcher with in-memory ring buffer and cooldown deduplication."""

    def __init__(
        self,
        config_path: Path = DEFAULT_ALERTS_CONFIG_PATH,
        *,
        max_recent: int = RECENT_ALERTS_MAXLEN,
    ):
        self.config_path = Path(config_path)
        self._recent_alerts: Deque[Dict[str, Any]] = deque(maxlen=max(1, int(max_recent)))
        self._cooldowns: Dict[Tuple[str, str], float] = {}
        self._pending_tasks: Set[asyncio.Task] = set()
        # Delayed anti-flap alerts: (event_type, dedup_key) -> scheduled asyncio.Task
        self._delayed_tasks: Dict[Tuple[str, str], asyncio.Task] = {}
        # Active alert latches for edge-triggered recovery notifications
        self._active_latches: Set[Tuple[str, str]] = set()

    def _load_config(self) -> Dict[str, Any]:
        file_cfg: Dict[str, Any] = {}
        if self.config_path.exists():
            try:
                parsed = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    file_cfg = parsed
            except Exception as exc:
                debug_logger.log_warning(
                    f"[ALERTS] Failed reading {self.config_path}: {exc}"
                )

        enabled = bool(file_cfg.get("enabled", True))
        env_enabled = os.environ.get("FLOW2API_ALERTS_ENABLED")
        if env_enabled is not None and env_enabled.strip() != "":
            enabled = env_enabled.strip().lower() in {"1", "true", "yes", "on"}

        webhook_url = str(
            os.environ.get("FLOW2API_ALERT_WEBHOOK_URL")
            or file_cfg.get("webhook_url")
            or ""
        ).strip()
        telegram_bot_token = str(
            os.environ.get("FLOW2API_ALERT_TELEGRAM_BOT_TOKEN")
            or file_cfg.get("telegram_bot_token")
            or ""
        ).strip()
        telegram_chat_id = str(
            os.environ.get("FLOW2API_ALERT_TELEGRAM_CHAT_ID")
            or file_cfg.get("telegram_chat_id")
            or ""
        ).strip()

        raw_cooldown = os.environ.get("FLOW2API_ALERT_COOLDOWN_SECONDS")
        if raw_cooldown is None or raw_cooldown.strip() == "":
            raw_cooldown = file_cfg.get("cooldown_seconds", DEFAULT_COOLDOWN_SECONDS)
        try:
            cooldown_seconds = max(0, int(raw_cooldown))
        except Exception:
            cooldown_seconds = DEFAULT_COOLDOWN_SECONDS

        raw_min_video = os.environ.get("FLOW2API_ALERT_MIN_VIDEO_TOKENS")
        if raw_min_video is None or raw_min_video.strip() == "":
            raw_min_video = file_cfg.get("min_video_tokens", DEFAULT_MIN_VIDEO_TOKENS)
        try:
            min_video_tokens = max(0, int(raw_min_video))
        except Exception:
            min_video_tokens = DEFAULT_MIN_VIDEO_TOKENS

        try:
            timeout_seconds = max(2, min(30, int(file_cfg.get("timeout_seconds", 10))))
        except Exception:
            timeout_seconds = 10

        webhook_secret = str(
            os.environ.get("FLOW2API_ALERT_WEBHOOK_SECRET")
            or file_cfg.get("webhook_secret")
            or ""
        ).strip()
        raw_grace = os.environ.get("FLOW2API_ALERT_GRACE_SECONDS")
        if raw_grace is None or raw_grace.strip() == "":
            raw_grace = file_cfg.get("grace_seconds", DEFAULT_GRACE_SECONDS)
        try:
            grace_seconds = max(0, int(raw_grace))
        except Exception:
            grace_seconds = DEFAULT_GRACE_SECONDS

        return {
            "enabled": enabled,
            "webhook_url": webhook_url,
            "webhook_secret": webhook_secret,
            "telegram_bot_token": telegram_bot_token,
            "telegram_chat_id": telegram_chat_id,
            "cooldown_seconds": cooldown_seconds,
            "grace_seconds": grace_seconds,
            "min_video_tokens": min_video_tokens,
            "timeout_seconds": timeout_seconds,
        }

    def get_min_video_tokens(self) -> int:
        return int(self._load_config()["min_video_tokens"])

    def _is_in_cooldown(
        self, event_type: str, dedup_key: str, cooldown_seconds: int, now: float
    ) -> bool:
        if cooldown_seconds <= 0:
            return False
        key = (event_type, dedup_key)
        last_sent = self._cooldowns.get(key)
        if last_sent is None:
            return False
        return (now - last_sent) < cooldown_seconds

    def _format_text(self, record: Dict[str, Any]) -> str:
        severity = str(record.get("severity") or "warning").upper()
        event = str(record.get("event") or "alert")
        title = str(record.get("title") or event)
        message = str(record.get("message") or "")
        lines = [f"[Flow2API][{severity}] {title} ({event})"]
        if message:
            lines.append(message)
        return "\n".join(lines)

    async def _post_json(
        self,
        url: str,
        payload: Dict[str, Any],
        *,
        timeout: int = 10,
        hmac_secret: str = "",
    ) -> Tuple[bool, str]:
        try:
            raw_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if hmac_secret:
                sig = hmac.new(
                    hmac_secret.encode("utf-8"), raw_body, hashlib.sha256
                ).hexdigest()
                headers["X-Webhook-Signature"] = f"sha256={sig}"
            async with AsyncSession(trust_env=False) as session:
                resp = await session.post(
                    url,
                    data=raw_body,
                    headers=headers,
                    timeout=timeout,
                )
                status = int(getattr(resp, "status_code", 0) or 0)
                if 200 <= status < 300:
                    return True, f"HTTP {status}"
                return False, f"HTTP {status}"
        except Exception as exc:
            return False, _redact_sensitive_text(f"{type(exc).__name__}: {exc}", limit=180)

    async def _deliver_record(
        self, record: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        cfg = cfg or self._load_config()
        timeout = int(cfg.get("timeout_seconds") or 10)
        formatted_text = self._format_text(record)
        results: Dict[str, Any] = {}

        webhook_url = str(cfg.get("webhook_url") or "").strip()
        if webhook_url:
            webhook_payload = {
                "event": record["event"],
                "severity": record["severity"],
                "title": record["title"],
                "message": record["message"],
                "details": record["details"],
                "timestamp": record["timestamp"],
                "text": formatted_text,
                "content": formatted_text,
            }
            webhook_secret = str(cfg.get("webhook_secret") or "")
            if webhook_secret:
                ok, detail = await self._post_json(
                    webhook_url,
                    webhook_payload,
                    timeout=timeout,
                    hmac_secret=webhook_secret,
                )
            else:
                ok, detail = await self._post_json(
                    webhook_url,
                    webhook_payload,
                    timeout=timeout,
                )
            results["webhook"] = {"ok": ok, "detail": detail}
            if not ok:
                debug_logger.log_warning(
                    f"[ALERTS] Webhook delivery failed for {record['event']}: {detail}"
                )

        tg_token = str(cfg.get("telegram_bot_token") or "").strip()
        tg_chat_id = str(cfg.get("telegram_chat_id") or "").strip()
        if tg_token and tg_chat_id:
            tg_url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
            tg_payload = {
                "chat_id": tg_chat_id,
                "text": formatted_text,
                "disable_web_page_preview": True,
            }
            ok, detail = await self._post_json(tg_url, tg_payload, timeout=timeout)
            results["telegram"] = {"ok": ok, "detail": detail}
            if not ok:
                debug_logger.log_warning(
                    f"[ALERTS] Telegram delivery failed for {record['event']}: {detail}"
                )

        if results:
            record["delivery"] = results
        return results

    def _schedule_delivery(self, record: Dict[str, Any], cfg: Dict[str, Any]) -> None:
        has_webhook = bool(cfg.get("webhook_url"))
        has_telegram = bool(
            cfg.get("telegram_bot_token") and cfg.get("telegram_chat_id")
        )
        if not has_webhook and not has_telegram:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _runner() -> None:
            try:
                await self._deliver_record(record, cfg)
            except Exception as exc:
                debug_logger.log_warning(
                    f"[ALERTS] Async delivery error for {record.get('event')}: "
                    f"{_redact_sensitive_text(exc, limit=180)}"
                )

        task = loop.create_task(_runner())
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    def notify(
        self,
        event_type: str,
        *,
        title: Optional[str] = None,
        message: str = "",
        severity: str = "warning",
        dedup_key: str = "",
        details: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Record an alert in the ring buffer and dispatch externally (best-effort, non-blocking).

        Returns the alert record if accepted, or None if disabled or suppressed by cooldown.
        """
        cfg = self._load_config()
        if not cfg.get("enabled", True) and not force:
            return None

        event = str(event_type or "alert").strip()
        dedup = str(dedup_key or "").strip()
        now_mono = time.monotonic()
        cooldown_seconds = int(cfg.get("cooldown_seconds") or 0)

        if not force and self._is_in_cooldown(event, dedup, cooldown_seconds, now_mono):
            return None

        self._cooldowns[(event, dedup)] = now_mono
        self._active_latches.add((event, dedup))
        record: Dict[str, Any] = {
            "event": event,
            "severity": str(severity or "warning").strip().lower(),
            "title": _redact_sensitive_text(title or event, limit=160),
            "message": _redact_sensitive_text(message, limit=600),
            "dedup_key": dedup,
            "details": _sanitize_details(details),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "delivery": {},
        }
        self._recent_alerts.append(record)
        self._schedule_delivery(record, cfg)
        return record

    async def notify_async(
        self,
        event_type: str,
        *,
        title: Optional[str] = None,
        message: str = "",
        severity: str = "warning",
        dedup_key: str = "",
        details: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Record an alert and await external delivery directly (useful for /api/alerts/test and tests)."""
        cfg = self._load_config()
        if not cfg.get("enabled", True) and not force:
            return None

        event = str(event_type or "alert").strip()
        dedup = str(dedup_key or "").strip()
        now_mono = time.monotonic()
        cooldown_seconds = int(cfg.get("cooldown_seconds") or 0)

        if not force and self._is_in_cooldown(event, dedup, cooldown_seconds, now_mono):
            return None

        self._cooldowns[(event, dedup)] = now_mono
        self._active_latches.add((event, dedup))
        record: Dict[str, Any] = {
            "event": event,
            "severity": str(severity or "warning").strip().lower(),
            "title": _redact_sensitive_text(title or event, limit=160),
            "message": _redact_sensitive_text(message, limit=600),
            "dedup_key": dedup,
            "details": _sanitize_details(details),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "delivery": {},
        }
        self._recent_alerts.append(record)
        await self._deliver_record(record, cfg)
        return record

    def notify_delayed(
        self,
        event_type: str,
        *,
        title: Optional[str] = None,
        message: str = "",
        severity: str = "warning",
        dedup_key: str = "",
        details: Optional[Dict[str, Any]] = None,
        grace_seconds: Optional[float] = None,
    ) -> bool:
        """Schedule a sustained-outage alert after grace_seconds; cancel silently if recovered before expiry."""
        cfg = self._load_config()
        if not cfg.get("enabled", True):
            return False
        event = str(event_type or "alert").strip()
        dedup = str(dedup_key or "").strip()
        key = (event, dedup)
        if key in self._delayed_tasks and not self._delayed_tasks[key].done():
            return False
        delay = float(cfg.get("grace_seconds", DEFAULT_GRACE_SECONDS)) if grace_seconds is None else max(0.0, float(grace_seconds))
        if delay <= 0:
            self.notify(
                event,
                title=title,
                message=message,
                severity=severity,
                dedup_key=dedup,
                details=details,
            )
            return True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False

        async def _delayed_runner() -> None:
            try:
                await asyncio.sleep(delay)
                self._delayed_tasks.pop(key, None)
                self.notify(
                    event,
                    title=title,
                    message=message,
                    severity=severity,
                    dedup_key=dedup,
                    details=details,
                )
            except asyncio.CancelledError:
                self._delayed_tasks.pop(key, None)

        task = loop.create_task(_delayed_runner())
        self._delayed_tasks[key] = task
        return True

    def mark_recovered(
        self,
        event_type: str,
        *,
        dedup_key: str = "",
        title: Optional[str] = None,
        message: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Cancel pending grace-window alert or emit an edge-triggered recovery notice if already alerted."""
        event = str(event_type or "alert").strip()
        dedup = str(dedup_key or "").strip()
        key = (event, dedup)
        pending = self._delayed_tasks.pop(key, None)
        if pending is not None and not pending.done():
            pending.cancel()
            return False
        if key in self._active_latches:
            self._active_latches.discard(key)
            self._cooldowns.pop(key, None)
            self.notify(
                f"{event}_recovered",
                title=title or f"Recovered: {event}",
                message=message or f"{event} ({dedup}) has recovered.",
                severity="info",
                dedup_key=dedup,
                details=details,
                force=True,
            )
            return True
        return False

    async def send_test_alert(
        self, message: str = "Flow2API test alert"
    ) -> Dict[str, Any]:
        record = await self.notify_async(
            "test_alert",
            title="Flow2API Alert Channel Test",
            message=message,
            severity="info",
            dedup_key="test",
            force=True,
        )
        return {
            "success": True,
            "alert": record,
        }

    async def flush(self) -> None:
        if not self._pending_tasks:
            return
        tasks = list(self._pending_tasks)
        await asyncio.gather(*tasks, return_exceptions=True)

    def get_status(self) -> Dict[str, Any]:
        cfg = self._load_config()
        return {
            "enabled": bool(cfg.get("enabled", True)),
            "webhook_configured": bool(cfg.get("webhook_url")),
            "telegram_configured": bool(
                cfg.get("telegram_bot_token") and cfg.get("telegram_chat_id")
            ),
            "cooldown_seconds": int(cfg.get("cooldown_seconds") or 0),
            "min_video_tokens": int(cfg.get("min_video_tokens") or 0),
            "recent_count": len(self._recent_alerts),
            "recent_alerts": list(self._recent_alerts),
        }


alert_notifier = AlertNotifier()
