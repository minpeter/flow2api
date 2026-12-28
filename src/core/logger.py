"""Debug logger module for detailed API request/response logging"""

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
from .config import config

_PROXY_CREDENTIAL_RE = re.compile(
    r"((?:https?|socks4a?|socks5h?)://)([^/\s]+)@",
    re.IGNORECASE,
)

_SENSITIVE_HEADER_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "x-goog-api-key",
        "x-auth-token",
        "x-csrf-token",
        "x-xsrf-token",
    }
)

_SENSITIVE_BODY_KEYS = frozenset(
    {
        "st",
        "at",
        "access_token",
        "accesstoken",
        "refresh_token",
        "refreshtoken",
        "session_token",
        "sessiontoken",
        "id_token",
        "idtoken",
        "token",
        "api_key",
        "apikey",
        "client_key",
        "clientkey",
        "password",
        "passwd",
        "secret",
        "cookie",
        "cookies",
        "set_cookie",
        "set-cookie",
        "authorization",
        "proxy_authorization",
        "recaptcha_token",
        "recaptchatoken",
        "grecaptcharesponse",
        "g_recaptcha_response",
    }
)

_INLINE_BEARER_RE = re.compile(
    r"(?i)\b(Bearer|Basic|Token)\s+([A-Za-z0-9._~+/=-]{8,})"
)
_INLINE_GOOGLE_TOKEN_RE = re.compile(
    r"\b(ya29\.[A-Za-z0-9._-]{12,}|AIza[0-9A-Za-z_-]{20,})"
)
_INLINE_COOKIE_SECRET_RE = re.compile(
    r"((?:__Secure-[A-Za-z0-9._-]+|__Host-[A-Za-z0-9._-]+|SAPISID|SID|HSID|SSID|APISID|NID|OSID|SIDCC)=)([^;\s,\"']+)"
)


def redact_proxy_url(text: Optional[str]) -> str:
    """Mask embedded user:pass credentials in proxy/HTTP URLs."""
    if text is None:
        return ""
    raw = str(text)
    if "://" not in raw or "@" not in raw:
        return raw
    return _PROXY_CREDENTIAL_RE.sub(r"\1***@", raw)


class DebugLogger:
    """Debug logger for API requests and responses"""

    def __init__(self):
        self.log_file = Path("logs.txt")
        self._setup_logger()

    def _setup_logger(self):
        """Setup file logger"""
        # Create logger
        self.logger = logging.getLogger("debug_logger")
        self.logger.setLevel(logging.DEBUG)

        # Remove existing handlers
        self.logger.handlers.clear()

        # Create file handler
        file_handler = logging.FileHandler(self.log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)

        # Create formatter
        formatter = logging.Formatter("%(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        file_handler.setFormatter(formatter)

        # Add handler
        self.logger.addHandler(file_handler)

        # Prevent propagation to root logger
        self.logger.propagate = False

    def _mask_token(self, token: str) -> str:
        """Mask token for logging (show first 6 and last 6 characters, or *** if short)."""
        raw = str(token or "")
        if not config.debug_mask_token:
            return raw
        if len(raw) <= 12:
            return "***" if raw else ""
        return f"{raw[:6]}...{raw[-6:]}"

    def _mask_cookie_pairs(self, cookie_value: str, *, is_set_cookie: bool = False) -> str:
        """Mask all cookie values while preserving cookie names (and Set-Cookie attributes)."""
        if not config.debug_mask_token:
            return str(cookie_value)
        raw = str(cookie_value or "")
        parts = raw.split(";")
        masked_parts = []
        set_cookie_attrs = {
            "path",
            "domain",
            "expires",
            "max-age",
            "samesite",
            "secure",
            "httponly",
            "priority",
            "partitioned",
        }
        for idx, part in enumerate(parts):
            stripped = part.strip()
            if not stripped:
                continue
            if "=" in stripped:
                name, val = stripped.split("=", 1)
                name_clean = name.strip()
                if is_set_cookie and idx > 0 and name_clean.lower() in set_cookie_attrs:
                    masked_parts.append(stripped)
                else:
                    masked_parts.append(f"{name_clean}={self._mask_token(val.strip())}")
            else:
                masked_parts.append(stripped)
        return "; ".join(masked_parts)

    def _redact_text_secrets(self, text: str) -> str:
        """Redact proxy credentials, bearer/Google tokens, and sensitive cookie values in text."""
        safe = redact_proxy_url(text)
        if not config.debug_mask_token:
            return safe
        safe = _INLINE_BEARER_RE.sub(
            lambda m: f"{m.group(1)} {self._mask_token(m.group(2))}",
            safe,
        )
        safe = _INLINE_GOOGLE_TOKEN_RE.sub(
            lambda m: self._mask_token(m.group(1)),
            safe,
        )
        safe = _INLINE_COOKIE_SECRET_RE.sub(
            lambda m: f"{m.group(1)}{self._mask_token(m.group(2))}",
            safe,
        )
        return safe

    def _sanitize_headers(self, headers: Optional[Dict[str, Any]]) -> Dict[str, str]:
        """Return a redacted copy of request or response headers."""
        if not headers:
            return {}
        masked_headers: Dict[str, str] = {}
        for key, raw_value in headers.items():
            key_str = str(key)
            key_lower = key_str.strip().lower()
            val_str = str(raw_value)
            if key_lower in ("authorization", "proxy-authorization"):
                parts = val_str.split(None, 1)
                if len(parts) == 2:
                    masked_headers[key_str] = f"{parts[0]} {self._mask_token(parts[1])}"
                else:
                    masked_headers[key_str] = self._mask_token(val_str)
            elif key_lower == "cookie":
                masked_headers[key_str] = self._mask_cookie_pairs(val_str, is_set_cookie=False)
            elif key_lower == "set-cookie":
                masked_headers[key_str] = self._mask_cookie_pairs(val_str, is_set_cookie=True)
            elif key_lower in _SENSITIVE_HEADER_NAMES:
                masked_headers[key_str] = self._mask_token(val_str)
            else:
                masked_headers[key_str] = self._redact_text_secrets(val_str)
        return masked_headers

    def _sanitize_payload(self, data: Any, max_length: int = 200) -> Any:
        """Recursively redact sensitive keys/secrets and truncate large binary/base64 fields."""
        if isinstance(data, dict):
            result = {}
            for key, value in data.items():
                key_lower = str(key).strip().lower()
                if key_lower in _SENSITIVE_BODY_KEYS:
                    if isinstance(value, str):
                        if key_lower in ("cookie", "cookies"):
                            result[key] = self._mask_cookie_pairs(value, is_set_cookie=False)
                        elif key_lower in ("set_cookie", "set-cookie"):
                            result[key] = self._mask_cookie_pairs(value, is_set_cookie=True)
                        else:
                            result[key] = self._mask_token(value)
                    elif isinstance(value, (dict, list)):
                        result[key] = self._sanitize_payload(value, max_length)
                    else:
                        result[key] = "***" if config.debug_mask_token else value
                elif (
                    key in ("encodedImage", "base64", "imageData", "data")
                    and isinstance(value, str)
                    and len(value) > max_length
                ):
                    result[key] = (
                        f"{value[:100]}... (truncated, total {len(value)} chars)"
                    )
                else:
                    result[key] = self._sanitize_payload(value, max_length)
            return result
        if isinstance(data, list):
            return [self._sanitize_payload(item, max_length) for item in data]
        if isinstance(data, str):
            safe_str = self._redact_text_secrets(data)
            if len(safe_str) > 10000:
                return f"{safe_str[:100]}... (truncated, total {len(safe_str)} chars)"
            return safe_str
        return data

    def _format_timestamp(self) -> str:
        """Format current timestamp"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    def _write_separator(self, char: str = "=", length: int = 100):
        """Write separator line"""
        self.logger.info(char * length)

    def _truncate_large_fields(self, data: Any, max_length: int = 200) -> Any:
        """对大字段进行截断处理，特别是 base64 编码的图片数据
        
        Args:
            data: 要处理的数据
            max_length: 字符串字段的最大长度
        
        Returns:
            截断后的数据副本
        """
        if isinstance(data, dict):
            result = {}
            for key, value in data.items():
                # 对特定的大字段进行截断
                if (
                    key in ("encodedImage", "base64", "imageData", "data")
                    and isinstance(value, str)
                    and len(value) > max_length
                ):
                    result[key] = (
                        f"{value[:100]}... (truncated, total {len(value)} chars)"
                    )
                else:
                    result[key] = self._truncate_large_fields(value, max_length)
            return result
        elif isinstance(data, list):
            return [self._truncate_large_fields(item, max_length) for item in data]
        elif isinstance(data, str) and len(data) > 10000:
            # 对超长字符串进行截断（可能是未知的 base64 字段）
            return f"{data[:100]}... (truncated, total {len(data)} chars)"
        return data

    def log_request(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        body: Optional[Any] = None,
        files: Optional[Dict] = None,
        proxy: Optional[str] = None,
    ):
        """Log API request details to log.txt"""

        if not config.debug_enabled or not config.debug_log_requests:
            return

        try:
            self._write_separator()
            self.logger.info(f"🔵 [REQUEST] {self._format_timestamp()}")
            self._write_separator("-")

            # Basic info
            self.logger.info(f"Method: {method}")
            self.logger.info(f"URL: {redact_proxy_url(url)}")

            # Headers
            self.logger.info("\n📋 Headers:")
            masked_headers = self._sanitize_headers(headers)
            for key, value in masked_headers.items():
                self.logger.info(f"  {key}: {value}")

            # Body
            if body is not None:
                self.logger.info("\n📦 Request Body:")
                if isinstance(body, (dict, list)):
                    safe_body = self._sanitize_payload(body)
                    body_str = json.dumps(safe_body, indent=2, ensure_ascii=False)
                    self.logger.info(body_str)
                elif isinstance(body, str):
                    try:
                        parsed = json.loads(body)
                        safe_body = self._sanitize_payload(parsed)
                        self.logger.info(json.dumps(safe_body, indent=2, ensure_ascii=False))
                    except Exception:
                        self.logger.info(self._redact_text_secrets(body))
                else:
                    self.logger.info(self._redact_text_secrets(str(body)))

            # Files
            if files:
                self.logger.info("\n📎 Files:")
                try:
                    if hasattr(files, "keys") and callable(
                        getattr(files, "keys", None)
                    ):
                        for key in files.keys():
                            self.logger.info(f"  {key}: <file data>")
                    else:
                        self.logger.info("  <multipart form data>")
                except (AttributeError, TypeError):
                    self.logger.info("  <binary file data>")

            # Proxy
            if proxy:
                self.logger.info(f"\n🌐 Proxy: {redact_proxy_url(proxy)}")

            self._write_separator()
            self.logger.info("")  # Empty line

        except Exception as e:
            self.logger.error(f"Error logging request: {e}")

    def log_response(
        self,
        status_code: int,
        headers: Dict[str, str],
        body: Any,
        duration_ms: Optional[float] = None,
    ):
        """Log API response details to log.txt"""

        if not config.debug_enabled or not config.debug_log_responses:
            return

        try:
            self._write_separator()
            self.logger.info(f"🟢 [RESPONSE] {self._format_timestamp()}")
            self._write_separator("-")

            # Status
            status_emoji = "✅" if 200 <= status_code < 300 else "❌"
            self.logger.info(f"Status: {status_code} {status_emoji}")

            # Duration
            if duration_ms is not None:
                self.logger.info(f"Duration: {duration_ms:.2f}ms")

            # Headers
            self.logger.info("\n📋 Response Headers:")
            for key, value in self._sanitize_headers(headers).items():
                self.logger.info(f"  {key}: {value}")

            # Body
            self.logger.info("\n📦 Response Body:")
            if isinstance(body, (dict, list)):
                body_to_log = self._sanitize_payload(body)
                body_str = json.dumps(body_to_log, indent=2, ensure_ascii=False)
                self.logger.info(body_str)
            elif isinstance(body, str):
                # Try to parse as JSON
                try:
                    parsed = json.loads(body)
                    parsed = self._sanitize_payload(parsed)
                    body_str = json.dumps(parsed, indent=2, ensure_ascii=False)
                    self.logger.info(body_str)
                except Exception:
                    safe_text = self._redact_text_secrets(body)
                    if len(safe_text) > 2000:
                        self.logger.info(f"{safe_text[:2000]}... (truncated)")
                    else:
                        self.logger.info(safe_text)
            else:
                self.logger.info(self._redact_text_secrets(str(body)))

            self._write_separator()
            self.logger.info("")  # Empty line

        except Exception as e:
            self.logger.error(f"Error logging response: {e}")

    def log_error(
        self,
        error_message: str,
        status_code: Optional[int] = None,
        response_text: Optional[str] = None,
    ):
        """Log API error details to log.txt"""

        if not config.debug_enabled:
            return

        try:
            self._write_separator()
            self.logger.info(f"🔴 [ERROR] {self._format_timestamp()}")
            self._write_separator("-")

            if status_code:
                self.logger.info(f"Status Code: {status_code}")

            self.logger.info(f"Error Message: {self._redact_text_secrets(error_message)}")

            if response_text:
                self.logger.info("\n📦 Error Response:")
                # Try to parse as JSON
                try:
                    parsed = json.loads(response_text)
                    parsed = self._sanitize_payload(parsed)
                    body_str = json.dumps(parsed, indent=2, ensure_ascii=False)
                    self.logger.info(body_str)
                except Exception:
                    safe_resp = self._redact_text_secrets(response_text)
                    if len(safe_resp) > 2000:
                        self.logger.info(f"{safe_resp[:2000]}... (truncated)")
                    else:
                        self.logger.info(safe_resp)

            self._write_separator()
            self.logger.info("")  # Empty line

        except Exception as e:
            self.logger.error(f"Error logging error: {e}")

    def log_info(self, message: str):
        """Log general info message to log.txt"""
        if not config.debug_enabled:
            return
        try:
            self.logger.info(f"ℹ️  [{self._format_timestamp()}] {redact_proxy_url(message)}")
        except Exception as e:
            self.logger.error(f"Error logging info: {e}")

    def log_warning(self, message: str):
        """Log warning message to log.txt"""
        if not config.debug_enabled:
            return
        try:
            self.logger.warning(f"⚠️  [{self._format_timestamp()}] {redact_proxy_url(message)}")
        except Exception as e:
            self.logger.error(f"Error logging warning: {e}")

    def log_ops(self, message: str, *, level: str = "warning"):
        """Always emit critical operational/auth events to stderr (journald) and delegate to debug_logger."""
        normalized_level = str(level or "warning").strip().upper()
        safe_message = redact_proxy_url(message)
        try:
            print(
                f"[{normalized_level}] [{self._format_timestamp()}] {safe_message}",
                file=sys.stderr,
                flush=True,
            )
        except Exception:
            pass
        if normalized_level == "ERROR":
            self.log_error(safe_message)
        elif normalized_level == "INFO":
            self.log_info(safe_message)
        else:
            self.log_warning(safe_message)


# Global debug logger instance
debug_logger = DebugLogger()
