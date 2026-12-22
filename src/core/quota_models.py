"""Canonical upstream Google Flow model-family mapping, image-type taxonomy,
chaining 24h window math, and upstream reset-timestamp parsing."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

from .account_tiers import (
    PAYGATE_TIER_NOT_PAID,
    PAYGATE_TIER_ONE,
    PAYGATE_TIER_TIER1P5,
    PAYGATE_TIER_TWO,
    normalize_user_paygate_tier,
)

WINDOW_24H_SECONDS = 86400.0
MIN_PARSED_RESET_SECONDS = 15.0
MAX_PARSED_RESET_SECONDS = 25 * 3600.0

# Official Google Flow Help Center (16729550 / 16352836) daily image caps
_OFFICIAL_DAILY_CAPS: Dict[str, Dict[str, int]] = {
    "nano-banana-3": {
        PAYGATE_TIER_NOT_PAID: 20,
        PAYGATE_TIER_ONE: 150,
        PAYGATE_TIER_TWO: 600,
        PAYGATE_TIER_TIER1P5: 600,
    },
    "nano-banana-3:2k": {
        PAYGATE_TIER_NOT_PAID: 0,
        PAYGATE_TIER_ONE: 75,
        PAYGATE_TIER_TWO: 300,
        PAYGATE_TIER_TIER1P5: 300,
    },
    "nano-banana-2.1": {
        PAYGATE_TIER_NOT_PAID: 400,
        PAYGATE_TIER_ONE: 1000,
        PAYGATE_TIER_TWO: 1000,
        PAYGATE_TIER_TIER1P5: 1000,
    },
    "nano-banana-2-lite": {
        PAYGATE_TIER_NOT_PAID: 400,
        PAYGATE_TIER_ONE: 1000,
        PAYGATE_TIER_TWO: 1000,
        PAYGATE_TIER_TIER1P5: 1000,
    },
    "nano-banana-pro": {
        PAYGATE_TIER_NOT_PAID: 0,
        PAYGATE_TIER_ONE: 100,
        PAYGATE_TIER_TWO: 500,
        PAYGATE_TIER_TIER1P5: 500,
    },
}

_FAMILY_SHORT_LABELS: Dict[str, str] = {
    "nano-banana-3": "NB3",
    "nano-banana-2.1": "NB2.1",
    "nano-banana-2-lite": "NB2 Lite",
    "nano-banana-pro": "NB Pro",
    "flow-svg": "Flow SVG",
    "flow-layers": "Flow Layers",
    "flow-segments": "Flow Segments",
    "gemini-tts": "Gemini TTS",
    "omni": "Omni 1.2",
    "omni-1.1": "Omni 1.1",
    "omni-1.1-extend": "Omni 1.1 Extend",
    "omni-1.2": "Omni 1.2",
    "omni-1.2-extend": "Omni 1.2 Extend",
    "veo": "Veo 3.1",
    "veo-lite": "Veo 3.1 Lite",
    "veo-fast": "Veo 3.1 Fast",
    "veo-fast-ultra": "Veo 3.1 Fast Ultra",
    "veo-quality": "Veo 3.1 Quality",
    "veo-ultra": "Veo 3.1 Ultra",
    "veo-extend": "Veo 3.1 Extend",
    "veo-r2v": "Veo 3.1 R2V",
}

_ISO_TS_RE = re.compile(
    r"(?:quotaResetTimeStamp|resetTime|reset_at|next_reset_at)[\"']?\s*[:=]\s*[\"']?"
    r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))",
    re.IGNORECASE,
)
_HMS_DURATION_RE = re.compile(
    r"(?:quotaResetDelay|retry[-_ ]?after|resets?\s+in|try\s+again\s+in)[\"']?\s*[:=]?\s*[\"']?"
    r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m(?:in(?:utes?)?)?)?\s*(?:(\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?)?",
    re.IGNORECASE,
)
_NUMERIC_RETRY_AFTER_RE = re.compile(
    r"(?:retry[-_ ]?after|quotaResetDelay)[\"']?\s*[:=]\s*[\"']?(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def normalize_quota_model_family(model: Optional[str]) -> Optional[str]:
    """Map any Flow2API model variant to its shared Google Flow quota bucket.

    Google Flow enforces per-model daily quotas at the upstream model family level
    (for example, all 169 aspect/resolution/thinking variants of Nano Banana 3 share
    the same ``BELUGA_THINKING_MED`` quota). Normalizing to the family ensures that
    hitting ``PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED`` on one variant blocks all
    sibling variants on that token instead of hammering Google Flow repeatedly.
    """
    cleaned = str(model or "").strip().lower()
    if not cleaned:
        return None
    norm = cleaned.replace("_", "-")

    # Image generation families
    if norm == "nano-banana-3" or norm.startswith("nano-banana-3-") or (
        norm.startswith("gemini-3.1-flash-image-thinking")
    ):
        return "nano-banana-3"
    if norm.startswith("gemini-3.1-flash-lite-image") or norm.startswith(
        "nano-banana-2-lite"
    ):
        return "nano-banana-2-lite"
    if norm.startswith("gemini-3.1-flash-image") or norm.startswith("nano-banana-2.1"):
        return "nano-banana-2.1"
    if norm.startswith("gemini-3.0-pro-image") or norm.startswith("nano-banana-pro"):
        return "nano-banana-pro"

    # Flow tool / audio families
    if norm.startswith("gemini-flow-svg"):
        return "flow-svg"
    if norm.startswith("gemini-flow-layers"):
        return "flow-layers"
    if norm.startswith("gemini-flow-segments"):
        return "flow-segments"
    if (
        norm.startswith("gemini-tts")
        or norm.startswith("tts-")
        or norm == "gemini-v4s-tts-flow"
    ):
        return "gemini-tts"

    # Video families (separate independent upstream Veo / Omni quota buckets)
    tokens = [tok for tok in norm.split("-") if tok]
    token_set = set(tokens)

    if norm.startswith("omni-1.1") or norm.startswith("abra"):
        if "extend" in token_set or "extension" in token_set:
            return "omni-1.1-extend"
        return "omni-1.1"
    if (
        norm == "omni"
        or norm.startswith("omni-1.2")
        or norm.startswith("omni-portrait")
        or norm.startswith("omni-landscape")
        or norm.startswith("macaron-cookie")
    ):
        if "extend" in token_set or "extension" in token_set:
            return "omni-1.2-extend"
        return "omni-1.2"
    if norm.startswith("omni-"):
        version = (
            tokens[1]
            if len(tokens) > 1 and any(ch.isdigit() for ch in tokens[1])
            else ""
        )
        base = f"omni-{version}" if version else "omni"
        if "extend" in token_set or "extension" in token_set:
            return f"{base}-extend"
        return base

    if norm == "veo":
        return "veo"
    if norm.startswith("veo-"):
        op = ""
        if "extend" in token_set or "extension" in token_set:
            op = "extend"
        elif "r2v" in token_set:
            op = "r2v"

        if "lite" in token_set:
            tier = "lite"
        elif "fast" in token_set:
            tier = "fast-ultra" if "ultra" in token_set else "fast"
        elif "quality" in token_set:
            tier = "quality"
        elif "ultra" in token_set:
            tier = "ultra"
        elif op and not (token_set & {"3.1", "3", "t2v", "i2v"}):
            tier = ""
        else:
            tier = "quality"

        parts = ["veo"]
        if tier:
            parts.append(tier)
        if op:
            parts.append(op)
        return "-".join(parts)

    return cleaned


def extract_model_resolution(
    model: Optional[str],
    *,
    image_size: Optional[str] = None,
    upsample: Optional[str] = None,
) -> str:
    """Extract normalized resolution label (1K/2K/4K/8K/1080p/720p) from model or config."""
    size_hint = str(image_size or "").strip().upper()
    if size_hint in {"1K", "2K", "4K", "8K"}:
        return size_hint
    up_hint = str(upsample or "").strip().upper()
    if "8K" in up_hint or up_hint.endswith("_E"):
        return "8K"
    if "4K" in up_hint:
        return "4K"
    if "2K" in up_hint:
        return "2K"

    norm = str(model or "").strip().lower().replace("_", "-")
    if not norm:
        return ""
    for suffix, label in (
        ("-8k", "8K"),
        ("-4k", "4K"),
        ("-2k", "2K"),
        ("-1080p", "1080p"),
        ("-720p", "720p"),
        ("-360p", "360p"),
    ):
        if norm.endswith(suffix) or f"{suffix}-" in norm:
            return label

    family = normalize_quota_model_family(norm)
    if family in {
        "nano-banana-3",
        "nano-banana-2.1",
        "nano-banana-2-lite",
        "nano-banana-pro",
    }:
        return "1K"
    return ""


def classify_request_media_type(
    operation: Optional[str],
    model: Optional[str] = None,
    *,
    request_body: Any = None,
    upsample: Optional[str] = None,
    native_2k: bool = False,
) -> Dict[str, str]:
    """Return structured log metadata: model_name, model_family, image_type, resolution, quota_scope."""
    parsed_model = str(model or "").strip()
    image_size_hint: Optional[str] = None
    if request_body is not None:
        parsed_body = request_body
        if isinstance(request_body, str) and request_body.strip():
            try:
                parsed_body = json.loads(request_body)
            except Exception:
                parsed_body = None
        if isinstance(parsed_body, dict):
            if not parsed_model and parsed_body.get("model"):
                parsed_model = str(parsed_body.get("model") or "").strip()
            gen_cfg = parsed_body.get("generationConfig")
            if isinstance(gen_cfg, dict):
                img_cfg = gen_cfg.get("imageConfig")
                if isinstance(img_cfg, dict) and img_cfg.get("imageSize"):
                    image_size_hint = str(img_cfg.get("imageSize"))

    op_str = str(operation or "").strip().lower()
    if "audio" in op_str or "tts" in op_str:
        scope = "audio"
    elif "video" in op_str:
        scope = "video"
    elif op_str:
        scope = "image"
    else:
        scope = ""
    family = normalize_quota_model_family(parsed_model) or ""
    if not scope and family == "gemini-tts":
        scope = "audio"
    elif not scope and (
        family == "omni"
        or family.startswith("omni-")
        or family == "veo"
        or family.startswith("veo-")
    ):
        scope = "video"
    elif not scope and family:
        scope = "image"

    resolution = extract_model_resolution(
        parsed_model, image_size=image_size_hint, upsample=upsample
    )
    short_label = _FAMILY_SHORT_LABELS.get(family, family or parsed_model)
    if short_label and resolution and family not in {
        "flow-svg",
        "flow-layers",
        "flow-segments",
        "gemini-tts",
    }:
        suffix = f"{resolution}*" if (native_2k and resolution == "2K") else resolution
        image_type = f"{short_label} · {suffix}"
    else:
        image_type = short_label

    quota_scope = f"{scope}:{family}" if (scope and family) else scope
    return {
        "model_name": parsed_model,
        "model_family": family,
        "image_type": image_type,
        "resolution": resolution,
        "quota_scope": quota_scope,
    }


def get_official_daily_cap(
    model_family: Optional[str],
    user_paygate_tier: Optional[str],
    *,
    resolution: str = "1K",
) -> Optional[int]:
    """Return Google Flow's official documented daily image cap when known."""
    fam = normalize_quota_model_family(model_family)
    if not fam:
        return None
    tier = normalize_user_paygate_tier(user_paygate_tier)
    if fam == "nano-banana-3" and str(resolution or "").upper() == "2K":
        cap_map = _OFFICIAL_DAILY_CAPS.get("nano-banana-3:2k", {})
        val = cap_map.get(tier)
        return val if (val is not None and val > 0) else None
    cap_map = _OFFICIAL_DAILY_CAPS.get(fam)
    if not cap_map:
        return None
    val = cap_map.get(tier)
    return val if (val is not None and val > 0) else None


def is_weighted_quota_family(model_family: Optional[str]) -> bool:
    """Return True when the model family uses resolution-weighted quota units (e.g. NB3: 1K=1u, 2K/4K=2u)."""
    return normalize_quota_model_family(model_family) == "nano-banana-3"


def get_quota_unit_weight(
    model_family: Optional[str],
    resolution: Optional[str] = None,
    *,
    model: Optional[str] = None,
) -> int:
    """Return per-generation quota weight in 1K-equivalent units.

    Verified empirically on live Ultra accounts & Google Flow Help (16729550):
    NB3 Ultra allows 600/day at 1K and 300/day at 2K -> 2K/4K consumes 2x 1K units.
    """
    fam = normalize_quota_model_family(model_family or model)
    if fam == "nano-banana-3":
        res = str(resolution or "").strip().upper()
        if not res and model:
            res = extract_model_resolution(model)
        if res in {"2K", "4K", "8K"}:
            return 2
    return 1


def compute_rolling_24h_quota_predictor(
    weighted_events: Iterable[tuple[float, int]],
    *,
    ceiling: Optional[int] = None,
    now_ts: Optional[float] = None,
    window_seconds: float = WINDOW_24H_SECONDS,
    cooldown_remaining_seconds: int = 0,
) -> Dict[str, Any]:
    """Predict rolling 24h quota utilization and recovery ETA using resolution-weighted units.

    Each event ``(timestamp_utc, weight)`` ages out individually at ``timestamp_utc + 24h``.
    Unlike a naive fixed-anchor chaining window (which falsely resets to 0 while an account is
    still hitting ``PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED``), this predictor tracks exact
    rolling weighted consumption and computes when enough units age out for capacity to reopen.
    """
    now = float(time.time() if now_ts is None else now_ts)
    cutoff = now - window_seconds
    in_window = sorted(
        (
            (float(ts), max(1, int(weight)))
            for ts, weight in weighted_events
            if ts is not None and float(ts) >= cutoff and float(ts) <= now + 60.0
        ),
        key=lambda item: item[0],
    )
    if not in_window:
        return {
            "active": False,
            "window_start_ts": None,
            "window_reset_ts": None,
            "window_used_raw": 0,
            "window_used_units": 0,
            "oldest_ageout_seconds": 0,
            "full_reset_seconds": 0,
            "next_slot_in_seconds": max(0, int(cooldown_remaining_seconds or 0)),
            "predicted_recovery_in_seconds": max(0, int(cooldown_remaining_seconds or 0)),
            "remaining_units": (0 if cooldown_remaining_seconds > 0 else ceiling),
            "utilization_pct": (0.0 if ceiling and ceiling > 0 else None),
        }

    used_raw = len(in_window)
    used_units = sum(w for _, w in in_window)
    oldest_ts = in_window[0][0]
    newest_ts = in_window[-1][0]
    oldest_ageout = max(0, int(round((oldest_ts + window_seconds) - now)))
    full_reset = max(0, int(round((newest_ts + window_seconds) - now)))

    cap = int(ceiling) if (ceiling is not None and int(ceiling) > 0) else None
    cd_rem = max(0, int(cooldown_remaining_seconds or 0))

    next_slot_sec = 0
    recovery_sec = 0
    if cap is not None and used_units >= cap:
        # Walk oldest -> newest to find when usage drops < cap (next slot) and <= 92% cap (stable headroom)
        headroom_target = max(0, int(cap * 0.92))
        rem = used_units
        found_slot = False
        found_headroom = False
        for ts, w in in_window:
            rem -= w
            eta = max(0, int(round((ts + window_seconds) - now)))
            if not found_slot and rem < cap:
                next_slot_sec = eta
                found_slot = True
            if not found_headroom and rem <= headroom_target:
                recovery_sec = eta
                found_headroom = True
                break
        if not found_slot:
            next_slot_sec = full_reset
        if not found_headroom:
            recovery_sec = full_reset
    elif cd_rem > 0:
        # Actively in upstream quota cooldown even though tracked rolling units < cap:
        # empirically Google Flow stays locked for hours even after single slots age out,
        # so recovery ETA tracks the active cooldown / next scheduled probe rather than 1-slot ageout.
        next_slot_sec = oldest_ageout
        recovery_sec = cd_rem

    if cap is not None:
        utilization_pct = round(min(999.0, 100.0 * used_units / cap), 1)
        remaining_units: Optional[int] = 0 if cd_rem > 0 else max(0, cap - used_units)
    else:
        utilization_pct = None
        remaining_units = None

    return {
        "active": True,
        "window_start_ts": oldest_ts,
        "window_reset_ts": newest_ts + window_seconds,
        "window_used_raw": used_raw,
        "window_used_units": used_units,
        "oldest_ageout_seconds": oldest_ageout,
        "full_reset_seconds": full_reset,
        "next_slot_in_seconds": next_slot_sec,
        "predicted_recovery_in_seconds": recovery_sec,
        "remaining_units": remaining_units,
        "utilization_pct": utilization_pct,
    }


def compute_chaining_24h_window(
    timestamps_utc: Iterable[float],
    *,
    now_ts: Optional[float] = None,
    window_seconds: float = WINDOW_24H_SECONDS,
) -> Dict[str, Any]:
    """Compute Google Flow's first-generation-anchored 24h chaining window.

    Per Google Flow Help (16729550):
    "Your daily limit for an image model resets 24 hours after your first
    generation with that model or shared model pool."
    """
    now = float(time.time() if now_ts is None else now_ts)
    sorted_ts = sorted(float(t) for t in timestamps_utc if t is not None)
    if not sorted_ts:
        return {
            "active": False,
            "window_start_ts": None,
            "window_reset_ts": None,
            "window_used": 0,
            "seconds_until_reset": 0,
        }

    window_start = sorted_ts[0]
    window_end = window_start + window_seconds
    window_used = 0
    for ts in sorted_ts:
        if ts >= window_end:
            window_start = ts
            window_end = window_start + window_seconds
            window_used = 1
        else:
            window_used += 1

    if now >= window_end:
        return {
            "active": False,
            "window_start_ts": None,
            "window_reset_ts": None,
            "window_used": 0,
            "seconds_until_reset": 0,
        }

    return {
        "active": True,
        "window_start_ts": window_start,
        "window_reset_ts": window_end,
        "window_used": window_used,
        "seconds_until_reset": max(0, int(round(window_end - now))),
    }


def _find_nested_reset_values(obj: Any, now_ts: float) -> Optional[float]:
    """Recursively inspect parsed JSON objects for Google reset timestamp / delay fields."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            lowered = str(key).lower()
            if lowered in {"quotaresettimestamp", "resettime", "reset_at", "next_reset_at"}:
                if isinstance(value, str):
                    try:
                        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                        delta = dt.timestamp() - now_ts
                        if delta > 0:
                            return delta
                    except Exception:
                        pass
                elif isinstance(value, (int, float)) and value > 1_000_000_000:
                    delta = float(value) - now_ts
                    if delta > 0:
                        return delta
            elif lowered in {"quotaresetdelay", "retrydelay", "retry_after"}:
                parsed = _parse_duration_token(value)
                if parsed is not None:
                    return parsed
            nested = _find_nested_reset_values(value, now_ts)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _find_nested_reset_values(item, now_ts)
            if nested is not None:
                return nested
    return None


def _parse_duration_token(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if value > 0 else None
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        val = float(text)
        return val if val > 0 else None
    m = re.fullmatch(
        r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?",
        text,
        re.IGNORECASE,
    )
    if m and any(m.groups()):
        h = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = float(m.group(3) or 0.0)
        total = h * 3600 + mins * 60 + secs
        return total if total > 0 else None
    return None


def parse_upstream_reset_seconds(
    error_text: Any,
    *,
    now_ts: Optional[float] = None,
) -> Optional[float]:
    """Extract authoritative cooldown seconds from upstream error JSON/text when present."""
    text = str(error_text or "").strip()
    if not text:
        return None
    now = float(time.time() if now_ts is None else now_ts)

    # 1. Try embedded JSON fragments first
    for start_char in ("{", "["):
        idx = text.find(start_char)
        if idx != -1:
            try:
                parsed_json = json.loads(text[idx:])
                found = _find_nested_reset_values(parsed_json, now)
                if found is not None and found > 0:
                    return max(
                        MIN_PARSED_RESET_SECONDS,
                        min(MAX_PARSED_RESET_SECONDS, float(found)),
                    )
            except Exception:
                pass

    # 2. ISO-8601 timestamp regex
    iso_match = _ISO_TS_RE.search(text)
    if iso_match:
        try:
            dt = datetime.fromisoformat(iso_match.group(1).replace("Z", "+00:00"))
            delta = dt.timestamp() - now
            if delta > 0:
                return max(
                    MIN_PARSED_RESET_SECONDS,
                    min(MAX_PARSED_RESET_SECONDS, float(delta)),
                )
        except Exception:
            pass

    # 3. Human/structured duration (Xh Ym Zs)
    dur_match = _HMS_DURATION_RE.search(text)
    if dur_match and any(dur_match.groups()):
        hours = int(dur_match.group(1) or 0)
        minutes = int(dur_match.group(2) or 0)
        seconds = float(dur_match.group(3) or 0.0)
        total = hours * 3600 + minutes * 60 + seconds
        if total > 0:
            return max(
                MIN_PARSED_RESET_SECONDS,
                min(MAX_PARSED_RESET_SECONDS, float(total)),
            )

    # 4. Bare numeric Retry-After
    num_match = _NUMERIC_RETRY_AFTER_RE.search(text)
    if num_match:
        try:
            val = float(num_match.group(1))
            if val > 0:
                return max(
                    MIN_PARSED_RESET_SECONDS,
                    min(MAX_PARSED_RESET_SECONDS, val),
                )
        except Exception:
            pass

    return None
