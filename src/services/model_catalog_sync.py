"""Dynamic HTrJv live model catalog synchronization and runtime DEPRECATED_MODEL_KEY quarantine."""

from __future__ import annotations

import asyncio
import os
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from ..core.database import Database
from ..core.logger import debug_logger
from ..core.quota_models import update_live_model_credit_costs
from .alert_notifier import AlertNotifier, alert_notifier as default_alert_notifier

DEFAULT_SYNC_INTERVAL_SECONDS = 3600
DEFAULT_INITIAL_DELAY_SECONDS = 15
MIN_LIVE_VIDEO_KEYS_GUARD = 5
MIN_LIVE_IMAGE_KEYS_GUARD = 2
SUNSET_ALERT_WINDOW_DAYS = 7

_PSEUDO_IMAGE_TOOL_MODELS = frozenset({"FLOW_SVG", "FLOW_LAYERS", "FLOW_SEGMENTS"})


def _get_default_model_config() -> Dict[str, Dict[str, Any]]:
    from .generation_handler import MODEL_CONFIG

    return MODEL_CONFIG


def _extract_htrjv_root(payload: Any) -> Optional[List[Any]]:
    """Defensively unwrap Flow's HTrJv RPC response root list."""
    if not isinstance(payload, list) or not payload:
        return None
    if (
        len(payload) >= 6
        and isinstance(payload[4], list)
        and isinstance(payload[5], list)
    ):
        return payload
    if isinstance(payload[0], list):
        if len(payload[0]) >= 6:
            return payload[0]
        if len(payload) == 1:
            return payload[0]
    return payload


def _parse_sunset_date(raw_sunset: Any) -> Optional[date]:
    if not isinstance(raw_sunset, list) or len(raw_sunset) < 3:
        return None
    try:
        year, month, day = int(raw_sunset[0]), int(raw_sunset[1]), int(raw_sunset[2])
        return date(year, month, day)
    except Exception:
        return None


def _extract_usage_default_resolution_id(usage: Any) -> Optional[int]:
    """Extract the default resolution enum ID from an HTrJv usage entry's slot [23] (e.g. [[1]] -> 1)."""
    if not isinstance(usage, list) or len(usage) <= 23:
        return None
    slot23 = usage[23]
    if (
        isinstance(slot23, list)
        and slot23
        and isinstance(slot23[0], list)
        and slot23[0]
        and isinstance(slot23[0][0], int)
        and not isinstance(slot23[0][0], bool)
    ):
        return int(slot23[0][0])
    return None


def _extract_usage_variable_tier_costs(usage: Any) -> Dict[int, Dict[int, int]]:
    """Extract {tier_id: {duration_s: credit_cost}} from an HTrJv usage entry's slot [25].

    Variable-duration models (e.g. macaron_cookie_edit, video upsamplers) store 0 in slot [4]
    and carry per-(tier_id, duration_s, resolution_id) credit costs inside slot [25][0].
    When slot [23] (default resolution) is absent and multiple resolution rows disagree in price
    for the same (tier_id, duration_s), fail closed instead of letting row order swing pricing.
    """
    var_costs: Dict[int, Dict[int, int]] = {}
    if not isinstance(usage, list) or len(usage) <= 25:
        return var_costs
    slot25 = usage[25]
    if not isinstance(slot25, list) or not slot25 or not isinstance(slot25[0], list):
        return var_costs
    target_res_id = _extract_usage_default_resolution_id(usage)
    candidates_by_key: Dict[Tuple[int, int], Dict[Optional[int], int]] = {}
    for row in slot25[0]:
        if not isinstance(row, list) or len(row) < 2:
            continue
        dims, price = row[0], row[1]
        if not isinstance(dims, list) or len(dims) < 2:
            continue
        tier_id = dims[0]
        duration_s = dims[1]
        if (
            not isinstance(tier_id, int)
            or isinstance(tier_id, bool)
            or not isinstance(duration_s, int)
            or isinstance(duration_s, bool)
            or duration_s < 1
        ):
            continue
        res_id: Optional[int] = None
        if len(dims) >= 3 and isinstance(dims[2], int) and not isinstance(dims[2], bool):
            res_id = int(dims[2])
        if target_res_id is not None and res_id != target_res_id:
            continue
        if (
            isinstance(price, list)
            and len(price) >= 2
            and isinstance(price[1], (int, float))
            and not isinstance(price[1], bool)
            and price[1] >= 0
        ):
            candidates_by_key.setdefault((int(tier_id), int(duration_s)), {})[res_id] = int(
                price[1]
            )

    usage_key = usage[0].strip() if usage and isinstance(usage[0], str) else "<unknown>"
    for (tier_id, duration_s), res_prices in candidates_by_key.items():
        unique_prices = set(res_prices.values())
        if len(unique_prices) == 1:
            var_costs.setdefault(tier_id, {})[duration_s] = next(iter(unique_prices))
        elif len(unique_prices) > 1:
            debug_logger.log_warning(
                f"[MODEL_CATALOG_SYNC] Ambiguous multi-resolution pricing without slot[23] "
                f"for {usage_key} tier={tier_id} duration={duration_s}s: {res_prices}; failing closed"
            )
    return var_costs


def _has_slot25_pricing_rows(usage: Any) -> bool:
    return (
        isinstance(usage, list)
        and len(usage) > 25
        and isinstance(usage[25], list)
        and bool(usage[25])
        and isinstance(usage[25][0], list)
        and bool(usage[25][0])
    )


def _extract_usage_tier_costs(usage: Any) -> Dict[int, int]:
    """Extract {tier_id: credit_cost} from an HTrJv usage entry's slot [4] and slot [25]."""
    costs: Dict[int, int] = {}
    if not isinstance(usage, list):
        return costs
    if len(usage) > 4 and isinstance(usage[4], list):
        for entry in usage[4]:
            if not isinstance(entry, list) or len(entry) < 2:
                continue
            tier_id = entry[0]
            if not isinstance(tier_id, int) or isinstance(tier_id, bool):
                continue
            val = entry[1]
            if (
                isinstance(val, list)
                and val
                and isinstance(val[0], list)
                and len(val[0]) >= 2
                and isinstance(val[0][1], (int, float))
                and not isinstance(val[0][1], bool)
                and val[0][1] >= 0
            ):
                costs[tier_id] = int(val[0][1])

    # Variable-duration models (e.g. macaron_cookie_edit*) report 0 in slot [4]
    # and carry real per-duration pricing in slot [25]. Use the standard 8s entry
    # (or nearest duration to 8s) as the representative routing cost when slot [4] is 0/absent.
    var_costs = _extract_usage_variable_tier_costs(usage)
    has_slot25 = _has_slot25_pricing_rows(usage)
    for tier_id, dur_map in var_costs.items():
        if not dur_map:
            continue
        ref_dur = 8 if 8 in dur_map else min(dur_map, key=lambda d: (abs(d - 8), d))
        default_var_cost = int(dur_map[ref_dur])
        if tier_id not in costs or (costs[tier_id] == 0 and default_var_cost > 0):
            costs[tier_id] = default_var_cost

    # Fail closed: if slot [25] declares variable pricing rows, do not let a slot [4]
    # zero placeholder poison paid tiers whose slot [25] pricing could not be resolved unambiguously.
    if has_slot25:
        for tier_id in list(costs.keys()):
            if costs[tier_id] == 0 and tier_id not in var_costs:
                costs.pop(tier_id, None)
    return costs


def _parse_family_section(
    section: Any,
    *,
    today: Optional[date] = None,
) -> Tuple[
    Set[str],
    List[Dict[str, Any]],
    Dict[str, Dict[int, int]],
    Dict[str, Dict[int, Dict[int, int]]],
]:
    keys: Set[str] = set()
    sunsets: List[Dict[str, Any]] = []
    key_costs: Dict[str, Dict[int, int]] = {}
    duration_key_costs: Dict[str, Dict[int, Dict[int, int]]] = {}
    if not isinstance(section, list):
        return keys, sunsets, key_costs, duration_key_costs

    ref_today = today or datetime.now(timezone.utc).date()

    for fam in section:
        if not isinstance(fam, list):
            continue
        display_name = str(fam[0]).strip() if len(fam) > 0 and isinstance(fam[0], str) else ""
        usages = fam[1] if len(fam) > 1 and isinstance(fam[1], list) else []
        family_id = str(fam[3]).strip() if len(fam) > 3 and isinstance(fam[3], str) else ""
        # aliases = fam[4] if len(fam) > 4 and isinstance(fam[4], list) else []
        # hidden = bool(fam[5]) if len(fam) > 5 else False
        raw_sunset = fam[6] if len(fam) > 6 else None

        fam_keys: List[str] = []
        for usage in usages:
            key = ""
            if isinstance(usage, list) and usage and isinstance(usage[0], str):
                key = usage[0].strip()
                tier_costs = _extract_usage_tier_costs(usage)
                if key and tier_costs:
                    key_costs[key] = tier_costs
                var_costs = _extract_usage_variable_tier_costs(usage)
                if key and var_costs:
                    duration_key_costs[key] = var_costs
            elif isinstance(usage, str):
                key = usage.strip()
            if key:
                keys.add(key)
                if key not in fam_keys:
                    fam_keys.append(key)

        sunset_dt = _parse_sunset_date(raw_sunset)
        if sunset_dt is not None:
            sunsets.append(
                {
                    "family_id": family_id,
                    "display_name": display_name,
                    "keys": fam_keys,
                    "sunset_date": sunset_dt.isoformat(),
                    "days_remaining": (sunset_dt - ref_today).days,
                }
            )

    return keys, sunsets, key_costs, duration_key_costs


def parse_htrjv_payload(
    payload: Any,
    *,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Parse Flow's HTrJv RPC payload into live model key sets, credit costs, and sunset notices."""
    root = _extract_htrjv_root(payload)
    if root is None:
        return {
            "live_video_keys": set(),
            "live_image_keys": set(),
            "live_extra_keys": set(),
            "sunsets": [],
            "key_costs": {},
            "duration_key_costs": {},
        }

    video_section = root[4] if len(root) > 4 else []
    image_section = root[5] if len(root) > 5 else []
    extra_section = root[7] if len(root) > 7 else []

    live_video_keys, video_sunsets, video_costs, video_dur_costs = _parse_family_section(
        video_section, today=today
    )
    live_image_keys, image_sunsets, image_costs, image_dur_costs = _parse_family_section(
        image_section, today=today
    )
    live_extra_keys, extra_sunsets, extra_costs, extra_dur_costs = _parse_family_section(
        extra_section, today=today
    )
    key_costs: Dict[str, Dict[int, int]] = {}
    key_costs.update(image_costs)
    key_costs.update(extra_costs)
    key_costs.update(video_costs)

    duration_key_costs: Dict[str, Dict[int, Dict[int, int]]] = {}
    duration_key_costs.update(image_dur_costs)
    duration_key_costs.update(extra_dur_costs)
    duration_key_costs.update(video_dur_costs)

    return {
        "live_video_keys": live_video_keys,
        "live_image_keys": live_image_keys,
        "live_extra_keys": live_extra_keys,
        "sunsets": video_sunsets + image_sunsets + extra_sunsets,
        "key_costs": key_costs,
        "duration_key_costs": duration_key_costs,
    }


def _collect_mapped_keys(model_config: Dict[str, Dict[str, Any]]) -> Set[str]:
    mapped: Set[str] = set()
    for cfg in model_config.values():
        if not isinstance(cfg, dict):
            continue
        for field in (
            "model_key",
            "reference_model_key",
            "start_model_key",
            "model_name",
            "upsample_model_key",
        ):
            val = cfg.get(field)
            if isinstance(val, str) and val.strip():
                mapped.add(val.strip())
        upsample = cfg.get("upsample")
        if isinstance(upsample, dict):
            up_key = upsample.get("model_key")
            if isinstance(up_key, str) and up_key.strip():
                mapped.add(up_key.strip())
    return mapped


def _collect_active_mapped_keys(model_config: Dict[str, Dict[str, Any]]) -> Set[str]:
    active: Set[str] = set()
    for cfg in model_config.values():
        if not isinstance(cfg, dict) or cfg.get("deprecated", False):
            continue
        for field in (
            "model_key",
            "reference_model_key",
            "start_model_key",
            "model_name",
            "upsample_model_key",
        ):
            val = cfg.get(field)
            if isinstance(val, str) and val.strip():
                active.add(val.strip())
    return active


class ModelCatalogSyncManager:
    """Synchronizes MODEL_CONFIG against Flow's live HTrJv model catalog and runtime deprecations."""

    def __init__(
        self,
        db: Optional[Database] = None,
        flow_client: Any = None,
        token_manager: Any = None,
        *,
        alert_notifier: Optional[AlertNotifier] = None,
        model_config: Optional[Dict[str, Dict[str, Any]]] = None,
        interval_seconds: Optional[int] = None,
        initial_delay_seconds: float = DEFAULT_INITIAL_DELAY_SECONDS,
    ):
        self.db = db
        self.flow_client = flow_client
        self.token_manager = token_manager
        self.alert_notifier = alert_notifier or default_alert_notifier
        self._model_config_override = model_config
        self._initial_delay_seconds = max(0.0, float(initial_delay_seconds))
        self._interval_seconds_override = interval_seconds

        self._task: Optional[asyncio.Task] = None
        self._sync_lock = asyncio.Lock()

        self.last_sync_at: Optional[str] = None
        self.last_sync_ok: Optional[bool] = None
        self.last_error: Optional[str] = None
        self.live_video_keys: Set[str] = set()
        self.live_image_keys: Set[str] = set()
        self.live_extra_keys: Set[str] = set()
        self.runtime_deprecated_keys: Set[str] = set()
        self.upcoming_sunsets: List[Dict[str, Any]] = []
        self.unmapped_live_keys: List[str] = []

    @property
    def model_config(self) -> Dict[str, Dict[str, Any]]:
        if self._model_config_override is not None:
            return self._model_config_override
        return _get_default_model_config()

    def _resolve_interval_seconds(self) -> int:
        if self._interval_seconds_override is not None:
            return max(0, int(self._interval_seconds_override))
        raw = os.environ.get("FLOW2API_MODEL_SYNC_INTERVAL_SECONDS")
        if raw is not None and raw.strip() != "":
            try:
                return max(0, int(raw.strip()))
            except Exception:
                pass
        return DEFAULT_SYNC_INTERVAL_SECONDS

    def is_enabled(self) -> bool:
        env_flag = os.environ.get("FLOW2API_MODEL_SYNC_ENABLED")
        if env_flag is not None and env_flag.strip() != "":
            if env_flag.strip().lower() in {"0", "false", "no", "off"}:
                return False
        return self._resolve_interval_seconds() > 0

    def apply_live_catalog(
        self,
        payload: Any,
        *,
        today: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Parse an HTrJv payload and update MODEL_CONFIG in place with safety guards."""
        parsed = parse_htrjv_payload(payload, today=today)
        live_video_keys: Set[str] = parsed["live_video_keys"]
        live_image_keys: Set[str] = parsed["live_image_keys"]
        live_extra_keys: Set[str] = parsed["live_extra_keys"]
        sunsets: List[Dict[str, Any]] = parsed["sunsets"]

        if (
            len(live_video_keys) < MIN_LIVE_VIDEO_KEYS_GUARD
            or len(live_image_keys) < MIN_LIVE_IMAGE_KEYS_GUARD
        ):
            reason = (
                f"HTrJv safety guard rejected payload "
                f"(video_keys={len(live_video_keys)} < {MIN_LIVE_VIDEO_KEYS_GUARD} or "
                f"image_keys={len(live_image_keys)} < {MIN_LIVE_IMAGE_KEYS_GUARD})"
            )
            debug_logger.log_warning(f"[MODEL_SYNC] {reason}")
            return {
                "applied": False,
                "reason": reason,
                "live_video_key_count": len(live_video_keys),
                "live_image_key_count": len(live_image_keys),
                "newly_deprecated_models": [],
                "upcoming_sunsets": [],
                "unmapped_live_keys": [],
            }

        catalog = self.model_config
        newly_deprecated_models: List[str] = []
        newly_deprecated_keys: Set[str] = set()

        for model_id, cfg in catalog.items():
            if not isinstance(cfg, dict):
                continue
            model_type = cfg.get("type")
            if model_type == "video":
                primary_key = str(cfg.get("model_key") or "").strip()
                ref_key = str(cfg.get("reference_model_key") or "").strip()
                start_key = str(cfg.get("start_model_key") or "").strip()
                checked_keys = [k for k in (primary_key, ref_key, start_key) if k]
                missing_keys = [k for k in checked_keys if k not in live_video_keys]
                if primary_key and primary_key not in live_video_keys:
                    was_active = not bool(cfg.get("deprecated", False))
                    cfg["deprecated"] = True
                    cfg["listed"] = False
                    cfg["replacement"] = (
                        "omni-1.2-flash-extend"
                        if cfg.get("video_type") == "extend"
                        else "omni-1.2-flash"
                    )
                    if was_active:
                        newly_deprecated_models.append(model_id)
                        newly_deprecated_keys.update(missing_keys)
                elif missing_keys:
                    # Drop stale secondary reference/start keys so runtime does not route to dead keys
                    if ref_key and ref_key not in live_video_keys:
                        cfg.pop("reference_model_key", None)
                        newly_deprecated_keys.add(ref_key)
                    if start_key and start_key not in live_video_keys:
                        cfg.pop("start_model_key", None)
                        newly_deprecated_keys.add(start_key)
            elif model_type == "image":
                model_name = str(cfg.get("model_name") or "").strip()
                if not model_name or model_name in _PSEUDO_IMAGE_TOOL_MODELS:
                    continue
                if model_name not in live_image_keys:
                    was_active = not bool(cfg.get("deprecated", False))
                    cfg["deprecated"] = True
                    cfg["listed"] = False
                    cfg["replacement"] = "nano-banana-3"
                    if was_active:
                        newly_deprecated_models.append(model_id)
                        newly_deprecated_keys.add(model_name)

        mapped_keys = _collect_mapped_keys(catalog)
        all_live_keys = live_video_keys | live_image_keys | live_extra_keys
        unmapped_live_keys = sorted(all_live_keys - mapped_keys)

        active_mapped_keys = _collect_active_mapped_keys(catalog)
        upcoming_sunsets: List[Dict[str, Any]] = []
        for entry in sunsets:
            days_remaining = int(entry.get("days_remaining", 9999))
            entry_keys = [k for k in (entry.get("keys") or []) if k]
            maps_active_model = any(k in active_mapped_keys for k in entry_keys)
            if maps_active_model and days_remaining <= SUNSET_ALERT_WINDOW_DAYS:
                is_overdue = days_remaining < 0
                enriched_entry = {**entry, "overdue": is_overdue}
                upcoming_sunsets.append(enriched_entry)
                family_label = entry.get("display_name") or entry.get("family_id")
                if is_overdue:
                    overdue_days = abs(days_remaining)
                    debug_logger.log_warning(
                        f"[MODEL_SYNC] Model family '{family_label}' "
                        f"passed scheduled sunset {entry.get('sunset_date')} "
                        f"by {overdue_days} day(s) but still maps active catalog models "
                        f"(keys={entry_keys[:5]})"
                    )
                else:
                    debug_logger.log_warning(
                        f"[MODEL_SYNC] Model family '{family_label}' "
                        f"sunsetting in {days_remaining} day(s) on {entry.get('sunset_date')} "
                        f"(keys={entry_keys[:5]})"
                    )
                if self.alert_notifier is not None:
                    self.alert_notifier.notify(
                        "model_sunset_overdue" if is_overdue else "model_sunset_soon",
                        title=(
                            f"Flow model sunset overdue: {family_label}"
                            if is_overdue
                            else f"Flow model sunset soon: {family_label}"
                        ),
                        message=(
                            f"Model family {family_label} "
                            f"passed its scheduled sunset on {entry.get('sunset_date')} "
                            f"({abs(days_remaining)} day(s) overdue) and still maps active models."
                            if is_overdue
                            else f"Model family {family_label} "
                            f"is scheduled to sunset on {entry.get('sunset_date')} "
                            f"({days_remaining} day(s) remaining)."
                        ),
                        severity="warning",
                        dedup_key=(
                            f"sunset_overdue:{family_label}:{entry.get('sunset_date')}"
                            if is_overdue
                            else f"sunset:{family_label}:{entry.get('sunset_date')}"
                        ),
                        details={
                            "family_id": entry.get("family_id"),
                            "display_name": entry.get("display_name"),
                            "sunset_date": entry.get("sunset_date"),
                            "days_remaining": days_remaining,
                            "overdue": is_overdue,
                            "keys": entry_keys[:10],
                        },
                    )

        if newly_deprecated_models:
            sorted_keys = sorted(newly_deprecated_keys)
            debug_logger.log_warning(
                f"[MODEL_SYNC] Auto-deprecated {len(newly_deprecated_models)} model(s) "
                f"absent from live HTrJv catalog (keys={sorted_keys})"
            )
            if self.alert_notifier is not None:
                self.alert_notifier.notify(
                    "model_deprecated",
                    title=f"Flow models auto-deprecated ({len(newly_deprecated_models)})",
                    message=(
                        f"HTrJv live catalog sync deprecated {len(newly_deprecated_models)} model(s) "
                        f"for missing upstream keys: {', '.join(sorted_keys[:10])}"
                    ),
                    severity="warning",
                    dedup_key=f"deprecated:{','.join(sorted_keys[:5])}",
                    details={
                        "source": "htrjv_sync",
                        "deprecated_keys": sorted_keys,
                        "affected_models": newly_deprecated_models[:20],
                        "affected_count": len(newly_deprecated_models),
                    },
                )

        self.live_video_keys = set(live_video_keys)
        self.live_image_keys = set(live_image_keys)
        self.live_extra_keys = set(live_extra_keys)
        self.upcoming_sunsets = list(upcoming_sunsets)
        self.unmapped_live_keys = list(unmapped_live_keys)
        credit_cost_keys_count = update_live_model_credit_costs(
            parsed.get("key_costs") or {},
            duration_key_costs=parsed.get("duration_key_costs") or {},
        )

        return {
            "applied": True,
            "live_video_key_count": len(live_video_keys),
            "live_image_key_count": len(live_image_keys),
            "live_extra_key_count": len(live_extra_keys),
            "credit_cost_keys_count": credit_cost_keys_count,
            "newly_deprecated_models": newly_deprecated_models,
            "newly_deprecated_keys": sorted(newly_deprecated_keys),
            "upcoming_sunsets": upcoming_sunsets,
            "unmapped_live_keys": unmapped_live_keys,
            "new_upstream_keys": unmapped_live_keys,
        }

    def mark_model_key_deprecated_runtime(
        self, model_key: str, source_model_id: str = ""
    ) -> List[str]:
        """Immediately deprecate all MODEL_CONFIG entries matching model_key upon live DEPRECATED_MODEL_KEY."""
        target_key = str(model_key or "").strip()
        if not target_key:
            return []

        catalog = self.model_config
        affected: List[str] = []

        for model_id, cfg in catalog.items():
            if not isinstance(cfg, dict):
                continue
            model_type = cfg.get("type")
            matched = False
            if model_type == "video":
                if (
                    str(cfg.get("model_key") or "").strip() == target_key
                    or str(cfg.get("reference_model_key") or "").strip() == target_key
                    or str(cfg.get("start_model_key") or "").strip() == target_key
                ):
                    matched = True
                    cfg["deprecated"] = True
                    cfg["listed"] = False
                    cfg["replacement"] = (
                        "omni-1.2-flash-extend"
                        if cfg.get("video_type") == "extend"
                        else "omni-1.2-flash"
                    )
            elif model_type == "image":
                model_name = str(cfg.get("model_name") or "").strip()
                if (
                    model_name
                    and model_name not in _PSEUDO_IMAGE_TOOL_MODELS
                    and model_name == target_key
                ):
                    matched = True
                    cfg["deprecated"] = True
                    cfg["listed"] = False
                    cfg["replacement"] = "nano-banana-3"
            if matched:
                affected.append(model_id)

        self.runtime_deprecated_keys.add(target_key)
        debug_logger.log_warning(
            f"[MODEL_SYNC] Runtime DEPRECATED_MODEL_KEY quarantined key='{target_key}' "
            f"(source_model='{source_model_id}', affected={len(affected)} model(s))"
        )
        if self.alert_notifier is not None:
            self.alert_notifier.notify(
                "model_deprecated",
                title=f"Runtime model key deprecated: {target_key}",
                message=(
                    f"Upstream returned DEPRECATED_MODEL_KEY for '{target_key}' "
                    f"(source_model={source_model_id or 'unknown'}); quarantined {len(affected)} model(s)."
                ),
                severity="warning",
                dedup_key=f"runtime_deprecated:{target_key}",
                details={
                    "source": "runtime_deprecated_model_key",
                    "model_key": target_key,
                    "source_model_id": source_model_id,
                    "affected_models": affected[:20],
                    "affected_count": len(affected),
                },
            )
        return affected

    async def _pick_sync_token(self) -> Optional[Any]:
        if self.db is None:
            return None
        tokens = await self.db.get_active_tokens()
        candidates = [
            t
            for t in tokens
            if getattr(t, "is_active", False)
            and str(getattr(t, "google_cookies", "") or "").strip()
        ]
        if not candidates:
            return None
        # Prefer tokens with a dedicated proxy_url configured and no ban_reason
        candidates.sort(
            key=lambda t: (
                0 if not getattr(t, "ban_reason", None) else 1,
                0 if str(getattr(t, "proxy_url", "") or "").strip() else 1,
                int(getattr(t, "id", 0) or 0),
            )
        )
        return candidates[0]

    async def _call_htrjv_with_token_proxy(self, token: Any) -> Any:
        if self.flow_client is None:
            raise RuntimeError("FlowClient is not configured for ModelCatalogSyncManager")

        proxy_url = str(getattr(token, "proxy_url", "") or "").strip()
        if not proxy_url:
            proxy_manager = getattr(self.flow_client, "proxy_manager", None)
            if proxy_manager is not None:
                if hasattr(proxy_manager, "get_request_proxy_url"):
                    proxy_url = str(await proxy_manager.get_request_proxy_url() or "").strip()
                elif hasattr(proxy_manager, "get_proxy_url"):
                    proxy_url = str(await proxy_manager.get_proxy_url() or "").strip()

        has_fp = hasattr(self.flow_client, "get_request_fingerprint") and hasattr(
            self.flow_client, "_set_request_fingerprint"
        )
        previous_fingerprint = (
            self.flow_client.get_request_fingerprint() if has_fp else None
        )
        if has_fp and proxy_url:
            next_fingerprint = dict(previous_fingerprint or {})
            next_fingerprint["proxy_url"] = proxy_url
            self.flow_client._set_request_fingerprint(next_fingerprint)

        try:
            return await self.flow_client._current_rpc(
                rpc_id="HTrJv",
                argument=[],
                google_cookies=token.google_cookies,
                token_id=token.id,
                source_path="/projects",
            )
        finally:
            if has_fp:
                self.flow_client._set_request_fingerprint(previous_fingerprint)
            if self.token_manager is not None and hasattr(
                self.token_manager, "persist_rotated_cookies"
            ):
                try:
                    await self.token_manager.persist_rotated_cookies(token)
                except Exception:
                    pass

    async def sync_once(self) -> Dict[str, Any]:
        """Fetch Flow's live HTrJv catalog via an active token's proxy and apply updates."""
        async with self._sync_lock:
            now_iso = datetime.now(timezone.utc).isoformat()
            token = await self._pick_sync_token()
            if token is None:
                self.last_sync_at = now_iso
                self.last_sync_ok = False
                self.last_error = "No active token with google_cookies available for HTrJv sync"
                debug_logger.log_warning(f"[MODEL_SYNC] {self.last_error}")
                return {"success": False, "error": self.last_error, "status": self.get_status()}

            try:
                payload = await self._call_htrjv_with_token_proxy(token)
                result = self.apply_live_catalog(payload)
                self.last_sync_at = now_iso
                if result.get("applied"):
                    self.last_sync_ok = True
                    self.last_error = None
                    debug_logger.log_info(
                        f"[MODEL_SYNC] HTrJv sync succeeded via token {token.id}: "
                        f"video_keys={result['live_video_key_count']}, "
                        f"image_keys={result['live_image_key_count']}, "
                        f"newly_deprecated={len(result['newly_deprecated_models'])}, "
                        f"unmapped={len(result['unmapped_live_keys'])}"
                    )
                    return {"success": True, "result": result, "status": self.get_status()}
                self.last_sync_ok = False
                self.last_error = str(result.get("reason") or "HTrJv payload not applied")
                return {
                    "success": False,
                    "error": self.last_error,
                    "result": result,
                    "status": self.get_status(),
                }
            except Exception as exc:
                self.last_sync_at = now_iso
                self.last_sync_ok = False
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                debug_logger.log_warning(
                    f"[MODEL_SYNC] HTrJv sync failed via token {token.id}: {self.last_error}"
                )
                return {"success": False, "error": self.last_error, "status": self.get_status()}

    async def _loop(self) -> None:
        if self._initial_delay_seconds > 0:
            await asyncio.sleep(self._initial_delay_seconds)
        while True:
            try:
                if self.is_enabled():
                    await self.sync_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                debug_logger.log_error(f"[MODEL_SYNC] Background loop error: {exc}")
            interval = max(60, self._resolve_interval_seconds() or DEFAULT_SYNC_INTERVAL_SECONDS)
            await asyncio.sleep(interval)

    def start(self) -> None:
        if not self.is_enabled():
            return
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

    def get_status(self) -> Dict[str, Any]:
        catalog = self.model_config
        deprecated_count = sum(
            1
            for cfg in catalog.values()
            if isinstance(cfg, dict) and cfg.get("deprecated", False)
        )
        return {
            "enabled": self.is_enabled(),
            "interval_seconds": self._resolve_interval_seconds(),
            "last_sync_at": self.last_sync_at,
            "last_sync_ok": self.last_sync_ok,
            "last_error": self.last_error,
            "live_video_key_count": len(self.live_video_keys),
            "live_image_key_count": len(self.live_image_keys),
            "deprecated_model_count": deprecated_count,
            "runtime_deprecated_keys": sorted(self.runtime_deprecated_keys),
            "upcoming_sunsets": list(self.upcoming_sunsets),
            "unmapped_live_keys": list(self.unmapped_live_keys),
        }
