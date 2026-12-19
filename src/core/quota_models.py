"""Canonical upstream Google Flow model-family mapping for quota tracking & cooldowns."""

from __future__ import annotations

from typing import Optional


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
    if norm.startswith("gemini-tts"):
        return "gemini-tts"

    # Video families
    if norm == "omni" or norm.startswith("omni-") or norm.startswith("abra"):
        return "omni"
    if norm == "veo" or norm.startswith("veo-"):
        return "veo"

    return cleaned
