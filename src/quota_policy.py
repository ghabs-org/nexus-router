"""Opt-in subscription and quota-aware ranking policy shared by router and CLI proxy.

Off by default (`enabled: false`). Enable via `scoring.quota_awareness.enabled` or
`cli_proxy.quota_awareness.enabled`. A value in routing.yaml always wins;
`NEXUS_ROUTER_QUOTA_AWARENESS` only applies where the key is absent, so it is not
a kill switch and does not enable the core router while routing.yaml says false.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from typing import Optional

from .health import _parse_iso8601, is_quota_window_reset
from .pricing import marginal_cost_score
from .types import ProviderHealth

DEFAULT_QUOTA_AWARENESS: dict = {
    "enabled": False,
    "stale_after_seconds": 3600.0,
    "stale_quota_score": 0.50,
    "missing_quota_score": 0.55,
    "reset_grace_score": 0.80,
    "soon_reset_hours": 4.0,
    "long_reset_hours": 168.0,
    "weights": {
        "quality": 0.40,
        "quota": 0.25,
        "marginal_cost": 0.20,
        "reliability": 0.15,
    },
}

_WEIGHT_KEYS = ("quality", "quota", "marginal_cost", "reliability")


def _normalize_weights(raw: Optional[dict]) -> dict[str, float]:
    defaults = DEFAULT_QUOTA_AWARENESS["weights"]
    source = raw if isinstance(raw, dict) else defaults
    values: dict[str, float] = {}
    for key in _WEIGHT_KEYS:
        val = source.get(key, defaults[key])
        if isinstance(val, bool) or val is None:
            return dict(defaults)
        try:
            num = float(val)
        except (TypeError, ValueError):
            return dict(defaults)
        if not math.isfinite(num) or num < 0.0:
            return dict(defaults)
        values[key] = num
    total = sum(values.values())
    if total <= 0.0:
        return dict(defaults)
    return {key: round(values[key] / total, 6) for key in _WEIGHT_KEYS}


def resolve_config(raw_cfg: Optional[dict]) -> dict:
    raw = raw_cfg if isinstance(raw_cfg, dict) else {}
    if "enabled" in raw and raw["enabled"] is not None:
        enabled = bool(raw["enabled"])
    else:
        enabled = os.getenv("NEXUS_ROUTER_QUOTA_AWARENESS", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
    return {
        "enabled": enabled,
        "stale_after_seconds": float(raw.get("stale_after_seconds", DEFAULT_QUOTA_AWARENESS["stale_after_seconds"])),
        "stale_quota_score": float(raw.get("stale_quota_score", DEFAULT_QUOTA_AWARENESS["stale_quota_score"])),
        "missing_quota_score": float(raw.get("missing_quota_score", DEFAULT_QUOTA_AWARENESS["missing_quota_score"])),
        "reset_grace_score": float(raw.get("reset_grace_score", DEFAULT_QUOTA_AWARENESS["reset_grace_score"])),
        "soon_reset_hours": float(raw.get("soon_reset_hours", DEFAULT_QUOTA_AWARENESS["soon_reset_hours"])),
        "long_reset_hours": float(raw.get("long_reset_hours", DEFAULT_QUOTA_AWARENESS["long_reset_hours"])),
        "weights": _normalize_weights(raw.get("weights")),
    }


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _clamp_ratio(value: Optional[float]) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(0.0, min(1.0, num))


def evaluate_provider_quota(
    provider_health: Optional[ProviderHealth],
    now: Optional[datetime] = None,
    cfg: Optional[dict] = None,
) -> dict:
    """Classify provider quota state as reset, missing, exhausted, stale, or fresh."""
    resolved = resolve_config(cfg)
    current = _to_utc(now if now is not None else datetime.now(timezone.utc))

    quota = (provider_health.quota or "unknown").strip().lower() if provider_health else "unknown"
    ratio = _clamp_ratio(provider_health.quota_remaining_ratio) if provider_health else None
    reset_at = provider_health.quota_reset_at if provider_health else None
    updated_at = (
        (provider_health.quota_updated_at or provider_health.last_check_at)
        if provider_health
        else None
    )
    updated_dt = _parse_iso8601(updated_at)
    reset_dt = _parse_iso8601(reset_at)
    age_seconds = round((current - updated_dt).total_seconds(), 1) if updated_dt is not None else None
    hours_to_reset = (
        round((reset_dt - current).total_seconds() / 3600.0, 2)
        if reset_dt is not None
        else None
    )

    def _result(status: str, reason: str, quota_score: float) -> dict:
        return {
            "status": status,
            "reason": reason,
            "quota_score": round(max(0.0, min(1.0, float(quota_score))), 4),
            "remaining_ratio": ratio,
            "reset_at": reset_at,
            "updated_at": updated_at,
            "age_seconds": age_seconds,
            "hours_to_reset": hours_to_reset,
        }

    # 1. Reset window elapsed since last quota observation.
    if provider_health is not None and (
        quota == "reset" or is_quota_window_reset(reset_at, updated_at, current)
    ):
        return _result("reset", "quota_reset_window_elapsed", resolved["reset_grace_score"])

    # 2. Missing quota telemetry.
    if provider_health is None or (quota in {"", "unknown"} and ratio is None):
        return _result("missing", "quota_missing", resolved["missing_quota_score"])

    # 3. Exhausted quota.
    if quota == "exhausted" or (ratio is not None and ratio <= 0.02):
        return _result("exhausted", "quota_exhausted", 0.0)

    # 4. Stale quota observation.
    if updated_dt is None or (current - updated_dt).total_seconds() > resolved["stale_after_seconds"]:
        raw_remaining = ratio if ratio is not None else (0.20 if quota == "low" else resolved["stale_quota_score"])
        stale_score = min(raw_remaining, resolved["stale_quota_score"])
        reason = "quota_stale:unknown_age" if age_seconds is None else f"quota_stale:{int(max(0, age_seconds))}s"
        return _result("stale", reason, stale_score)

    # 5. Fresh quota observation.
    remaining = ratio if ratio is not None else (
        0.85 if quota == "healthy" else 0.20 if quota == "low" else resolved["missing_quota_score"]
    )
    if reset_dt is not None and reset_dt > current:
        hrs = (reset_dt - current).total_seconds() / 3600.0
        soon = resolved["soon_reset_hours"]
        long_h = resolved["long_reset_hours"]
        urgency_boost = 0.0
        conservation_penalty = 0.0
        if soon > 0 and hrs <= soon and remaining >= 0.25:
            urgency_boost = 0.15 * (1.0 - hrs / soon) * remaining
        elif hrs > soon and remaining < 0.50:
            horizon = min(1.0, (hrs - soon) / max(1.0, long_h - soon))
            conservation_penalty = 0.15 * horizon * (1.0 - remaining)
        quota_score = remaining + urgency_boost - conservation_penalty
        if urgency_boost > 0.02:
            reason = "quota_fresh_reset_soon"
        elif conservation_penalty > 0.02:
            reason = "quota_fresh_conserving"
        else:
            reason = "quota_fresh"
        return _result("fresh", reason, quota_score)

    return _result("fresh", "quota_fresh", remaining)


def compute_quota_aware_score(
    *,
    model_id: str,
    provider: str,
    expected_quality: float,
    reliability: float,
    provider_health: Optional[ProviderHealth],
    fallback_cost_score: float = 0.65,
    now: Optional[datetime] = None,
    cfg: Optional[dict] = None,
) -> tuple[float, dict]:
    """Combine expected quality, quota state/reset, marginal cost, and reliability."""
    resolved = resolve_config(cfg)
    weights = resolved["weights"]
    qinfo = evaluate_provider_quota(provider_health, now=now, cfg=resolved)
    cost_score, cost_source, blended_usd = marginal_cost_score(
        model_id, provider, fallback_cost_score=fallback_cost_score
    )
    quality = max(0.0, min(1.0, float(expected_quality)))
    rel = max(0.0, min(1.0, float(reliability)))
    score = (
        weights["quality"] * quality
        + weights["quota"] * qinfo["quota_score"]
        + weights["marginal_cost"] * cost_score
        + weights["reliability"] * rel
    )
    score = round(max(0.0, min(1.0, score)), 4)
    explanation = {
        **qinfo,
        "expected_quality": round(quality, 4),
        "reliability": round(rel, 4),
        "marginal_cost_score": cost_score,
        "cost_source": cost_source,
        "blended_usd_per_mtok": blended_usd,
        "quota_aware_score": score,
        "allow_primary": bool(provider_health.allow_primary) if provider_health is not None else True,
        "allow_fallback": bool(provider_health.allow_fallback) if provider_health is not None else True,
    }
    return score, explanation
