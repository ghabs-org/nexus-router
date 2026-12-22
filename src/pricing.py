"""Model tariffs (policies/pricing.yaml) for outcome cost estimates.

Subscription providers have no per-call price: their marginal cost is 0 and the
estimate says so. Models without a tariff keep the old score-based proxy, marked
as such, so reports never present a guess as a price.
"""

from __future__ import annotations

import fnmatch
from typing import Optional

import yaml

from .paths import POLICIES_ROOT

PRICING_FILE = POLICIES_ROOT / "pricing.yaml"
_cache: dict = {"mtime": None, "table": {"models": {}, "subscription_providers": []}}


def pricing_table() -> dict:
    """The tariff table, re-read when the file changes; empty when there is no file."""
    try:
        mtime = PRICING_FILE.stat().st_mtime
    except OSError:
        return {"models": {}, "subscription_providers": [], "source": None}
    if _cache["mtime"] != mtime:
        with open(PRICING_FILE) as file:
            raw = yaml.safe_load(file) or {}
        models = {
            str(pattern): _price(price)
            for pattern, price in (raw.get("models") or {}).items()
            if isinstance(price, dict)
        }
        _cache.update(
            mtime=mtime,
            table={"models": models, "subscription_providers": list(raw.get("subscription_providers") or [])},
        )
    return {**_cache["table"], "source": str(PRICING_FILE)}


def _price(raw: dict) -> dict:
    price = {
        "input_per_mtok": float(raw.get("input_per_mtok", 0)),
        "output_per_mtok": float(raw.get("output_per_mtok", 0)),
    }
    tier = raw.get("long_context")
    if isinstance(tier, dict) and int(tier.get("above_input_tokens") or 0) > 0:
        price["long_context"] = {
            "above_input_tokens": int(tier["above_input_tokens"]),
            "input_per_mtok": float(tier.get("input_per_mtok", price["input_per_mtok"])),
            "output_per_mtok": float(tier.get("output_per_mtok", price["output_per_mtok"])),
        }
    return price


def rates(price: dict, input_tokens: Optional[int]) -> tuple[float, float]:
    """(input, output) USD per MTok; a long-context tier prices the whole request."""
    tier = price.get("long_context")
    if tier and int(input_tokens or 0) > tier["above_input_tokens"]:
        return tier["input_per_mtok"], tier["output_per_mtok"]
    return price["input_per_mtok"], price["output_per_mtok"]


def tariff(model_id: str) -> Optional[dict]:
    """Exact id first, then the most specific matching glob (longest pattern)."""
    models = pricing_table()["models"]
    if model_id in models:
        return models[model_id]
    matches = [pattern for pattern in models if fnmatch.fnmatchcase(model_id, pattern)]
    return models[max(matches, key=len)] if matches else None


def estimate(
    model_id: Optional[str], provider: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]
) -> tuple[Optional[float], Optional[str]]:
    """(usd, source) with source tariff|subscription, or (None, None) when no price applies."""
    if provider and provider in pricing_table()["subscription_providers"]:
        return 0.0, "subscription"
    price = tariff(model_id or "")
    if price is None or (input_tokens is None and output_tokens is None):
        return None, None
    input_rate, output_rate = rates(price, input_tokens)
    usd = (int(input_tokens or 0) * input_rate + int(output_tokens or 0) * output_rate) / 1e6
    return round(usd, 8), "tariff"


def marginal_cost_score(
    model_id: Optional[str],
    provider: Optional[str],
    fallback_cost_score: float = 0.65,
) -> tuple[float, str, Optional[float]]:
    """Return (score in (0, 1], source, blended_usd_per_mtok) for ranking."""
    if provider and provider in pricing_table()["subscription_providers"]:
        return 1.0, "subscription", 0.0
    price = tariff(model_id or "")
    if price is None and provider and model_id and "/" not in model_id:
        price = tariff(f"{provider}/{model_id}")
    if price is not None:
        blended = 0.75 * price["input_per_mtok"] + 0.25 * price["output_per_mtok"]
        score = round(1.0 / (1.0 + max(0.0, blended) / 5.0), 4)
        return score, "tariff", round(blended, 6)
    clamped = round(max(0.0, min(1.0, float(fallback_cost_score))), 4)
    return clamped, "proxy", None
