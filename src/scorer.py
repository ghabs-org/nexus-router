"""
scorer.py — Model scoring engine for Nexus Router.

Takes:
- ClassifierOutput (from Nexus classifier agent)
- List of candidate models (from normalized registry)
- Provider health snapshot
- Learned model stats (from SQLite)
- Policy weights (from routing.yaml)

Returns:
- Ranked list of ModelScore objects
"""

from datetime import datetime, timedelta, timezone
import math
import re
from typing import Optional

from .types import ClassifierOutput, ModelScore, ProviderHealth
from .quota_policy import compute_quota_aware_score, resolve_config as resolve_quota_config

# ── Scoring weights (can be overridden from routing.yaml) ────────────────────
DEFAULT_WEIGHTS = {
    "task_fit":   0.50,
    "health":     0.20,
    "preference": 0.10,
    "learned":    0.10,
    "cost":       0.05,
    "speed":      0.03,
    "eco":        0.02,
}

# Models scoring below this health score are excluded entirely
HEALTH_HARD_CUTOFF = 0.30

# Task type → model capability dimension used for task_fit
TASK_TO_DIMENSION = {
    "coding":          "coding",
    "code_review":     "review",
    "reasoning":       "reasoning",
    "summarization":   "summarize",
    "fast_utility":    "fast",
    "long_context":    "context",
    "vision":          "vision",
    "general_chat":    "reasoning",
    "eco":             "eco",
}

# Minimum vision score to be eligible for vision tasks
VISION_MIN_SCORE = 0.50

# Context window thresholds for long_context task
LONG_CONTEXT_MIN_TOKENS = 200_000

# Lightweight models are fine for cheap/fast turns, but should not win
# high-complexity reasoning unless the user explicitly picked fast/free routing.
LIGHTWEIGHT_MODEL_HINTS = {"mini", "flash", "haiku"}

# Complexity → scoring adjustments for preference dimension
COMPLEXITY_PREFERENCE = {
    "low":    {"fast": +0.10, "cost": +0.10, "coding": -0.05, "reasoning": -0.05},
    "medium": {},
    "high":   {"coding": +0.10, "reasoning": +0.10, "review": +0.10, "fast": -0.10},
}

# cost_profile → weighting adjustment
COST_PROFILE_WEIGHT = {
    "cheap":    {"cost": 0.20, "speed": 0.05, "eco": 0.10, "task_fit": 0.35, "health": 0.20, "preference": 0.05, "learned": 0.05},
    "balanced": DEFAULT_WEIGHTS,
    "premium":  {"task_fit": 0.60, "health": 0.15, "preference": 0.10, "learned": 0.10, "cost": 0.02, "speed": 0.02, "eco": 0.01},
    "reasoning": {"task_fit": 0.62, "health": 0.14, "preference": 0.10, "learned": 0.10, "cost": 0.01, "speed": 0.02, "eco": 0.01},
    "eco":      {"eco": 0.45, "cost": 0.20, "task_fit": 0.15, "health": 0.10, "preference": 0.05, "learned": 0.05, "speed": 0.00},
}

# Default modes rank task benchmarks first; policy lists are fallback priors.
# "off" is shadow-only and must predict what "auto" would do.
POLICY_ORDERED_MODES = {"", "auto", "balanced", "off"}

# Per-task routing objective weights.
# Explicitly captures task tradeoffs:
# - fast_utility: latency-first among healthy models
# - reasoning/coding/long_context/vision: quality-first (latency secondary)
TASK_OBJECTIVE_WEIGHTS = {
    "fast_utility": {"quality": 0.18, "latency": 0.52, "reliability": 0.15, "cost": 0.15},
    "reasoning": {"quality": 0.62, "latency": 0.05, "reliability": 0.23, "cost": 0.10},
    "coding": {"quality": 0.58, "latency": 0.08, "reliability": 0.22, "cost": 0.12},
    "code_review": {"quality": 0.56, "latency": 0.08, "reliability": 0.24, "cost": 0.12},
    "long_context": {"quality": 0.60, "latency": 0.05, "reliability": 0.23, "cost": 0.12},
    "vision": {"quality": 0.58, "latency": 0.08, "reliability": 0.22, "cost": 0.12},
    "default": {"quality": 0.42, "latency": 0.18, "reliability": 0.22, "cost": 0.18},
}

TURN_LATENCY_MIN_SAMPLES = 3
TURN_LATENCY_PRIOR_SAMPLES = 3

LATENCY_OBJECTIVE_FRESH_MINUTES = 30
LATENCY_OBJECTIVE_STALE_HOURS = 24


def score_models(
    classifier: ClassifierOutput,
    models: list[dict],
    provider_health: dict[str, ProviderHealth],
    learned_stats: dict[str, dict],
    policy_weights: Optional[dict] = None,
    fitted_weights_bundle: Optional[dict] = None,
    fitted_weights_min_samples: int = 40,
    routing_policy: Optional[dict] = None,
    route_mode: Optional[str] = None,
    free_only: bool = False,
    cooling_models: Optional[set[str]] = None,
    quota_awareness: Optional[dict] = None,
    now: Optional[datetime] = None,
    low_quality_tolerance: float = 0.0,
) -> list[ModelScore]:
    """
    Score all candidate models and return a ranked list.

    Args:
        classifier:      Structured classifier output
        models:          List of normalized model dicts from registry
        provider_health: Dict of provider_id → ProviderHealth
        learned_stats:   Dict of model_id → stats from DB
        policy_weights:  Optional weight override (from routing.yaml)
        routing_policy:  Optional routing policy dict (for preference ordering)
        low_quality_tolerance: On low-complexity turns, models this close to the best
                         task benchmark tie on quality and rank by composite score

    Returns:
        List of ModelScore sorted by total_score descending.
        Excluded models are appended at the end with excluded=True.
    """
    weights, weight_source = _resolve_weights(
        classifier,
        policy_weights,
        fitted_weights_bundle=fitted_weights_bundle,
        fitted_weights_min_samples=fitted_weights_min_samples,
    )
    task_dim = TASK_TO_DIMENSION.get(classifier.task_type, "reasoning")
    score_mechanisms_base = [weight_source]
    preference_order = _build_preference_order(classifier.task_type, routing_policy)
    benchmark_mode = not free_only and (route_mode or "").strip().lower() in POLICY_ORDERED_MODES
    # Explicit modes (fast/eco/free/reasoning) keep their chosen objectives.
    # An unavailable preferred provider must not suppress healthy alternatives.
    policy_ordered = (
        not free_only
        and (route_mode or "").strip().lower() in POLICY_ORDERED_MODES
        and any(
            m["id"] in preference_order and m.get("availability", {}).get("authed", False)
            and m.get("availability", {}).get("available") is not False
            and (
                provider_health[m["provider"]].health_score
                if m["provider"] in provider_health else 0.85
            ) >= HEALTH_HARD_CUTOFF
            for m in models
        )
    )
    # Build preference config: merge routing_policy overrides over safe defaults.
    # Feedback is ALWAYS enabled regardless of routing_policy state.
    _preference_defaults: dict = {
        "enabled": True,
        "max_bump": 0.08,
        "max_penalty": 0.30,
        "min_samples": 3,
        "decay_window_days": 30,
        "hard_exclude_enabled": True,
        "hard_exclude_min_samples": 10,
        "hard_exclude_centered_score_lte": -0.8,
    }
    _policy_preference_cfg = ((routing_policy or {}).get("feedback", {}) or {}).get("model_preference", {}) or {}
    preference_cfg = {**_preference_defaults, **{k: v for k, v in _policy_preference_cfg.items() if v is not None}}
    qa_cfg = resolve_quota_config(quota_awareness)
    qa_enabled = bool(qa_cfg["enabled"])

    eligible  = []
    excluded  = []

    for model_dict in models:
        model_id  = model_dict["id"]
        provider  = model_dict["provider"]
        scores_raw = model_dict.get("scores", {})
        features  = model_dict.get("features", {})
        avail     = model_dict.get("availability", {})
        benchmark = _task_benchmark(model_dict, classifier.task_type)

        # ── Hard exclusions ──────────────────────────────────────────────────

        # Must be available/authed
        if not avail.get("authed", False):
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="not_authed",
            ))
            continue

        if avail.get("available") is False:
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="not_available",
            ))
            continue

        # Free filter: only allow models explicitly marked free.
        if free_only and features.get("is_free") is not True:
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="not_free",
            ))
            continue

        if policy_ordered and model_id not in preference_order and benchmark is None:
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="not_in_task_policy",
            ))
            continue

        # Shared free tiers are rate limited upstream and carry no benchmark
        # data, so they win on cost alone. Only serve them when asked to.
        requested_mode = (route_mode or "").strip().lower()
        if not free_only and requested_mode != "free" and _is_shared_free_tier(model_id):
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="shared_free_tier",
            ))
            continue

        # Vision task: must have vision support
        if classifier.task_type == "vision" and scores_raw.get("vision", 0.0) < VISION_MIN_SCORE:
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="no_vision_support",
            ))
            continue

        # Long context: must have large enough context window
        if classifier.needs_long_context or classifier.task_type == "long_context":
            ctx = features.get("contextWindow", 0)
            if ctx < LONG_CONTEXT_MIN_TOKENS:
                excluded.append(ModelScore(
                    model_id=model_id, provider=provider,
                    total_score=0.0, task_fit=0.0, health=0.0,
                    preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                    excluded=True, exclusion_reason=f"context_too_small:{ctx}",
                ))
                continue

        # High-complexity reasoning guardrail: do not let cheap/lightweight
        # variants win by small learned/cost/speed differences. Explicit
        # fast/free modes are the opt-out when the user really wants cheap.
        mode = (route_mode or "").strip().lower()
        if (
            classifier.task_type == "reasoning"
            and classifier.complexity == "high"
            and mode not in {"fast", "free"}
            and _is_lightweight_model(model_id)
        ):
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="lightweight_excluded_for_high_reasoning",
            ))
            continue

        # Per-model circuit breaker (src/cooldowns.py) for this task scope
        if cooling_models and model_id in cooling_models:
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=0.0,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="model_cooldown",
            ))
            continue

        # Provider health hard cutoff
        ph = provider_health.get(provider)
        health_score = ph.health_score if ph else 0.85  # assume reasonable if no data
        if ph is not None and not ph.allow_primary and not ph.allow_fallback:
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=health_score,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason="provider_disallowed",
            ))
            continue
        if health_score < HEALTH_HARD_CUTOFF:
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=0.0, health=health_score,
                preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                excluded=True, exclusion_reason=f"health_too_low:{health_score:.2f}",
            ))
            continue

        # ── Component scores ─────────────────────────────────────────────────

        # Task fit: primary dimension score for this task type
        task_fit = scores_raw.get(task_dim, 0.70)

        # Complexity adjustment to task fit
        complexity_adj = COMPLEXITY_PREFERENCE.get(classifier.complexity, {})
        task_fit = min(1.0, task_fit + complexity_adj.get(task_dim, 0.0))

        # Health component: direct from provider health
        health = health_score

        # Generic quota pressure: if provider health says quota is low,
        # make cheap/auto style routing less eager to burn that provider.
        quota_penalty = _quota_pressure(ph, classifier, route_mode)

        # Preference: rank in routing policy (higher = earlier in list = more preferred)
        preference = _preference_score(model_id, preference_order)

        # Learned: derived from historical success rate + override avoidance
        learned = _learned_score(model_id, classifier.task_type, learned_stats)
        model_preference_bump, preference_meta = _model_preference_bump(
            model_id,
            classifier.task_type,
            learned_stats,
            preference_cfg,
            now,
        )
        learned = round(max(0.0, min(1.0, learned + model_preference_bump)), 4)

        # Cost: direct from model capability profile
        cost_score = scores_raw.get("cost", 0.65)
        # cost_profile adjustments
        if classifier.cost_profile == "cheap":
            cost_score = min(1.0, cost_score + 0.10)
        elif classifier.cost_profile == "premium":
            cost_score = max(0.0, cost_score - 0.10)
        elif classifier.cost_profile == "reasoning":
            # Slightly de-emphasize pure cost so stronger models can win when task fit is high.
            cost_score = max(0.0, cost_score - 0.05)

        # Speed/Eco: direct from model capability profile
        speed_score = scores_raw.get("fast", 0.70)
        eco_score = scores_raw.get("eco", 0.50)
        reasoning_score = scores_raw.get("reasoning", 0.70)

        hard_exclude_enabled = bool(preference_cfg.get("hard_exclude_enabled", True))
        hard_exclude_min_samples = max(1, int(preference_cfg.get("hard_exclude_min_samples", 10) or 10))
        hard_exclude_centered_lte = float(preference_cfg.get("hard_exclude_centered_score_lte", -0.8) or -0.8)
        centered_score = preference_meta.get("centered_score")
        decay_factor = preference_meta.get("decay_factor", 1.0)
        decayed_centered_score = None
        if isinstance(centered_score, (int, float)) and isinstance(decay_factor, (int, float)):
            decayed_centered_score = float(centered_score) * float(decay_factor)
        reason_tag = str(preference_meta.get("top_reason_tag") or "")
        if (
            hard_exclude_enabled
            and int(preference_meta.get("samples", 0) or 0) >= hard_exclude_min_samples
            and isinstance(decayed_centered_score, (int, float))
            and float(decayed_centered_score) <= hard_exclude_centered_lte
        ):
            excluded.append(ModelScore(
                model_id=model_id, provider=provider,
                total_score=0.0, task_fit=round(task_fit, 4), health=round(health, 4),
                preference=round(preference, 4), learned=round(learned, 4),
                model_preference_bump=round(model_preference_bump, 4),
                model_preference_samples=int(preference_meta.get("samples", 0)),
                model_preference_reason_tag=preference_meta.get("top_reason_tag"),
                model_preference_centered_score=round(float(centered_score), 4),
                cost=round(cost_score, 4), speed=round(speed_score, 4),
                excluded=True,
                exclusion_reason=(
                    f"feedback_hard_exclude:{classifier.task_type}:samples={int(preference_meta.get('samples', 0))}"
                    f":centered={float(centered_score):.2f}"
                    f":decayed={float(decayed_centered_score):.2f}"
                    + (f":reason={reason_tag}" if reason_tag else "")
                ),
            ))
            continue

        # ── Composite score ──────────────────────────────────────────────────
        base_total = (
            task_fit   * weights["task_fit"]
            + health   * weights["health"]
            + preference * weights["preference"]
            + learned  * weights["learned"]
            + cost_score * weights["cost"]
            + speed_score * weights["speed"]
            + eco_score * weights["eco"]
        )

        latency_component = _latency_objective_score(ph, now)
        turn_latency = _turn_latency_score(model_id, classifier.task_type, learned_stats)
        if turn_latency is not None:
            observed, samples, median_ms = turn_latency
            # Recorded turn times on this task outweigh the provider probe as they accumulate.
            weight = samples / (samples + TURN_LATENCY_PRIOR_SAMPLES)
            latency_component = round(weight * observed + (1.0 - weight) * latency_component, 4)
        objective_weights = _task_objective_weights(classifier.task_type)
        quality_component = _quality_component(classifier.task_type, task_fit, scores_raw)
        reliability_component = min(1.0, max(0.0, (health + learned) / 2.0))
        objective_total = (
            objective_weights["quality"] * quality_component
            + objective_weights["latency"] * latency_component
            + objective_weights["reliability"] * reliability_component
            + objective_weights["cost"] * cost_score
        )

        # Blend the legacy composite with explicit task objectives.
        total = (0.45 * base_total) + (0.55 * objective_total) - quota_penalty

        component_scores = {
            "task_fit": round(float(task_fit), 4),
            "health": round(float(health), 4),
            "preference": round(float(preference), 4),
            "learned": round(float(learned), 4),
            "cost": round(float(cost_score), 4),
            "speed": round(float(speed_score), 4),
            "eco": round(float(eco_score), 4),
            "latency_objective": round(float(latency_component), 4),
            **({"turn_latency_s": round(turn_latency[2] / 1000.0, 1), "turn_latency_samples": turn_latency[1]}
               if turn_latency is not None else {}),
            "quality_objective": round(float(quality_component), 4),
            "reliability_objective": round(float(reliability_component), 4),
            "quota_penalty": round(float(quota_penalty), 4),
        }
        component_contributions = {
            "task_fit": round(float(task_fit * weights["task_fit"]), 4),
            "health": round(float(health * weights["health"]), 4),
            "preference": round(float(preference * weights["preference"]), 4),
            "learned": round(float(learned * weights["learned"]), 4),
            "cost": round(float(cost_score * weights["cost"]), 4),
            "speed": round(float(speed_score * weights["speed"]), 4),
            "eco": round(float(eco_score * weights["eco"]), 4),
            "objective_quality": round(float(objective_weights["quality"] * quality_component), 4),
            "objective_latency": round(float(objective_weights["latency"] * latency_component), 4),
            "objective_reliability": round(float(objective_weights["reliability"] * reliability_component), 4),
            "objective_cost": round(float(objective_weights["cost"] * cost_score), 4),
            "quota_penalty": round(float(-quota_penalty), 4),
        }

        mode = (route_mode or "").strip().lower()
        if mode == "fast":
            total += _fast_mode_correction(task_fit=task_fit, cost_score=cost_score, speed_score=speed_score)
        elif mode == "reasoning":
            total = _reasoning_mode_total(
                task_fit=task_fit,
                reasoning_score=reasoning_score,
                health=health,
                learned=learned,
                preference=preference,
                speed_score=speed_score,
                quota_penalty=quota_penalty,
            )
        elif mode == "eco":
            total = _eco_mode_total(
                task_fit=task_fit,
                eco_score=scores_raw.get("eco", 0.50),
                cost_score=cost_score,
                health=health,
                learned=learned,
                preference=preference,
                quota_penalty=quota_penalty,
            )

        quota_explanation = None
        score_mechanisms = list(score_mechanisms_base)
        if qa_enabled:
            expected_quality = benchmark[0] if benchmark is not None else quality_component
            total, quota_explanation = compute_quota_aware_score(
                model_id=model_id,
                provider=provider,
                expected_quality=expected_quality,
                reliability=reliability_component,
                provider_health=ph,
                fallback_cost_score=cost_score,
                now=now,
                cfg=qa_cfg,
            )
            component_scores["quota_score"] = quota_explanation["quota_score"]
            component_scores["marginal_cost_score"] = quota_explanation["marginal_cost_score"]
            component_scores["quota_aware_score"] = total
            score_mechanisms.append("quota_awareness")

        eligible.append(ModelScore(
            model_id=model_id,
            provider=provider,
            total_score=round(total, 4),
            task_fit=round(task_fit, 4),
            health=round(health, 4),
            preference=round(preference, 4),
            learned=round(learned, 4),
            model_preference_bump=round(model_preference_bump, 4),
            model_preference_samples=int(preference_meta.get("samples", 0)),
            model_preference_reason_tag=preference_meta.get("top_reason_tag"),
            model_preference_centered_score=preference_meta.get("centered_score"),
            cost=round(cost_score, 4),
            speed=round(speed_score, 4),
            eco=round(eco_score, 4),
            component_scores=component_scores,
            component_contributions=component_contributions,
            score_mechanisms=score_mechanisms,
            benchmark_score=benchmark[0] if benchmark else None,
            benchmark_dimension=benchmark[1] if benchmark else None,
            benchmark_source=benchmark[2] if benchmark else None,
            quota_explanation=quota_explanation,
        ))

    # Sort eligible descending by total score
    eligible.sort(key=lambda x: x.total_score, reverse=True)
    if benchmark_mode and any(s.benchmark_score is not None for s in eligible):
        # Reject unbenchmarked models even when routing.yaml has no static
        # candidate list for this task; listed candidates remain allowed.
        kept = []
        for s in eligible:
            if s.benchmark_score is None and s.model_id not in preference_order:
                excluded.append(ModelScore(
                    model_id=s.model_id, provider=s.provider,
                    total_score=0.0, task_fit=0.0, health=0.0,
                    preference=0.0, learned=0.0, cost=0.0, speed=0.0,
                    excluded=True, exclusion_reason="no_task_benchmark",
                ))
            else:
                kept.append(s)
        eligible = kept
        if qa_enabled:
            eligible.sort(key=lambda s: (
                not (s.quota_explanation or {}).get("allow_primary", True),
                (s.component_scores or {}).get("quota_penalty", 0.0) >= 1.0,
                -s.total_score,
                -(s.benchmark_score if s.benchmark_score is not None else -1.0),
                s.model_id,
            ))
        else:
            best = max(s.benchmark_score for s in eligible if s.benchmark_score is not None)
            band = low_quality_tolerance if classifier.complexity == "low" else 0.0

            def _evidence(s: ModelScore) -> float:
                if s.benchmark_score is None:
                    return -1.0
                return best if band > 0 and s.benchmark_score >= best - band else s.benchmark_score

            if band > 0:
                for score in eligible:
                    if score.benchmark_score is not None and best - band <= score.benchmark_score < best:
                        score.score_mechanisms.append("low_complexity_band")
            # Published task evidence beats static preference and cold-start priors.
            # All hard exclusions above still apply; exhausted quota drops to the back.
            eligible.sort(key=lambda s: (
                (s.component_scores or {}).get("quota_penalty", 0.0) >= 1.0,
                -_evidence(s),
                -s.total_score,
                s.model_id,
            ))
        for score in eligible:
            score.score_mechanisms.append("benchmark_priority")
    elif qa_enabled:
        eligible.sort(key=lambda s: (
            not (s.quota_explanation or {}).get("allow_primary", True),
            (s.component_scores or {}).get("quota_penalty", 0.0) >= 1.0,
            -s.total_score,
            s.model_id,
        ))
    elif policy_ordered:
        # With no usable task benchmark, keep the existing policy fallback.
        eligible.sort(key=lambda x: (
            (x.component_scores or {}).get("quota_penalty", 0.0) >= 1.0,
            preference_order.index(x.model_id),
        ))
    return eligible + excluded


def _task_benchmark(model: dict, task_type: str) -> Optional[tuple[float, str, str]]:
    """Measured task evidence, never a family/manual/catalog-only prior.

    Window size and image support are eligibility facts, not quality evals;
    use reasoning evidence when those tasks lack a direct benchmark.
    """
    dimension = TASK_TO_DIMENSION.get(task_type, "reasoning")
    dimensions = [dimension]
    if task_type in {"long_context", "vision"}:
        dimensions.append("reasoning")
    for dim in dimensions:
        value = (model.get("scores") or {}).get(dim)
        source = str((model.get("scoreSource") or {}).get(dim) or "")
        # A derived label alone is not evidence: validate its measured inputs.
        required = ()
        if "derived:benchmark_coding_reasoning" in source:
            required = ("coding", "reasoning")
        elif "derived:benchmark_reasoning" in source:
            required = ("reasoning",)
        sources = model.get("scoreSource") or {}
        derived = bool(required) and all(_has_benchmark_publisher(str(sources.get(d) or "")) for d in required)
        if not (_has_benchmark_publisher(source) or derived):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(value) and 0.0 <= value <= 1.0:
            return float(value), dim, source
    return None


def _has_benchmark_publisher(source: str) -> bool:
    """Unwrap same-model/twin provenance and reject synthetic/unknown donors."""
    measured = re.search(r"(?:^|:)benchmark(-inherited)?:", source)
    if not measured:
        return False
    publisher = source[measured.end():]
    if measured.group(1):
        publisher = publisher.rsplit(":", 1)[-1]
    return any(p and p not in {"catalog-only", "unknown"} and ":" not in p
               for p in publisher.split("+"))


def _task_objective_weights(task_type: str) -> dict[str, float]:
    return TASK_OBJECTIVE_WEIGHTS.get(task_type, TASK_OBJECTIVE_WEIGHTS["default"])


def _quality_component(task_type: str, task_fit: float, scores_raw: dict) -> float:
    if task_type == "reasoning":
        return min(1.0, max(0.0, float(scores_raw.get("reasoning", task_fit))))
    if task_type == "coding":
        coding = float(scores_raw.get("coding", task_fit))
        return min(1.0, max(0.0, (task_fit + coding) / 2.0))
    if task_type == "code_review":
        review = float(scores_raw.get("review", task_fit))
        return min(1.0, max(0.0, (task_fit + review) / 2.0))
    if task_type in ("long_context", "vision"):
        # Window size / image support only say the model can take the input;
        # reasoning (the dimension with benchmark data) says how well it uses it.
        reasoning = float(scores_raw.get("reasoning", task_fit))
        return min(1.0, max(0.0, (task_fit + reasoning) / 2.0))
    return min(1.0, max(0.0, task_fit))


def _turn_latency_score(model_id: str, task_type: str, learned_stats: dict) -> Optional[tuple[float, int, float]]:
    """(score, samples, median ms) from this model's recorded turns on this task, if enough.

    Relative to the task's typical turn: as long as usual scores 0.5, half as long
    0.67, twice as long 0.33, so long agentic task types are not counted as slow.
    """
    entry = ((learned_stats.get(model_id) or {}).get("turn_latency") or {}).get(task_type)
    if not isinstance(entry, dict) or int(entry.get("samples") or 0) < TURN_LATENCY_MIN_SAMPLES:
        return None
    median_ms = float(entry.get("median_ms") or 0.0)
    task_median_ms = float(entry.get("task_median_ms") or 0.0)
    if median_ms <= 0 or task_median_ms <= 0:
        return None
    return round(1.0 / (1.0 + median_ms / task_median_ms), 4), int(entry["samples"]), median_ms


def _latency_objective_score(provider_health: Optional[ProviderHealth], now: Optional[datetime] = None) -> float:
    if not provider_health:
        return 0.55

    latency = provider_health.latency_ms_p50
    if latency is None:
        return 0.55

    try:
        latency_ms = max(1.0, float(latency))
    except (TypeError, ValueError):
        return 0.55

    freshness_source = provider_health.latency_updated_at or provider_health.last_check_at
    if freshness_source:
        try:
            seen_at = datetime.fromisoformat(freshness_source)
            age = (now or datetime.now(timezone.utc)) - seen_at
            if age > timedelta(hours=LATENCY_OBJECTIVE_STALE_HOURS):
                return 0.35
            if age > timedelta(minutes=LATENCY_OBJECTIVE_FRESH_MINUTES):
                latency_ms *= 1.75
        except Exception:
            pass

    # Saturating inverse curve: 100ms ~= 0.95, 500ms ~= 0.80, 2000ms ~= 0.50.
    score = 1.0 / (1.0 + (latency_ms / 2000.0))
    return round(min(1.0, max(0.0, score)), 4)


def _resolve_weights(
    classifier: ClassifierOutput,
    policy_weights: Optional[dict],
    fitted_weights_bundle: Optional[dict] = None,
    fitted_weights_min_samples: int = 40,
) -> tuple[dict, str]:
    """Resolve scoring weights from policy override, learned fit, or static defaults."""
    if policy_weights:
        normalized = _normalize_weight_map(policy_weights)
        if normalized:
            return normalized, "policy_weights"

    fitted_weights = ((fitted_weights_bundle or {}).get("task_weights") or {}) if isinstance(fitted_weights_bundle, dict) else {}
    activated = bool((fitted_weights_bundle or {}).get("activated", False)) if isinstance(fitted_weights_bundle, dict) else False
    task_payload = fitted_weights.get(classifier.task_type) if isinstance(fitted_weights, dict) else None
    if activated and isinstance(task_payload, dict):
        samples = int(task_payload.get("samples") or 0)
        weights = _normalize_weight_map(task_payload.get("weights") or {})
        if samples >= max(1, int(fitted_weights_min_samples or 1)) and weights:
            return weights, "fitted_weights"

    static = COST_PROFILE_WEIGHT.get(classifier.cost_profile, DEFAULT_WEIGHTS)
    return _normalize_weight_map(static), "static_weights"


def _normalize_weight_map(weights: dict) -> dict[str, float]:
    keys = ("task_fit", "health", "preference", "learned", "cost", "speed", "eco")
    raw = {k: float(weights.get(k, 0.0) or 0.0) for k in keys}
    total = sum(v for v in raw.values() if v > 0)
    if total <= 0:
        return {}
    return {k: round(max(0.0, raw[k]) / total, 6) for k in keys}


def _quota_pressure(
    provider_health: Optional[ProviderHealth],
    classifier: ClassifierOutput,
    route_mode: Optional[str],
) -> float:
    """
    Generic quota-aware penalty.

    Goal:
    - when a provider is on low remaining quota, avoid spending it on cheap chatter
    - still allow it to win for higher-value work if task fit is clearly better
    """
    if not provider_health:
        return 0.0

    quota = (provider_health.quota or "unknown").strip().lower()
    ratio = provider_health.quota_remaining_ratio
    penalty = 0.0

    if quota == "exhausted":
        return 1.0

    if ratio is not None:
        try:
            ratio = max(0.0, min(1.0, float(ratio)))
        except (TypeError, ValueError):
            ratio = None

    if ratio is not None:
        if ratio <= 0.10:
            penalty += 0.25
        elif ratio <= 0.25:
            penalty += 0.16
        elif ratio <= 0.50:
            penalty += 0.06
    elif quota == "low":
        penalty += 0.12

    mode = (route_mode or "").strip().lower()
    if mode in {"auto", "fast"}:
        penalty *= 1.35
    elif mode == "balanced":
        penalty *= 1.10

    if classifier.task_type in {"fast_utility", "general_chat", "summarization"}:
        penalty *= 1.25
    elif classifier.task_type in {"coding", "code_review", "reasoning", "long_context"}:
        penalty *= 0.75

    return round(min(max(penalty, 0.0), 0.45), 4)


def _fast_mode_correction(task_fit: float, cost_score: float, speed_score: float) -> float:
    """
    Provider-agnostic correction for fast mode.

    Intuition:
    - Reward higher cost/speed scores beyond the neutral midpoint (0.5)
    - Apply a guardrail so very low task-fit models are less likely to win

    This avoids vendor-specific rules while still reducing "same strong model always wins"
    behavior in fast mode.
    """
    cost_delta = cost_score - 0.5
    speed_delta = speed_score - 0.5
    task_fit_guardrail = max(0.0, 0.68 - task_fit)

    correction = (0.28 * cost_delta) + (0.12 * speed_delta) - (0.08 * task_fit_guardrail)
    return correction


def _reasoning_mode_total(
    task_fit: float,
    reasoning_score: float,
    health: float,
    learned: float,
    preference: float,
    speed_score: float,
    quota_penalty: float,
) -> float:
    """
    Dedicated scoring path for explicit reasoning mode.

    Principle:
    - explicit `route_mode=reasoning` should noticeably change the ranking
    - reasoning score should dominate the outcome
    - health / learned history are secondary guardrails
    - task fit matters, but much less once we are already in explicit reasoning mode
    - speed and generic preference should be almost negligible
    """
    return (
        (0.68 * reasoning_score)
        + (0.12 * health)
        + (0.10 * learned)
        + (0.06 * task_fit)
        + (0.02 * preference)
        + (0.01 * speed_score)
        - quota_penalty
    )


def _eco_mode_total(
    task_fit: float,
    eco_score: float,
    cost_score: float,
    health: float,
    learned: float,
    preference: float,
    quota_penalty: float,
) -> float:
    """
    Dedicated scoring path for explicit eco mode.

    Principle:
    - eco score (efficiency/size) and cost score dominate
    - task fit is a floor/filter
    - health/learned are secondary
    """
    return (
        (0.40 * eco_score)
        + (0.30 * cost_score)
        + (0.10 * health)
        + (0.10 * task_fit)
        + (0.05 * learned)
        + (0.05 * preference)
        - quota_penalty
    )


def _build_preference_order(task_type: str, routing_policy: Optional[dict]) -> list[str]:
    """Extract ordered model list from routing policy for a given task type."""
    if not routing_policy:
        return []
    candidates = routing_policy.get("routing", {}).get(task_type, {}).get("candidates", [])
    return [c["model"] for c in sorted(candidates, key=lambda c: c.get("priority", 99))]


def _preference_score(model_id: str, preference_order: list[str]) -> float:
    """
    Score a model based on its position in the routing policy preference list.
    First = 1.0, second = 0.85, third = 0.70, etc. Not listed = 0.50.
    """
    if not preference_order:
        return 0.50
    try:
        idx = preference_order.index(model_id)
        return max(0.50, 1.0 - idx * 0.10)
    except ValueError:
        return 0.50


def _learned_score(model_id: str, task_type: str, learned_stats: dict[str, dict]) -> float:
    """
    Derive a learned score from historical routing outcomes.

    Factors:
    - Overall success rate (weighted most)
    - Task-specific selection frequency (as proxy for performance)
    - Override rate (high overrides = model wasn't great for this task)
    """
    stats = learned_stats.get(model_id)
    if not stats or not stats.get("total_selected"):
        return 0.75  # neutral prior for unseen models

    success_rate   = stats.get("success_rate") or 0.75
    override_rate  = stats.get("total_override", 0) / max(stats["total_selected"], 1)

    # Base from success rate
    score = success_rate

    # Penalise for high override rate (users kept switching away)
    score -= min(override_rate * 0.20, 0.20)

    return round(max(0.0, min(1.0, score)), 4)


def _model_preference_bump(
    model_id: str,
    task_type: str,
    learned_stats: dict[str, dict],
    preference_cfg: dict,
    now: Optional[datetime] = None,
) -> tuple[float, dict[str, object]]:
    # Feedback is always enabled; preference_cfg always has 'enabled': True from score_models.
    # Guard: if somehow called with an empty/disabled cfg, apply sensible defaults.
    if not preference_cfg.get("enabled", True):
        return 0.0, {"samples": 0}

    stats = learned_stats.get(model_id) or {}
    feedback = stats.get("feedback_preference")
    if not isinstance(feedback, dict):
        return 0.0, {"samples": 0}

    task_feedback = feedback.get(task_type) or feedback.get("*")
    if not isinstance(task_feedback, dict):
        return 0.0, {"samples": 0}

    samples = int(task_feedback.get("samples") or 0)
    min_samples = max(1, int(preference_cfg.get("min_samples", 3) or 3))
    if samples < min_samples:
        return 0.0, {"samples": samples}

    score = float(task_feedback.get("score") or 0.0)

    # Asymmetric: penalise harder than reward (bad routing costs more than missing a good model)
    max_bump = float(preference_cfg.get("max_bump", 0.08) or 0.08)
    max_penalty = float(preference_cfg.get("max_penalty", 0.30) or 0.30)
    decay_days = max(1, int(preference_cfg.get("decay_window_days", 30) or 30))
    last_feedback_at = _parse_iso_utc(task_feedback.get("last_feedback_at"))
    if last_feedback_at is None:
        decay_factor = 1.0
    else:
        age_days = max(0.0, ((now or datetime.now(timezone.utc)) - last_feedback_at).total_seconds() / 86400.0)
        decay_factor = max(0.0, 1.0 - min(age_days / decay_days, 1.0))

    sample_factor = min(1.0, samples / max(min_samples * 3, 1))

    # Convert [0,1] feedback score into centered signal [-1,+1].
    # < 0 means preference penalty, > 0 means preference boost.
    centered = max(-1.0, min(1.0, (score - 0.5) * 2.0))
    if centered >= 0:
        bump = min(max_bump, max_bump * centered * decay_factor * sample_factor)
    else:
        bump = max(-max_penalty, -max_penalty * abs(centered) * decay_factor * sample_factor)

    return round(bump, 4), {
        "samples": samples,
        "top_reason_tag": task_feedback.get("top_reason_tag"),
        "decay_factor": round(decay_factor, 4),
        "centered_score": round(centered, 4),
    }


def _parse_iso_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_shared_free_tier(model_id: str) -> bool:
    """Return True for OpenRouter's shared free pool (`...:free`, `openrouter/free`)."""
    return model_id.endswith(":free") or model_id == "openrouter/free"


def _is_lightweight_model(model_id: str) -> bool:
    """Return True for explicit lightweight model-name tokens.

    Use token matching instead of substring matching so `gemini` does not match
    `mini`.
    """
    import re

    tokens = {token for token in re.split(r"[^a-z0-9]+", model_id.lower()) if token}
    return bool(tokens & LIGHTWEIGHT_MODEL_HINTS)
