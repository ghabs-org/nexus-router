"""
router.py — Main routing entrypoint for Nexus Router.

Usage:
    from nexus_router import Router

    router = Router()
    decision = router.route(classifier_output, pre_signals)
    print(decision.selected_model)
"""

import hashlib
import json
import os
import random
import uuid
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Optional

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

from .types import ClassifierOutput, PreSignals, RoutingDecision
from . import light_turns
from .complexity import (
    ComplexitySignal,
    assess as assess_complexity,
    raise_one_level,
    resolve_config as resolve_complexity_config,
)
from .escalation import is_correction
from .health import load_provider_health
from .scorer import score_models
from .cooldowns import blocked_models, cooling_models
from .privacy import private_a2a, is_phone_peer
from .db import ensure_schema, load_model_stats, load_model_metadata, write_decision, write_private_decision
from .paths import ARTIFACTS_ROOT, REGISTRY_FILE, POLICIES_ROOT

ROOT = Path(__file__).parent.parent

ROUTING_FILE  = POLICIES_ROOT / "routing.yaml"
DEFAULT_CONFIDENCE_GATE_MIN = 0.65


class Router:
    """
    Main Nexus Router.

    Typical flow:
    1. Load model registry + routing policy once at startup
    2. For each turn: call route(classifier, pre_signals)
    3. Optionally call record_outcome(decision_id, ...) after turn completes
    """

    def __init__(
        self,
        registry_path: Optional[Path] = None,
        routing_path: Optional[Path]  = None,
        persist: bool = True,
        snapshot: Optional[dict] = None,
    ):
        """
        Args:
            registry_path: Path to normalized models.json (default: auto)
            routing_path:  Path to routing.yaml (default: auto)
            persist:       Whether to write decisions to SQLite (default: True)
            snapshot:      Frozen state for replays: health, learned_stats, model_metadata,
                           fitted_weights and now. The database is then never opened.
        """
        self.registry_path = registry_path or REGISTRY_FILE
        self.routing_path  = routing_path or ROUTING_FILE
        self.persist       = persist and snapshot is None
        self._snapshot     = snapshot

        self._registry     = self._load_registry()
        self._routing      = self._load_routing()
        self._fitted_weights_cache: dict | None = None
        self._fitted_weights_cache_mtime: float | None = None
        # Temporary switch: keep routing.yaml on disk but ignore it unless explicitly enabled.
        # Re-enable by setting NEXUS_ROUTER_ENABLE_ROUTING_POLICY=1.
        self._use_routing_policy = os.getenv(
            "NEXUS_ROUTER_ENABLE_ROUTING_POLICY", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}

        if self.persist:
            ensure_schema()

    # ── Public API ────────────────────────────────────────────────────────────

    def route(
        self,
        classifier: ClassifierOutput,
        pre_signals: Optional[PreSignals] = None,
        nexus_context: Optional[dict] = None,
        route_mode: Optional[str] = None,
        source_type: Optional[str] = None,
        source_tag: Optional[str] = None,
        mode: Optional[str] = None,
        message_text: Optional[str] = None,
        classifier_source: Optional[str] = None,
        free_only: bool = False,
        allowed_providers: Optional[list[str]] = None,
        experiment_key: Optional[str] = None,
        dry_run: bool = False,
        available_models: Optional[list] = None,
        correction: Optional[dict] = None,
        message_signals: Optional[tuple] = None,
        a2a_peer: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> RoutingDecision:
        """
        Route a request to the best available model.

        Args:
            classifier:    Structured output from Nexus classifier agent
            pre_signals:   Pre-linguistic signals (optional, for logging)
            nexus_context: Optional dict with nexus_workflow_id, nexus_step_id,
                           nexus_issue_id, nexus_project
            allowed_providers: Optional provider ids the caller can actually run
            experiment_key: Stable key (e.g. conversation) for A/B assignment
            dry_run:       Score and explain only: nothing is written, no exploration
            available_models: Caller catalog — the exact models the caller can run
                           (ids or {id, context_window, vision}); unknown ids are
                           scored from family priors and benchmarks
            correction:    Correction memory match that set the classifier's task
                           (correction_memory.Match.explain), recorded in reason/explain
            message_signals: (ComplexitySignal, is_correction) computed earlier, for
                           replays that no longer hold the message text
            a2a_peer:      Name of the A2A agent that sent the message, if one did

        Returns:
            RoutingDecision with selected_model, fallbacks, score, reason
        """
        pre_signals  = pre_signals or PreSignals()
        nexus_context = nexus_context or {}
        # A/B experiment: this call scores with the variant's scoring overrides.
        self._reload_if_changed()
        policy_id, routing = _experiment_routing(self._routing, experiment_key)
        if dry_run:
            # A preview must be deterministic: never explore a random challenger.
            scoring = dict(routing.get("scoring") or {})
            scoring["exploration"] = {**(scoring.get("exploration") or {}), "enabled": False}
            routing = {**routing, "scoring": scoring}

        # The local classifier has no notion of difficulty: it reports its own
        # confidence as complexity. Opt-in: use the shared signal instead.
        complexity_cfg = resolve_complexity_config((routing.get("scoring") or {}).get("complexity_signal"))
        complexity_explain = None
        if complexity_cfg["enabled"] and (message_text or message_signals):
            judged_by = correction.get("from_source") if correction else classifier_source
            signals = message_signals or (assess_complexity(message_text, pre_signals), is_correction(message_text))
            classifier, complexity_explain = _apply_complexity_signal(classifier, *signals, judged_by, complexity_cfg)

        light_cfg = light_turns.resolve_config((routing.get("scoring") or {}).get("light_turns"))

        # 1. Determine effective route mode
        normalized_route_mode = str(route_mode or "auto").strip().lower()
        confidence_gate_threshold = _confidence_gate_threshold(routing)
        confidence_gate_triggered = False
        confidence_gate_reason: str | None = None

        # 2. Hard-force task based on explicit route_mode (precedence)
        if normalized_route_mode == "reasoning":
            effective_classifier = replace(classifier, task_type="reasoning", cost_profile="premium")
        elif normalized_route_mode == "fast":
            effective_classifier = replace(classifier, task_type="fast_utility", cost_profile="cheap")
        elif normalized_route_mode == "eco":
            effective_classifier = replace(classifier, task_type="eco", cost_profile="eco")
        elif normalized_route_mode == "free":
            effective_classifier = replace(classifier, task_type="fast_utility", cost_profile="cheap")
        else:
            # Only apply heuristics for auto/balanced
            effective_classifier = _adapt_classifier_for_light_chat(classifier, pre_signals)

        if (
            normalized_route_mode in {"auto", "balanced", "off"}
            and classifier.confidence < confidence_gate_threshold
        ):
            effective_classifier, confidence_gate_reason = _apply_confidence_gate(
                classifier=effective_classifier,
                original_classifier=classifier,
                min_confidence=confidence_gate_threshold,
            )
            confidence_gate_triggered = True
        # 4. Perform routing with hard-filtered free_only if requested
        # (Router.score will handle the is_free filtering)

        # Load fresh health and learned stats on each call
        # (cheap reads; health file is small, DB lookup is indexed)
        snapshot = self._snapshot
        provider_health = load_provider_health() if snapshot is None else snapshot["health"]
        learned_stats   = load_model_stats() if snapshot is None else snapshot["learned_stats"]

        # Score all models
        routing_policy = routing if self._use_routing_policy else None
        policy_weights = (
            routing.get("scoring", {}).get("weights")
            if self._use_routing_policy
            else None
        )
        fitted_weights_bundle, fitted_weights_min_samples = self._load_fitted_weights_bundle(routing)
        # DB metadata (e.g. is_free) overlays the static catalog on every route.
        live_registry = _overlay_model_metadata(
            self._registry, load_model_metadata() if snapshot is None else snapshot["model_metadata"])
        if available_models:
            live_registry = _caller_catalog(live_registry, available_models)
        allowed = {str(p) for p in allowed_providers or []}
        if allowed:
            live_registry = [m for m in live_registry if m.get("provider") in allowed]

        quota_awareness_cfg = (routing.get("scoring") or {}).get("quota_awareness") or None
        # Cooldowns last minutes: a replay compares policies, not one moment's outage.
        cooling = cooling_models(effective_classifier.task_type) if snapshot is None else set()
        blocked = blocked_models() if snapshot is None else set()
        score = partial(
            score_models,
            classifier=effective_classifier,
            models=live_registry,
            provider_health=provider_health,
            learned_stats=learned_stats,
            policy_weights=policy_weights,
            fitted_weights_bundle=fitted_weights_bundle,
            fitted_weights_min_samples=fitted_weights_min_samples,
            routing_policy=routing_policy,
            route_mode=normalized_route_mode,
            free_only=(free_only or normalized_route_mode == "free"),
            quota_awareness=quota_awareness_cfg,
            now=None if snapshot is None else snapshot["now"],
            low_quality_tolerance=complexity_cfg["low_quality_tolerance"] if complexity_explain else 0.0,
        )

        def may_lead(s) -> bool:
            return not s.excluded and getattr(provider_health.get(s.provider), "allow_primary", True)

        scored = score(cooling_models=cooling | blocked)
        if blocked and not any(map(may_lead, scored)):
            # A model that failed hours ago is still a better answer than none.
            scored = score(cooling_models=cooling)

        eligible = [s for s in scored if not s.excluded]
        excluded = [s for s in scored if s.excluded]

        if not eligible:
            raise RuntimeError(
                f"No eligible models for task_type={classifier.task_type!r}. "
                "Check auth, quota, and model registry."
            )

        primary_eligible = [s for s in eligible if may_lead(s)]
        if not primary_eligible:
            raise RuntimeError(
                f"No eligible primary models for task_type={classifier.task_type!r}. "
                "Check provider controls, auth, quota, and model registry."
            )

        primary, bandit_mechanisms, bandit_reason = _select_primary_with_bandit(
            eligible_scores=primary_eligible,
            learned_stats=learned_stats,
            route_mode=normalized_route_mode,
            provenance_mode=mode,
            routing_config=routing,
        )
        lighter = None
        if (light_cfg["enabled"] and normalized_route_mode in {"auto", "balanced"} and classifier_source != "explicit"
                and (message_text or message_signals)):
            turn = message_signals or (assess_complexity(message_text, pre_signals), is_correction(message_text))
            if light_turns.is_light(light_cfg, effective_classifier.task_type, pre_signals, *turn, a2a_peer=a2a_peer):
                lighter = light_turns.choose(light_cfg, primary, primary_eligible)
        light_explain = {"from": primary.model_id, "to": lighter.model_id} if lighter else None
        primary = lighter or primary

        ranked_for_fallbacks = [primary] + [
            s for s in eligible
            if s.model_id != primary.model_id and getattr(provider_health.get(s.provider), "allow_fallback", True)
        ]
        fallbacks = _build_fallback_chain(ranked_for_fallbacks, primary_provider=primary.provider, limit=5)

        mechanisms = list(primary.score_mechanisms or [])
        mechanisms.extend(bandit_mechanisms)
        if confidence_gate_triggered:
            mechanisms.append("confidence_gate")

        reason = _build_reason(primary, classifier, effective_classifier, pre_signals)
        if primary.quota_explanation:
            qa = primary.quota_explanation
            remaining_note = (
                f", remaining={qa['remaining_ratio']:.0%}"
                if qa.get("remaining_ratio") is not None
                else ""
            )
            reason.append(
                f"quota awareness: {primary.provider} status={qa['status']} "
                f"({qa['reason']}, cost={qa['cost_source']}{remaining_note})"
            )
        if correction:
            reason.append(
                f"correction memory: {correction['from_task']} -> {correction['task_type']} "
                f"(similarity {correction['similarity']:.2f}, {correction['support']} earlier feedback)"
            )
        if bandit_reason:
            reason.append(bandit_reason)
        if light_explain:
            mechanisms.append("light_turn")
            reason.append(f"short, plain message: '{primary.model_id}' instead of '{light_explain['from']}'")
        if confidence_gate_triggered:
            reason.append(
                f"confidence gate fired (<{confidence_gate_threshold:.2f}); routed as '{effective_classifier.task_type}'"
            )
            if confidence_gate_reason:
                reason.append(confidence_gate_reason)
        if mechanisms:
            reason.append(f"mechanisms: {', '.join(dict.fromkeys(mechanisms))}")
        if normalized_route_mode in {"auto", "balanced", "fast", "reasoning", "eco", "free", "off"}:
            reason.append(f"route mode: {normalized_route_mode}")
        if allowed:
            reason.append(f"restricted to providers: {', '.join(sorted(allowed))}")
        if policy_id:
            reason.append(f"policy: {policy_id}")

        decision = RoutingDecision(
            task_type=effective_classifier.task_type,
            confidence=classifier.confidence,
            selected_model=primary.model_id,
            selected_provider=primary.provider,
            fallbacks=fallbacks,
            score=primary.total_score,
            reason=reason,
            excluded_models=[
                {"model": e.model_id, "reason": e.exclusion_reason}
                for e in excluded[:10]  # cap to keep output sane
            ],
            all_scores=scored,
            original_task_type=classifier.task_type,
            mechanisms=list(dict.fromkeys(mechanisms)),
            confidence_gate_triggered=confidence_gate_triggered,
            confidence_gate_threshold=confidence_gate_threshold,
            confidence_gate_reason=confidence_gate_reason,
            selected_component_scores=dict(primary.component_scores or {}),
            selected_component_contributions=dict(primary.component_contributions or {}),
            policy_id=policy_id,
        )
        decision.explain = _build_explain(
            decision, ranked_for_fallbacks, excluded, classifier, classifier_source,
            normalized_route_mode, sorted(allowed),
        )
        if primary.quota_explanation:
            decision.explain["quota_awareness"] = {
                "enabled": True,
                "selected_provider": primary.provider,
                **primary.quota_explanation,
            }
        if complexity_explain:
            decision.explain["complexity_signal"] = complexity_explain
            if complexity_explain["applied"]:
                decision.explain["rules_triggered"].append("complexity_signal")
        if light_explain:
            decision.explain["light_turn"] = light_explain
            decision.explain["rules_triggered"].append("light_turn")
        if correction:
            decision.explain["rules_triggered"].append("correction_memory")
            decision.explain["classifier"]["correction_memory"] = correction
        if available_models:
            decision.explain["rules_triggered"].append("caller_catalog")
        if dry_run:
            decision.explain["rules_triggered"].append("dry_run")

        # Persist if enabled. Skip ephemeral compiled prompt probes: they pollute
        # training data and are not actual user messages.
        # Exception: explicit shadow/off observation exists to collect training
        # signal (feedback cards need the decision_id); source_type stays on the
        # record so training queries can filter for raw-user purity.
        shadow_observation = (str(mode or "").strip().lower() == "shadow") or (
            normalized_route_mode in ("off", "shadow")
        )
        should_persist = self.persist and not dry_run and (
            (source_type or 'standalone') != 'compiled-prompt' or shadow_observation
        )
        if self.persist and not dry_run and private_a2a(a2a_peer, channel):
            decision.decision_id = write_private_decision(
                decision, pre_signals.estimated_tokens, phone=is_phone_peer(a2a_peer),
            )
        elif should_persist:
            ph = provider_health.get(primary.provider)
            if ph is None:
                from .types import ProviderHealth
                ph = ProviderHealth(provider=primary.provider)

            decision_id = write_decision(
                decision=decision,
                classifier=classifier,
                pre_signals=pre_signals,
                provider_health=ph,
                nexus_workflow_id=nexus_context.get("nexus_workflow_id"),
                nexus_step_id=nexus_context.get("nexus_step_id"),
                nexus_issue_id=nexus_context.get("nexus_issue_id"),
                nexus_project=nexus_context.get("nexus_project"),
                route_mode=normalized_route_mode,
                mode=mode,
                source_type=(source_type or 'standalone'),
                source_tag=source_tag,
                message_text=message_text,
                classifier_source=classifier_source,
            )
            decision.decision_id = decision_id

        return decision

    def _reload_if_changed(self) -> None:
        """Hot reload: re-read routing.yaml / the registry when their files change."""
        stamp = (_mtime(self.routing_path), _mtime(self.registry_path))
        previous = getattr(self, "_loaded_stamp", None)
        self._loaded_stamp = stamp
        if previous is None or previous == stamp:
            return
        try:
            routing, registry = self._load_routing(), self._load_registry()
        except Exception as exc:  # keep serving the last good policy
            print(f"[router] policy reload failed, keeping previous: {exc}", flush=True)
            return
        self._routing, self._registry = routing, registry
        print("[router] reloaded routing policy / registry", flush=True)

    def _load_fitted_weights_bundle(self, routing: Optional[dict] = None) -> tuple[dict | None, int]:
        routing = self._routing if routing is None else routing
        cfg = ((routing or {}).get("scoring", {}) or {}).get("fitted_weights", {}) or {}
        enabled = bool(cfg.get("enabled", True))
        min_samples = max(1, int(cfg.get("min_samples_per_task", 40) or 40))
        if not enabled:
            return None, min_samples
        if self._snapshot is not None:
            return self._snapshot.get("fitted_weights"), min_samples

        artifact_raw = str(cfg.get("artifact_path") or (ARTIFACTS_ROOT / "scorer" / "fitted_weights.active.json"))
        artifact_path = Path(os.path.expanduser(artifact_raw))
        if not artifact_path.exists():
            return None, min_samples

        try:
            stat = artifact_path.stat()
            mtime = float(stat.st_mtime)
        except OSError:
            return None, min_samples

        if self._fitted_weights_cache is not None and self._fitted_weights_cache_mtime == mtime:
            return self._fitted_weights_cache, min_samples

        try:
            payload = json.loads(artifact_path.read_text())
        except Exception:
            return None, min_samples

        if not isinstance(payload, dict):
            return None, min_samples

        self._fitted_weights_cache = payload
        self._fitted_weights_cache_mtime = mtime
        return payload, min_samples

    def explain(self, decision: RoutingDecision) -> str:
        """Return a human-readable explanation of a routing decision."""
        lines = [
            f"Task:     {decision.task_type}",
            f"Model:    {decision.selected_model}  (score={decision.score:.3f})",
            f"Fallbacks: {', '.join(decision.fallbacks) or 'none'}",
            f"Reason:",
        ]
        for r in decision.reason:
            lines.append(f"  - {r}")
        if decision.excluded_models:
            lines.append(f"Excluded: {len(decision.excluded_models)} models")
        return "\n".join(lines)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _load_registry(self) -> list[dict]:
        if not self.registry_path.exists():
            raise FileNotFoundError(
                f"Model registry not found at {self.registry_path}. "
                "Run: python src/generate_registry.py"
            )
        with open(self.registry_path) as f:
            data = json.load(f)
        return data.get("models", [])

    def _load_routing(self) -> dict:
        if not self.routing_path.exists():
            return {}
        if not HAS_YAML:
            return {}
        with open(self.routing_path) as f:
            return yaml.safe_load(f) or {}


# ── Experiments + explainability ──────────────────────────────────────────────

def _mtime(path) -> Optional[float]:
    try:
        return Path(path).stat().st_mtime
    except (OSError, TypeError):
        return None


_CALLER_ENTRY_CACHE: dict = {}
DEFAULT_CALLER_CONTEXT = 200_000
# Providers that serve another provider's models under a different login. Their
# models share the twin's benchmark evidence; pricing and quota stay their own.
MODEL_TWIN_PROVIDERS = {"openai-codex": "openai"}
# Score keys that measure the model itself (quality), not how it is billed or served.
TWIN_QUALITY_KEYS = ("coding", "review", "reasoning", "summarize", "context", "vision", "tools", "multilingual")


def _with_twin_evidence(entry: dict, index: dict) -> dict:
    """Copy measured quality scores from the twin provider's entry for the same model.

    Only scores the twin backs with evidence (benchmark or derived) are copied;
    defaults and priors stay as they were, and cost/speed/eco never transfer.
    """
    provider, _, model = entry["id"].partition("/")
    twin = index.get(f"{MODEL_TWIN_PROVIDERS.get(provider)}/{model}")
    if not twin:
        return entry
    scores, sources = dict(entry.get("scores") or {}), dict(entry.get("scoreSource") or {})
    for key in TWIN_QUALITY_KEYS:
        source = str((twin.get("scoreSource") or {}).get(key) or "")
        if key in (twin.get("scores") or {}) and source.startswith(("benchmark:", "derived:")):
            scores[key] = twin["scores"][key]
            sources[key] = f"twin:{twin['id']}:{source}"
    return {**entry, "scores": scores, "scoreSource": sources}


def _caller_catalog(registry: list[dict], items: list) -> list[dict]:
    """Exactly the caller's runnable models, marked available.

    Known ids reuse their registry entry; unknown ids (models newer than the
    catalog) are scored like the registry generator would, from family priors,
    overrides and stored benchmarks, then take measured quality scores from a
    twin provider's entry for the same model (``MODEL_TWIN_PROVIDERS``).
    """
    index = {model["id"]: model for model in registry}
    wanted = []
    for item in items:
        spec = {"id": item} if isinstance(item, str) else dict(item)
        if isinstance(spec.get("id"), str) and "/" in spec["id"]:
            wanted.append(spec)
    unknown = [spec for spec in wanted if spec["id"] not in index]
    if unknown:
        from . import generate_registry as gen  # lazily: only callers with new models pay for it

        stamp = (_mtime(gen.FAMILIES_FILE), _mtime(gen.OVERRIDES_FILE))
        missing = [spec for spec in unknown if (spec["id"], stamp) not in _CALLER_ENTRY_CACHE]
        if missing:
            raw = {"models": [{
                "key": spec["id"],
                "available": True,
                "contextWindow": int(spec.get("context_window") or DEFAULT_CALLER_CONTEXT),
                "input": "text+image" if spec.get("vision") else "text",
            } for spec in missing]}
            entries = gen.normalize(
                raw, gen.load_yaml(gen.FAMILIES_FILE), gen.load_yaml(gen.OVERRIDES_FILE),
                {"models": gen.load_benchmark_scores()}, outcome_counts=gen.load_outcome_counts(),
            )
            for entry in entries:
                _CALLER_ENTRY_CACHE[(entry["id"], stamp)] = entry
        for spec in unknown:
            if (spec["id"], stamp) in _CALLER_ENTRY_CACHE:
                index[spec["id"]] = _with_twin_evidence(_CALLER_ENTRY_CACHE[(spec["id"], stamp)], index)
    catalog = []
    for spec in wanted:
        base = index.get(spec["id"])
        if base is None:
            continue
        entry = dict(base)
        entry["availability"] = {**(base.get("availability") or {}), "authed": True, "available": True}
        features = dict(base.get("features") or {})
        if "vision" in spec:
            features["supportsVision"] = bool(spec["vision"])
        if spec.get("context_window"):
            features["contextWindow"] = int(spec["context_window"])
        entry["features"] = features
        catalog.append(entry)
    return catalog


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base or {})
    for key, value in (override or {}).items():
        merged[key] = _deep_merge(merged.get(key) or {}, value) if isinstance(value, dict) else value
    return merged


def _experiment_routing(routing: Optional[dict], key: Optional[str]) -> tuple[Optional[str], dict]:
    """Pick the A/B variant for this call; returns (policy_id, routing for this call).

    routing.yaml:
      experiment:
        id: weights-2026-11
        split: 0.5            # share of keys sent to the second variant
        variants:
          control: {}
          candidate: {exploration: {enabled: false}}   # overrides of `scoring`
    Same key -> same variant. No key -> per-decision coin flip.
    """
    routing = routing or {}
    experiment = routing.get("experiment") or {}
    variants = experiment.get("variants") or {}
    if not experiment.get("id") or not isinstance(variants, dict) or not variants:
        return None, routing
    names = list(variants)[:2]
    seed = f"{experiment['id']}:{key or uuid.uuid4().hex}".encode()
    bucket = int.from_bytes(hashlib.blake2s(seed, digest_size=8).digest(), "big") / 2**64
    name = names[-1] if len(names) > 1 and bucket < float(experiment.get("split", 0.5)) else names[0]
    scoring = _deep_merge(routing.get("scoring") or {}, variants.get(name) or {})
    return f"{experiment['id']}:{name}", {**routing, "scoring": scoring}


def _build_explain(decision, ranked, excluded, classifier, classifier_source, route_mode, allowed) -> dict:
    rules = list(decision.mechanisms or [])
    if route_mode not in {"auto", "balanced"}:
        rules.append(f"route_mode:{route_mode}")
    if allowed:
        rules.append("provider_filter")
    return {
        "rules_triggered": list(dict.fromkeys(rules)),
        "classifier": {
            "source": classifier_source,
            "task_type": classifier.task_type,
            "effective_task_type": decision.task_type,
            "complexity": classifier.complexity,
            "confidence": classifier.confidence,
            "provider": getattr(classifier, "classifier_provider", None),
            "model": getattr(classifier, "classifier_model", None),
        },
        "model_scores": [
            {
                "model": s.model_id,
                "provider": s.provider,
                "total": round(s.total_score, 4),
                "components": s.component_scores or {
                    "task_fit": s.task_fit, "health": s.health, "preference": s.preference,
                    "learned": s.learned, "cost": s.cost, "speed": s.speed,
                },
                "contributions": s.component_contributions or {},
                "benchmark": {
                    "score": s.benchmark_score,
                    "dimension": s.benchmark_dimension,
                    "source": s.benchmark_source,
                } if s.benchmark_score is not None else None,
                **({"quota": s.quota_explanation} if s.quota_explanation is not None else {}),
            }
            for s in ranked[:5]
        ],
        "exclusions": dict(Counter(str(e.exclusion_reason).split(":")[0] for e in excluded)),
        "allowed_providers": allowed,
        "policy_id": decision.policy_id,
    }


# ── Reason builder ────────────────────────────────────────────────────────────

def _adapt_classifier_for_light_chat(
    classifier: ClassifierOutput,
    pre_signals: PreSignals,
) -> ClassifierOutput:
    """
    Remap only *very lightweight* general chat to fast_utility.

    Important: high-confidence classifier output should dominate routing.
    We only downgrade to fast_utility when the turn is genuinely tiny/simple.
    """
    if classifier.task_type != "general_chat":
        return classifier

    has_rich_signals = any([
        pre_signals.has_code,
        pre_signals.has_diff,
        pre_signals.has_logs,
        pre_signals.has_image,
        pre_signals.has_file_refs,
        pre_signals.has_url,
    ])

    # Be conservative with fast_utility downgrades.
    # If the classifier itself is weak/noisy, over-downgrading creates far more
    # damage than leaving the turn as general_chat.
    if (
        classifier.complexity == "low"
        and classifier.confidence < 0.35
        and not has_rich_signals
        and pre_signals.estimated_tokens <= 6
        and pre_signals.message_length <= 20
    ):
        return replace(classifier, task_type="fast_utility", cost_profile="cheap")

    # Extremely weak, tiny, structure-free chat can still downgrade.
    if (
        classifier.complexity in (None, "medium")
        and classifier.confidence <= 0.25
        and not has_rich_signals
        and pre_signals.estimated_tokens <= 4
        and pre_signals.message_length <= 12
    ):
        return replace(classifier, task_type="fast_utility", complexity="low", cost_profile="cheap")

    return classifier


# Sources whose complexity is not a judgement of the task: the local model maps its
# confidence onto low/medium/high, and the fallback always says medium.
UNJUDGED_COMPLEXITY_SOURCES = {"local", "fallback"}


def _apply_complexity_signal(
    classifier: ClassifierOutput,
    signal: ComplexitySignal,
    rejected: bool,
    source: Optional[str],
    cfg: dict,
) -> tuple[ClassifierOutput, dict]:
    """(classifier with the complexity to route on, explanation without message text)."""
    level, corrected = classifier.complexity, False
    if source in UNJUDGED_COMPLEXITY_SOURCES:
        level = signal.level
    if cfg["escalate_on_correction"] and source != "explicit" and rejected:
        # Bounded: one level, for this turn only. The next message is judged afresh.
        signal = raise_one_level(replace(signal, level=level if level in {"low", "medium"} else "high"), "user_correction")
        level, corrected = signal.level, True
    explain = {**signal.explain(), "applied": level != classifier.complexity, "from": classifier.complexity,
               "to": level, "user_correction": corrected}
    return replace(classifier, complexity=level), explain


def _confidence_gate_threshold(routing_policy: Optional[dict]) -> float:
    raw = ((routing_policy or {}).get("scoring", {}) or {}).get("confidence_gate", {}) or {}
    value = raw.get("min_confidence", DEFAULT_CONFIDENCE_GATE_MIN)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = DEFAULT_CONFIDENCE_GATE_MIN
    return min(0.99, max(0.01, parsed))


def _apply_confidence_gate(
    classifier: ClassifierOutput,
    original_classifier: ClassifierOutput,
    min_confidence: float,
) -> tuple[ClassifierOutput, str]:
    target_task = "general_chat"
    reason = "safe_generalist"
    if original_classifier.needs_vision:
        target_task = "vision"
        reason = "safe_generalist_with_vision"
    elif original_classifier.needs_long_context:
        target_task = "long_context"
        reason = "safe_generalist_with_long_context"

    gated = replace(
        classifier,
        task_type=target_task,
        subtype=None,
        complexity="medium",
        cost_profile="balanced",
    )
    return (
        gated,
        f"confidence={original_classifier.confidence:.2f} below threshold={min_confidence:.2f} -> {target_task} ({reason})",
    )




def _select_primary_with_bandit(
    eligible_scores: list,
    learned_stats: dict[str, dict],
    route_mode: str,
    provenance_mode: Optional[str],
    routing_config: Optional[dict],
):
    if not eligible_scores:
        raise RuntimeError("bandit selection called with no eligible scores")

    if "benchmark_priority" in (eligible_scores[0].score_mechanisms or []):
        # Missing local history is not evidence against a published benchmark.
        # Auto/shadow must not explore a lower-ranked prior over real evidence.
        return eligible_scores[0], [], None

    cfg = _exploration_config(routing_config)
    if not cfg["enabled"] or len(eligible_scores) <= 1:
        return eligible_scores[0], [], None

    # route_mode=off means no routing mutation, keep deterministic top score.
    if route_mode == "off":
        return eligible_scores[0], [], None

    seed = cfg.get("seed")
    rng = random.Random(seed) if seed is not None else random

    top_k = max(2, int(cfg["top_k"]))
    contenders = eligible_scores[: min(len(eligible_scores), top_k)]
    sampled = []
    prior_strength = float(cfg["family_prior_strength"])
    uncertainty_bonus = float(cfg["uncertainty_bonus"])

    for score in contenders:
        stats = learned_stats.get(score.model_id) or {}
        total = max(0, int(stats.get("total_selected") or 0))
        success = max(0.0, float(stats.get("total_success") or 0.0))
        success = min(success, float(total))

        prior_mean = float((score.component_scores or {}).get("task_fit", score.task_fit))
        prior_mean = min(0.99, max(0.01, prior_mean))

        alpha = 1.0 + (prior_mean * prior_strength) + success
        beta = 1.0 + ((1.0 - prior_mean) * prior_strength) + max(0.0, float(total) - success)
        sample = rng.betavariate(alpha, beta)
        uncertainty = prior_strength / (prior_strength + float(total) + 1.0)
        utility = sample + (uncertainty_bonus * uncertainty)
        sampled.append((utility, sample, uncertainty, score, total))

    sampled.sort(key=lambda item: item[0], reverse=True)
    challenger_utility, challenger_sample, challenger_uncertainty, challenger, challenger_total = sampled[0]

    challenger.component_scores = dict(challenger.component_scores or {})
    challenger.component_scores["bandit_sample"] = round(float(challenger_sample), 4)
    challenger.component_scores["bandit_uncertainty"] = round(float(challenger_uncertainty), 4)

    if str(provenance_mode or "route").strip().lower() == "shadow" and cfg["shadow_log_challenger"]:
        return (
            eligible_scores[0],
            ["bandit_shadow"],
            (
                f"bandit shadow challenger: {challenger.model_id} "
                f"(sample={challenger_sample:.3f}, uncertainty={challenger_uncertainty:.3f}, observations={challenger_total})"
            ),
        )

    explore = float(cfg["epsilon"]) > 0 and rng.random() < float(cfg["epsilon"])

    if explore and challenger.model_id != eligible_scores[0].model_id:
        return (
            challenger,
            ["bandit_explore_thompson"],
            (
                f"bandit exploration selected challenger {challenger.model_id} "
                f"(sample={challenger_sample:.3f}, uncertainty={challenger_uncertainty:.3f}, observations={challenger_total})"
            ),
        )

    return eligible_scores[0], ["bandit_exploit"], None


def _exploration_config(routing_config: Optional[dict]) -> dict[str, object]:
    raw = ((routing_config or {}).get("scoring", {}) or {}).get("exploration", {}) or {}

    epsilon_raw = raw.get("epsilon", 0.03)
    try:
        epsilon = float(epsilon_raw)
    except (TypeError, ValueError):
        epsilon = 0.03

    top_k_raw = raw.get("top_k", 3)
    try:
        top_k = int(top_k_raw)
    except (TypeError, ValueError):
        top_k = 3

    prior_strength_raw = raw.get("family_prior_strength", 6.0)
    try:
        prior_strength = float(prior_strength_raw)
    except (TypeError, ValueError):
        prior_strength = 6.0

    uncertainty_bonus_raw = raw.get("uncertainty_bonus", 0.08)
    try:
        uncertainty_bonus = float(uncertainty_bonus_raw)
    except (TypeError, ValueError):
        uncertainty_bonus = 0.08

    seed_raw = raw.get("seed")
    seed = None
    if isinstance(seed_raw, int):
        seed = seed_raw
    elif isinstance(seed_raw, str) and seed_raw.strip().isdigit():
        seed = int(seed_raw.strip())

    return {
        "enabled": bool(raw.get("enabled", True)),
        "strategy": str(raw.get("strategy") or "thompson"),
        "epsilon": min(1.0, max(0.0, epsilon)),
        "top_k": max(1, top_k),
        "family_prior_strength": max(0.1, prior_strength),
        "uncertainty_bonus": min(1.0, max(0.0, uncertainty_bonus)),
        "shadow_log_challenger": bool(raw.get("shadow_log_challenger", True)),
        "seed": seed,
    }


def _overlay_model_metadata(models: list[dict], metadata: dict[str, dict]) -> list[dict]:
    """Apply mutable DB-backed model metadata over static catalog defaults."""
    if not metadata:
        return models

    live_models = []
    for model in models:
        override = metadata.get(model.get("id", ""), {})
        if "is_free" not in override:
            live_models.append(model)
            continue
        model_copy = dict(model)
        features = dict(model_copy.get("features") or {})
        features["is_free"] = override.get("is_free")
        model_copy["features"] = features
        live_models.append(model_copy)
    return live_models


def _build_fallback_chain(eligible_scores: list, *, primary_provider: str, limit: int = 5) -> list[str]:
    """Build fallback chain preferring provider diversity.

    Strategy:
    - first pass: pick highest-ranked models from providers different from primary
    - second pass: fill remaining slots from any provider by ranking order
    """
    selected: list[str] = []
    seen: set[str] = set()

    for score in eligible_scores[1:]:
        if len(selected) >= limit:
            break
        if score.provider == primary_provider:
            continue
        if score.model_id in seen:
            continue
        seen.add(score.model_id)
        selected.append(score.model_id)

    for score in eligible_scores[1:]:
        if len(selected) >= limit:
            break
        if score.model_id in seen:
            continue
        seen.add(score.model_id)
        selected.append(score.model_id)

    return selected


def _build_reason(
    primary,
    classifier: ClassifierOutput,
    effective_classifier: ClassifierOutput,
    pre_signals: PreSignals,
) -> list[str]:
    reasons = []

    # Task classification
    reasons.append(f"task classified as '{classifier.task_type}' (confidence={classifier.confidence:.0%})")

    if effective_classifier.task_type != classifier.task_type:
        reasons.append(
            f"adapted to '{effective_classifier.task_type}' for lightweight chat"
        )

    if classifier.subtype:
        reasons.append(f"subtype: {classifier.subtype}")

    if classifier.complexity != "medium":
        reasons.append(f"complexity: {classifier.complexity}")

    # Pre-signals (keep these explicit so /route explain is understandable)
    if pre_signals.has_code:
        reasons.append("inline/fenced code detected")
    if pre_signals.has_diff:
        reasons.append("diff/patch detected")
    if pre_signals.has_image:
        reasons.append("image attachment detected")
    if pre_signals.has_logs:
        reasons.append("log/stack trace detected")
    if pre_signals.has_file_refs:
        reasons.append("file path/reference detected")
    if pre_signals.has_url:
        reasons.append("URL detected")
    if pre_signals.estimated_tokens > 50_000:
        reasons.append(f"large context estimated (~{pre_signals.estimated_tokens:,} tokens)")

    # Model selection rationale
    if "low_complexity_band" in (primary.score_mechanisms or []) and primary.benchmark_score is not None:
        reasons.append(
            f"'{primary.model_id}' is close enough to the best task benchmark for a low-complexity turn "
            f"({primary.benchmark_dimension}={primary.benchmark_score:.4f}); composite score decided"
        )
    elif "benchmark_priority" in (primary.score_mechanisms or []) and primary.benchmark_score is not None:
        reasons.append(
            f"'{primary.model_id}' leads eligible task benchmarks "
            f"({primary.benchmark_dimension}={primary.benchmark_score:.4f}, "
            f"source={primary.benchmark_source}); local history is not required"
        )
    reasons.append(
        f"'{primary.model_id}' composite score={primary.total_score:.4f} "
        f"(task_fit={primary.task_fit:.2f}, health={primary.health:.2f}, "
        f"pref={primary.preference:.2f}, learned={primary.learned:.2f})"
    )

    if primary.component_contributions:
        contrib = primary.component_contributions
        summary = (
            f"score contributions: "
            f"task_fit={float(contrib.get('task_fit', 0.0)):+.3f}, "
            f"health={float(contrib.get('health', 0.0)):+.3f}, "
            f"preference={float(contrib.get('preference', 0.0)):+.3f}, "
            f"learned={float(contrib.get('learned', 0.0)):+.3f}, "
            f"cost={float(contrib.get('cost', 0.0)):+.3f}, "
            f"speed={float(contrib.get('speed', 0.0)):+.3f}, "
            f"eco={float(contrib.get('eco', 0.0)):+.3f}, "
            f"quota_penalty={float(contrib.get('quota_penalty', 0.0)):+.3f}"
        )
        reasons.append(summary)

    if primary.model_preference_bump > 0:
        detail = (
            f"feedback preference bump +{primary.model_preference_bump:.3f} "
            f"from {primary.model_preference_samples} recent samples"
        )
        if primary.model_preference_reason_tag:
            detail += f" ({primary.model_preference_reason_tag})"
        reasons.append(detail)

    if classifier.cost_profile == "cheap":
        reasons.append("cost-sensitive routing applied")
    elif classifier.cost_profile == "premium":
        reasons.append("premium quality routing applied")

    if classifier.detected_language and classifier.detected_language not in ("en", "unknown"):
        reasons.append(f"non-English prompt detected ({classifier.detected_language})")

    return reasons
