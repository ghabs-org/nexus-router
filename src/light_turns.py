"""Opt-in: answer short, plain messages with a lighter model of nearly the same quality.

Found in feedback on the strongest models: messages of up to 40 characters were called too
powerful far more often than right. See docs/light-turns.md for the numbers and their limits.
"""

from __future__ import annotations

from typing import Optional

from .complexity import ComplexitySignal
from .types import ModelScore, PreSignals

TASKS = frozenset({"general_chat", "coding", "code_review", "reasoning"})


def _number(value, default: float, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        return default
    return value


def resolve_config(raw: Optional[dict]) -> dict:
    """routing.yaml `scoring.light_turns`; off unless enabled, and safe on bad values."""
    raw = raw if isinstance(raw, dict) else {}
    models = raw.get("models")
    return {
        "enabled": raw.get("enabled") is True,
        "max_chars": int(_number(raw.get("max_chars"), 40, 1, 500)),
        "max_quality_gap": _number(raw.get("max_quality_gap"), 0.10, 0.0, 0.25),
        "models": [str(m) for m in models] if isinstance(models, list) else [],
    }


def is_light(cfg: dict, task: str, signals: PreSignals, signal: ComplexitySignal, correction: bool) -> bool:
    """A short message that shows no sign of hard work and does not reject the last answer."""
    return (
        cfg["enabled"] and task in TASKS and not correction
        and 0 < signals.message_length <= cfg["max_chars"]
        and (signal.level == "low" or not signal.evidence)
        and not any((signals.has_image, signals.has_code, signals.has_diff, signals.has_logs,
                     signals.has_url, signals.has_file_refs))
    )


def choose(cfg: dict, primary: ModelScore, candidates: list[ModelScore]) -> Optional[ModelScore]:
    """The first listed model close enough to the primary, or None to keep the primary.

    A model with a better benchmark than the primary is not lighter, so it never replaces it.
    """
    if primary.benchmark_score is None or primary.model_id in cfg["models"]:
        return None
    usable = {s.model_id: s for s in candidates if s.benchmark_score is not None}
    for model in cfg["models"]:
        score = usable.get(model)
        if score and 0 <= primary.benchmark_score - score.benchmark_score <= cfg["max_quality_gap"]:
            return score
    return None
