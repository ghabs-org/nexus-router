"""Shared complexity signal: labelled examples and its opt-in effect on core routing."""

import json
from pathlib import Path

import pytest

from src import db
from src.classifier import extract_pre_signals
from src.complexity import assess, raise_one_level, resolve_config
from src.gateway_classifier import TaskClassifier
from src.local_classifier import _build_classifier_output
from src.router import Router
from src.types import ClassifierOutput, PreSignals

EXAMPLES = json.loads((Path(__file__).parent / "fixtures/complexity_examples.json").read_text())
ENABLED = "scoring:\n  exploration: {enabled: false}\n  complexity_signal: {enabled: true, low_quality_tolerance: 0.05}\n"


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: e["id"])
def test_labelled_examples(example):
    signal = assess(example["text"], extract_pre_signals(example["text"]))
    assert signal.level == example["level"], signal


def test_same_task_spans_every_level():
    levels = {e["level"] for e in EXAMPLES if e["task"] == "coding"}
    assert levels == {"low", "medium", "high"}


def test_explanation_never_contains_the_prompt():
    explain = assess("Find the root cause of the zanzibar outage").explain()
    assert "zanzibar" not in json.dumps(explain)
    assert explain == {"level": "high", "score": 2, "reasons": ["root_cause"], "evidence": True, "calibrated": False}


def test_pasted_code_and_injected_blocks_are_not_the_instruction():
    assert assess("Add a docstring\n```\n# deadlock race condition architecture\n```").level == "medium"
    injected = "<system-reminder>Our architecture has a race condition</system-reminder>Add a flag"
    assert assess(injected).evidence is False


def test_neutral_text_reports_no_evidence_and_logs_alone_are_not_demanding():
    assert assess("").evidence is False
    logs = "Fix this\nTraceback (most recent call last)\n"
    signal = assess(logs, extract_pre_signals(logs))
    assert (signal.level, signal.evidence, signal.reasons) == ("medium", False, ("logs",))


def test_raise_is_one_bounded_step():
    low = assess("Fix the typo")
    assert raise_one_level(low, "x").level == "medium"
    assert raise_one_level(raise_one_level(raise_one_level(low, "x"), "x"), "x").level == "high"


@pytest.mark.parametrize("raw", [None, {}, "on", {"enabled": "true"}, {"enabled": 1}, {"enabled": False}])
def test_only_a_boolean_true_enables(raw):
    assert resolve_config(raw)["enabled"] is False


@pytest.mark.parametrize("value", [-1, 0.9, float("nan"), "x", None])
def test_bad_tolerance_falls_back_to_benchmark_first(value):
    assert resolve_config({"enabled": True, "low_quality_tolerance": value})["low_quality_tolerance"] == 0.0


# ── Core router ──────────────────────────────────────────────────────────────

def _model(model_id, coding, cost, reasoning=0.9):
    return {"id": model_id, "provider": model_id.split("/")[0],
            "features": {"contextWindow": 300_000, "supportsTools": True},
            "availability": {"authed": True, "available": True},
            "scores": {"coding": coding, "reasoning": reasoning, "review": coding, "fast": cost, "cost": cost, "eco": 0.5},
            "scoreSource": {"coding": "benchmark:livebench", "reasoning": "benchmark:livebench"}}


@pytest.fixture
def make_router(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    registry = tmp_path / "models.json"
    registry.write_text(json.dumps({"models": [
        _model("lab-a/premium", 0.95, 0.20, reasoning=0.95),
        _model("lab-b/value", 0.92, 0.95, reasoning=0.80),
        _model("lab-c/weak", 0.60, 1.00, reasoning=0.60),
        _model("lab-d/tiny-mini", 0.91, 0.90, reasoning=0.99),
    ]}))

    def build(policy):
        path = tmp_path / f"routing-{abs(hash(policy))}.yaml"
        path.write_text(policy)
        router = Router(registry_path=registry, routing_path=path, persist=True)
        router._use_routing_policy = True
        return router
    return build


def _local(task, confidence):
    """What the local model really emits: complexity follows its confidence."""
    return _build_classifier_output(task, confidence, 0.5, PreSignals())


def test_local_complexity_follows_confidence_not_difficulty():
    assert _local("coding", 0.95).complexity == "high"
    assert _local("coding", 0.50).complexity == "low"


def test_off_matches_a_policy_without_the_key(make_router):
    for text in (e["text"] for e in EXAMPLES):
        args = dict(classifier=_local("coding", 0.95), message_text=text, classifier_source="local", dry_run=True)
        absent = make_router("scoring:\n  exploration: {enabled: false}\n").route(**args)
        off = make_router("scoring:\n  exploration: {enabled: false}\n  complexity_signal: {enabled: false, low_quality_tolerance: 0.2}\n").route(**args)
        assert (absent.selected_model, absent.fallbacks, absent.score, absent.explain) == \
            (off.selected_model, off.fallbacks, off.score, off.explain)
        assert "complexity_signal" not in off.explain


def test_simple_and_complex_prompts_in_one_category_route_differently(make_router):
    router = make_router(ENABLED)
    simple = router.route(_local("coding", 0.95), message_text="Fix the typo in the README title", classifier_source="local")
    hard = router.route(_local("coding", 0.70), message_text="Debug an intermittent deadlock between the writer threads", classifier_source="local")
    assert simple.selected_model != "lab-a/premium" and "low_complexity_band" in simple.mechanisms
    assert simple.selected_model != "lab-c/weak"  # outside the band, however cheap
    assert hard.selected_model == "lab-a/premium"
    assert (simple.explain["complexity_signal"]["from"], simple.explain["complexity_signal"]["to"]) == ("high", "low")
    assert "complexity_signal" in hard.explain["rules_triggered"]
    assert any("close enough" in line for line in simple.reason)
    with db._connect() as conn:
        assert [r[0] for r in conn.execute("SELECT complexity FROM routing_decisions ORDER BY rowid")] == ["low", "high"]


def test_high_reasoning_guardrail_follows_the_task_not_the_confidence(make_router):
    text = "Design a multi-region event ingestion platform"
    unsure = dict(classifier=_local("reasoning", 0.70), message_text=text, classifier_source="local", dry_run=True)
    assert make_router("scoring:\n  exploration: {enabled: false}\n").route(**unsure).selected_model == "lab-d/tiny-mini"
    assert make_router(ENABLED).route(**unsure).selected_model == "lab-a/premium"


@pytest.mark.parametrize("source", ["explicit", "jev", "llm", "heuristic", None])
def test_judged_complexity_is_kept(make_router, source):
    classifier = ClassifierOutput(task_type="coding", complexity="medium", confidence=0.9)
    decision = make_router(ENABLED).route(classifier, message_text="Fix the typo", classifier_source=source, dry_run=True)
    assert decision.explain["complexity_signal"]["to"] == "medium"
    assert decision.explain["complexity_signal"]["applied"] is False


def test_correction_memory_uses_the_original_source(make_router):
    correction = {"from_task": "reasoning", "from_source": "local", "task_type": "coding", "similarity": 1.0, "support": 2}
    decision = make_router(ENABLED).route(_local("coding", 0.95), message_text="Fix the typo", classifier_source="memory",
                                          correction=correction, dry_run=True)
    assert decision.explain["complexity_signal"]["to"] == "low"


def test_correction_raises_one_level_for_one_turn_and_only_when_enabled(make_router):
    jev = ClassifierOutput(task_type="coding", complexity="low", confidence=0.9)
    args = dict(classifier=jev, message_text="no, still failing", classifier_source="jev", dry_run=True)
    assert make_router(ENABLED).route(**args).explain["complexity_signal"]["to"] == "low"
    router = make_router(ENABLED.replace("enabled: true,", "enabled: true, escalate_on_correction: true,"))
    raised = router.route(**args).explain["complexity_signal"]
    assert (raised["to"], raised["user_correction"]) == ("medium", True)
    assert router.route(**{**args, "message_text": "thanks, now add a flag"}).explain["complexity_signal"]["to"] == "low"
    assert router.route(**{**args, "classifier_source": "explicit"}).explain["complexity_signal"]["to"] == "low"
    assert jev.complexity == "low"  # the caller's object is untouched


# ── Gateway classifier ───────────────────────────────────────────────────────

PROFILES = {"utility": [], "standard": [], "deep": []}


@pytest.mark.parametrize("text,profile", [
    ("Debug the race condition in the worker", "deep"),
    ("Fix the typo in the title", "utility"),
    ("Help me with this", "standard"),
])
def test_gateway_uses_the_signal_only_when_enabled(text, profile):
    baseline, _ = TaskClassifier({}, PROFILES, "standard").choose(text, [])
    actual, explain = TaskClassifier({"use_complexity": True}, PROFILES, "standard").choose(text, [])
    assert (baseline, actual) == ("standard", profile)
    assert text not in json.dumps(explain)
    assert TaskClassifier({"use_complexity": True, "mode": "rules"}, PROFILES, "standard").choose(text, [])[0] == "standard"


def test_gateway_setting_is_validated():
    with pytest.raises(ValueError):
        TaskClassifier({"use_complexity": "yes"}, PROFILES, "standard")
