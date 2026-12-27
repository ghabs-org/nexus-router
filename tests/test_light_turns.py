"""Opt-in lighter model for short, plain messages."""

import json

import pytest

from src import db, light_turns
from src.router import Router
from src.types import ClassifierOutput, ModelScore, PreSignals

LAB = "lab-a/strong"
MODELS = {LAB: 0.99, "lab-b/lighter": 0.94, "lab-c/weak": 0.70}


@pytest.fixture
def route(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")

    def run(text="what's the plan for today?", policy="{enabled: true, models: [lab-b/lighter]}", task="general_chat",
            models=(LAB, "lab-b/lighter", "lab-c/weak"), switch_off=None, **kwargs):
        registry, routing = tmp_path / "models.json", tmp_path / "routing.yaml"
        registry.write_text(json.dumps({"models": [
            {"id": m, "provider": m.split("/")[0], "features": {"contextWindow": 300_000, "supportsTools": True},
             "availability": {"authed": True, "available": True},
             "scores": {d: MODELS[m] for d in ("coding", "reasoning", "review", "fast")},
             "scoreSource": {d: "benchmark:livebench" for d in ("coding", "reasoning")}} for m in models]}))
        routing.write_text(f"scoring:\n  exploration: {{enabled: false}}\n  light_turns: {policy}\n")
        router = Router(registry_path=registry, routing_path=routing, persist=True)
        router._use_routing_policy = True
        if switch_off:
            with db._connect() as conn:
                conn.execute("INSERT INTO providers (provider, enabled, status, allow_primary) VALUES (?, 1, 'enabled', 0)", (switch_off,))
        signals = kwargs.pop("signals", {})
        return router.route(ClassifierOutput(task_type=task, complexity="medium", confidence=0.9),
                            PreSignals(message_length=len(text), **signals), message_text=text, dry_run=True,
                            classifier_source=kwargs.pop("source", "local"), **kwargs)
    return run


def test_a_short_plain_message_gets_the_lighter_model_and_says_why(route):
    decision = route()
    assert decision.selected_model == "lab-b/lighter"
    assert decision.fallbacks[0] == LAB  # the stronger model is still first in line
    assert decision.explain["light_turn"] == {"from": LAB, "to": "lab-b/lighter"}
    assert "light_turn" in decision.mechanisms


@pytest.mark.parametrize("policy", ["{}", "{enabled: false, models: [lab-b/lighter]}", "{enabled: 'yes', models: [lab-b/lighter]}",
                                    "{enabled: true}", "{enabled: true, models: lab-b/lighter}", "[1]"])
def test_anything_but_a_complete_opt_in_changes_nothing(route, policy):
    decision = route(policy=policy)
    assert decision.selected_model == LAB and "light_turn" not in decision.explain


@pytest.mark.parametrize("change", [
    {"text": "please go through the whole plan for today and tell me more"},
    {"text": "find the race condition"},
    {"text": "no, that's wrong"},
    {"signals": {"has_code": True}}, {"signals": {"has_image": True}}, {"signals": {"has_url": True}},
    {"route_mode": "reasoning"}, {"source": "explicit"}, {"task": "long_context"},
], ids=["long", "hard topic", "correction", "code", "image", "link", "user asked for reasoning", "caller chose the task", "other task"])
def test_other_turns_keep_the_strong_model(route, change):
    assert "light_turn" not in route(**change).explain


LONG = "please go through the whole plan for today and tell me more"
PEERS = "{enabled: true, models: [lab-b/lighter], peer_max_chars: {Lampo: 100, broken: many}}"


@pytest.mark.parametrize("text, peer, light", [
    (LONG, "lampo", True), (LONG, "LAMPO", True), (LONG * 2, "lampo", False), (LONG, "codex", False), (LONG, "broken", False),
    (LONG, None, False), ("find the race condition", "lampo", False), ("what's the plan?", "codex", True)])
def test_a_named_agent_has_its_own_limit(route, text, peer, light):
    assert ("light_turn" in route(text, policy=PEERS, a2a_peer=peer).explain) is light


def test_a_much_weaker_model_is_never_used(route):
    assert route(policy="{enabled: true, models: [lab-c/weak]}").selected_model == LAB
    assert route(policy="{enabled: true, models: [lab-c/weak, lab-b/lighter]}").selected_model == "lab-b/lighter"


def test_a_stronger_model_is_not_a_lighter_one():
    def score(model, benchmark):
        return ModelScore(model_id=model, provider="lab", total_score=0, task_fit=0, health=1, preference=0, learned=0,
                          cost=0, speed=0, benchmark_score=benchmark)
    cfg = light_turns.resolve_config({"enabled": True, "models": ["best", "lighter"]})
    primary, best, lighter = score("primary", 0.95), score("best", 0.97), score("lighter", 0.94)
    assert light_turns.choose(cfg, primary, [primary, best, lighter]) is lighter
    assert light_turns.choose(cfg, primary, [primary, best]) is None
    assert light_turns.choose(cfg, primary, [primary, score("lighter", None)]) is None


def test_a_provider_that_may_not_lead_is_not_chosen(route):
    assert route(switch_off="lab-b").selected_model == LAB


@pytest.mark.parametrize("raw", [{"max_chars": 0}, {"max_chars": True}, {"max_chars": "many"}, {"max_quality_gap": 5},
                                 {"max_quality_gap": float("nan")}, None, 3])
def test_bad_numbers_fall_back_to_the_defaults(raw):
    cfg = light_turns.resolve_config(raw)
    assert (cfg["max_chars"], cfg["max_quality_gap"], cfg["enabled"]) == (40, 0.10, False)
