"""Policy replay: deterministic, read-only, free of message text, honest about missing data."""

import copy
import hashlib
import json
import sqlite3

import pytest

from scripts import policy_replay as pr
from src import db, health
from src.paths import POLICIES_ROOT
from src.router import Router
from src.types import ClassifierOutput, PreSignals

SHIPPED = POLICIES_ROOT / "routing.yaml"
STATIC = "scoring:\n  exploration: {enabled: false}\n"


def _model(model_id, coding, cost, source="benchmark:livebench"):
    return {"id": model_id, "provider": model_id.split("/")[0], "features": {"contextWindow": 300_000},
            "availability": {"authed": True, "available": True},
            "scores": {"coding": coding, "reasoning": coding, "review": coding, "fast": cost, "cost": cost, "eco": 0.5},
            "scoreSource": {"coding": source, "reasoning": source}}


MODELS = [_model("lab-a/best", 0.95, 0.2), _model("lab-b/value", 0.92, 0.95), _model("lab-c/weak", 0.60, 1.0)]


@pytest.fixture
def policy(tmp_path):
    def write(text, name="policy.yaml"):
        path = tmp_path / name
        path.write_text(text)
        return path
    return write


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    """A database with real decisions, outcomes and a provider whose health decays on read."""
    path = tmp_path / "live.sqlite"
    registry = tmp_path / "models.json"
    registry.write_text(json.dumps({"models": MODELS}))
    monkeypatch.setattr(db, "DB_PATH", path)
    router = Router(registry_path=registry, persist=True)
    for name in ("lab-a", "lab-b", "lab-c"):  # providers start disabled until an operator enables them
        db.upsert_provider_health_state(name, {"auth": "ok", "quota": "healthy", "health_score": 1})
    with db._connect() as conn:
        conn.execute("UPDATE providers SET enabled=1, status='enabled'")
    for text, success in (("Fix the typo in zanzibar.md", True), ("Debug the zanzibar deadlock", False), ("Add a zanzibar flag", None)):
        decision = router.route(ClassifierOutput(task_type="coding", complexity="medium", confidence=0.9), PreSignals(),
                                message_text=text, classifier_source="local", route_mode="auto")
        if success is not None:
            db.update_outcome(decision_id=decision.decision_id, success=success, latency_ms=1000, input_tokens=100, output_tokens=10)
    health.record_observation("lab-a", auth_status="ok", latency_ms=100, http_status=200)
    with db._connect() as conn:
        conn.execute("UPDATE provider_health_state SET last_check_at='2020-01-01T00:00:00+00:00', health_score=0.99")
    return path, registry


def _fingerprint(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return hashlib.sha256("\n".join(conn.iterdump()).encode()).hexdigest()


def test_snapshot_and_replay_leave_the_database_untouched(recorded, policy):
    path, registry = recorded
    before = _fingerprint(path)
    snapshot = pr.take_snapshot(path, registry, days=30, limit=100)
    pr.compare(snapshot, policy(STATIC), SHIPPED)
    assert db.DB_PATH == path
    assert _fingerprint(path) == before


def test_snapshot_holds_no_message_text_or_ids(recorded):
    path, registry = recorded
    text = json.dumps(pr.take_snapshot(path, registry, days=30, limit=100), default=str)
    assert "zanzibar" not in text
    with sqlite3.connect(path) as conn:
        assert not any(row[0] in text for row in conn.execute("SELECT id FROM routing_decisions"))
    assert json.loads(text)["inputs"][1]["signals"]["reasons"] == ["concurrency"]


def test_replay_never_opens_the_database_and_repeats_exactly(recorded, policy, monkeypatch):
    path, registry = recorded
    snapshot = json.loads(json.dumps(pr.take_snapshot(path, registry, days=30, limit=100), default=str))

    def forbidden(*args, **kwargs):
        raise AssertionError("a replay must not touch the database")
    monkeypatch.setattr(db, "_connect", forbidden)
    exploring = policy("scoring:\n  exploration: {enabled: true, epsilon: 1.0}\nexperiment:\n  id: x\n  split: 0.5\n"
                       "  variants: {control: {}, candidate: {complexity_signal: {enabled: true, low_quality_tolerance: 0.05}}}\n", "x.yaml")
    first = pr.compare(snapshot, policy(STATIC), exploring)
    assert all(pr.compare(snapshot, policy(STATIC), exploring) == first for _ in range(5))


def test_unrun_models_have_no_outcome(recorded, policy):
    path, registry = recorded
    snapshot = pr.take_snapshot(path, registry, days=30, limit=100)
    band = policy(STATIC + "  complexity_signal: {enabled: true, low_quality_tolerance: 0.05}\n", "band.yaml")
    report = pr.compare(snapshot, policy(STATIC), band)
    assert report["baseline_reproduces_recorded_pick"] == 1.0
    assert report["total"]["changes"] == [{"from": "lab-a/best", "to": "lab-b/value", "count": 1}]
    observed = report["total"]["observed"]
    assert observed["baseline"] == {"available": 2, "unavailable": 1, "success_rate": 0.5, "fallback_rate": 0.0, "median_latency_ms": 1000}
    # The typo turn succeeded on lab-a; that says nothing about lab-b.
    assert (observed["candidate"]["available"], observed["candidate"]["success_rate"]) == (1, 0.0)
    assert report["total"]["estimated"]["cost_usd"]["paired"] == 0  # lab models have no tariff
    assert report["thresholds"]["cost_increase"]["verdict"] == "unknown"


# ── Automated comparisons on the committed golden inputs ─────────────────────

@pytest.fixture(scope="module")
def golden():
    return json.loads(json.dumps(pr.golden_snapshot()))


def test_shipped_policy_equals_itself(golden):
    report = pr.compare(golden, SHIPPED, SHIPPED)
    assert report["total"]["inputs"] >= 50 and report["total"]["changed"] == 0
    assert "fail" not in {v["verdict"] for v in report["thresholds"].values()}


@pytest.mark.parametrize("change", ["catalog", "benchmark", "scoring"])
def test_each_kind_of_change_is_reported(change, policy):
    inputs = [{"classifier": {"task_type": "coding", "confidence": 0.9}, "source": "local", "route_mode": "auto",
               "pre_signals": {}, "signals": {"level": "low", "score": 0, "reasons": ["trivial_edit"], "evidence": True, "correction": False},
               "observed": None}] * 25
    snapshot = {"version": 1, "now": "2026-01-01T00:00:00+00:00", "source": "test", "inputs": inputs, "health": {},
                "learned_stats": {}, "model_metadata": {}, "fitted_weights": None, "registry": MODELS}
    registry, candidate = None, policy(STATIC)
    if change == "catalog":
        registry = MODELS[2:]
    elif change == "benchmark":
        registry = copy.deepcopy(MODELS)
        registry[2]["scores"]["coding"] = 0.99
    else:
        candidate = policy(STATIC + "  complexity_signal: {enabled: true, low_quality_tolerance: 0.05}\n", "candidate.yaml")
    report = pr.compare(snapshot, policy(STATIC), candidate, candidate_registry=registry)
    expected = {"catalog": "lab-c/weak", "benchmark": "lab-c/weak", "scoring": "lab-b/value"}[change]
    assert report["total"]["changes"] == [{"from": "lab-a/best", "to": expected, "count": 25}]
    assert report["thresholds"]["changed_share"]["verdict"] == "fail"
    assert report["thresholds"]["quality_drop"]["verdict"] == {"catalog": "fail", "benchmark": "pass", "scoring": "fail"}[change]


def test_check_exits_by_threshold_and_bad_input_is_an_error(golden, policy, tmp_path, capsys):
    path = tmp_path / "snap.json"
    assert pr.main(["snapshot", "--golden", "--out", str(path)]) == 0
    assert path.stat().st_mode & 0o777 == 0o600
    empty = tmp_path / "none.json"
    empty.write_text(json.dumps({"models": []}))
    base = ["compare", "--snapshot", str(path), "--baseline", str(SHIPPED), "--candidate", str(SHIPPED)]
    assert pr.main([*base, "--check"]) == 0
    broken = [*base, "--candidate-registry", str(empty)]
    assert pr.main(broken) == 0  # advisory by default
    assert pr.main([*broken, "--check"]) == 1
    assert "fail    new_unroutable" in capsys.readouterr().out
    assert pr.main([*base[:-1], str(tmp_path / "missing.yaml")]) == 2
    path.write_text(json.dumps({**golden, "version": 99}))
    assert pr.main(base) == 2
