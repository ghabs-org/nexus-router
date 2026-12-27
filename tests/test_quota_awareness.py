"""Phase 2 tests: opt-in subscription and quota awareness with fixed clock."""

import json
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from src import db, health, pricing, quota_policy, router as router_module, server
from src.cli_classifier import CallCategory
from src.cli_proxy import CliProxy, Target
from src.gateway_budget import BudgetLedger
from src.gateway_policy import PolicyError
from src.router import Router
from src.scorer import score_models
from src.types import ClassifierOutput, ProviderHealth

FIXED_NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
FIXED_ISO = FIXED_NOW.isoformat()
CODING = ClassifierOutput(task_type="coding", complexity="medium", confidence=0.90)


def _model(model_id: str, provider: str, *, coding: float = 0.90, reasoning: float = 0.88, cost: float = 0.50) -> dict:
    return {
        "id": model_id,
        "provider": provider,
        "features": {"contextWindow": 266_000, "supportsVision": True, "supportsTools": True},
        "availability": {"authed": True, "available": True},
        "scores": {
            "coding": coding,
            "review": coding,
            "reasoning": reasoning,
            "summarize": 0.80,
            "fast": 0.70,
            "cost": cost,
            "eco": 0.60,
            "context": 0.85,
            "vision": 0.75,
        },
        "scoreSource": {"coding": "benchmark:livebench", "reasoning": "benchmark:artificialanalysis"},
    }


def _health(
    provider: str,
    *,
    quota: str = "healthy",
    ratio: float | None = 0.80,
    reset_at: str | None = None,
    updated_at: str | None = FIXED_ISO,
    health_score: float = 0.95,
    allow_primary: bool = True,
    allow_fallback: bool = True,
) -> ProviderHealth:
    return ProviderHealth(
        provider=provider,
        auth="ok",
        quota=quota,
        quota_remaining_ratio=ratio,
        quota_reset_at=reset_at,
        quota_updated_at=updated_at,
        last_check_at=updated_at,
        health_score=health_score,
        allow_primary=allow_primary,
        allow_fallback=allow_fallback,
    )


def _write_router(tmp_path, models: list[dict], routing_yaml: str) -> Router:
    reg = tmp_path / "models.json"
    pol = tmp_path / "routing.yaml"
    reg.write_text(json.dumps({"models": models}))
    pol.write_text(routing_yaml)
    return Router(registry_path=reg, routing_path=pol, persist=False)


def _patch_router_env(monkeypatch, health_map: dict[str, ProviderHealth]):
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return FIXED_NOW if tz is not None else FIXED_NOW.replace(tzinfo=None)

    monkeypatch.setattr(router_module, "load_provider_health", lambda: health_map)
    monkeypatch.setattr(router_module, "load_model_stats", lambda: {})
    monkeypatch.setattr(router_module, "load_model_metadata", lambda: {})
    monkeypatch.setattr(router_module, "cooling_models", lambda _task: set())
    monkeypatch.setattr(health, "_now_dt", lambda: FIXED_NOW)
    monkeypatch.setattr(health, "_now_iso", lambda: FIXED_ISO)
    monkeypatch.setattr(quota_policy, "datetime", FixedDatetime)


def test_baseline_parity_when_quota_awareness_disabled(tmp_path, monkeypatch):
    models = [
        _model("anthropic/claude-opus-5-5", "anthropic", coding=0.95, cost=0.40),
        _model("openai-codex/gpt-5.4", "openai-codex", coding=0.92, cost=0.70),
    ]
    health_map = {
        "anthropic": _health("anthropic", quota="low", ratio=0.15, updated_at=FIXED_ISO),
        "openai-codex": _health("openai-codex", quota="healthy", ratio=0.95, updated_at=FIXED_ISO),
    }
    _patch_router_env(monkeypatch, health_map)
    monkeypatch.delenv("NEXUS_ROUTER_QUOTA_AWARENESS", raising=False)

    omitted = _write_router(tmp_path, models, "scoring: {}\n").route(CODING)
    explicit_off = _write_router(tmp_path, models, "scoring:\n  quota_awareness:\n    enabled: false\n").route(CODING)

    assert omitted.selected_model == explicit_off.selected_model == "anthropic/claude-opus-5-5"
    assert omitted.fallbacks == explicit_off.fallbacks
    assert omitted.score == explicit_off.score
    assert "quota_awareness" not in omitted.mechanisms
    assert "quota_awareness" not in explicit_off.mechanisms
    assert "quota_awareness" not in explicit_off.explain

    proxy_cfg = {
        "providers": {
            "anthropic": {"base_url": "https://api.anthropic.com", "protocols": ["messages"]},
            "openai-codex": {"base_url": "https://api.openai.com", "protocols": ["chat"]},
        },
        "routes": {"MAIN_EXECUTION": ["anthropic:claude-opus-5-5", "openai-codex:gpt-5.4"]},
    }
    assert CliProxy(proxy_cfg)._ordered(CallCategory.MAIN_EXECUTION)[0] == [
        Target("anthropic", "claude-opus-5-5"),
        Target("openai-codex", "gpt-5.4"),
    ]
    proxy_cfg["quota_awareness"] = {"enabled": False}
    assert CliProxy(proxy_cfg)._ordered(CallCategory.MAIN_EXECUTION)[0] == [
        Target("anthropic", "claude-opus-5-5"),
        Target("openai-codex", "gpt-5.4"),
    ]


def test_subscription_fresh_quota_beats_equal_paid_provider_and_explains(tmp_path, monkeypatch):
    models = [
        _model("anthropic/claude-opus-5-5", "anthropic", coding=0.90, cost=0.50),
        _model("openai-codex/gpt-5.4", "openai-codex", coding=0.90, cost=0.50),
    ]
    health_map = {
        "anthropic": _health("anthropic", quota="healthy", ratio=0.90, updated_at=FIXED_ISO),
        "openai-codex": _health("openai-codex", quota="healthy", ratio=0.90, updated_at=FIXED_ISO),
    }
    _patch_router_env(monkeypatch, health_map)
    r = _write_router(tmp_path, models, "scoring:\n  quota_awareness:\n    enabled: true\n")
    decision = r.route(CODING)

    assert decision.selected_model == "openai-codex/gpt-5.4"
    assert "quota_awareness" in decision.mechanisms
    qa = decision.explain["quota_awareness"]
    assert qa["enabled"] is True
    assert qa["status"] == "fresh"
    assert qa["cost_source"] == "subscription"
    assert qa["blended_usd_per_mtok"] == 0.0
    assert any("quota awareness: openai-codex" in line for line in decision.reason)


def test_reset_soon_outranks_far_reset_and_low_far_reset_conserves():
    models = [
        _model("sub-far/m", "sub-far", coding=0.90),
        _model("sub-soon/m", "sub-soon", coding=0.90),
    ]
    far_reset = (FIXED_NOW + timedelta(hours=140)).isoformat()
    soon_reset = (FIXED_NOW + timedelta(hours=1)).isoformat()
    health_map = {
        "sub-far": _health("sub-far", quota="healthy", ratio=0.70, reset_at=far_reset, updated_at=FIXED_ISO),
        "sub-soon": _health("sub-soon", quota="healthy", ratio=0.70, reset_at=soon_reset, updated_at=FIXED_ISO),
    }
    ranked = score_models(
        CODING, models, health_map, {}, quota_awareness={"enabled": True}, now=FIXED_NOW
    )
    assert ranked[0].model_id == "sub-soon/m"
    assert ranked[0].quota_explanation["reason"] == "quota_fresh_reset_soon"
    assert ranked[0].total_score > ranked[1].total_score

    conserve_health = {
        "sub-far": _health("sub-far", quota="low", ratio=0.30, reset_at=far_reset, updated_at=FIXED_ISO),
        "sub-soon": _health("sub-soon", quota="healthy", ratio=0.80, reset_at=far_reset, updated_at=FIXED_ISO),
    }
    ranked2 = score_models(
        CODING, models, conserve_health, {}, quota_awareness={"enabled": True}, now=FIXED_NOW
    )
    far = next(s for s in ranked2 if s.model_id == "sub-far/m")
    assert ranked2[0].model_id == "sub-soon/m"
    assert far.quota_explanation["reason"] == "quota_fresh_conserving"


def test_quality_and_reliability_still_override_free_weak_model():
    models = [
        _model("nvidia/weak-free", "nvidia", coding=0.40, cost=1.0),
        _model("anthropic/claude-opus-5-5", "anthropic", coding=0.96, cost=0.40),
    ]
    health_map = {
        "nvidia": _health("nvidia", quota="healthy", ratio=1.0, health_score=0.50),
        "anthropic": _health("anthropic", quota="healthy", ratio=0.75, health_score=0.98),
    }
    ranked = score_models(
        CODING, models, health_map, {}, quota_awareness={"enabled": True}, now=FIXED_NOW
    )
    assert ranked[0].model_id == "anthropic/claude-opus-5-5"


def test_stale_and_missing_quota_are_conservative_and_explained(tmp_path, monkeypatch):
    stale_ts = (FIXED_NOW - timedelta(hours=3)).isoformat()
    models = [
        _model("sub-stale/m", "sub-stale", coding=0.90),
        _model("sub-missing/m", "sub-missing", coding=0.90),
        _model("sub-fresh/m", "sub-fresh", coding=0.90),
    ]
    health_map = {
        "sub-stale": _health("sub-stale", quota="healthy", ratio=0.95, updated_at=stale_ts),
        "sub-missing": _health("sub-missing", quota="unknown", ratio=None, updated_at=None),
        "sub-fresh": _health("sub-fresh", quota="healthy", ratio=0.90, updated_at=FIXED_ISO),
    }
    _patch_router_env(monkeypatch, health_map)
    ranked = score_models(
        CODING, models, health_map, {}, quota_awareness={"enabled": True}, now=FIXED_NOW
    )
    assert ranked[0].model_id == "sub-fresh/m"
    stale_info = next(s for s in ranked if s.model_id == "sub-stale/m").quota_explanation
    missing_info = next(s for s in ranked if s.model_id == "sub-missing/m").quota_explanation
    assert stale_info["status"] == "stale" and stale_info["reason"].startswith("quota_stale:")
    assert missing_info["status"] == "missing" and missing_info["reason"] == "quota_missing"

    # Missing quota remains eligible when it is the only option and exposes reason.
    r = _write_router(tmp_path, [models[1]], "scoring:\n  quota_awareness:\n    enabled: true\n")
    dec = r.route(CODING)
    assert dec.selected_model == "sub-missing/m"
    assert dec.explain["quota_awareness"]["status"] == "missing"
    assert any("quota_missing" in line for line in dec.reason)


def test_exhausted_and_reset_quota_windows_with_fixed_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    monkeypatch.setattr(db, "REGISTRY_FILE", tmp_path / "models.json")
    db.ensure_schema()

    reset_at = "2026-12-21T12:00:00+00:00"
    obs_at = "2026-12-21T10:00:00+00:00"

    # Before reset (11:00 UTC): exhausted -> health 0.0 -> excluded.
    before = datetime(2026, 12, 21, 11, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(health, "_now_dt", lambda: before)
    monkeypatch.setattr(health, "_now_iso", lambda: before.isoformat())
    monkeypatch.setattr(db, "_now_iso", lambda: before.isoformat())
    health.record_observation(
        "p-reset",
        auth_status="ok",
        quota_state="exhausted",
        quota_remaining_ratio=0.0,
        quota_reset_at=reset_at,
        quota_updated_at=obs_at,
    )
    with db._connect() as conn:
        conn.execute("UPDATE providers SET enabled=1, status='enabled' WHERE provider='p-reset'")
        conn.commit()
    h_before = health.load_provider_health(["p-reset"])["p-reset"]
    assert h_before.health_score == 0.0
    m = _model("p-reset/m", "p-reset")
    assert score_models(CODING, [m], {"p-reset": h_before}, {}, quota_awareness={"enabled": True}, now=before)[0].excluded

    # After reset (12:05 UTC), observation still from 10:00 UTC: recovers!
    after = datetime(2026, 12, 21, 12, 5, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(health, "_now_dt", lambda: after)
    monkeypatch.setattr(health, "_now_iso", lambda: after.isoformat())
    monkeypatch.setattr(db, "_now_iso", lambda: after.isoformat())
    h_after = health.load_provider_health(["p-reset"])["p-reset"]
    assert h_after.health_score > 0.8
    assert h_after.quota == "reset"
    scored_after = score_models(CODING, [m], {"p-reset": h_after}, {}, quota_awareness={"enabled": True}, now=after)
    assert not scored_after[0].excluded
    assert scored_after[0].quota_explanation["status"] == "reset"
    assert scored_after[0].quota_explanation["reason"] == "quota_reset_window_elapsed"

    # A fresh observation AFTER reset still saying exhausted keeps it excluded.
    health.record_observation(
        "p-reset",
        auth_status="ok",
        quota_state="exhausted",
        quota_remaining_ratio=0.0,
        quota_reset_at=reset_at,
        quota_updated_at=after.isoformat(),
    )
    h_still = health.load_provider_health(["p-reset"])["p-reset"]
    assert h_still.health_score == 0.0
    assert h_still.quota == "exhausted"


def test_controls_disabled_and_fallback_only_enforced_with_quota_awareness(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    monkeypatch.setattr(db, "REGISTRY_FILE", tmp_path / "models.json")
    db.ensure_schema()

    monkeypatch.setattr(health, "_now_dt", lambda: FIXED_NOW)
    monkeypatch.setattr(health, "_now_iso", lambda: FIXED_ISO)
    monkeypatch.setattr(db, "_now_iso", lambda: FIXED_ISO)

    for prov, enabled, allow_p, allow_f, ratio in (
        ("anthropic", 1, 1, 1, 0.50),
        ("openai-codex", 1, 0, 1, 1.00),  # fallback-only subscription
        ("nvidia", 0, 1, 1, 1.00),        # disabled
    ):
        db.upsert_provider_health_state(prov, {
            "auth": "ok", "quota": "healthy", "quota_remaining_ratio": ratio,
            "quota_updated_at": FIXED_ISO, "last_check_at": FIXED_ISO, "health_score": 0.95,
        })
        with db._connect() as conn:
            conn.execute(
                "UPDATE providers SET enabled=?, status=?, allow_primary=?, allow_fallback=? WHERE provider=?",
                (enabled, "enabled" if enabled else "disabled", allow_p, allow_f, prov),
            )
            conn.commit()

    models = [
        _model("anthropic/claude-opus-5-5", "anthropic", coding=0.88),
        _model("openai-codex/gpt-5.4", "openai-codex", coding=0.95),
        _model("nvidia/free-model", "nvidia", coding=0.99, cost=1.0),
    ]
    r = _write_router(tmp_path, models, "scoring:\n  quota_awareness:\n    enabled: true\n")
    dec = r.route(CODING)
    assert dec.selected_model == "anthropic/claude-opus-5-5"
    assert "openai-codex/gpt-5.4" in dec.fallbacks
    assert all(not f.startswith("nvidia/") for f in dec.fallbacks)

    proxy = CliProxy({
        "providers": {
            "anthropic": {"base_url": "https://api.anthropic.com", "protocols": ["messages"]},
            "openai-codex": {"base_url": "https://api.openai.com", "protocols": ["chat"]},
            "nvidia": {"base_url": "https://integrate.api.nvidia.com/v1", "protocols": ["chat"]},
        },
        "routes": {"MAIN_EXECUTION": ["openai-codex:gpt-5.4", "anthropic:claude-opus-5-5", "nvidia:free-model"]},
        "quota_awareness": {"enabled": True},
    })
    ordered, _ = proxy._ordered(CallCategory.MAIN_EXECUTION)
    assert ordered[0] == Target("anthropic", "claude-opus-5-5")
    assert not proxy._healthy(Target("nvidia", "free-model"), fallback=True, category=CallCategory.MAIN_EXECUTION)


def test_continuation_affinity_and_budget_enforced_with_quota_awareness(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    monkeypatch.setattr(db, "REGISTRY_FILE", tmp_path / "models.json")
    db.ensure_schema()

    class OK(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.hits.append(body["model"])
            out = json.dumps({"id": "resp-1", "model": body["model"], "ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    up1 = ThreadingHTTPServer(("127.0.0.1", 0), OK)
    up2 = ThreadingHTTPServer(("127.0.0.1", 0), OK)
    up1.hits, up2.hits = [], []
    threading.Thread(target=up1.serve_forever, daemon=True).start()
    threading.Thread(target=up2.serve_forever, daemon=True).start()
    for name in ("p1", "p2"):
        db.upsert_provider_health_state(name, {
            "auth": "ok", "quota": "healthy", "quota_remaining_ratio": 0.90,
            "quota_updated_at": health._now_iso(), "last_check_at": health._now_iso(), "health_score": 1.0,
        })
        with db._connect() as conn:
            conn.execute("UPDATE providers SET enabled=1, status='enabled' WHERE provider=?", (name,))
            conn.commit()
    proxy = CliProxy({
        "providers": {
            "p1": {"base_url": f"http://127.0.0.1:{up1.server_port}/v1", "protocols": ["responses"]},
            "p2": {"base_url": f"http://127.0.0.1:{up2.server_port}/v1", "protocols": ["responses"]},
        },
        "routes": {"MAIN_EXECUTION": ["p1:m1", "p2:m2"]},
        "quota_awareness": {"enabled": True},
    })
    monkeypatch.setattr(server, "_cli_proxy", proxy)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.RouterHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{httpd.server_port}", timeout=5, trust_env=False) as client:
            headers = {"x-session-id": "cont-qa"}
            r1 = client.post("/v1/responses", json={"model": "cli", "input": "start"}, headers=headers)
            assert r1.status_code == 200 and r1.headers["X-Nexus-Routed-Model"] == "p1:m1"
            # Lower p1 quota below p2; continuation must stay on pinned p1.
            db.upsert_provider_health_state("p1", {
                "auth": "ok", "quota": "low", "quota_remaining_ratio": 0.20,
                "quota_updated_at": health._now_iso(), "last_check_at": health._now_iso(), "health_score": 0.65,
            })
            # Temporarily make p1 still >= 0.8 healthy for continuation affinity test.
            db.upsert_provider_health_state("p1", {
                "auth": "ok", "quota": "healthy", "quota_remaining_ratio": 0.35,
                "quota_updated_at": health._now_iso(), "last_check_at": health._now_iso(), "health_score": 0.85,
            })
            r2 = client.post(
                "/v1/responses",
                json={"model": "cli", "input": "continue", "previous_response_id": "resp-1"},
                headers=headers,
            )
            assert r2.status_code == 200 and r2.headers["X-Nexus-Routed-Model"] == "p1:m1"
            assert not up2.hits
            # Exhaust p1: continuation fails closed with 503 rather than switching to p2.
            db.upsert_provider_health_state("p1", {
                "auth": "ok", "quota": "exhausted", "quota_remaining_ratio": 0.0,
                "quota_updated_at": health._now_iso(), "last_check_at": health._now_iso(), "health_score": 0.0,
            })
            r3 = client.post(
                "/v1/responses",
                json={"model": "cli", "input": "continue", "previous_response_id": "resp-1"},
                headers=headers,
            )
            assert r3.status_code == 503 and not up2.hits
            assert client.post(
                "/v1/responses",
                json={"model": "cli", "input": "continue", "previous_response_id": "resp-1"},
            ).status_code == 409
    finally:
        httpd.shutdown()
        httpd.server_close()
        up1.shutdown()
        up1.server_close()
        up2.shutdown()
        up2.server_close()

    # Budget ledger continues enforcing caps even when quota metadata is present.
    from types import SimpleNamespace

    classification = SimpleNamespace(
        request_id="req-budget-qa",
        principal="alice",
        session="sess-budget-qa",
        explanation={},
        choices=({"target": "p1:m1"},),
    )
    gw_config = {
        "max_output_tokens": 1000,
        "models": {
            "p1:m1": {
                "context_window": 100_000,
                "max_output_tokens": 1000,
                "pricing": {"input": 10.0, "cache_read": 1.0, "cache_write_5m": 10.0, "cache_write_1h": 10.0, "output": 50.0},
            }
        },
    }
    with pytest.raises(PolicyError, match="allowance") as exc_info:
        BudgetLedger().reserve(classification, {"max_cost_usd_24h": 0.01}, gw_config, {"max_tokens": 1000})
    assert exc_info.value.status == 402
