"""Tests for provider health probe handling."""

from pathlib import Path
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import health
from src import health_updater


class _Result:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_probe_provider_auth_marks_capacity_failure_as_exhausted_quota(monkeypatch):
    calls = {"record": None, "log": None}

    def fake_run(*args, **kwargs):
        return _Result(1, stdout="", stderr="HTTP 429 Too Many Requests: No capacity available; quota exhausted for now")

    def fake_record_observation(**kwargs):
        calls["record"] = kwargs

    def fake_log_provider_observation(**kwargs):
        calls["log"] = kwargs

    monkeypatch.setattr(health_updater.subprocess, "run", fake_run)
    monkeypatch.setattr(health_updater, "record_observation", fake_record_observation)
    monkeypatch.setattr(health_updater, "log_provider_observation", fake_log_provider_observation)

    result = health_updater.probe_provider_auth("google-gemini-cli")

    assert result["auth"] == "ok"
    assert result["quota"] == "exhausted"
    assert calls["record"]["provider"] == "google-gemini-cli"
    assert calls["record"]["quota_state"] == "exhausted"
    assert calls["record"]["http_status"] == 429
    assert calls["log"]["quota_state"] == "exhausted"
    assert calls["log"]["http_status"] == 429


def test_observe_turn_outcome_escalates_repeated_429s_to_exhausted(monkeypatch):
    calls = {"record": [], "log": []}

    def fake_record_observation(**kwargs):
        calls["record"].append(kwargs)

    def fake_log_provider_observation(**kwargs):
        calls["log"].append(kwargs)

    monkeypatch.setattr(health_updater, "record_observation", fake_record_observation)
    monkeypatch.setattr(health_updater, "log_provider_observation", fake_log_provider_observation)

    health_updater.observe_turn_outcome("google-gemini-cli", 429, None, "capacity", None, None)

    assert calls["record"][-1]["quota_state"] == "exhausted"
    assert calls["record"][-1]["http_status"] == 429
    assert calls["log"][-1]["quota_state"] == "exhausted"


def test_record_observation_soft_bans_provider_after_rate_limit(monkeypatch):
    state = {}

    monkeypatch.setattr(health, "load_provider_health_state", lambda providers=None: state)
    monkeypatch.setattr(health, "upsert_provider_health_state", lambda provider, payload: state.__setitem__(provider, {"provider": provider, **payload}))

    health.record_observation(
        provider="google-gemini-cli",
        auth_status="unknown",
        quota_state="low",
        error_type="rate_limit",
        http_status=429,
    )

    providers = health.load_provider_health(["google-gemini-cli"])
    provider = providers["google-gemini-cli"]

    assert provider.consecutive_rate_limits == 1
    assert provider.rate_limit_cooldown_until is not None
    assert provider.health_score == 0.0


def test_record_observation_escalates_soft_ban_window_with_repeat_429s(monkeypatch):
    state = {}

    monkeypatch.setattr(health, "load_provider_health_state", lambda providers=None: state)
    monkeypatch.setattr(health, "upsert_provider_health_state", lambda provider, payload: state.__setitem__(provider, {"provider": provider, **payload}))

    base = datetime(2026, 3, 31, 13, 0, tzinfo=timezone.utc)
    moments = [
        base,
        base,
        (base + timedelta(minutes=1)),
        (base + timedelta(minutes=1)),
    ]

    monkeypatch.setattr(health, "_now_dt", lambda: moments.pop(0))

    health.record_observation(
        provider="google-gemini-cli",
        auth_status="unknown",
        quota_state="low",
        error_type="rate_limit",
        http_status=429,
    )
    health.record_observation(
        provider="google-gemini-cli",
        auth_status="unknown",
        quota_state="low",
        error_type="rate_limit",
        http_status=429,
    )

    providers = health.load_provider_health(["google-gemini-cli"])
    provider = providers["google-gemini-cli"]
    cooldown_until = datetime.fromisoformat(provider.rate_limit_cooldown_until)

    assert provider.consecutive_rate_limits == 2
    assert cooldown_until == base + timedelta(minutes=15)


def test_record_observation_clears_rate_limit_soft_ban_after_success(monkeypatch):
    state = {}

    monkeypatch.setattr(health, "load_provider_health_state", lambda providers=None: state)
    monkeypatch.setattr(health, "upsert_provider_health_state", lambda provider, payload: state.__setitem__(provider, {"provider": provider, **payload}))

    health.record_observation(
        provider="google-gemini-cli",
        auth_status="unknown",
        quota_state="low",
        error_type="rate_limit",
        http_status=429,
    )
    health.record_observation(
        provider="google-gemini-cli",
        auth_status="ok",
        quota_state="healthy",
        error_type=None,
        http_status=200,
    )

    providers = health.load_provider_health(["google-gemini-cli"])
    provider = providers["google-gemini-cli"]

    assert provider.consecutive_rate_limits == 0
    assert provider.rate_limit_cooldown_until is None
    assert provider.health_score > 0.0


def test_cooldown_sql_and_eligibility_agree_across_timestamp_formats(tmp_path, monkeypatch):
    import pytest

    from src import cli_proxy, cooldowns, db
    from src.cli_classifier import CallCategory
    from src.cli_proxy import CliProxy, Target
    from src.scorer import score_models
    from src.types import ClassifierOutput

    fixed_now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    fixed_iso = fixed_now.isoformat()

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now if tz is not None else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    monkeypatch.setattr(db, "REGISTRY_FILE", tmp_path / "models.json")
    monkeypatch.setattr(db, "_now_iso", lambda: fixed_iso)
    monkeypatch.setattr(health, "_now_iso", lambda: fixed_iso)
    monkeypatch.setattr(health, "_now_dt", lambda: fixed_now)
    monkeypatch.setattr(cooldowns, "_now", lambda: fixed_now)
    monkeypatch.setattr(cli_proxy, "datetime", FixedDatetime)

    db.ensure_schema()
    cases = [
        ("p-expired-t", "2026-12-21T08:00:00+00:00", False),
        ("p-current", "2026-12-21T12:00:00+00:00", False),
        ("p-future", "2026-12-21T14:00:00+00:00", True),
        ("p-null", None, False),
        ("p-offset-expired", "2026-12-21T14:00:00+04:00", False),  # 10:00 UTC
        ("p-offset-active", "2026-12-21T09:00:00-05:00", True),    # 14:00 UTC
        ("p-z-expired", "2026-12-21T08:00:00Z", False),
        ("p-space-expired", "2026-12-21 08:00:00", False),
    ]
    for provider, until, expected_cooling in cases:
        db.upsert_provider_health_state(provider, {
            "auth": "ok",
            "quota": "healthy",
            "health_score": 0.95,
            "rate_limit_cooldown_until": until,
            "last_check_at": fixed_iso,
        })
        with db._connect() as conn:
            conn.execute("UPDATE providers SET enabled=1, status='enabled' WHERE provider=?", (provider,))
            conn.commit()
            db._seed_known_providers(conn)
            conn.commit()
            row = conn.execute("SELECT health_status FROM providers WHERE provider=?", (provider,)).fetchone()
        expected_status = "cooldown" if expected_cooling else "healthy"
        assert row["health_status"] == expected_status, (provider, until, row["health_status"])

        loaded = health.load_provider_health([provider])[provider]
        models = [{
            "id": f"{provider}/m",
            "provider": provider,
            "scores": {"coding": 0.9, "review": 0.8, "reasoning": 0.8, "summarize": 0.7, "fast": 0.7, "cost": 0.7, "context": 0.8, "vision": 0.7},
            "features": {"contextWindow": 200_000},
            "availability": {"authed": True, "available": True},
        }]
        scored = score_models(ClassifierOutput(task_type="coding", confidence=0.9), models, {provider: loaded}, {})
        assert scored[0].excluded is expected_cooling, (provider, until, scored[0])

        proxy = CliProxy({
            "providers": {provider: {"base_url": "https://example.invalid", "protocols": ["messages"]}},
            "routes": {"MAIN_EXECUTION": [f"{provider}:m"]},
        })
        assert proxy._healthy(Target(provider, "m"), category=CallCategory.MAIN_EXECUTION) is (not expected_cooling)

    # Verify cooldowns.active() compares normalized instants across offsets and NULL.
    with db._connect() as conn:
        conn.executemany(
            "INSERT INTO model_cooldowns (model, scope, failures, window_started_at, cooldown_until) VALUES (?,?,?,?,?)",
            [
                ("m/expired-offset", "coding", 0, fixed_iso, "2026-12-21T14:00:00+04:00"),
                ("m/active-offset", "coding", 0, fixed_iso, "2026-12-21T09:00:00-05:00"),
                ("m/null", "coding", 0, fixed_iso, None),
            ],
        )
        conn.commit()
    assert cooldowns.cooling_models("coding") == {"m/active-offset"}
    assert [r["model"] for r in cooldowns.active("coding")] == ["m/active-offset"]
