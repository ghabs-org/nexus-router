"""One provider state, three routing paths: where they must agree, and where they differ on purpose.

The core router ranks models in ``score_models``. The CLI proxy checks each target in ``_healthy``,
and the gateway inherits that check. Change a row only together with docs/shared-infrastructure.md.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src import cooldowns, db
from src.cli_classifier import CallCategory
from src.cli_proxy import CliProxy, Target
from src.gateway import GatewayProxy
from src.health import load_provider_health
from src.scorer import score_models
from src.types import ClassifierOutput

MAIN = CallCategory.MAIN_EXECUTION
BOTH, LEAD, BACKUP, NEITHER = (True, True), (True, False), (False, True), (False, False)


def at(minutes):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    db.ensure_schema()


def provider(controls=None, **health):
    db.upsert_provider_health_state("lab", {"auth": "ok", "quota": "healthy", "last_check_at": at(0), **health})
    controls = {"enabled": 1, "status": "enabled", **(controls or {})}
    with db._connect() as conn:
        conn.execute(f"UPDATE providers SET {', '.join(f'{k}=?' for k in controls)} WHERE provider='lab'",
                     tuple(controls.values()))


def core():
    """(may answer first, may be a fallback), by the rules of Router.route."""
    [score] = score_models(
        classifier=ClassifierOutput(task_type="coding", complexity="medium", confidence=0.9),
        models=[{"id": "lab/m", "provider": "lab", "scores": {"coding": 0.9}, "availability": {"authed": True}}],
        provider_health=load_provider_health(), learned_stats={}, cooling_models=cooldowns.cooling_models("coding"))
    health = load_provider_health(["lab"]).get("lab")
    return tuple(not score.excluded and getattr(health, role, True) for role in ("allow_primary", "allow_fallback"))


def cli():
    proxy = CliProxy({"providers": {"lab": {"base_url": "http://127.0.0.1:1", "protocols": ["chat"]}},
                      "routes": {MAIN.value: ["lab:m"]}})
    return tuple(proxy._healthy(Target("lab", "m"), fallback=fallback, category=MAIN) for fallback in (False, True))


@pytest.mark.parametrize("controls,health,expected", [
    ({}, {}, BOTH),
    ({"enabled": 0}, {}, NEITHER),
    ({"status": "disabled"}, {}, NEITHER),
    ({"status": "maintenance"}, {}, NEITHER),
    ({"allow_primary": 0}, {}, BACKUP),
    ({"allow_fallback": 0}, {}, LEAD),
    ({"allow_primary": 0, "allow_fallback": 0}, {}, NEITHER),
    ({}, {"auth": "expired"}, NEITHER),
    ({}, {"quota": "exhausted"}, NEITHER),
    ({}, {"rate_limit_cooldown_until": at(5)}, NEITHER),
    ({}, {"rate_limit_cooldown_until": at(-5)}, BOTH),
], ids=["healthy", "switched-off", "disabled", "maintenance", "fallback-only", "primary-only", "no-role",
        "auth-expired", "quota-exhausted", "cooling", "cooldown-over"])
def test_paths_agree_on_a_provider(store, controls, health, expected):
    provider(controls, **health)
    assert (core(), cli()) == (expected, expected)


def test_paths_agree_on_a_cooling_model(store):
    provider()
    for _ in range(int(cooldowns.config()["failures"])):
        cooldowns.record_failure("lab/m", "coding")
        cooldowns.record_failure("lab:m", MAIN.value)
    assert (core(), cli()) == (NEITHER, NEITHER)


def test_wire_paths_need_better_health_than_the_core_router(store):
    """The core router lowers a weak provider's score; a wire path would hand it a live request."""
    provider(recent_error_rate=0.9)
    assert 0.3 < load_provider_health(["lab"])["lab"].health_score < 0.8
    assert (core(), cli()) == (BOTH, NEITHER)


def test_wire_paths_need_a_known_provider(store):
    """The core router assumes an unseen provider works; a wire path needs a row in the database."""
    assert (core(), cli()) == (BOTH, NEITHER)


def test_gateway_uses_the_cli_proxy_checks_and_attempt_loop():
    for shared in ("_healthy", "_forward", "_observe"):
        assert getattr(GatewayProxy, shared) is getattr(CliProxy, shared)
