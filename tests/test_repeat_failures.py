"""Models that keep failing hours apart are set aside, and turns are credited to the model that ran."""

from datetime import datetime, timedelta, timezone

import pytest

from src import cooldowns, db
from src.types import PreSignals

from tests.test_router_v2 import CODING, explicit_route, http, router  # noqa: F401

HOUR = timedelta(hours=1)


@pytest.fixture
def clock(router, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cooldowns, "config", lambda: {**cooldowns.DEFAULTS, "repeat_failures": 5.0})
    now = [datetime(2026, 12, 20, tzinfo=timezone.utc)]
    monkeypatch.setattr(cooldowns, "_now", lambda: now[0])
    return now


def fail(clock, times, model="p/m", scope="coding", apart=HOUR):
    for _ in range(times):
        cooldowns.record_turn(model, scope, False)
        clock[0] += apart


def block_hours(clock):
    [row] = cooldowns.active(cooldowns.ALL_TASKS)
    return (datetime.fromisoformat(row["cooldown_until"]) - clock[0]) / HOUR


def test_five_failures_hours_apart_block_the_model_for_every_task(clock):
    fail(clock, 2, scope="coding")
    fail(clock, 2, scope="reasoning")
    assert cooldowns.blocked_models() == set()
    fail(clock, 1, apart=timedelta(0))
    assert cooldowns.blocked_models() == {"p/m"} and block_hours(clock) == 1
    clock[0] += HOUR
    assert cooldowns.blocked_models() == set()  # one retry is allowed


def test_each_failed_retry_doubles_the_block_up_to_a_day(clock):
    fail(clock, 4)
    seen = []
    for _ in range(7):
        fail(clock, 1, apart=timedelta(0))
        seen.append(block_hours(clock))
        clock[0] += timedelta(hours=seen[-1])
    assert seen == [1, 2, 4, 8, 16, 24, 24]


def test_a_success_clears_the_count_and_late_failures_do_not_extend_a_block(clock):
    fail(clock, 4)
    cooldowns.record_turn("p/m", "reasoning", True)
    fail(clock, 4)
    assert cooldowns.blocked_models() == set()
    fail(clock, 3, apart=timedelta(0))
    assert block_hours(clock) == 1


def test_the_block_is_off_without_the_setting(clock, monkeypatch):
    fail(clock, 5, apart=timedelta(0))
    monkeypatch.setattr(cooldowns, "config", lambda: dict(cooldowns.DEFAULTS))
    assert cooldowns.blocked_models() == set()
    fail(clock, 9, model="p/other")
    assert not [r for r in cooldowns.active(cooldowns.ALL_TASKS) if r["model"] == "p/other"]


def test_shipped_policy_turns_the_block_on():
    cfg = cooldowns.config()
    assert (cfg["repeat_failures"], cfg["repeat_block_seconds"], cfg["repeat_block_max_seconds"]) == (5, 3600, 86400)


def test_blocked_model_is_not_selected_unless_nothing_else_is_left(clock, router):  # noqa: F811
    first = router.route(CODING, PreSignals()).selected_model
    fail(clock, 5, model=first, scope="reasoning", apart=timedelta(0))
    second = router.route(CODING, PreSignals())
    assert second.selected_model != first and first not in second.fallbacks
    for model in {m["id"] for m in router._registry} - {first}:
        fail(clock, 5, model=model, scope="reasoning", apart=timedelta(0))
    assert router.route(CODING, PreSignals()).selected_model == first


def outcome(http, success, **extra):  # noqa: F811
    decision = explicit_route(http).json()
    assert http.post("/outcome", json={"decision_id": decision["decision_id"], "success": success, **extra}).status_code == 200
    return decision["selected_model"]


def test_five_failed_turns_over_http_move_the_route(clock, http):  # noqa: F811
    first = outcome(http, False)
    clock[0] += HOUR
    for _ in range(4):
        assert outcome(http, False) == first
        clock[0] += timedelta(minutes=10)
    assert explicit_route(http).json()["selected_model"] != first


def test_turn_is_credited_to_the_model_that_ran(clock, http):  # noqa: F811
    first = outcome(http, True, fallback_used=True, fallback_model="lab/backup")
    stats = db.load_model_stats()
    assert (stats[first]["total_selected"], stats[first]["total_success"]) == (1, 0)
    assert (stats["lab/backup"]["total_selected"], stats["lab/backup"]["total_success"]) == (1, 1)


def test_a_skipped_pick_gets_neither_credit_nor_blame(clock, http):  # noqa: F811
    for _ in range(6):
        first = outcome(http, True, fallback_used=True, fallback_model="lab/backup", selected_skipped=True)
    outcome(http, False, selected_skipped=True)
    stats = db.load_model_stats()
    assert first not in stats and stats["lab/backup"]["total_success"] == 6
    with db._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM model_cooldowns").fetchone()[0] == 0


def test_a_bare_fallback_name_from_an_older_plugin_adds_no_statistics(clock, http):  # noqa: F811
    outcome(http, True, fallback_used=True, fallback_model="gpt-6.3-astra")
    assert "gpt-6.3-astra" not in db.load_model_stats()
