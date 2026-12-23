"""A provider must be able to come back after a rate limit or a quota error.

On 2026-12-14 one 429 marked a provider as exhausted. It had no quota feed, so it stayed blocked.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src import db, health
from src.health_updater import observe_turn_outcome

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def clock(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    db.ensure_schema()
    with db._connect() as conn:
        conn.execute("INSERT INTO providers (provider, enabled, status) VALUES ('lab', 1, 'enabled')")
    current = {"now": NOW}
    monkeypatch.setattr(health, "_now_dt", lambda: current["now"])
    monkeypatch.setattr(health, "_now_iso", lambda: current["now"].isoformat())
    return lambda **step: current.update(now=current["now"] + timedelta(**step))


def lab():
    return health.load_provider_health(["lab"])["lab"]


def rate_limited(hint="low"):
    observe_turn_outcome("lab", 429, None, "rate_limit", quota_hint=hint)


@pytest.mark.parametrize("times", [1, 3])
def test_a_rate_limit_is_not_a_used_up_quota(clock, times):
    for _ in range(times):
        rate_limited()
    assert lab().quota == "unknown" and lab().health_score == 0  # the cooldown still blocks it
    clock(hours=2)
    assert lab().health_score > 0.3


def test_a_rate_limit_on_a_measured_low_quota_means_used_up(clock):
    observe_turn_outcome("lab", 200, 100, None, quota_remaining_ratio=0.1)
    rate_limited()
    assert lab().quota == "exhausted"


def test_a_reported_exhaustion_blocks_for_a_day_and_then_lets_it_try(clock):
    observe_turn_outcome("lab", 429, None, "rate_limit", quota_hint="exhausted", quota_remaining_ratio=0.0)
    clock(hours=23)
    assert lab().quota == "exhausted" and lab().health_score == 0
    clock(hours=2)
    assert lab().quota == "unknown" and lab().quota_remaining_ratio is None and lab().health_score > 0.3


def test_an_old_row_without_a_quota_time_recovers(clock):
    old = (NOW - timedelta(days=9)).isoformat()
    db.upsert_provider_health_state("lab", {"auth": "unknown", "quota": "exhausted", "recent_error_rate": 0.9116,
                                            "last_failure_at": old, "last_check_at": NOW.isoformat(), "health_score": 0})
    assert lab().quota == "unknown" and lab().health_score > 0.3


def test_a_known_reset_time_is_waited_for(clock):
    health.record_observation("lab", "ok", quota_remaining_ratio=0.0, quota_reset_at=(NOW + timedelta(days=5)).isoformat())
    clock(days=4)
    assert lab().quota == "exhausted" and lab().health_score == 0
    clock(days=2)
    assert lab().quota == "reset"


def test_an_answer_proves_the_quota_is_not_used_up(clock):
    rate_limited("exhausted")
    clock(minutes=10)
    observe_turn_outcome("lab", 200, 100, None)
    assert lab().quota == "unknown" and lab().health_score > 0.3


def test_a_sign_in_check_does_not_clear_an_exhausted_quota(clock):
    rate_limited("exhausted")
    clock(minutes=10)
    health.record_observation("lab", "ok")
    assert lab().quota == "exhausted"
