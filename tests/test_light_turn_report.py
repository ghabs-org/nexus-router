from datetime import datetime, timedelta, timezone

import pytest

from scripts.light_turn_report import render, report
from src import db

NOW = datetime.now(timezone.utc)


@pytest.fixture
def conn(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    db.ensure_schema()
    with db._connect() as conn:
        def turn(id, mechanisms, ok, fallback=0, days=1, source="raw-user", verdicts=()):
            conn.execute("INSERT INTO routing_decisions (id, created_at, task_type, selected_model, selected_provider, mode, source_type, "
                         "mechanisms, outcome_success, fallback_used, latency_ms) VALUES (?, ?, 'coding', 'a/x', 'a', 'route', ?, ?, ?, ?, 2000)",
                         (id, (NOW - timedelta(days=days)).isoformat(), source, mechanisms, ok, fallback))
            for n, verdict in enumerate(verdicts):
                conn.execute("INSERT INTO route_feedback (id, decision_id, created_at, verdict, model_verdict) VALUES (?, ?, ?, 'correct', ?)",
                             (f"{id}{n}", id, (NOW + timedelta(seconds=n)).isoformat(), verdict))
        turn("a", '["light_turn"]', 1, verdicts=["ok", "too_cheap", ""])
        turn("b", '["static_weights", "light_turn"]', 1, fallback=1)
        turn("c", '["light_turn"]', None)
        turn("d", '["static_weights"]', 0, verdicts=["too_powerful"])
        turn("old", '["light_turn"]', 0, days=30, verdicts=["too_cheap"])
        turn("job", '["light_turn"]', 0, source="cron")
        yield conn


def test_moved_turns_are_counted_apart_with_the_last_verdict(conn):
    result = report(conn, 7)
    assert result["light"] == {"turns": 3, "finished": 2, "success_rate": 1.0, "first_try_rate": .5, "avg_seconds": 2,
                               "feedback": {"ok": 0, "too_cheap": 1, "too_powerful": 0}}
    assert result["other"]["turns"] == 1 and result["other"]["feedback"]["too_powerful"] == 1
    assert "too few to judge" in render(result, 7)


def test_an_empty_period_still_prints(conn):
    assert "0 turns, n/a succeeded" in render(report(conn, 0), 0)
