"""Outages and stopped quota readings must show up instead of looking healthy."""

import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src import db, diagnostics, health, quota_sync

NOW = datetime.now(timezone.utc)


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    db.ensure_schema()

    def turns(*results, model="openai/x", mode="route", fallback=None, minutes=1):
        """Oldest first, one a minute, ending `minutes` ago."""
        with db._connect() as conn:
            for age, ok in zip(range(minutes + len(results) - 1, minutes - 1, -1), results):
                conn.execute(
                    "INSERT INTO routing_decisions (id, created_at, task_type, selected_model, selected_provider, mode, "
                    "outcome_success, fallback_used, fallback_model) VALUES (?, ?, 'coding', ?, ?, ?, ?, ?, ?)",
                    (os.urandom(6).hex(), (NOW - timedelta(minutes=age)).isoformat(), model, model.split("/")[0],
                     mode, ok, int(bool(fallback)), fallback))
    return turns


def failing():
    return {o["provider"]: o["failures"] for o in diagnostics._outages(NOW)}


def test_three_failures_in_a_row_are_an_outage_until_one_succeeds(store):
    store(1, 0, 0, minutes=10)
    assert failing() == {}
    store(0, minutes=5)
    assert failing() == {"openai": 3}
    assert any("openai: the last 3 turns all failed" in w for w in diagnostics.collect()["warnings"])
    store(1, minutes=1)
    assert failing() == {}


def test_unrecorded_shadow_and_old_turns_do_not_count(store):
    store(0, 0, None, minutes=10)
    store(0, 0, 0, mode="shadow", minutes=5)
    store(0, 0, 0, model="lab/old", minutes=60 * 25)
    assert failing() == {}


def test_a_failed_fallback_counts_for_the_provider_that_ran(store):
    store(0, 0, 0, model="lab/first", fallback="backup/second")
    assert failing() == {"backup": 3}


def test_a_removed_model_is_not_an_outage(store):
    store(0, 0, 0, model="lab/removed", minutes=5)
    assert diagnostics._outages(NOW, {"lab/kept"}) == []
    store(0, 0, 0, model="lab/kept", minutes=1)
    assert [o["failures"] for o in diagnostics._outages(NOW, {"lab/kept"})] == [3]


def snapshot(at, ratio=0.7):
    return {"provider": "openai", "auth": "ok", "quota_remaining_ratio": ratio, "collected_at": at.isoformat()}


def test_a_repeated_snapshot_does_not_look_like_a_new_measurement(store):
    measured = NOW - timedelta(hours=3)
    assert "skipped" not in quota_sync.sync_provider_snapshot(snapshot(measured))
    health.record_observation("openai", "ok", error_type="server", http_status=500)
    before = db.load_provider_health_state(["openai"])["openai"]
    assert quota_sync.sync_provider_snapshot(snapshot(measured))["skipped"]
    assert db.load_provider_health_state(["openai"])["openai"] == before
    assert any("openai quota was last measured" in w for w in diagnostics.collect()["warnings"])
    assert quota_sync.sync_provider_snapshot(snapshot(NOW, 0.6))["quota_remaining_ratio"] == 0.6
    assert not any("quota was last measured" in w for w in diagnostics.collect()["warnings"])


def test_sync_wrapper_skips_a_python_without_yaml(tmp_path):
    fake = tmp_path / "python3"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "ops" / "quota-sync.sh"
    run = subprocess.run(["bash", str(script), "--input", str(tmp_path / "none.json"), "--skip-missing"], text=True, capture_output=True,
                         env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "NEXUS_ROUTER_STATE_ROOT": str(tmp_path)})
    if "no python3 with PyYAML" in run.stderr:
        pytest.skip("the system python has no PyYAML here")
    assert run.returncode == 0, run.stderr


def test_sync_says_when_it_skips_an_old_snapshot(monkeypatch, capsys):
    from types import SimpleNamespace
    from src import cli
    monkeypatch.setattr(cli, "load_snapshots_from_path", lambda *a, **k: [])
    monkeypatch.setattr(cli, "sync_snapshots", lambda snapshots: [{"provider": "openai", "skipped": "not newer than the last snapshot"}])
    cli.cmd_quota_sync(SimpleNamespace(input="-", skip_missing=False, json=False))
    assert capsys.readouterr().out == "openai: skipped, not newer than the last snapshot\n"


def test_benchmarks_that_stop_updating_are_reported(store):
    def warned(days):
        with db._connect() as conn:
            conn.execute("DELETE FROM benchmark_model_scores")
            conn.execute("INSERT INTO benchmark_model_scores (model_id, source, updated_at) VALUES ('a/x', 'artificialanalysis', ?), "
                         "('b/x', 'inherited:a/x', ?), ('c/x', 'artificialanalysis+livebench', ?)",
                         ((NOW - timedelta(days=days)).strftime("%Y-%m-%d"), *[NOW.strftime("%Y-%m-%d")] * 2))
        return any("benchmark scores were last updated" in w for w in diagnostics.collect()["warnings"])
    assert warned(10) and not warned(1)
