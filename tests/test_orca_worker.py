from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from src import orca_worker as worker

NOW = datetime.now(timezone.utc)
PRIMARY, BACKUP = "openai-codex", "github-copilot"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    path = tmp_path / "fake.db"
    monkeypatch.setattr(worker, "ROUTER_DB_PATH", path)
    monkeypatch.setattr(worker, "STATE_ROOT", tmp_path)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "ORCA_PAIRING_CODE"):
        monkeypatch.delenv(key, raising=False)
    db = sqlite3.connect(path, isolation_level=None)
    db.executescript(Path("src/schema.sql").read_text())
    job = dict(task="task_example", approved=True, worktree="path:/fake tree", item=12,
               bot="Router", role="build", requires=["tools"], routes=[],
               expires=(NOW + timedelta(minutes=10)).isoformat())
    job["from"] = "orca_session_id:abc-123"
    for provider in [PRIMARY, BACKUP]:
        job["routes"].append(dict(provider=provider, model="mock", bot="Router",
                                  role="build", capabilities=["tools"], subscription_only=True))
        db.execute("INSERT INTO providers(provider,enabled,status) VALUES (?,1,'enabled')", (provider,))
        db.execute("INSERT INTO provider_health_state(provider,auth,quota,quota_updated_at,"
                   "last_check_at,quota_remaining_ratio) VALUES (?,'ok','healthy',?,?,1)",
                   (provider, NOW.isoformat(), NOW.isoformat()))
    calls = []

    def fake(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(worker.subprocess, "run", fake)
    yield db, job, calls
    db.close()


def exhaust(db):
    db.execute("UPDATE provider_health_state SET quota='exhausted', quota_remaining_ratio=0 "
               "WHERE provider=?", (PRIMARY,))


def test_start_once(setup):
    db, job, calls = setup
    exhaust(db)
    for _ in range(2):
        worker.launch(job, worker.plan(job, NOW))
    assert calls == [["orca", "orchestration", "worker-start", "--environment", "local",
                      "--from", job["from"], "--task", job["task"], "--agent", "copilot",
                      "--model", "mock", "--json", "--full", "--item", "12",
                      "--worktree", "path:/fake tree"]]


@pytest.mark.parametrize("change", ["missing", "all", "stale", "capability", "subscription",
                                   "bot", "disabled", "review", "near", "fallback"])
def test_handoff(setup, change):
    db, job, calls = setup
    exhaust(db)
    backup = job["routes"][1]
    if change == "missing":
        db.execute("DELETE FROM provider_health_state WHERE provider=?", (PRIMARY,))
    elif change == "all":
        db.execute("UPDATE provider_health_state SET quota_remaining_ratio=0")
    elif change == "stale":
        db.execute("UPDATE provider_health_state SET quota_updated_at='2020-01-01T00:00:00Z'")
    elif change == "near":
        db.execute("UPDATE provider_health_state SET quota_remaining_ratio=0.01 WHERE provider=?", (PRIMARY,))
    elif change == "disabled":
        db.execute("UPDATE providers SET enabled=0")
    elif change == "fallback":
        db.execute("UPDATE providers SET allow_fallback=0")
    elif change == "review":
        job.update(role="review", builder_provider=BACKUP, builder_bot="Builder")
        for route in job["routes"]:
            route.update(role="review")
    else:
        backup[{"bot": "bot", "subscription": "subscription_only", "capability": "capabilities"}[change]] = (
            {"bot": "Other", "subscription": False, "capability": []}[change])
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert not calls


def test_reset(setup):
    db, job, _ = setup
    exhaust(db)
    reset = NOW + timedelta(seconds=1)
    db.execute("UPDATE provider_health_state SET quota_reset_at=? WHERE provider=?", (reset.isoformat(), PRIMARY))
    assert worker.plan(job, NOW)["recommendation"] == BACKUP
    assert worker.plan(job, reset)["recommendation"] is None
    later = reset + timedelta(seconds=1)
    db.execute("UPDATE provider_health_state SET quota='healthy', quota_remaining_ratio=1, "
               "quota_updated_at=?", (later.isoformat(),))
    assert worker.plan(job, later)["recommendation"] == PRIMARY


@pytest.mark.parametrize("kind", ["context_length", "timeout", "server", "rate_limit"])
def test_circuit(setup, kind):
    db, job, _ = setup
    until = NOW + timedelta(seconds=20)
    db.execute("UPDATE provider_health_state SET consecutive_rate_limits=1, "
               "rate_limit_cooldown_until=? WHERE provider=?", (until.isoformat(), PRIMARY))
    db.execute("INSERT INTO provider_health_log(id,provider,http_status,error_type,observed_at) "
               "VALUES ('event',?,429,?,?)", (PRIMARY, kind, NOW.isoformat()))
    assert worker.plan(job, NOW)["recommendation"] == (BACKUP if kind == "rate_limit" else None)
    assert worker.plan(job, until)["recommendation"] == PRIMARY


def test_interruption(setup):
    db, job, calls = setup
    worker.launch(job, worker.plan(job, NOW))
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota", state="partial")
    with pytest.raises(ValueError):
        worker.plan(job, NOW)
    job["retry"]["state"] = "failed_before_execution"
    for _ in range(2):
        worker.launch(job, worker.plan(job, NOW))
    assert len(calls) == 2
    assert calls[-1][-2:] == ["--retry-of", "ctx_example"]
    assert "--worktree" not in calls[-1]


def test_ambiguous(setup, monkeypatch):
    _, job, _ = setup
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("private", 90)
    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        worker.launch(job, worker.plan(job, NOW))
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP


def test_mcp(setup, monkeypatch, capsys):
    _, job, calls = setup
    requests = [dict(id=1, method="tools/call", params={"name": name})
                for name in ("orca_availability", "start")]
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(
        "\n".join(map(json.dumps, requests)).encode())))
    worker.serve(lambda: worker.plan(job, NOW))
    output = capsys.readouterr().out
    assert PRIMARY in output and "error" in output and "fake tree" not in output
    assert not calls


def test_cli_demo(tmp_path):
    """Run the real entry point with only a synthetic Orca executable on PATH."""
    path = tmp_path / "fake.db"
    with sqlite3.connect(path) as db:
        db.executescript(Path("src/schema.sql").read_text())
        for provider, ratio in [(PRIMARY, 0), (BACKUP, 1)]:
            db.execute("INSERT INTO providers(provider,enabled,status) VALUES (?,1,'enabled')", (provider,))
            db.execute("INSERT INTO provider_health_state(provider, auth, quota, quota_remaining_ratio,"
                       "last_check_at,quota_updated_at) VALUES (?,'ok',?,?,?,?)",
                       (provider, "healthy" if ratio else "exhausted", ratio, NOW.isoformat(), NOW.isoformat()))
    stub = tmp_path / "orca"
    stub.write_text('#!/bin/sh\necho "$@" >> "$TRACE"\necho private-output >&2\n')
    stub.chmod(0o700)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "from": "orca_session_id:abc", "task": "task_demo", "worktree": "path:/demo",
        "approved": True, "expires": (NOW + timedelta(minutes=10)).isoformat(),
        "role": "build", "bot": "Router", "requires": ["tools"],
        "routes": [dict(provider=p, model="mock", bot="Router", role="build",
                        subscription_only=True, capabilities=["tools"]) for p in (PRIMARY, BACKUP)]
    }))
    job.chmod(0o600)
    trace = tmp_path / "trace"
    env = dict(PATH=str(tmp_path), TRACE=str(trace), HOME=str(tmp_path),
               NEXUS_ROUTER_DB_PATH=str(path), NEXUS_ROUTER_STATE_ROOT=str(tmp_path / "state"))

    def run(action, message=""):
        result = subprocess.run([sys.executable, "-m", "src.orca_worker", action, str(job)],
                                env=env, input=message, capture_output=True, text=True, timeout=10)
        assert not result.stderr
        print(result.stdout.strip())
        return json.loads(result.stdout)

    assert run("check")["recommendation"] == BACKUP
    assert "result" in run("mcp", json.dumps({"id": 1, "method": "tools/call",
                                              "params": {"name": "orca_availability"}}))
    assert not trace.exists()
    assert run("start")["provider"] == BACKUP
    assert run("start") == worker.STOP
    assert trace.read_text().count("--agent copilot") == 1


def test_approval_and_billing(setup, monkeypatch):
    _, job, calls = setup
    job["approved"] = False
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    job["approved"] = True
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert not calls


def test_concurrent(setup):
    from concurrent.futures import ThreadPoolExecutor

    _, job, calls = setup
    result = worker.plan(job, NOW)
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(lambda _: worker.launch(job, result), range(4)))
    assert len(calls) == 1
    assert outcomes.count(worker.STOP) == 3


def test_changed_approval(setup):
    db, job, calls = setup
    worker.launch(job, worker.plan(job, NOW))
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota",
                        state="failed_before_execution")
    job["worktree"] = "path:/changed"
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert len(calls) == 1
