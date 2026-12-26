from datetime import datetime, timedelta, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread

import pytest

from src import ghabs_pilot, orca_worker as worker
from tests.test_ghabs_pilot import NOW as PILOT_NOW, pilot  # noqa: F401

NOW = datetime.now(timezone.utc)
PRIMARY, BACKUP = "openai-codex", "github-copilot"


def approve(job, root=None, path=None, **changes):
    target = (root or worker.STATE_ROOT) / "orca" / "approvals" / (job["task"] + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = dict(job=job, database=str(path or worker.ROUTER_DB_PATH), source="direct_provider_structured",
                approvals_verified=True, settled_zero_effects_verified=True,
                providers={p: dict(model="mock", model_verified=True, subscription_verified=True,
                                   no_overage=True, account=p, observation_account=p)
                           for p in (PRIMARY, BACKUP)})
    data.update(changes)
    target.write_text(json.dumps(data))
    target.chmod(0o600)
    return target


def receipt(**changes):
    result = dict(state="ready", taskId="task_example", dispatchId="ctx_example",
                  launch=dict(effective=dict(agent="codex", model="mock")))
    result.update(changes)
    return json.dumps(dict(ok=True, result=result)).encode()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    path = tmp_path / "fake.db"
    monkeypatch.setattr(worker, "ROUTER_DB_PATH", path)
    monkeypatch.setattr(worker, "STATE_ROOT", tmp_path)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "ORCA_PAIRING_CODE"):
        monkeypatch.delenv(key, raising=False)
    db = sqlite3.connect(path, isolation_level=None)
    db.executescript(Path("src/schema.sql").read_text())
    job = dict(project="router", task="task_example", approved=True, worktree="path:/fake tree", item=12,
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
    approve(job)
    calls = []

    def fake(args, **kwargs):
        calls.append(args)
        details = dict(agent=args[args.index("--agent") + 1], model="mock")
        retry = dict(dispatchId="ctx_retry", retryOf="ctx_example") if "--retry-of" in args else {}
        task = args[args.index("--task") + 1]
        if task == "task_second":
            retry = dict(dispatchId="ctx_second")
        return subprocess.CompletedProcess(args, 0, receipt(taskId=task, launch=dict(effective=details), **retry))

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
    approve(job)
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
    approve(job)
    for _ in range(2):
        worker.launch(job, worker.plan(job, NOW))
    assert len(calls) == 2
    with sqlite3.connect(worker.STATE_ROOT / "orca" / "starts.sqlite") as ledger:
        assert ledger.execute("SELECT ready, dispatch FROM starts ORDER BY retry").fetchall() == [
            (1, "ctx_example"), (1, "ctx_retry")]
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
    with stub.open("a") as stream:
        stream.write("echo '" + receipt(taskId="task_demo", launch=dict(effective=dict(agent="copilot", model="mock"))).decode() + "'\n")
    stub.chmod(0o700)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "from": "orca_session_id:abc", "task": "task_demo", "project": "router", "worktree": "path:/demo",
        "approved": True, "expires": (NOW + timedelta(minutes=10)).isoformat(),
        "role": "build", "bot": "Router", "requires": ["tools"],
        "routes": [dict(provider=p, model="mock", bot="Router", role="build",
                        subscription_only=True, capabilities=["tools"]) for p in (PRIMARY, BACKUP)]
    }))
    job.chmod(0o600)
    approve(json.loads(job.read_text()), tmp_path / "state", path)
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
    reply = run("mcp", json.dumps({"id": 2, "method": "tools/call",
                                   "params": {"name": "orca_availability"}}))
    assert json.loads(reply["result"]["content"][0]["text"])["recommendation"] is None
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
    approve(job)
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert len(calls) == 1


@pytest.mark.parametrize("output", [
    b"", b"bad", b"{}", b'{"ok":true,"result":null}', receipt(dispatchId=None),
    receipt(dispatchId="other"), receipt(taskId="task_other"), receipt(state="failed"),
    receipt(state="outcome_unknown"), receipt(failedStage="start"), receipt(lastError="error"),
    b'{"ok":true,"result":{"state":"ready","taskId":"task_example","dispatchId":"ctx_example"}}',
    receipt(launch={}), receipt(launch=None), receipt(launch={"requested": {"agent": "codex", "model": "mock"}}),
    receipt(launch={"effective": {"agent": "codex"}}), receipt(launch={"effective": {"model": "mock"}}),
    receipt(launch={"effective": {"agent": "other", "model": "mock"}}), receipt(retryOf="ctx_other"),
    receipt(launch={"effective": {"agent": "codex", "model": "other"}}),
    receipt().replace(b'"ready"', b'"failed","state":"ready"'),
    receipt().replace(b'"ok": true', b'"ok": false'),
    receipt().replace(b'"ok": true', b'"ok": true,"dispatchId":"ctx_other"'),
])
def test_bad_receipt_consumed(setup, monkeypatch, output):
    db, job, calls = setup

    def fake(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, output)

    monkeypatch.setattr(subprocess, "run", fake)
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert worker.plan(job, NOW)["recommendation"] is None
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota",
                        state="failed_before_execution")
    approve(job)
    assert worker.plan(job, NOW)["recommendation"] is None
    assert len(calls) == 1


def test_exact_dispatch_and_verification(setup):
    db, job, calls = setup
    assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_unrelated", provider=PRIMARY, reason="quota",
                        state="failed_before_execution")
    approve(job)
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    job["retry"]["dispatch"] = "ctx_example"
    approve(job, settled_zero_effects_verified=False)
    assert worker.plan(job, NOW)["recommendation"] is None
    approve(job)
    assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
    assert len(calls) == 2


def test_legacy(setup):
    db, job, _ = setup
    with sqlite3.connect(worker.STATE_ROOT / "orca" / "starts.sqlite") as conn:
        conn.execute("CREATE TABLE starts(task,retry,provider,binding,ready)")
        conn.execute("INSERT INTO starts VALUES(?,0,?,?,1)", (job["task"], PRIMARY, "legacy"))
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota",
                        state="failed_before_execution")
    approve(job)
    assert worker.plan(job, NOW)["recommendation"] is None


@pytest.mark.parametrize("field,value", [("no_overage", False), ("model_verified", False),
                                         ("subscription_verified", False), ("observation_account", "other")])
def test_external_proof(setup, field, value):
    _, job, _ = setup
    path = approve(job)
    data = json.loads(path.read_text())
    data["providers"][BACKUP][field] = value
    path.write_text(json.dumps(data))
    assert worker.plan(job, NOW)["recommendation"] is None


def test_source_and_caller(setup):
    _, job, _ = setup
    for source in ("synthetic", "inferred"):
        approve(job, source=source)
        assert worker.plan(job, NOW)["recommendation"] is None
    approve(job)
    job["from"] = "orca_session_id:other"
    assert worker.plan(job, NOW)["recommendation"] is None


def test_account_change_invalidates_retry(setup):
    db, job, _ = setup
    assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota",
                        state="failed_before_execution")
    path = approve(job)
    data = json.loads(path.read_text())
    data["providers"][BACKUP].update(account="replacement", observation_account="replacement")
    path.write_text(json.dumps(data))
    assert worker.plan(job, NOW)["recommendation"] is None


def test_shared_account_claim_stops_generic_start(setup):
    _, job, calls = setup
    worker.reserve(worker.STATE_ROOT / "orca", "fixture", worker.account_key(PRIMARY, PRIMARY))
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert not calls


def test_generic_approval_cannot_launch_ghabs(setup):
    _, job, calls = setup
    job["bot"] = "Ghabs"
    for route in job["routes"]:
        route["bot"] = "Ghabs"
    approve(job)
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert not calls


def test_generic_rechecks_recommendation_after_waiting(setup):
    db, job, calls = setup
    result = worker.plan(job, NOW)
    exhaust(db)
    assert worker.launch(job, result) == worker.STOP
    assert not calls


@pytest.mark.parametrize("pilot_first", [False, True])
def test_shared_project_excludes_distinct_tasks_and_accounts(setup, pilot, tmp_path, pilot_first):  # noqa: F811
    _, job, calls = setup
    root = tmp_path / "orca"
    root.chmod(0o700)
    for name in ("enabled.json", "confirmations.json"):
        (tmp_path / name).rename(root / name)
    job["project"] = "Router"
    approve(job)
    if pilot_first:
        assert ghabs_pilot.supervise(root, pilot, lambda: PILOT_NOW) == PRIMARY
        assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
        assert not calls
    else:
        assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
        with pytest.raises(FileExistsError):
            ghabs_pilot.supervise(root, pilot, lambda: PILOT_NOW)
        assert not pilot.calls


def test_generic_project_claim_and_independent_project(setup):
    db, job, calls = setup
    assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
    exhaust(db)
    job["task"] = "task_second"
    approve(job)
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert len(calls) == 1
    assert not (worker.STATE_ROOT / "orca" / "task_second.reserved").exists()
    job["project"] = "different"
    approve(job)
    assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
    assert len(calls) == 2


def test_missing_project_refused(setup):
    _, job, calls = setup
    del job["project"]
    approve(job)
    with pytest.raises(ValueError):
        worker.plan(job, NOW)
    assert not calls


def test_revocation_during_sqlite_wait(setup, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    _, job, calls = setup
    result = worker.plan(job, NOW)
    path = worker.STATE_ROOT / "orca" / "starts.sqlite"
    connect = sqlite3.connect
    waiting = Event()

    class Observed(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "BEGIN IMMEDIATE":
                waiting.set()
            return super().execute(sql, *args)

    with connect(path) as blocker, ThreadPoolExecutor(1) as pool:
        blocker.execute("CREATE TABLE starts(task, retry, provider, binding, ready DEFAULT 0, dispatch)")
        blocker.execute("BEGIN IMMEDIATE")
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, factory=Observed, **kw))
        attempt = pool.submit(worker.launch, job, result)
        try:
            assert waiting.wait(3)
            approve(job, approvals_verified=False)
        finally:
            blocker.commit()
        assert attempt.result() == worker.STOP
    assert not calls


@pytest.mark.parametrize("stage", ["plan", "reserve"])
@pytest.mark.parametrize("change", ["job", "source", "approval", "settled", "removed"])
def test_revocation_before_spawn(setup, monkeypatch, stage, change):
    db, job, calls = setup
    if change == "settled":
        assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
        exhaust(db)
        job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota",
                            state="failed_before_execution")
        calls.clear()
    path = approve(job)
    result = worker.plan(job, NOW)
    original = getattr(worker, stage)

    def revoke(*args):
        value = original(*args)
        if change == "removed":
            path.unlink(missing_ok=True)
        else:
            data = json.loads(path.read_text())
            if change == "job":
                data["job"]["item"] = 99
            elif change == "source":
                data["source"] = "inferred"
            elif change == "approval":
                data["approvals_verified"] = False
            else:
                data["settled_zero_effects_verified"] = False
            path.write_text(json.dumps(data))
        return value

    monkeypatch.setattr(worker, stage, revoke)
    assert worker.launch(job, result) == worker.STOP
    assert not calls
    if stage == "reserve":
        approve(job)
        assert worker.plan(job, NOW)["recommendation"] is None


@pytest.mark.parametrize("link", [{}, dict(retryOf=None), dict(retryOf="ctx_wrong")])
def test_retry_must_prove_linkage(setup, monkeypatch, link):
    db, job, _ = setup
    assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota",
                        state="failed_before_execution")
    approve(job)
    output = receipt(dispatchId="ctx_retry", launch=dict(effective=dict(agent="copilot", model="mock")), **link)
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: subprocess.CompletedProcess(args, 0, output))
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    with sqlite3.connect(worker.STATE_ROOT / "orca" / "starts.sqlite") as ledger:
        assert ledger.execute("SELECT ready, dispatch FROM starts WHERE retry=1").fetchone() == (0, None)
    assert worker.plan(job, NOW)["recommendation"] is None


def test_verified_retry_cannot_take_another_project_claim(setup):
    db, job, calls = setup
    assert worker.launch(job, worker.plan(job, NOW))["status"] == "ready"
    exhaust(db)
    job["retry"] = dict(dispatch="ctx_example", provider=PRIMARY, reason="quota",
                        state="failed_before_execution")
    approve(job)
    claim = worker.STATE_ROOT / "orca" / (worker.project_key(job["project"]) + ".reserved")
    claim.write_text("different-task-binding")
    assert worker.launch(job, worker.plan(job, NOW)) == worker.STOP
    assert len(calls) == 1 and claim.read_text() == "different-task-binding"


def test_generic_start_waits_for_the_shared_lock(setup):
    _, job, calls = setup
    result = worker.plan(job, NOW)
    directory = worker.STATE_ROOT / "orca"
    held = os.open(directory, os.O_DIRECTORY)
    fcntl.flock(held, fcntl.LOCK_EX)
    attempt = Thread(target=worker.launch, args=(job, result))
    attempt.start()
    attempt.join(0.3)
    assert attempt.is_alive() and not calls and not list(directory.glob("*.reserved"))
    os.close(held)
    attempt.join(10)
    assert len(calls) == 1
