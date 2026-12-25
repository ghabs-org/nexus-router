"""The adapter runs a fake orca executable. No real server or worker is started."""
import hashlib
import json
import os
import sys

import pytest

from src import ghabs_pilot as p
from src import ghabs_pilot_server
from src.ghabs_pilot_server import ENDPOINT, PilotServer, read_task
from tests.test_ghabs_pilot import ALIASES, NOW, pilot, save  # noqa: F401

FAKE = """#!{python}
import json, os, sys
home = os.environ["HOME"]
state = json.load(open(home + "/state.json"))
with open(home + "/log", "a") as log:
    log.write(json.dumps([sys.argv[1:], sorted(os.environ)]) + "\\n")
key = " ".join(sys.argv[1:3])
if key == "orchestration worker-start":
    if state["exit"]:
        raise SystemExit(state["exit"])
    options = dict(zip(sys.argv[3:], sys.argv[4:]))
    result = state["receipt"] or dict(
        state="ready", taskId=options["--task"], dispatchId="ctx_fake",
        launch=dict(effective=dict(agent=options["--agent"], model=options["--model"])))
elif key == "environment show":
    result = dict(environment=state["environment"])
elif key == "orchestration task-list":
    if state["raw"] is not None:
        sys.stdout.write(state["raw"] * state["repeat"])
        raise SystemExit
    result = state["tasks"]
elif key == "orchestration dispatch-show":
    result = dict(dispatch=state["dispatch"])
else:
    result = dict(runtime=dict(runtimeId="shared"))
print(json.dumps(dict(ok=True, result=result)))
"""


# Stands in for sudo. It must be asked for exactly the pilot user, a clean environment and the reader.
SUDO = """#!{python}
import json, os, sys, time
home = os.environ["HOME"]
with open(home + "/sudo-log", "a") as log:
    log.write(json.dumps([sys.argv[1:], sorted(os.environ)]) + "\\n")
reply = json.load(open(home + "/reading.json"))
reply["time"] = reply["time"] or time.time()
print(json.dumps(reply))
"""
TEXT = "private task text"


class Orca:
    def __init__(self, home, job):
        self.home = home
        self.row = dict(id=job["task"], run_id=job["run"], status="ready", spec=TEXT)
        self.tasks = dict(runId=job["run"], count=1, tasks=[self.row])
        self.state = dict(exit=0, receipt=None, raw=None, repeat=1, tasks=self.tasks, dispatch=None, environment=dict(
            id=job["server"]["id"], name=p.SERVER, runtimeId="pilot", endpoints=[dict(endpoint=ENDPOINT)]))
        self.save()

    def save(self):
        (self.home / "state.json").write_text(json.dumps(self.state))

    def log(self):
        path = self.home / "log"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def starts(self):
        return [args for args, _ in self.log() if args[1] == "worker-start"]


@pytest.fixture
def orca(pilot, tmp_path_factory, monkeypatch):  # noqa: F811
    home = tmp_path_factory.mktemp("orca")
    for name, text in (("orca", FAKE), ("sudo", SUDO)):
        (home / name).write_text(text.format(python=sys.executable))
        (home / name).chmod(0o700)
    monkeypatch.setattr(ghabs_pilot_server, "SUDO", str(home / "sudo"))
    pilot.job["spec_sha256"] = hashlib.sha256(TEXT.encode()).hexdigest()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(home) + os.pathsep + os.environ["PATH"])
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ORCA_ENVIRONMENT", "ORCA_PAIRING_CODE"):
        monkeypatch.setenv(key, "fixture")
    return Orca(home, pilot.job)


def start(pilot, orca, tmp_path, **options):  # noqa: F811
    save(tmp_path / "enabled.json", pilot.job)
    route = pilot.job["routes"][0]
    (orca.home / "reading.json").write_text(json.dumps(dict(
        provider=route["provider"], account_alias=route["account_alias"], status="included", reason="ok", time=NOW)))
    return p.supervise(tmp_path, PilotServer(pilot.job, **options), lambda: NOW)


@pytest.mark.parametrize("provider,model,agent", [
    (p.CODEX, "primary", "codex"), (p.CLAUDE, "claude-model", "claude")])
def test_starts_the_exact_agent_once(pilot, orca, tmp_path, provider, model, agent):  # noqa: F811
    pilot.job["routes"] = [dict(provider=provider, model=model, account_alias=ALIASES[provider])]
    assert start(pilot, orca, tmp_path, dispatch=True) == provider
    with pytest.raises(FileExistsError):
        start(pilot, orca, tmp_path, dispatch=True)
    job = pilot.job
    assert orca.starts() == [["orchestration", "worker-start", "--on", job["server"]["id"], "--from", job["from"],
                              "--task", job["task"], "--worktree", job["worktree"], "--agent", agent,
                              "--model", model, "--json", "--full"]]
    assert all(not {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ORCA_ENVIRONMENT", "ORCA_PAIRING_CODE"} & set(env)
               for _, env in orca.log())


@pytest.mark.parametrize("options", [{}, dict(dispatch=False), dict(dispatch=1), dict(dispatch="true")])
def test_switch_is_off_by_default(pilot, orca, tmp_path, options):  # noqa: F811
    with pytest.raises(ValueError):
        start(pilot, orca, tmp_path, **options)
    assert not orca.log() and not (orca.home / "sudo-log").exists() and not list(tmp_path.glob("*.reserved"))


@pytest.mark.parametrize("change", [
    dict(name="other"), dict(id="other"), dict(runtimeId="shared"), dict(runtimeId=None),
    dict(endpoints=[]), dict(endpoints=[dict(endpoint="ws://127.0.0.1:6768")]),
    dict(endpoints=[dict(endpoint=ENDPOINT), dict(endpoint="wss://example.test")])])
def test_other_server_is_refused(pilot, orca, tmp_path, change):  # noqa: F811
    orca.state["environment"].update(change)
    orca.save()
    with pytest.raises(ValueError):
        start(pilot, orca, tmp_path, dispatch=True)
    assert not orca.starts() and not list(tmp_path.glob("*.reserved"))


@pytest.mark.parametrize("change", [
    dict(exit=1), dict(receipt=dict(state="outcome_unknown", taskId="task_fake", dispatchId="ctx_fake")),
    dict(receipt=dict(state="ready", taskId="task_fake", dispatchId="ctx_fake",
                      launch=dict(effective=dict(agent="codex", model="other"))))])
def test_failed_or_unclear_start_is_never_repeated(pilot, orca, tmp_path, change):  # noqa: F811
    orca.state.update(change)
    orca.save()
    with pytest.raises(ValueError):
        start(pilot, orca, tmp_path, dispatch=True)
    with pytest.raises(FileExistsError):
        start(pilot, orca, tmp_path, dispatch=True)
    assert len(orca.starts()) == 1


def test_grant_is_single_use_and_bound_to_the_route(pilot, orca):  # noqa: F811
    server, route = PilotServer(pilot.job, dispatch=True), pilot.job["routes"][0]
    usage = dict(status="included")
    binding = p.digest(pilot.job)
    grant = server.authorize_included_only(binding, route, usage)
    with pytest.raises(ValueError):
        server.compare_and_start(grant, binding, dict(route, model="other"))
    with pytest.raises(ValueError):
        server.compare_and_start(grant, binding, route)
    assert not orca.starts()


def test_supervisor_reads_the_task_and_the_usage_with_fixed_commands(pilot, orca, tmp_path):  # noqa: F811
    start(pilot, orca, tmp_path, dispatch=True)
    reads = [["orchestration", "task-list", "--run", "run_fake", "--json", "--full"],
             ["orchestration", "dispatch-show", "--task", "task_fake", "--json", "--full"]]
    assert [args for args, _ in orca.log() if args[1] in ("task-list", "dispatch-show")] == reads * 2
    (args, env), = [json.loads(line) for line in (orca.home / "sudo-log").read_text().splitlines()]
    assert args == ["-n", "-u", "ghabs-pilot", "--", "/usr/bin/env", "-i", "HOME=/var/lib/ghabs-pilot",
                    "PATH=/usr/bin:/bin", "LANG=C.UTF-8", "/usr/bin/python3", "-I",
                    "/opt/ghabs-pilot/ghabs_pilot_usage.py", p.CODEX, "first", "primary"]
    assert set(env) <= {"HOME", "LANG", "LC_CTYPE", "PATH"}
    assert TEXT not in (tmp_path / "pilot.log").read_text()


def test_task_reader_returns_the_hash_and_never_the_text(orca):
    assert read_task("run_fake", "task_fake") == dict(
        task="task_fake", run="run_fake", state="ready", dispatched=False,
        spec_sha256=hashlib.sha256(TEXT.encode()).hexdigest())
    orca.state["dispatch"] = dict(task_id="task_fake", status="failed")
    orca.save()
    assert read_task("run_fake", "task_fake")["dispatched"] is True


@pytest.mark.parametrize("change", [
    lambda o: o.tasks.update(runId="run_other"), lambda o: o.tasks.update(count=2), lambda o: o.tasks.update(tasks=[]),
    lambda o: o.tasks.update(tasks=[o.row, o.row], count=2), lambda o: o.row.update(run_id="run_other"),
    lambda o: o.row.update(spec=None), lambda o: o.row.update(spec=" "), lambda o: o.row.update(spec="\ud800"),
    lambda o: o.state.update(dispatch=dict(task_id="task_other")), lambda o: o.state.update(dispatch=TEXT),
    lambda o: o.state.update(raw=TEXT), lambda o: o.state.update(raw=""), lambda o: o.state.update(raw="[]"),
    lambda o: o.state.update(raw="x" * 65536, repeat=200)])
def test_unclear_task_stops_without_quoting_it(pilot, orca, tmp_path, change, caplog, capfd):  # noqa: F811
    change(orca)
    orca.save()
    with pytest.raises(ValueError) as error:
        start(pilot, orca, tmp_path, dispatch=True)
    assert str(error.value) == "task_unreadable" and error.value.__context__ is None and error.value.__cause__ is None
    assert not orca.starts() and not list(tmp_path.glob("*.reserved")) and not (tmp_path / "pilot.log").exists()
    assert TEXT not in caplog.text + "".join(capfd.readouterr())


@pytest.mark.parametrize("change", [
    lambda o: o.row.update(spec=TEXT + "."), lambda o: o.row.update(status="dispatched"),
    lambda o: o.state.update(dispatch=dict(task_id="task_fake", status="failed"))])
def test_changed_or_used_task_is_not_started(pilot, orca, tmp_path, change):  # noqa: F811
    change(orca)
    orca.save()
    with pytest.raises(ValueError):
        start(pilot, orca, tmp_path, dispatch=True)
    assert not orca.starts() and not (orca.home / "sudo-log").exists()
