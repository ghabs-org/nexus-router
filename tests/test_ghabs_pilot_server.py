"""The adapter runs a fake orca executable. No real server or worker is started."""
import json
import os
import sys

import pytest

from src import ghabs_pilot as p
from src.ghabs_pilot_server import ENDPOINT, PilotServer
from tests.test_ghabs_pilot import ALIASES, NOW, pilot  # noqa: F401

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
else:
    result = dict(runtime=dict(runtimeId="shared"))
print(json.dumps(dict(ok=True, result=result)))
"""


class Orca:
    def __init__(self, home, job):
        self.home = home
        self.state = dict(exit=0, receipt=None, environment=dict(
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
    command = home / "orca"
    command.write_text(FAKE.format(python=sys.executable))
    command.chmod(0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(home) + os.pathsep + os.environ["PATH"])
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ORCA_ENVIRONMENT", "ORCA_PAIRING_CODE"):
        monkeypatch.setenv(key, "fixture")
    return Orca(home, pilot.job)


def start(pilot, tmp_path, **options):  # noqa: F811
    return p.supervise(tmp_path, PilotServer(pilot, pilot.job, **options), lambda: NOW)


@pytest.mark.parametrize("provider,model,agent", [
    (p.CODEX, "primary", "codex"), (p.CLAUDE, "claude-model", "claude"),
    (p.ANTIGRAVITY, "agy-model", "antigravity")])
def test_starts_the_exact_agent_once(pilot, orca, tmp_path, provider, model, agent):  # noqa: F811
    pilot.job["routes"] = [dict(provider=provider, model=model, account_alias=ALIASES[provider])]
    (tmp_path / "enabled.json").write_text(json.dumps(pilot.job))
    assert start(pilot, tmp_path, dispatch=True) == provider
    with pytest.raises(FileExistsError):
        start(pilot, tmp_path, dispatch=True)
    job = pilot.job
    assert orca.starts() == [["orchestration", "worker-start", "--on", job["server"]["id"], "--from", job["from"],
                              "--task", job["task"], "--worktree", job["worktree"], "--agent", agent,
                              "--model", model, "--json", "--full"]]
    assert all(not {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ORCA_ENVIRONMENT", "ORCA_PAIRING_CODE"} & set(env)
               for _, env in orca.log())


@pytest.mark.parametrize("options", [{}, dict(dispatch=False), dict(dispatch=1), dict(dispatch="true")])
def test_switch_is_off_by_default(pilot, orca, tmp_path, options):  # noqa: F811
    with pytest.raises(ValueError):
        start(pilot, tmp_path, **options)
    assert not orca.log() and not list(tmp_path.glob("*.reserved"))


@pytest.mark.parametrize("change", [
    dict(name="other"), dict(id="other"), dict(runtimeId="shared"), dict(runtimeId=None),
    dict(endpoints=[]), dict(endpoints=[dict(endpoint="ws://127.0.0.1:6768")]),
    dict(endpoints=[dict(endpoint=ENDPOINT), dict(endpoint="wss://example.test")])])
def test_other_server_is_refused(pilot, orca, tmp_path, change):  # noqa: F811
    orca.state["environment"].update(change)
    orca.save()
    with pytest.raises(ValueError):
        start(pilot, tmp_path, dispatch=True)
    assert not orca.starts() and not list(tmp_path.glob("*.reserved"))


@pytest.mark.parametrize("change", [
    dict(exit=1), dict(receipt=dict(state="outcome_unknown", taskId="task_fake", dispatchId="ctx_fake")),
    dict(receipt=dict(state="ready", taskId="task_fake", dispatchId="ctx_fake",
                      launch=dict(effective=dict(agent="codex", model="other"))))])
def test_failed_or_unclear_start_is_never_repeated(pilot, orca, tmp_path, change):  # noqa: F811
    orca.state.update(change)
    orca.save()
    with pytest.raises(ValueError):
        start(pilot, tmp_path, dispatch=True)
    with pytest.raises(FileExistsError):
        start(pilot, tmp_path, dispatch=True)
    assert len(orca.starts()) == 1


def test_grant_is_single_use_and_bound_to_the_route(pilot, orca):  # noqa: F811
    server, route = PilotServer(pilot, pilot.job, dispatch=True), pilot.job["routes"][0]
    usage = p.Observation("included", NOW, NOW + 60)
    binding = p.digest(pilot.job)
    grant = server.authorize_included_only(binding, route, usage)
    with pytest.raises(ValueError):
        server.compare_and_start(grant, binding, dict(route, model="other"))
    with pytest.raises(ValueError):
        server.compare_and_start(grant, binding, route)
    assert not orca.starts()
