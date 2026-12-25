from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json

import pytest

from src import ghabs_pilot as p

NOW = 1800000000


class FakeHost:
    def __init__(self, job):
        self.job = job
        self.calls = []
        self.grant = b"fixture"
        self.model = "primary"
        self.limits = dict(planType="plus", spendControlReached=False, limitId="codex", rateLimitReachedType=None,
                           credits=dict(hasCredits=False, unlimited=False, balance=None),
                           primary=dict(usedPercent=15, resetsAt=NOW + 90),
                           secondary=dict(usedPercent=25, resetsAt=NOW + 120))
        self.reply = dict(accountId="fixture", ordinaryUsageAllowed=True, rateLimits=self.limits)

    def limit(self):
        self.reply.update(ordinaryUsageAllowed=False)
        self.limits.update(rateLimitReachedType="rate_limit_reached")
        self.limits["primary"]["usedPercent"] = 100

    def snapshot(self):
        return dict(snapshot=deepcopy(self.job), state="unstarted", dispatches=[])

    def codex_reader(self, alias):
        assert alias == "first"
        return "fixture", self.read

    def read(self, method, params):
        if method == "account/rateLimits/read":
            return self.reply
        assert method == "model/list"
        return dict(nextCursor=None, data=[dict(id=self.model, model=self.model, hidden=False)])

    def authorize_included_only(self, binding, route, usage):
        assert binding == p.digest(self.job)
        return self.grant

    def compare_and_start(self, grant, binding, route):
        assert grant == self.grant and binding == p.digest(self.job)
        self.calls.append(route["provider"])
        return json.dumps(dict(ok=True, result=dict(dispatchId="ctx_fake", state="ready",
                                                    taskId=self.job["task"], launch={"effective": {
                                                        "agent": p.AGENTS[route["provider"]],
                                                        "model": route["model"]}}))).encode()


@pytest.fixture
def pilot(tmp_path):
    tmp_path.chmod(0o700)
    job = dict(bot="Ghabs", task="task_fake", run="run_fake", revision=1,
               worktree="identity:fake", permissions_sha256="a"*64, spec_sha256="b"*64,
               expires=datetime.fromtimestamp(NOW + 90, timezone.utc).isoformat(),
               routes=[dict(provider=p.PRIMARY, model="primary", account_alias="first")])
    job["from"] = "orca_session_id:fake"
    path = tmp_path / "enabled.json"
    path.write_text(json.dumps(job))
    path.chmod(0o600)
    return FakeHost(job)


def test_primary_and_duplicate(pilot, tmp_path):
    assert p.supervise(tmp_path, pilot, lambda: NOW) == p.PRIMARY
    with pytest.raises(FileExistsError):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert pilot.calls == [p.PRIMARY]


def test_race_starts_once(pilot, tmp_path):
    def attempt(_):
        try:
            return p.supervise(tmp_path, pilot, lambda: NOW)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(attempt, range(4))).count(p.PRIMARY) == 1
    assert pilot.calls == [p.PRIMARY]


@pytest.mark.parametrize("change", ["account", "model", "unknown", "changed", "bot", "limited",
                                   "expired", "billing", "mode", "disabled", "conflict", "plan",
                                   "context", "bool", "permissions", "other_caller", "spend"])
def test_block(pilot, tmp_path, change):
    if change == "account":
        pilot.reply["accountId"] = "other"
    elif change == "model":
        pilot.model = "other"
    elif change == "unknown":
        pilot.reply["ordinaryUsageAllowed"] = None
    elif change == "changed":
        pilot.job["revision"] += 1
    elif change == "bot":
        pilot.job["bot"] = "Atlas"
        (tmp_path / "enabled.json").write_text(json.dumps(pilot.job))
    elif change == "limited":
        pilot.limit()
    elif change == "spend":
        pilot.limits["spendControlReached"] = None
    elif change == "expired":
        pilot.limits["primary"]["resetsAt"] = NOW
    elif change == "billing":
        pilot.grant = None
    elif change == "mode":
        tmp_path.chmod(0o755)
    elif change == "disabled":
        (tmp_path / "enabled.json").unlink()
    elif change == "conflict":
        pilot.reply["ordinaryUsageAllowed"] = False
    elif change == "plan":
        pilot.limits["planType"] = "free"
    elif change == "context":
        pilot.limit()
        pilot.limits["rateLimitReachedType"] = "context_length"
    elif change == "bool":
        pilot.limits["primary"]["usedPercent"] = True
    elif change == "permissions":
        pilot.job["permissions_sha256"] = "c"*64
    else:
        pilot.job["from"] = "orca_session_id:other"
    with pytest.raises((ValueError, FileNotFoundError)):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert not pilot.calls


def test_preflight(pilot, tmp_path):
    result = p.preflight(tmp_path, tmp_path)
    assert result["dispatch"] == "disabled" and result["blockers"]
    assert "fixture" not in json.dumps(result) and not pilot.calls


def test_lost_receipt(pilot, tmp_path):
    pilot.compare_and_start = lambda *args: b""
    with pytest.raises(ValueError):
        p.supervise(tmp_path, pilot, lambda: NOW)
    with pytest.raises(FileExistsError):
        p.supervise(tmp_path, pilot, lambda: NOW)


def test_revoke_after_read(pilot, tmp_path):
    def revoke(*args):
        (tmp_path / "enabled.json").unlink()
        return b"fixture"
    pilot.authorize_included_only = revoke
    with pytest.raises(FileNotFoundError):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert not pilot.calls


def test_reset_during_authorization(pilot, tmp_path):
    now = [NOW]

    def expire(*args):
        now[0] += 61
        return b"fixture"
    pilot.authorize_included_only = expire
    with pytest.raises(ValueError):
        p.supervise(tmp_path, pilot, lambda: now[0])
    assert not pilot.calls


COPILOT = dict(provider="github-copilot", model="backup", account_alias="second")


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("routes", [lambda codex: [COPILOT], lambda codex: [codex, COPILOT],
                                    lambda codex: [COPILOT, codex]])
def test_copilot_is_always_refused(pilot, tmp_path, routes, limited):
    if limited:
        pilot.limit()
    pilot.job["routes"] = routes(pilot.job["routes"][0])
    (tmp_path / "enabled.json").write_text(json.dumps(pilot.job))
    with pytest.raises(ValueError):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert not pilot.calls and "github-copilot" not in p.PILOT_PROVIDERS
    assert p.preflight(tmp_path, tmp_path)["approval"] == "absent_or_invalid"


MISSING = object()


def blocked(pilot, tmp_path, target, field, value):
    if value is MISSING:
        del target[field]
    else:
        target[field] = value
    with pytest.raises((KeyError, TypeError, ValueError)):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert not pilot.calls and not list(tmp_path.glob("*.reserved"))


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("field,value", [
    ("hasCredits", True), ("hasCredits", None), ("hasCredits", MISSING),
    ("unlimited", True), ("unlimited", None), ("unlimited", MISSING), ("balance", "12.50")])
def test_codex_credits_block(pilot, tmp_path, limited, field, value):
    if limited:
        pilot.limit()
    blocked(pilot, tmp_path, pilot.limits["credits"], field, value)


@pytest.mark.parametrize("value", [None, MISSING])
def test_codex_credits_unavailable(pilot, tmp_path, value):
    blocked(pilot, tmp_path, pilot.limits, "credits", value)


def test_codex_reached_type_missing(pilot, tmp_path):
    blocked(pilot, tmp_path, pilot.limits, "rateLimitReachedType", MISSING)


def test_codex_second_bucket_blocks(pilot, tmp_path):
    blocked(pilot, tmp_path, pilot.reply, "rateLimitsByLimitId",
            {"codex": pilot.limits, "other": pilot.limits})


def test_codex_single_bucket_is_accepted(pilot, tmp_path):
    pilot.reply["rateLimitsByLimitId"] = {"codex": pilot.limits}
    assert p.supervise(tmp_path, pilot, lambda: NOW) == p.PRIMARY
