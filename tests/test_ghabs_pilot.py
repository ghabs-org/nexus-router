from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import os
from threading import Thread

import pytest

from src import ghabs_pilot as p, ghabs_pilot_usage as u

NOW = 1800000000
ALIASES = {p.ANTIGRAVITY: "second", p.CODEX: "first", p.CLAUDE: "claude"}


def stamp(seconds):
    return datetime.fromtimestamp(NOW + seconds, timezone.utc).isoformat()


class Claude:
    def __init__(self):
        self.account = dict(email="fixture", apiProvider="firstParty")
        self.row = dict(value="opus", resolvedModel="claude-model")
        self.limits = dict(five_hour=dict(utilization=10, resets_at=stamp(90)),
                           seven_day=dict(utilization=20, resets_at=stamp(120)),
                           seven_day_opus=None, model_scoped=[], extra_usage=dict(is_enabled=False))
        self.report = dict(subscription_type="max", rate_limits_available=True, rate_limits=self.limits)

    def ask(self, subtype, params):
        if subtype == "initialize":
            return dict(account=self.account, models=[self.row])
        assert (subtype, params) == ("get_usage", dict(skip_behaviors=True))
        return self.report


class FakeHost:
    def __init__(self, job):
        self.job = job
        self.calls = []
        self.claude = Claude()
        self.grant = b"fixture"
        self.google = "limited"
        self.model = "primary"
        self.limits = dict(planType="plus", spendControlReached=False, limitId="codex", rateLimitReachedType=None,
                           credits=dict(hasCredits=False, unlimited=False, balance=None), individualLimit=None,
                           primary=dict(usedPercent=15, resetsAt=NOW + 90),
                           secondary=dict(usedPercent=25, resetsAt=NOW + 120))
        self.login = dict(type="chatgpt", email="fixture", planType="plus")
        self.reply = dict(accountId="account", ordinaryUsageAllowed=True, rateLimits=self.limits)

    def limit(self):
        self.reply.update(ordinaryUsageAllowed=False)
        self.limits.update(rateLimitReachedType="rate_limit_reached")
        self.limits["primary"]["usedPercent"] = 100

    def snapshot(self):
        return dict(snapshot=deepcopy(self.job), state="ready", dispatched=False)

    def usage(self, route):
        assert route["account_alias"] == ALIASES[route["provider"]]
        if route["provider"] == p.ANTIGRAVITY:
            return u.reading(p.ANTIGRAVITY, "second", lambda started: self.google, lambda: NOW)
        judge, ask = {p.CODEX: (u.codex_usage, self.read), p.CLAUDE: (u.claude_usage, self.claude.ask)}[route["provider"]]
        return u.reading(route["provider"], route["account_alias"],
                         lambda started: judge(ask, "fixture", route["model"], started), lambda: NOW)

    def subscription(self, route):
        proof = dict(route=route, source="direct_provider", subscription_only=True,
                     paid_usage=False, api_billing=False, switching=False, model_verified=True,
                     account_verified=True, task_eligible=True, time=NOW)
        if route["provider"] == p.ANTIGRAVITY:
            proof["account_type"] = "personal"
        return proof

    def read(self, method, params):
        if method == "account/read":
            return dict(account=dict(self.login))
        if method == "account/rateLimits/read":
            return self.reply
        assert method == "model/list"
        return dict(nextCursor=None, data=[dict(id=self.model, model=self.model, hidden=False)])

    def authorize_included_only(self, request):
        self.seal = p.digest(request)
        return self.grant

    def compare_and_start(self, grant, request):
        assert grant == self.grant and self.seal == p.digest(request)
        route = request["route"]
        self.calls.append(route["provider"])
        return json.dumps(dict(ok=True, result=dict(dispatchId="ctx_fake", state="ready",
                                                    taskId=self.job["task"], launch={"effective": {
                                                        "agent": p.AGENTS[route["provider"]],
                                                        "model": route["model"]}}))).encode()


def save(path, value):
    path.write_text(json.dumps(value))
    path.chmod(0o600)


def route(provider, model):
    return dict(provider=provider, model=model, account_alias=ALIASES[provider])


def use(pilot, tmp_path, *routes):
    pilot.job["routes"] = list(routes)
    save(tmp_path / "enabled.json", pilot.job)


@pytest.fixture
def pilot(tmp_path):
    tmp_path.chmod(0o700)
    job = dict(bot="Ghabs", task="task_fake", run="run_fake",
               project="router", item=None, worktree="identity:wt2:local:fake", permissions_sha256=p.digest(p.PERMISSIONS), spec_sha256="b"*64,
               expires=datetime.fromtimestamp(NOW + 90, timezone.utc).isoformat(),
               server=dict(name=p.SERVER, id="00000000-pilot"),
               routes=[dict(provider=p.CODEX, model="primary", account_alias="first")])
    job["from"] = "orca_session_id:fake"
    save(tmp_path / "enabled.json", job)
    dates = dict(date=stamp(-60), expires=stamp(3600))
    save(tmp_path / "confirmations.json", {
        "pilot-server": dict(server_id=job["server"]["id"], settings=p.PERMISSIONS, **dates),
        **{provider: dict(account_alias=ALIASES[provider], confirmed=list(needed), **dates)
           for provider, needed in p.OWNER_CONFIRMS.items()}})
    return FakeHost(job)


def test_primary_and_duplicate(pilot, tmp_path):
    assert p.supervise(tmp_path, pilot, lambda: NOW) == p.CODEX
    with pytest.raises(FileExistsError):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert pilot.calls == [p.CODEX]


def test_race_starts_once(pilot, tmp_path):
    def attempt(_):
        try:
            return p.supervise(tmp_path, pilot, lambda: NOW)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(attempt, range(4))).count(p.CODEX) == 1
    assert pilot.calls == [p.CODEX]


@pytest.mark.parametrize("change", ["account", "model", "unknown", "changed", "bot", "limited",
                                   "expired", "billing", "mode", "disabled", "conflict", "plan",
                                   "context", "bool", "permissions", "other_caller", "spend"])
def test_block(pilot, tmp_path, change):
    if change == "account":
        pilot.login["email"] = "other"
    elif change == "model":
        pilot.model = "other"
    elif change == "unknown":
        pilot.reply["ordinaryUsageAllowed"] = None
    elif change == "changed":
        pilot.job["spec_sha256"] = "d"*64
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


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("place", [lambda codex, other: [other], lambda codex, other: [codex, other],
                                   lambda codex, other: [other, codex]])
@pytest.mark.parametrize("provider", ["github-copilot", "gemini", "opencode"])
def test_other_providers_are_always_refused(pilot, tmp_path, provider, place, limited):
    if limited:
        pilot.limit()
    other = dict(provider=provider, model="backup", account_alias="second")
    use(pilot, tmp_path, *place(pilot.job["routes"][0], other))
    with pytest.raises(ValueError):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert not pilot.calls and provider not in p.PILOT_PROVIDERS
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


@pytest.mark.parametrize("value", [MISSING, {}, dict(unit="usd", limit="0", used="0"), dict(limit="unlimited")])
def test_codex_individual_limit_blocks(pilot, tmp_path, value):
    blocked(pilot, tmp_path, pilot.limits, "individualLimit", value)


@pytest.mark.parametrize("field,value", [
    ("type", "apiKey"), ("type", "amazonBedrock"), ("type", MISSING), ("email", None), ("email", "other"),
    ("planType", "pro"), ("planType", MISSING)])
def test_codex_login_blocks(pilot, tmp_path, field, value):
    blocked(pilot, tmp_path, pilot.login, field, value)


def test_codex_login_must_not_change_during_the_read(pilot, tmp_path):
    read = pilot.read

    def switch(method, params):
        if method == "model/list":
            pilot.login["workspaceName"] = "other"
        return read(method, params)
    pilot.read = switch
    blocked(pilot, tmp_path, {}, "unused", None)


def test_codex_usage_without_account_blocks(pilot, tmp_path):
    blocked(pilot, tmp_path, pilot.reply, "accountId", None)


def test_codex_second_bucket_blocks(pilot, tmp_path):
    blocked(pilot, tmp_path, pilot.reply, "rateLimitsByLimitId",
            {"codex": pilot.limits, "other": pilot.limits})


def test_codex_single_bucket_is_accepted(pilot, tmp_path):
    pilot.reply["rateLimitsByLimitId"] = {"codex": pilot.limits}
    assert p.supervise(tmp_path, pilot, lambda: NOW) == p.CODEX


GOOGLE = route(p.ANTIGRAVITY, "google-model")
CLAUDE = route(p.CLAUDE, "claude-model")


def test_claude_is_used_only_when_codex_is_out(pilot, tmp_path):
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    pilot.limit()
    assert p.supervise(tmp_path, pilot, lambda: NOW) == p.CLAUDE
    assert pilot.calls == [p.CLAUDE]


def test_doubt_does_not_move_to_the_next_provider(pilot, tmp_path):
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    blocked(pilot, tmp_path, pilot.limits["credits"], "hasCredits", True)


def test_all_providers_out(pilot, tmp_path):
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    pilot.limit()
    blocked(pilot, tmp_path, pilot.claude.limits["five_hour"], "utilization", 100)


@pytest.mark.parametrize("path,value", [
    ("account.email", "other"), ("account.email", MISSING), ("account.apiProvider", "bedrock"),
    ("account.apiProvider", MISSING), ("account.apiKeySource", "ANTHROPIC_API_KEY"),
    ("row.resolvedModel", "other"), ("report.subscription_type", None), ("report.subscription_type", "team"),
    ("report.rate_limits_available", False), ("report.rate_limits", None),
    ("limits.extra_usage", None), ("limits.extra_usage", MISSING), ("limits.extra_usage", dict(is_enabled=True)),
    ("limits.extra_usage", dict(is_enabled=None)), ("limits.five_hour", None), ("limits.seven_day", MISSING),
    ("limits.five_hour", dict(utilization=None, resets_at=stamp(90))),
    ("limits.five_hour", dict(utilization=1, resets_at=None)),
    ("limits.five_hour", dict(utilization=1, resets_at=stamp(-1))),
    ("limits.five_hour", dict(utilization=100, resets_at=stamp(90))),
    ("limits.seven_day_opus", dict(utilization=100, resets_at=stamp(90))),
    ("limits.model_scoped", MISSING), ("limits.model_scoped", None),
    ("limits.model_scoped", [dict(display_name="Other", utilization=1, resets_at=stamp(90))]),
    ("limits.new_window", dict(utilization=100, resets_at=stamp(90))), ("limits.new_window", "full"),
    ("limits.new_window", dict(utilization=None))])
def test_claude_blocks(pilot, tmp_path, path, value):
    pilot.limit()
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    part, field = path.split(".")
    blocked(pilot, tmp_path, getattr(pilot.claude, part), field, value)


def test_claude_unknown_full_window_is_doubt_not_exhaustion(pilot):
    limits = pilot.claude.limits
    limits["new_window"] = dict(utilization=99)
    assert pilot.usage(CLAUDE)["status"] == "included"
    limits["five_hour"]["utilization"] = 100
    assert pilot.usage(CLAUDE)["status"] == "limited"
    limits["new_window"] = dict(utilization=100)
    assert pilot.usage(CLAUDE)["status"] == "stopped"


@pytest.mark.parametrize("change", [
    dict(status="included", reason="window_full"), dict(status="free"), dict(status=["included"]), dict(reason="other"),
    dict(time=NOW - 60), dict(time=NOW + 1), dict(time=True), dict(time=float("nan")), dict(time="now"),
    dict(provider=p.CLAUDE), dict(account_alias="other"), dict(email="fixture"), None])
def test_a_reading_with_anything_unexpected_stops_and_is_not_logged(pilot, tmp_path, change):
    good = pilot.usage(pilot.job["routes"][0])
    pilot.usage = lambda route: None if change is None else {**good, **change}
    blocked(pilot, tmp_path, {}, "unused", None)
    assert [json.loads(line) for line in (tmp_path / "pilot.log").read_text().splitlines()] == [
        dict(provider=p.CODEX, account_alias="first", status="stopped", reason="reader_failed", time=NOW)]


def test_log_has_only_the_allowed_fields(pilot, tmp_path):
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    pilot.limit()
    p.supervise(tmp_path, pilot, lambda: NOW)
    log = tmp_path / "pilot.log"
    assert log.stat().st_mode & 0o777 == 0o600 and "fixture" not in log.read_text()
    assert [json.loads(line) for line in log.read_text().splitlines()] == [
        dict(provider=p.CODEX, account_alias="first", status="limited", reason="window_full", time=NOW),
        dict(provider=p.ANTIGRAVITY, account_alias="second", status="limited", reason="window_full", time=NOW),
        dict(provider=p.CLAUDE, account_alias="claude", status="included", reason="ok", time=NOW)]


@pytest.mark.parametrize("change", [dict(state="pending"), dict(state="dispatched"), dict(dispatched=True),
                                    dict(dispatched=None)])
def test_only_a_ready_task_without_a_dispatch_starts(pilot, tmp_path, change):
    current = pilot.snapshot()
    pilot.snapshot = lambda: {**current, **change}
    blocked(pilot, tmp_path, {}, "unused", None)


@pytest.mark.parametrize("provider", [p.CODEX, p.CLAUDE])
@pytest.mark.parametrize("field,value", [
    ("confirmed", []), ("confirmed", ["other"]), ("account_alias", "other"), ("date", MISSING),
    ("date", stamp(60)), ("expires", stamp(0)), ("expires", stamp(8 * 86400)), ("expires", MISSING)])
def test_owner_confirmation_blocks(pilot, tmp_path, provider, field, value):
    if provider == p.CLAUDE:
        pilot.limit()
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    path = tmp_path / "confirmations.json"
    entries = json.loads(path.read_text())
    if value is MISSING:
        del entries[provider][field]
    else:
        entries[provider][field] = value
    save(path, entries)
    blocked(pilot, tmp_path, {}, "unused", None)


@pytest.mark.parametrize("field,value", [
    ("server_id", "00000000-other"), ("settings", MISSING), ("settings", {}), ("expires", stamp(0)),
    ("date", stamp(60)), ("expires", stamp(8 * 86400)), (None, None),
    *[("settings", {**p.PERMISSIONS, key: value}) for key, value in [
        ("agentPermissionDefault", "full-access"), ("agentPermissionOverrides", dict(codex="full-access")),
        ("nativeChatPermissionMode", "full-access"), ("nativeChatResumeWorkOnRestart", True),
        ("nativeChatAutoContinueAfterUsageLimit", True), ("automaticAccountSwitching", True)]]])
def test_server_settings_confirmation_blocks(pilot, tmp_path, field, value):
    path = tmp_path / "confirmations.json"
    entries = json.loads(path.read_text())
    if field is None:
        del entries["pilot-server"]
    elif value is MISSING:
        del entries["pilot-server"][field]
    else:
        entries["pilot-server"][field] = value
    save(path, entries)
    blocked(pilot, tmp_path, {}, "unused", None)


def test_only_the_restricted_permissions_can_be_approved(pilot, tmp_path):
    loose = {**p.PERMISSIONS, "agentPermissionDefault": "full-access"}
    pilot.job["permissions_sha256"] = p.digest(loose)
    save(tmp_path / "enabled.json", pilot.job)
    entries = json.loads((tmp_path / "confirmations.json").read_text())
    entries["pilot-server"]["settings"] = loose
    save(tmp_path / "confirmations.json", entries)
    blocked(pilot, tmp_path, {}, "unused", None)


def test_revision_is_not_part_of_the_approval(pilot, tmp_path):
    blocked_job = dict(pilot.job, revision=1)
    pilot.job = blocked_job
    save(tmp_path / "enabled.json", blocked_job)
    blocked(pilot, tmp_path, {}, "unused", None)


def test_owner_confirmation_missing_or_withdrawn(pilot, tmp_path):
    path = tmp_path / "confirmations.json"

    def withdraw(*args):
        path.unlink()
        return b"fixture"
    pilot.authorize_included_only = withdraw
    for _ in range(2):
        with pytest.raises((FileNotFoundError, FileExistsError)):
            p.supervise(tmp_path, pilot, lambda: NOW)
    assert not pilot.calls


@pytest.mark.parametrize("server", [None, {}, dict(name="local", id="00000000-pilot"),
                                    dict(name=p.SERVER), dict(name=p.SERVER, id="local")])
def test_server_must_be_approved_by_name_and_id(pilot, tmp_path, server):
    pilot.job["server"] = server
    save(tmp_path / "enabled.json", pilot.job)
    blocked(pilot, tmp_path, {}, "unused", None)


def test_antigravity_before_claude(pilot, tmp_path):
    pilot.limit()
    pilot.google = "included"
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    assert p.supervise(tmp_path, pilot, lambda: NOW) == p.ANTIGRAVITY
    assert pilot.calls == [p.ANTIGRAVITY]


@pytest.mark.parametrize("bad", [
    dict(paid_usage=True), dict(api_billing=True), dict(subscription_only=1), dict(switching=True),
    dict(time=NOW - 60), dict(time=NOW + 1), dict(source="statusline"), dict(account_type="workspace"),
    dict(route=CLAUDE), dict(account_verified=False), dict(task_eligible=None), dict(model_verified=False)])
def test_bad_proof_on_second_read_blocks_even_exhausted_google(pilot, tmp_path, bad):
    pilot.limit()
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    original = pilot.subscription

    def change(route):
        proof = original(route)
        if hasattr(pilot, "seal") and route == GOOGLE:
            proof.update(bad)
        return proof

    pilot.subscription = change
    blocked(pilot, tmp_path, {}, "unused", None)


def test_primary_reset_cancels_authorized_fallback(pilot, tmp_path):
    pilot.limit()
    use(pilot, tmp_path, pilot.job["routes"][0], GOOGLE, CLAUDE)
    authorize = pilot.authorize_included_only

    def reset(request):
        pilot.reply.update(ordinaryUsageAllowed=True)
        pilot.limits.update(rateLimitReachedType=None)
        pilot.limits["primary"]["usedPercent"] = 0
        return authorize(request)

    pilot.authorize_included_only = reset
    blocked(pilot, tmp_path, {}, "unused", None)


@pytest.mark.parametrize("field,value", [
    ("worktree", "identity:fake"), ("worktree", "identity:wt2:host:instance:extra"),
    ("worktree", "identity:wt2::instance"), ("item", 7), ("item", True), ("project", ""),
    ("routes", [CLAUDE]), ("routes", [GOOGLE, CLAUDE])])
def test_invalid_scope(pilot, tmp_path, field, value):
    pilot.job[field] = value
    save(tmp_path / "enabled.json", pilot.job)
    blocked(pilot, tmp_path, {}, "unused", None)


@pytest.mark.parametrize("same_project", [True, False])
def test_unsettled_claim_spans_tasks_and_placements(pilot, tmp_path, same_project):
    assert p.supervise(tmp_path, pilot, lambda: NOW) == p.CODEX
    pilot.job.update(task="task_next", item=8, server=dict(name=p.SERVER, id="local"))
    path = tmp_path / "confirmations.json"
    entries = json.loads(path.read_text())
    entries["pilot-server"]["server_id"] = "local"
    if same_project:
        pilot.job["routes"][0]["account_alias"] = "other"
        entries[p.CODEX]["account_alias"] = "other"
    else:
        pilot.job["project"] = "other"
    save(path, entries)
    save(tmp_path / "enabled.json", pilot.job)
    with pytest.raises(FileExistsError):
        p.supervise(tmp_path, pilot, lambda: NOW)
    assert pilot.calls == [p.CODEX]


def test_pilot_waits_for_the_shared_lock(pilot, tmp_path):
    held = os.open(tmp_path, os.O_DIRECTORY)
    fcntl.flock(held, fcntl.LOCK_EX)
    attempt = Thread(target=p.supervise, args=(tmp_path, pilot, lambda: NOW))
    attempt.start()
    attempt.join(0.3)
    assert attempt.is_alive() and not pilot.calls and not list(tmp_path.glob("*.reserved"))
    os.close(held)
    attempt.join(10)
    assert pilot.calls == [p.CODEX]


@pytest.mark.parametrize("change", ["removed", "altered"])
def test_approval_withdrawn_while_reserving_stops_the_start(pilot, tmp_path, monkeypatch, change):
    original = p.reserve

    def withdraw(*args):
        original(*args)
        if change == "removed":
            (tmp_path / "enabled.json").unlink(missing_ok=True)
        else:
            save(tmp_path / "enabled.json", dict(pilot.job, spec_sha256="c" * 64))

    monkeypatch.setattr(p, "reserve", withdraw)
    with pytest.raises((ValueError, FileNotFoundError)):
        p.supervise(tmp_path, pilot, lambda: NOW)
    # The attempt stays consumed: a person must look at it before anything starts again.
    assert not pilot.calls and list(tmp_path.glob("*.reserved"))
