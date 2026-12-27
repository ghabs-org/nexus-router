"""The usage reader runs fake codex and claude programs. No real program or account is used."""
import json
import os
import pwd
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src import ghabs_pilot_usage as u

EMAIL, ACCOUNT, SECRET = "owner@example.test", "account-private", "sk-private-value"
PRIVATE = (EMAIL, ACCOUNT, SECRET, "12.34")
SOURCE = Path(u.__file__)

# Both fakes log their start and every line they receive, then answer from a script.
FAKE = """#!{python}
import json, os, sys, time
home = os.environ["HOME"]
def log(value):
    with open(home + "/log", "a") as stream:
        stream.write(json.dumps(value) + "\\n")
log(dict(args=sys.argv[1:], env=sorted(os.environ), cwd=os.getcwd(), files=os.listdir()))
script = json.load(open(home + "/script.json"))
print("{secret} {email}", file=sys.stderr, flush=True)
for line in sys.stdin:
    message = json.loads(line)
    log(message)
    name = message.get("method") or message["request"]["subtype"]
    if name == "initialized":
        continue
    step = script.get(name, dict())
    for text in step.get("before", []):
        print(text, flush=True)
    time.sleep(step.get("sleep", 0))
    if step.get("flood"):
        try:
            while True:
                sys.stdout.write("x" * 65536)
        except BrokenPipeError:
            os._exit(1)
    if step.get("exit"):
        print("{secret}", file=sys.stderr)
        raise SystemExit(3)
    if "id" in message:
        reply = dict(id=message["id"], result=step.get("reply"))
    else:
        reply = dict(type="control_response", response=dict(
            subtype="success", request_id=message["request_id"], response=step.get("reply")))
    print(step.get("raw") or json.dumps(dict(reply, **step.get("extra", dict()))), flush=True)
"""


class Place:
    def __init__(self, home, provider):
        self.home, self.provider = home, provider
        later = int(time.time()) + 3600
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(later))
        self.limits = dict(planType="plus", spendControlReached=False, limitId="codex", rateLimitReachedType=None,
                           credits=dict(hasCredits=False, unlimited=False, balance=None), individualLimit=None,
                           primary=dict(usedPercent=1, resetsAt=later), secondary=dict(usedPercent=2, resetsAt=later))
        self.login = dict(type="chatgpt", email=EMAIL, planType="plus")
        self.windows = dict(five_hour=dict(utilization=1, resets_at=stamp),
                            seven_day=dict(utilization=2, resets_at=stamp),
                            model_scoped=[], extra_usage=dict(is_enabled=False))
        self.session = dict(models=[dict(value="model")], account=dict(email=EMAIL, apiProvider="firstParty"))
        self.script = {
            "initialize": dict(reply=dict(codexHome=str(home / ".codex")) if provider == u.CODEX else self.session),
            "account/read": dict(reply=dict(account=self.login)),
            "account/rateLimits/read": dict(reply=dict(accountId=ACCOUNT, ordinaryUsageAllowed=True,
                                                       rateLimits=self.limits)),
            "model/list": dict(reply=dict(nextCursor=None, data=[dict(id="model", model="model", hidden=False)])),
            "get_usage": dict(reply=dict(subscription_type="max", rate_limits_available=True,
                                         rate_limits=self.windows))}

    def run(self, capfd, caplog):
        """Run the reader and check that nothing private leaves it in any case."""
        (self.home / "script.json").write_text(json.dumps(self.script))
        os.environ.pop("PYTEST_CURRENT_TEST", None)  # pytest's own variable is not allowed either
        assert u.main([self.provider, "first", "model"]) == 0
        out, err = capfd.readouterr()
        assert not err and not caplog.text and out.count("\n") == 1
        assert not any(value in out for value in PRIVATE)
        value = json.loads(out)
        assert list(value) == ["provider", "account_alias", "status", "reason", "time"]
        assert (value["provider"], value["account_alias"]) == (self.provider, "first")
        assert value["reason"] in u.REASONS[value["status"]] and 0 <= time.time() - value["time"] < 30
        return value["status"], value["reason"]

    def log(self):
        path = self.home / "log"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def place(tmp_path_factory, monkeypatch, provider):
    root = tmp_path_factory.mktemp("pilot")
    home = root / "home"
    (home / ".codex").mkdir(parents=True)
    home.chmod(0o700)
    program = root / "program"
    program.write_text(FAKE.format(python=sys.executable, secret=SECRET, email=EMAIL))
    program.chmod(0o700)
    (home / ".codex/config.toml").write_text(
        'forced_login_method = "chatgpt"\nsandbox_mode = "read-only"\napproval_policy = "on-request"\n')
    # A sign-in file that must never be opened; opening it would fail, and the read with it.
    (home / ".codex/auth.json").write_text(SECRET)
    (home / ".codex/auth.json").chmod(0)
    accounts = root / "accounts.json"
    accounts.write_text(json.dumps({provider: dict(account_alias="first", email=EMAIL)}))
    accounts.chmod(0o640)
    user = pwd.getpwuid(os.getuid())
    fake_user = pwd.struct_passwd((u.PILOT_USER, "x", user.pw_uid, user.pw_gid, "", str(home), "/usr/sbin/nologin"))
    monkeypatch.setattr(u.pwd, "getpwall", lambda: [fake_user])
    monkeypatch.setattr(u.os, "getgroups", lambda: [os.getgid()])
    monkeypatch.setattr(u, "PILOT_HOME", str(home))
    monkeypatch.setattr(u, "REAL_HOME", str(root / "closed"))
    monkeypatch.setattr(u, "ACCOUNTS", str(accounts))
    monkeypatch.setattr(u, "ACCOUNTS_OWNER", os.getuid())
    monkeypatch.setattr(u, "SYSTEM_CONFIG", (str(root / "system"),))
    monkeypatch.setattr(u, "PROGRAMS", {provider: str(program)})
    for key in list(os.environ):
        monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    return Place(home, provider)


@pytest.fixture
def codex(tmp_path_factory, monkeypatch):
    return place(tmp_path_factory, monkeypatch, u.CODEX)


@pytest.fixture
def claude(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(u, "CLAUDE_START_SHOWN_FREE", True)
    return place(tmp_path_factory, monkeypatch, u.CLAUDE)


def test_codex_read(codex, capfd, caplog):
    assert codex.run(capfd, caplog) == ("included", "ok")
    start, *messages = codex.log()
    assert start["args"][:-1] == ["app-server", "--forced-login-method", "chatgpt", "--log-dir"]
    assert set(start["env"]) == {"HOME", "LANG", "PATH"} and start["files"] == []
    assert not os.path.exists(start["cwd"]) and not os.path.exists(start["args"][-1])
    assert [message["method"] for message in messages] == [
        "initialize", "initialized", "account/read", "account/rateLimits/read", "model/list", "account/read"]
    assert not messages[2]["params"]["refreshToken"]


def test_codex_window_full(codex, capfd, caplog):
    codex.limits["primary"]["usedPercent"] = 100
    codex.limits["rateLimitReachedType"] = "rate_limit_reached"
    codex.script["account/rateLimits/read"]["reply"]["ordinaryUsageAllowed"] = False
    assert codex.run(capfd, caplog) == ("limited", "window_full")


def test_claude_read(claude, capfd, caplog):
    claude.script["initialize"]["before"] = [json.dumps(dict(type="system", subtype="init"))]
    assert claude.run(capfd, caplog) == ("included", "ok")
    start, *messages = claude.log()
    assert set(start["env"]) == {"HOME", "LANG", "PATH"} and start["files"] == []
    assert start["args"][-5:] == ["--setting-sources", "", "--strict-mcp-config", "--tools", ""]
    assert [(m["type"], m["request"]) for m in messages] == [
        ("control_request", dict(subtype="initialize")),
        ("control_request", dict(subtype="get_usage", skip_behaviors=True))]


def test_claude_is_switched_off():
    assert u.CLAUDE_START_SHOWN_FREE is False


def test_claude_does_not_start_while_switched_off(claude, capfd, caplog, monkeypatch):
    monkeypatch.setattr(u, "CLAUDE_START_SHOWN_FREE", False)
    assert claude.run(capfd, caplog) == ("stopped", "switched_off") and not claude.log()


@pytest.mark.parametrize("change,reason", [
    (lambda c: c.login.update(email="other@example.test"), "wrong_account"),
    (lambda c: c.login.update(email=None), "wrong_account"),
    (lambda c: c.login.update(type="apiKey"), "wrong_account"),
    (lambda c: c.script["account/read"]["reply"].update(account=None), "wrong_account"),
    (lambda c: c.login.update(planType="pro"), "wrong_account"),
    (lambda c: c.limits.update(credits=dict(hasCredits=True, unlimited=False, balance="12.34")), "paid_use_possible"),
    (lambda c: c.limits.update(individualLimit=dict(limit="12.34", used="0")), "paid_use_possible"),
    (lambda c: c.limits["primary"].update(resetsAt=int(time.time()) + 30), "unclear_evidence"),
    (lambda c: c.limits.pop("individualLimit"), "unclear_evidence"),
    (lambda c: c.script["model/list"]["reply"].update(data=[]), "model_unavailable"),
    (lambda c: c.script["model/list"]["reply"].update(nextCursor="more"), "model_unavailable"),
    (lambda c: c.script["initialize"]["reply"].update(codexHome="/home/ubuntu/.codex"), "unsafe_environment")])
def test_codex_reply_stops(codex, capfd, caplog, change, reason):
    change(codex)
    assert codex.run(capfd, caplog) == ("stopped", reason)


@pytest.mark.parametrize("change,reason", [
    (lambda c: c.session["account"].update(email="other@example.test"), "wrong_account"),
    (lambda c: c.session["account"].update(apiKeySource="ANTHROPIC_API_KEY"), "wrong_account"),
    (lambda c: c.windows.update(extra_usage=dict(is_enabled=True, used_credits=12.34)), "paid_use_possible"),
    (lambda c: c.windows.pop("model_scoped"), "age_unproven"),
    (lambda c: c.windows.update(model_scoped=[dict(display_name="Other", utilization=1)]), "age_unproven"),
    (lambda c: c.windows.update(new_window=dict(utilization=100)), "unclear_evidence")])
def test_claude_reply_stops(claude, capfd, caplog, change, reason):
    change(claude)
    assert claude.run(capfd, caplog) == ("stopped", reason)


BROKEN = [
    (dict(raw=SECRET), "protocol_error"), (dict(raw="[]"), "protocol_error"), (dict(raw="[" * 100000), "protocol_error"),
    (dict(raw='{"id": 1, "id": 2}'), "protocol_error"), (dict(exit=True), "program_failed"),
    (dict(flood=True), "too_much_output"), (dict(sleep=30), "timeout")]


@pytest.mark.parametrize("provider,step", [("codex", "account/rateLimits/read"), ("claude", "get_usage")])
@pytest.mark.parametrize("broken,reason", BROKEN)
def test_broken_program_stops(request, capfd, caplog, monkeypatch, provider, step, broken, reason):
    fake = request.getfixturevalue(provider)
    if reason == "timeout":
        monkeypatch.setattr(u.Program.__init__, "__defaults__", (1.5, u.BYTES))
    fake.script[step].update(broken)
    started = time.monotonic()
    assert fake.run(capfd, caplog) == ("stopped", reason)
    assert time.monotonic() - started < 15
    # The child is gone, also when it was slow or still writing.
    assert not any(str(fake.home.parent / "program").encode() in read(path) for path in Path("/proc").glob("[0-9]*/cmdline"))


def read(path):
    try:
        return path.read_bytes()
    except OSError:
        return b""


@pytest.mark.parametrize("extra", [
    dict(error=dict(message=SECRET)), dict(id=99), dict(result=None)])
def test_codex_wrong_answer_stops(codex, capfd, caplog, extra):
    codex.script["account/read"]["extra"] = extra
    assert codex.run(capfd, caplog) == ("stopped", "protocol_error")


@pytest.mark.parametrize("message,reason", [
    (dict(method="account/updated", params=dict(note=SECRET)), "ok"),
    (dict(id=7, method="item/commandExecution/requestApproval"), "unexpected_method"),
    (dict(id=7, method="account/chatgptAuthTokens/refresh"), "unexpected_method"),
    (dict(method="turn/started"), "unexpected_method"), (dict(method="thread/started"), "unexpected_method"),
    (dict(method=None), "unexpected_method")])
def test_codex_extra_methods(codex, capfd, caplog, message, reason):
    codex.script["account/read"]["before"] = [json.dumps(message)]
    assert codex.run(capfd, caplog)[1] == reason
    if reason != "ok":
        assert [m.get("method") for m in codex.log()][-1] == "account/read"


@pytest.mark.parametrize("kind", ["assistant", "user", "result", "stream_event", "control_request", None])
def test_claude_extra_messages(claude, capfd, caplog, kind):
    claude.script["get_usage"]["before"] = [json.dumps(dict(type=kind, text=SECRET))]
    assert claude.run(capfd, caplog) == ("stopped", "unexpected_method")


def test_only_the_allowed_methods_can_be_sent():
    class Recorder:
        sent = []

        def send(self, message):
            self.sent.append(message)

        def receive(self):
            return dict(id=1, result=dict(codexHome="/x/.codex"))
    ask = u.codex_channel(Recorder(), "/x")
    for method in ("thread/start", "turn/start", "account/login/start", "account/logout", "config/value/write",
                   "account/rateLimitResetCredit/consume", "account/usage/read"):
        with pytest.raises(u.Stop):
            ask(method, {})
    with pytest.raises(u.Stop):
        u.claude_channel(Recorder())("set_model", {})
    assert [message["method"] for message in Recorder.sent] == ["initialize", "initialized"]


@pytest.mark.parametrize("key", ["OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL",
                                 "AWS_PROFILE", "GOOGLE_APPLICATION_CREDENTIALS", "CODEX_HOME", "HTTPS_PROXY", "OTHER"])
def test_unsafe_environment(codex, capfd, caplog, monkeypatch, key):
    monkeypatch.setenv(key, SECRET)
    assert codex.run(capfd, caplog) == ("stopped", "unsafe_environment") and not codex.log()


def test_other_user_home_or_group(codex, capfd, caplog, monkeypatch, tmp_path):
    def refused(reason="not_pilot_user"):
        assert codex.run(capfd, caplog) == ("stopped", reason) and not codex.log()
    with monkeypatch.context() as change:
        change.setattr(u.pwd, "getpwall", list)
        refused()
    with monkeypatch.context() as change:
        change.setattr(u.os, "getuid", lambda: 0)
        refused()
    with monkeypatch.context() as change:
        change.setattr(u.os, "getgroups", lambda: [os.getgid(), 988])
        refused()
    with monkeypatch.context() as change:
        change.setenv("HOME", str(tmp_path))
        refused()
    with monkeypatch.context() as change:
        change.setattr(u, "REAL_HOME", str(tmp_path))
        refused("real_home_open")
    codex.home.chmod(0o750)
    refused()


@pytest.mark.parametrize("text", [
    "", "not toml", 'sandbox_mode = "read-only"', *['forced_login_method = "chatgpt"\nsandbox_mode = "read-only"\n'
    'approval_policy = "on-request"\n' + extra for extra in (
        'openai_base_url = "https://example.test"', 'chatgpt_base_url = "https://example.test"',
        'model_provider = "other"', '[model_providers.other]\nname = "other"',
        '[profiles.x]\nmodel_provider = "other"', '[[list]]\nenv_key = "OPENAI_API_KEY"')],
    'forced_login_method = "api"\nsandbox_mode = "read-only"\napproval_policy = "on-request"',
    'forced_login_method = "chatgpt"\nsandbox_mode = "danger-full-access"\napproval_policy = "on-request"'])
def test_unsafe_codex_config(codex, capfd, caplog, text):
    (codex.home / ".codex/config.toml").write_text(text)
    assert codex.run(capfd, caplog) == ("stopped", "unsafe_config") and not codex.log()


def test_other_config_sources(codex, capfd, caplog, monkeypatch, tmp_path):
    with monkeypatch.context() as change:
        change.setattr(u, "SYSTEM_CONFIG", (str(tmp_path),))
        assert codex.run(capfd, caplog) == ("stopped", "unsafe_config")
    (codex.home / ".codex/.env").write_text("OPENAI_BASE_URL=" + SECRET)
    assert codex.run(capfd, caplog) == ("stopped", "unsafe_config") and not codex.log()


@pytest.mark.parametrize("change", ["missing", "readable", "writable", "owner", "link", "alias", "empty", "broken"])
def test_expected_account_file(codex, capfd, caplog, monkeypatch, change):
    path = Path(u.ACCOUNTS)
    if change == "missing":
        path.unlink()
    elif change == "readable":
        path.chmod(0o644)
    elif change == "writable":
        path.chmod(0o660)
    elif change == "owner":
        monkeypatch.setattr(u, "ACCOUNTS_OWNER", os.getuid() + 1)
    elif change == "link":
        path.rename(path.with_name("real"))
        path.symlink_to(path.with_name("real"))
    elif change == "alias":
        path.write_text(json.dumps({u.CODEX: dict(account_alias="second", email=EMAIL)}))
    elif change == "empty":
        path.write_text(json.dumps({u.CODEX: dict(account_alias="first", email="")}))
    else:
        path.write_text(EMAIL)
    assert codex.run(capfd, caplog) == ("stopped", "no_expected_account") and not codex.log()


@pytest.mark.parametrize("args", [[], ["github-copilot", "first", "model"], [u.CODEX, EMAIL, "model"],
                                  [u.CODEX, "first", "--help"], [u.CODEX, "first", "model", "more"]])
def test_other_arguments_are_refused_silently(args, capfd):
    assert u.main(args) == 2 and capfd.readouterr() == ("", "")


def test_the_copied_file_runs_alone_and_refuses_this_user(tmp_path):
    copy = tmp_path / "reader.py"
    copy.write_bytes(SOURCE.read_bytes())
    reply = subprocess.run([sys.executable, "-I", str(copy), u.CODEX, "first", "model"], cwd="/", capture_output=True,
                           env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, timeout=30)
    value = json.loads(reply.stdout)
    assert (value["status"], value["reason"], reply.stderr) == ("stopped", "not_pilot_user", b"")


def test_unknown_reason_never_leaves_the_process():
    def work(started):
        raise u.Stop(SECRET)
    assert u.reading(u.CODEX, "first", work, lambda: 1)["reason"] == "unclear_evidence"
