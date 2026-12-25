"""Read one subscription's allowance as the pilot user and print one line without private data.

This file is copied to /opt/ghabs-pilot and run there on its own, so it uses only the standard
library. The supervisor starts it; a worker never does. It never opens a credential file: the
provider's own program signs its requests. Nobody has run it against a real program or account.
"""
from datetime import datetime, timezone
import json
import math
import os
import pwd
import re
import select
import signal
import stat
import subprocess
import sys
import tempfile
import time
import tomllib

CODEX, CLAUDE = "openai-codex", "anthropic"
PILOT_USER, PILOT_HOME, REAL_HOME = "ghabs-pilot", "/var/lib/ghabs-pilot", "/home/ubuntu"
PROGRAMS = {CODEX: "/opt/ghabs-pilot/codex/bin/codex", CLAUDE: "/opt/ghabs-pilot/claude"}
# Written by the owner as root; the pilot user may only read it.
ACCOUNTS, ACCOUNTS_OWNER = "/etc/ghabs-pilot/accounts.json", 0
SYSTEM_CONFIG = ("/etc/codex", "/etc/claude-code")
# Off until someone has shown that starting Claude Code makes no model request.
CLAUDE_START_SHOWN_FREE = False

SECONDS, BYTES = 20, 1048576
VALID_SECONDS = 60
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}")
CODEX_METHODS = ("initialize", "account/read", "account/rateLimits/read", "model/list")
CLAUDE_REQUESTS = ("initialize", "get_usage")
CLAUDE_SCOPED = ("seven_day_oauth_apps", "seven_day_opus", "seven_day_sonnet")
# Settings that could send requests to another address or pay with a key.
UNSAFE_KEY = re.compile("base_url|model_provider|api_key|env_key|bearer_token")
REASONS = {
    "included": ("ok",),
    "limited": ("window_full",),
    "stopped": ("unclear_evidence", "unsafe_environment", "not_pilot_user", "real_home_open", "unsafe_config",
                "no_expected_account", "switched_off", "timeout", "too_much_output", "protocol_error",
                "unexpected_method", "program_failed", "wrong_account", "paid_use_possible", "age_unproven",
                "model_unavailable", "reader_failed"),
}


class Stop(ValueError):
    """Carries a fixed reason code and never provider data."""


def need(condition, reason="unclear_evidence"):
    if not condition:
        raise Stop(reason)


def unique(pairs):
    need(len(dict(pairs)) == len(pairs), "protocol_error")
    return dict(pairs)


def moment(value):
    stamp = datetime.fromisoformat(value)
    need(stamp.tzinfo is not None)
    return stamp.astimezone(timezone.utc).timestamp()


def percent(value):
    need(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100)
    return value


class Program:
    """One child process with a total time and output limit. Its stderr is discarded."""

    def __init__(self, argv, env, cwd, seconds=SECONDS, limit=BYTES):
        self.deadline, self.left, self.buffer = time.monotonic() + seconds, limit, b""
        try:
            self.child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, env=env, cwd=cwd, start_new_session=True)
        except OSError:
            self.child = None
        need(self.child, "program_failed")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.child.returncode is None:
            try:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait()
            except PermissionError:
                pass  # sudo runs as root; the usage reader behind it ends at its own time limit.
        self.child.stdout.close()
        try:
            self.child.stdin.close()
        except OSError:
            pass

    def chunk(self):
        wait = self.deadline - time.monotonic()
        need(wait > 0 and select.select([self.child.stdout], [], [], wait)[0], "timeout")
        data = os.read(self.child.stdout.fileno(), 65536)
        self.left -= len(data)
        need(self.left >= 0, "too_much_output")
        return data

    def send(self, message):
        try:
            self.child.stdin.write(json.dumps(message).encode() + b"\n")
            self.child.stdin.flush()
        except OSError:
            raise Stop("program_failed") from None

    def receive(self):
        while b"\n" not in self.buffer:
            data = self.chunk()
            need(data, "program_failed")
            self.buffer += data
        line, _, self.buffer = self.buffer.partition(b"\n")
        try:
            message = json.loads(line, object_pairs_hook=unique)
        except (ValueError, RecursionError):
            message = None
        need(isinstance(message, dict), "protocol_error")
        return message

    def output(self):
        """Everything the program prints, once it has ended without an error."""
        self.child.stdin.close()
        parts = []
        while data := self.chunk():
            parts.append(data)
        try:
            code = self.child.wait(max(0.1, self.deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            code = None
        need(code is not None, "timeout")
        need(code == 0, "program_failed")
        return b"".join(parts)


def codex_channel(program, home):
    """JSON-RPC over stdin and stdout. Only the four read methods can be sent."""
    count = 0

    def ask(method, params):
        nonlocal count
        need(method in CODEX_METHODS, "unexpected_method")
        count += 1
        program.send({"id": count, "method": method, "params": params})
        while True:
            message = program.receive()
            if "method" in message:
                # Plain notices are ignored. A request to us, or a sign of agent work, ends the read.
                need("id" not in message and isinstance(message["method"], str)
                     and not message["method"].startswith(("thread/", "turn/", "item/")), "unexpected_method")
                continue
            need(message.get("id") == count and isinstance(message.get("result"), dict)
                 and "error" not in message, "protocol_error")
            return message["result"]

    started = ask("initialize", {"clientInfo": {"name": "ghabs_pilot", "title": None, "version": "1"},
                                 "capabilities": None})
    need(started["codexHome"] == home + "/.codex", "unsafe_environment")
    # The protocol requires this notice after initialize. It asks for nothing.
    program.send({"method": "initialized"})
    return ask


def claude_channel(program):
    """Claude Code's control protocol. A user message is never sent."""
    count = 0

    def ask(subtype, params):
        nonlocal count
        need(subtype in CLAUDE_REQUESTS, "unexpected_method")
        count += 1
        program.send({"type": "control_request", "request_id": str(count),
                      "request": {"subtype": subtype, **params}})
        while True:
            message = program.receive()
            if message.get("type") == "system":
                continue
            need(message.get("type") == "control_response", "unexpected_method")
            reply = message["response"]
            need(reply.get("request_id") == str(count) and reply.get("subtype") == "success"
                 and isinstance(reply.get("response"), dict), "protocol_error")
            return reply["response"]

    return ask


def codex_usage(ask, email, model, started):
    account = ask("account/read", {"refreshToken": False})["account"]
    need(isinstance(account, dict) and account["type"] == "chatgpt" and account["email"] == email, "wrong_account")
    reply = ask("account/rateLimits/read", {"excludeResetCreditDetails": True})
    need(isinstance(reply["accountId"], str) and reply["accountId"].strip(), "wrong_account")
    limits = reply["rateLimits"]
    need(limits["planType"] in ("plus", "pro") and account["planType"] == limits["planType"], "wrong_account")
    need(limits["limitId"] == "codex" and not limits.get("normalModelSlug"))
    buckets = reply.get("rateLimitsByLimitId")
    need(buckets is None or buckets == {"codex": limits})
    allowed = reply["ordinaryUsageAllowed"]
    need(type(allowed) is bool and limits.get("spendControlReached") is False)
    # Null credits means unavailable, not zero.
    credits = limits["credits"]
    need(isinstance(credits, dict) and credits["hasCredits"] is False and credits["unlimited"] is False
         and (credits.get("balance") is None or float(credits["balance"]) == 0), "paid_use_possible")
    # A spending limit for this person or workspace means that paid use is set up.
    need(limits["individualLimit"] is None, "paid_use_possible")
    windows = [limits["primary"], limits["secondary"]]
    for window in windows:
        need(type(window["usedPercent"]) is int and 0 <= window["usedPercent"] <= 100)
        # No window may reset while this reading is still in use.
        need(type(window["resetsAt"]) is int and window["resetsAt"] >= started + VALID_SECONDS)
    # The app server always sends this key: null reports no limit type, absent is no evidence.
    reached = limits["rateLimitReachedType"]
    full = any(window["usedPercent"] == 100 for window in windows)
    need((allowed and reached is None and not full)
         or (not allowed and reached == "rate_limit_reached" and full))
    catalog = ask("model/list", {"includeHidden": False})
    need(catalog["nextCursor"] is None, "model_unavailable")
    matches = [row for row in catalog["data"] if row["id"] == model]
    need(len(matches) == 1 and matches[0]["hidden"] is False and matches[0]["model"] == model, "model_unavailable")
    need(ask("account/read", {"refreshToken": False})["account"] == account, "wrong_account")
    return "included" if allowed else "limited"


def claude_usage(ask, email, model, started):
    """Agent SDK 0.3.358 and CLI 2.1.358 document these replies."""
    session = ask("initialize", {})
    account = session["account"]
    need(account["email"] == email and account["apiProvider"] == "firstParty"
         and account.get("apiKeySource") in (None, "none"), "wrong_account")
    # Rows may be aliases; resolvedModel is the model they really run.
    need(any(model == row.get("resolvedModel", row["value"]) for row in session["models"]), "model_unavailable")
    # Without skip_behaviors it would read the local transcripts.
    reply = ask("get_usage", {"skip_behaviors": True})
    # subscription_type is null for API keys and other backends.
    need(reply["subscription_type"] in ("pro", "max") and reply["rate_limits_available"] is True, "wrong_account")
    limits = reply["rate_limits"]
    need(limits["extra_usage"]["is_enabled"] is False, "paid_use_possible")
    # The reply has no time stamp. The SDK types say model_scoped is absent in an answer from
    # cached data and is empty only when the usage endpoint itself answered. Nothing else is proof.
    need(limits.get("model_scoped") == [], "age_unproven")
    windows = [limits["five_hour"], limits["seven_day"]]
    for window in windows:
        need(moment(window["resets_at"]) >= started + VALID_SECONDS)
    # Which model a scoped window covers is not reported, so a full one counts for every model.
    scoped = [limits.get(key) for key in CLAUDE_SCOPED]
    used = [percent(window["utilization"]) for window in windows + [w for w in scoped if w is not None]]
    for key in limits.keys() - {"five_hour", "seven_day", "model_scoped", "extra_usage", *CLAUDE_SCOPED}:
        # A window this code does not know may be a paid one, so a full one is never "limited".
        need(limits[key] is None or percent(limits[key]["utilization"]) < 100)
    return "limited" if max(used) == 100 else "included"


def check_place():
    """Only the pilot user, with an empty environment and without the real home, may read usage."""
    need(set(os.environ) <= {"HOME", "PATH", "LANG"}, "unsafe_environment")
    user = next((entry for entry in pwd.getpwall() if entry.pw_name == PILOT_USER), None)
    need(user and user.pw_uid == os.getuid() == os.geteuid() != 0 and set(os.getgroups()) <= {os.getgid()}, "not_pilot_user")
    need(os.environ.get("HOME") == user.pw_dir == PILOT_HOME, "not_pilot_user")
    info = os.lstat(PILOT_HOME)
    need(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077, "not_pilot_user")
    need(not os.access(REAL_HOME, os.R_OK) and not os.access(REAL_HOME, os.X_OK), "real_home_open")
    need(not any(os.path.lexists(path) for path in SYSTEM_CONFIG), "unsafe_config")


def small_file(path):
    with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        need(stat.S_ISREG(info.st_mode) and info.st_size <= 65536)
        return info, stream.read(65537)


def expected_email(provider, alias):
    try:
        info, data = small_file(ACCOUNTS)
        need(info.st_uid == ACCOUNTS_OWNER and not info.st_mode & 0o027)
        entry = json.loads(data, object_pairs_hook=unique)[provider]
        need(set(entry) == {"account_alias", "email"} and entry["account_alias"] == alias)
        need(isinstance(entry["email"], str) and entry["email"].strip())
        return entry["email"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    raise Stop("no_expected_account")


def check_codex_config():
    """config.toml holds settings, not the sign-in. Codex also loads .env, so that may not exist."""
    folder = PILOT_HOME + "/.codex/"
    try:
        config = tomllib.loads(small_file(folder + "config.toml")[1].decode())
    except (OSError, ValueError):
        config = {}
    need(config.get("forced_login_method") == "chatgpt" and config.get("sandbox_mode") == "read-only"
         and config.get("approval_policy") == "on-request", "unsafe_config")
    parts = [config]
    while parts:
        part = parts.pop()
        if isinstance(part, dict):
            need(not any(UNSAFE_KEY.search(key) for key in part), "unsafe_config")
        parts += part.values() if isinstance(part, dict) else part if isinstance(part, list) else ()
    need(not os.path.lexists(folder + ".env"), "unsafe_config")


def read_usage(provider, alias, model, started):
    check_place()
    need(provider != CLAUDE or CLAUDE_START_SHOWN_FREE, "switched_off")
    email = expected_email(provider, alias)
    if provider == CODEX:
        check_codex_config()
    env = {"HOME": PILOT_HOME, "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    with tempfile.TemporaryDirectory(prefix="ghabs-usage-") as folder:
        work, logs = folder + "/work", folder + "/logs"
        os.mkdir(work)
        os.mkdir(logs)
        if provider == CODEX:
            argv = [PROGRAMS[CODEX], "app-server", "--forced-login-method", "chatgpt", "--log-dir", logs]
            with Program(argv, env, work) as program:
                return codex_usage(codex_channel(program, PILOT_HOME), email, model, started)
        argv = [PROGRAMS[CLAUDE], "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config", "--tools", ""]
        with Program(argv, env, work) as program:
            return claude_usage(claude_channel(program), email, model, started)


def reading(provider, alias, work, clock=time.time):
    """The only thing that leaves this process. Every failure becomes a fixed reason code."""
    started = clock()
    try:
        status = work(started)
        reason = REASONS[status][0]
    except Stop as stop:
        status, reason = "stopped", str(stop)
        reason = reason if reason in REASONS[status] else "unclear_evidence"
    except Exception:
        status, reason = "stopped", "unclear_evidence"
    return {"provider": provider, "account_alias": alias, "status": status, "reason": reason, "time": started}


def main(args):
    if len(args) != 3 or args[0] not in PROGRAMS or not all(NAME.fullmatch(arg) for arg in args[1:]):
        return 2
    provider, alias, model = args
    print(json.dumps(reading(provider, alias, lambda started: read_usage(provider, alias, model, started))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
