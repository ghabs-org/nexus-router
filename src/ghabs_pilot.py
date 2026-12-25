"""One-shot Ghabs admission for a separate pilot Orca server. Dispatch is off by default."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .ghabs_pilot_usage import CLAUDE, CODEX, NAME, REASONS, VALID_SECONDS
from .orca_worker import AGENTS, instant, private_json, ready_dispatch, require, unique

# Every other provider is refused. docs/ghabs-pilot.md says why.
PILOT_PROVIDERS = (CODEX, CLAUDE)
SERVER = "ghabs-pilot"
# What no installed CLI reports. Only the owner can check these in the account settings.
OWNER_CONFIRMS = {
    CODEX: ("credit_auto_top_up_off",),
    CLAUDE: ("usage_credits_off", "usage_credit_auto_reload_off"),
}
# Settings the owner must confirm on the pilot server; Orca's CLI cannot read them.
# A new Orca 1.4.319 profile starts agents with full access and resumes work by itself.
PERMISSIONS = {
    "agentPermissionDefault": "ask",
    "agentPermissionOverrides": {},
    "nativeChatPermissionMode": "ask",
    "nativeChatResumeWorkOnRestart": False,
    "nativeChatAutoContinueAfterUsageLimit": False,
    "automaticAccountSwitching": False,
}
CONFIRMATION_DAYS = 7
BLOCKERS = (
    "dispatch_switch_off_by_default",
    "separate_orca_server_never_run",
    "readers_never_run_against_real_programs",
    "no_atomic_account_and_task_check_at_start",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def approve_scope(job, current, now):
    """Compare a separately approved snapshot with the authenticated host snapshot."""
    require(set(job) == {"bot", "from", "task", "run", "spec_sha256", "worktree",
                         "permissions_sha256", "routes", "expires", "server"})
    require(job["bot"] == "Ghabs" and re.fullmatch(r"task_[a-zA-Z0-9_-]+", job["task"]))
    require(re.fullmatch(r"orca_session_id:[a-zA-Z0-9-]+", job["from"]))
    require(re.fullmatch(r"identity:[a-zA-Z0-9._-]+", job["worktree"]))
    require(re.fullmatch(r"run_[a-zA-Z0-9_-]+", job["run"]))
    # Orca tasks have no revision; the hash of the task text shows any change.
    require(re.fullmatch("[0-9a-f]{64}", job["spec_sha256"]))
    require(job["permissions_sha256"] == digest(PERMISSIONS))
    require(0 < instant(job["expires"]).timestamp() - now <= 300)
    require(current["state"] == "ready" and current["dispatched"] is False)
    require(digest(current["snapshot"]) == digest(job))
    require(set(job["server"]) == {"name", "id"} and job["server"]["name"] == SERVER)
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{7,63}", job["server"]["id"]))
    routes = job["routes"]
    providers = [r["provider"] for r in routes]
    require(providers and len(set(providers)) == len(providers) and set(providers) <= set(PILOT_PROVIDERS))
    for route in routes:
        require(set(route) == {"provider", "account_alias", "model"})
        for field in ("account_alias", "model"):
            require(NAME.fullmatch(route[field]))


def private_root(root):
    info = root.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o700 and root.resolve() == root)


def approval(root):
    private_root(root)
    path = root / "enabled.json"
    require(stat.S_ISREG(path.lstat().st_mode))
    return private_json(path)


def confirmed_until(root, job, route, now):
    """Return when the owner's dated confirmations for this server and account end. Never assume one."""
    path = root / "confirmations.json"
    require(stat.S_ISREG(path.lstat().st_mode))
    entries = private_json(path)
    server, account = entries["pilot-server"], entries[route["provider"]]
    require(set(server) == {"server_id", "settings", "date", "expires"})
    require(server["server_id"] == job["server"]["id"] and digest(server["settings"]) == job["permissions_sha256"])
    require(set(account) == {"account_alias", "confirmed", "date", "expires"})
    require(account["account_alias"] == route["account_alias"])
    require(sorted(account["confirmed"]) == sorted(OWNER_CONFIRMS[route["provider"]]))
    ends = []
    for entry in (server, account):
        date, expires = (instant(entry[key]).timestamp() for key in ("date", "expires"))
        require(date <= now < expires <= date + CONFIRMATION_DAYS * 86400)
        ends.append(expires)
    return min(ends)


def reserve(root, job):
    # Exclusive durable tombstone, even on lost acknowledgement or process death.
    name = root / (job["task"] + ".reserved")
    with os.fdopen(os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
        stream.write(digest(job))
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checked(value, route, now):
    """Accept only the allowed fields from a usage reader; anything else counts as a failed read."""
    names = {"provider": route["provider"], "account_alias": route["account_alias"]}
    if (isinstance(value, dict) and set(value) == {*names, "status", "reason", "time"}
            and names.items() <= value.items() and type(value["time"]) in (int, float)
            and now - VALID_SECONDS < value["time"] <= now and isinstance(value["status"], str)
            and value["reason"] in REASONS.get(value["status"], ())):
        return value
    return {**names, "status": "stopped", "reason": "reader_failed", "time": now}


def record(root, reading):
    """Append one checked reading. It holds no email, account id, balance or task text."""
    fd = os.open(root / "pilot.log", os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(json.dumps(reading) + "\n")


def supervise(root, host, clock):
    """Internal port for a trusted host. No CLI option loads a host implementation."""
    job = approval(root)
    current = host.snapshot()
    approve_scope(job, current, clock())
    if (root / (job["task"] + ".reserved")).exists():
        raise FileExistsError("attempt already consumed")
    # Only proven exhaustion moves on to the next provider. Any doubt stops the pilot.
    for route in job["routes"]:
        confirmed_until(root, job, route, clock())
        # The reader finds the account behind the alias in a file that only the owner can write.
        usage = checked(host.usage(route), route, clock())
        record(root, usage)
        if usage["status"] != "limited":
            break
    require(usage["status"] == "included")
    until = usage["time"] + VALID_SECONDS
    # A host-issued single-use authorization must bind the billing policy, account,
    # approval, exact task text and model to an atomic compare-and-start.
    grant = host.authorize_included_only(digest(job), route, usage)
    require(isinstance(grant, bytes) and grant)
    require(digest(approval(root)) == digest(job))
    approve_scope(job, host.snapshot(), clock())
    require(clock() < until)
    reserve(root, job)
    require(digest(approval(root)) == digest(job))
    require(clock() < min(until, instant(job["expires"]).timestamp(),
                          confirmed_until(root, job, route, clock())))
    receipt = host.compare_and_start(grant, digest(job), route)
    ready_dispatch(receipt, job, route["provider"], route["model"])
    effective = json.loads(receipt, object_pairs_hook=unique)["result"]["launch"]["effective"]
    require(effective["agent"] == AGENTS[route["provider"]] and effective["model"] == route["model"])
    return route["provider"]


def preflight(root, schema):
    result = {"dispatch": "disabled", "blockers": list(BLOCKERS),
              "approval": "absent_or_invalid", "codex_schema": "unverified"}
    try:
        fields = json.loads((schema / "v2/GetAccountRateLimitsResponse.json").read_text())
        require({"accountId", "ordinaryUsageAllowed", "rateLimits"} <= fields["properties"].keys())
        require({"primary", "secondary", "planType", "rateLimitReachedType", "spendControlReached", "credits",
                 "individualLimit"}
                <= fields["definitions"]["RateLimitSnapshot"]["properties"].keys())
        require({"hasCredits", "unlimited"} <= fields["definitions"]["CreditsSnapshot"]["properties"].keys())
        result["codex_schema"] = "usage_fields_present"
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        pass
    try:
        job = approval(root)
        # Syntax only. No local file can prove actual host state.
        approve_scope(job, {"snapshot": job, "dispatched": False, "state": "ready"},
                      datetime.now(timezone.utc).timestamp())
        result["approval"] = ("consumed" if (root / (job["task"] + ".reserved")).exists()
                              else "syntax_only")
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        pass
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight"])
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(preflight(args.state, args.schema)))
    raise SystemExit(2)
