"""One-shot Ghabs admission for a separate pilot Orca server. Dispatch is off by default."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from .orca_worker import AGENTS, instant, private_json, ready_dispatch, require, unique

CODEX, CLAUDE = "openai-codex", "anthropic"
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
    "no_authenticated_task_or_usage_source",
    "no_atomic_account_and_task_check_at_start",
)


@dataclass(frozen=True)
class Observation:
    status: str
    measured: float
    valid_until: float


def codex_usage(read, email, model, clock):
    """Use an already authenticated, account-bound RPC reader. Never persist its replies."""
    require(isinstance(email, str) and email.strip())
    started = clock()
    account = read("account/read", {"refreshToken": False})["account"]
    require(account["type"] == "chatgpt" and account["email"] == email)
    reply = read("account/rateLimits/read", {"excludeResetCreditDetails": True})
    require(isinstance(reply["accountId"], str) and reply["accountId"].strip())
    limits = reply["rateLimits"]
    require(limits["planType"] in ("plus", "pro") and account["planType"] == limits["planType"])
    require(limits["limitId"] == "codex" and not limits.get("normalModelSlug"))
    buckets = reply.get("rateLimitsByLimitId")
    require(buckets is None or buckets == {"codex": limits})
    allowed = reply["ordinaryUsageAllowed"]
    require(type(allowed) is bool and limits.get("spendControlReached") is False)
    # Null credits means unavailable, not zero.
    credits = limits["credits"]
    require(isinstance(credits, dict) and credits["hasCredits"] is False and credits["unlimited"] is False)
    require(credits.get("balance") is None or float(credits["balance"]) == 0)
    # A spending limit for this person or workspace means that paid use is set up.
    require(limits["individualLimit"] is None)
    windows = [limits["primary"], limits["secondary"]]
    for window in windows:
        require(type(window["usedPercent"]) is int and 0 <= window["usedPercent"] <= 100)
        require(type(window["resetsAt"]) is int and window["resetsAt"] > started)
    until = min(started + 60, *(w["resetsAt"] for w in windows))
    # The app server always sends this key: null reports no limit type, absent is no evidence.
    reached = limits["rateLimitReachedType"]
    if allowed and reached is None and all(w["usedPercent"] < 100 for w in windows):
        status = "included"
    elif not allowed and reached == "rate_limit_reached" and any(w["usedPercent"] == 100 for w in windows):
        status = "limited"
    else:
        raise ValueError("ambiguous usage")
    catalog = read("model/list", {"includeHidden": False})
    require(catalog["nextCursor"] is None)
    matches = [m for m in catalog["data"] if m["id"] == model]
    require(len(matches) == 1 and matches[0]["hidden"] is False and matches[0]["model"] == model)
    require(read("account/read", {"refreshToken": False})["account"] == account)
    require(started <= clock() < until)
    return Observation(status, started, until)


def number(value, low, high):
    require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high)
    return value


CLAUDE_SCOPED = ("seven_day_oauth_apps", "seven_day_opus", "seven_day_sonnet")


def claude_usage(client, email, model, clock):
    """Read the Agent SDK's account, model and get_usage replies (SDK 0.3.358, CLI 2.1.358)."""
    require(isinstance(email, str) and email.strip())

    def check_identity():
        account = client.accountInfo()
        require(account["email"] == email and account["apiProvider"] == "firstParty")
        require(account.get("apiKeySource") in (None, "none"))

    started = clock()
    check_identity()
    # Rows may be aliases; resolvedModel is the model they really run.
    require(any(model == row.get("resolvedModel", row["value"]) for row in client.supportedModels()))
    reply = client.usage()
    check_identity()
    # subscription_type is null for API keys and other backends.
    require(reply["subscription_type"] in ("pro", "max") and reply["rate_limits_available"] is True)
    limits = reply["rate_limits"]
    require(limits["extra_usage"]["is_enabled"] is False)
    # The reply has no time stamp. The SDK types say model_scoped is absent in an answer from
    # cached data and is empty only when the usage endpoint itself answered. Nothing else is proof.
    require(limits["model_scoped"] == [])
    windows = [limits["five_hour"], limits["seven_day"]]
    resets = [instant(window["resets_at"]).timestamp() for window in windows]
    # Which model a scoped window covers is not reported, so a full one counts for every model.
    scoped = [limits.get(key) for key in CLAUDE_SCOPED]
    used = [number(window["utilization"], 0, 100) for window in windows + [w for w in scoped if w is not None]]
    for key in limits.keys() - {"five_hour", "seven_day", "model_scoped", "extra_usage", *CLAUDE_SCOPED}:
        # A window this code does not know may be a paid one, so a full one is never "limited".
        require(limits[key] is None or number(limits[key]["utilization"], 0, 100) < 100)
    until = min(started + 60, *resets)
    require(started <= clock() < until)
    return Observation("limited" if max(used) == 100 else "included", started, until)


USAGE = {CODEX: codex_usage, CLAUDE: claude_usage}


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
    require(current["state"] == "unstarted" and current["dispatches"] == [])
    require(digest(current["snapshot"]) == digest(job))
    require(set(job["server"]) == {"name", "id"} and job["server"]["name"] == SERVER)
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{7,63}", job["server"]["id"]))
    routes = job["routes"]
    providers = [r["provider"] for r in routes]
    require(providers and len(set(providers)) == len(providers) and set(providers) <= set(PILOT_PROVIDERS))
    for route in routes:
        require(set(route) == {"provider", "account_alias", "model"})
        for field in ("account_alias", "model"):
            require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", route[field]))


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
        # Host must resolve aliases against a pinned session, never against job-supplied flags.
        account, source = host.reader(route["provider"], route["account_alias"])
        usage = USAGE[route["provider"]](source, account, route["model"], clock)
        if usage.status != "limited":
            break
    require(usage.status == "included" and usage.measured <= clock() < usage.valid_until <= usage.measured + 60)
    # A host-issued single-use authorization must bind the billing policy, account,
    # approval, exact task text and model to an atomic compare-and-start.
    grant = host.authorize_included_only(digest(job), route, usage)
    require(isinstance(grant, bytes) and grant)
    require(digest(approval(root)) == digest(job))
    approve_scope(job, host.snapshot(), clock())
    require(usage.measured <= clock() < usage.valid_until)
    reserve(root, job)
    require(digest(approval(root)) == digest(job))
    require(clock() < min(usage.valid_until, instant(job["expires"]).timestamp(),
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
        approve_scope(job, {"snapshot": job, "dispatches": [], "state": "unstarted"},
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
