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

CODEX, CLAUDE, ANTIGRAVITY = "openai-codex", "anthropic", "google-antigravity"
# Copilot is excluded by owner decision (2026-12-25); any other provider is refused.
PILOT_PROVIDERS = (CODEX, CLAUDE, ANTIGRAVITY)
SERVER = "ghabs-pilot"
# What no installed CLI reports. Only the owner can check these in the account settings.
OWNER_CONFIRMS = {
    CODEX: ("credit_auto_top_up_off",),
    CLAUDE: (),
    ANTIGRAVITY: ("personal_google_account", "paid_ai_pro_plan", "ai_credit_overages_off"),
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


def codex_usage(read, account_id, model, clock):
    """Use an already authenticated, account-bound RPC reader. Never persist its replies."""
    require(isinstance(account_id, str) and account_id.strip())
    started = clock()
    reply = read("account/rateLimits/read", {"excludeResetCreditDetails": True})
    require(reply["accountId"] == account_id)
    limits = reply["rateLimits"]
    require(limits["planType"] in ("plus", "pro"))
    require(limits["limitId"] == "codex" and not limits.get("normalModelSlug"))
    buckets = reply.get("rateLimitsByLimitId")
    require(buckets is None or buckets == {"codex": limits})
    allowed = reply["ordinaryUsageAllowed"]
    require(type(allowed) is bool and limits.get("spendControlReached") is False)
    # Null credits means unavailable, not zero.
    credits = limits["credits"]
    require(isinstance(credits, dict) and credits["hasCredits"] is False and credits["unlimited"] is False)
    require(credits.get("balance") is None or float(credits["balance"]) == 0)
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
    require(started <= clock() < until)
    return Observation(status, started, until)


def number(value, low, high):
    require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high)
    return value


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
    windows = [limits["five_hour"], limits["seven_day"]]
    resets = [instant(window["resets_at"]).timestamp() for window in windows]
    # Scoped windows carry display labels only, so a full one counts for every model.
    scoped = [limits.get(key) for key in ("seven_day_oauth_apps", "seven_day_opus", "seven_day_sonnet")]
    require(isinstance(limits["model_scoped"], list))
    windows += [window for window in scoped if window is not None] + limits["model_scoped"]
    used = [number(window["utilization"], 0, 100) for window in windows]
    until = min(started + 60, *resets)
    require(started <= clock() < until)
    return Observation("limited" if max(used) == 100 else "included", started, until)


def antigravity_usage(source, email, model, clock):
    """Read agy's documented status line payload and settings.json. The owner confirms the plan."""
    require(isinstance(email, str) and email.strip())
    started = clock()
    settings = source.settings()
    # Written out, not defaulted. The other keys select an API key or a billed cloud project.
    require(settings["useG1Credits"] is False)
    require(not {"modelProvider", "gcp", "customModelsConfig"} & settings.keys())
    status = source.status_line()
    require(status["product"] == "antigravity" and status["email"] == email)
    require(status["plan_tier"] == "Pro" and status["model"]["id"] == model)
    buckets = list(status["quota"].values())
    require(buckets)
    left, resets = [], []
    for bucket in buckets:
        require(bucket.get("disabled", False) is False)
        left.append(number(bucket["remaining_fraction"], 0, 1))
        reset = instant(bucket["reset_time"]).timestamp()
        # The payload has no time stamp; its two reset fields show when it was written.
        require(abs(reset - number(bucket["reset_in_seconds"], 0, math.inf) - started) <= 60)
        resets.append(reset)
    until = min(started + 60, *resets)
    require(started <= clock() < until)
    # Which bucket serves which model is undocumented, so an empty one counts for every model.
    return Observation("limited" if min(left) == 0 else "included", started, until)


USAGE = {CODEX: codex_usage, CLAUDE: claude_usage, ANTIGRAVITY: antigravity_usage}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def approve_scope(job, current, now):
    """Compare a separately approved snapshot with the authenticated host snapshot."""
    require(set(job) == {"bot", "from", "task", "run", "revision", "spec_sha256", "worktree",
                         "permissions_sha256", "routes", "expires", "server"})
    require(job["bot"] == "Ghabs" and re.fullmatch(r"task_[a-zA-Z0-9_-]+", job["task"]))
    require(re.fullmatch(r"orca_session_id:[a-zA-Z0-9-]+", job["from"]))
    require(re.fullmatch(r"identity:[a-zA-Z0-9._-]+", job["worktree"]))
    require(re.fullmatch(r"run_[a-zA-Z0-9_-]+", job["run"]))
    require(type(job["revision"]) is int and job["revision"] > 0)
    for field in ("permissions_sha256", "spec_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", job[field]))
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


def confirmed_until(root, route, now):
    """Return when the owner's dated confirmation for this account ends. Never assume one."""
    required = OWNER_CONFIRMS[route["provider"]]
    if not required:
        return math.inf
    path = root / "confirmations.json"
    require(stat.S_ISREG(path.lstat().st_mode))
    entry = private_json(path)[route["provider"]]
    require(set(entry) == {"account_alias", "confirmed", "date", "expires"})
    require(entry["account_alias"] == route["account_alias"] and sorted(entry["confirmed"]) == sorted(required))
    date, expires = (instant(entry[key]).timestamp() for key in ("date", "expires"))
    require(date <= now < expires <= date + CONFIRMATION_DAYS * 86400)
    return expires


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
        confirmed_until(root, route, clock())
        # Host must resolve aliases against a pinned session, never against job-supplied flags.
        account, source = host.reader(route["provider"], route["account_alias"])
        usage = USAGE[route["provider"]](source, account, route["model"], clock)
        if usage.status != "limited":
            break
    require(usage.status == "included" and usage.measured <= clock() < usage.valid_until <= usage.measured + 60)
    # A host-issued single-use authorization must bind the billing policy, account,
    # approval, exact task revision and model to an atomic compare-and-start.
    grant = host.authorize_included_only(digest(job), route, usage)
    require(isinstance(grant, bytes) and grant)
    require(digest(approval(root)) == digest(job))
    approve_scope(job, host.snapshot(), clock())
    require(usage.measured <= clock() < usage.valid_until)
    reserve(root, job)
    require(digest(approval(root)) == digest(job))
    require(clock() < min(usage.valid_until, instant(job["expires"]).timestamp(),
                          confirmed_until(root, route, clock())))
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
        require({"primary", "secondary", "planType", "rateLimitReachedType", "spendControlReached", "credits"}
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
