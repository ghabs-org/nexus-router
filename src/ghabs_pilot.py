"""One-shot Ghabs admission. No production dispatch transport on Orca 1.4.319."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .orca_worker import AGENTS, instant, private_json, ready_dispatch, require, unique
from .pricing import pricing_table

PRIMARY = "openai-codex"
ALTERNATIVE = "github-copilot"
BLOCKERS = (
    "orca_account_permissions_and_task_revision_not_pinnable",
    "codex_overage_policy_unverified",
    "copilot_account_quota_and_billing_unverified",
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
    windows = [limits["primary"], limits["secondary"]]
    for window in windows:
        require(type(window["usedPercent"]) is int and 0 <= window["usedPercent"] <= 100)
        require(type(window["resetsAt"]) is int and window["resetsAt"] > started)
    until = min(started + 60, *(w["resetsAt"] for w in windows))
    reached = limits.get("rateLimitReachedType")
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


def copilot_usage(client, login, model, clock):
    """Read the SDK connection's premium interaction quota, never a billing grant."""
    require(isinstance(login, str) and login.strip())

    def check_identity():
        auth = client.getAuthStatus()
        require(auth["isAuthenticated"] is True and auth["login"] == login)

    started = clock()
    check_identity()
    matches = [entry for entry in client.listModels() if entry["id"] == model]
    require(len(matches) == 1 and matches[0]["policy"]["state"] == "enabled")
    quota = client.rpc.account.getQuota()["quotaSnapshots"]["premium_interactions"]
    check_identity()
    total, used = quota["entitlementRequests"], quota["usedRequests"]
    require(type(total) is int and type(used) is int and 0 <= used < total)
    remaining = quota["remainingPercentage"]
    require(type(remaining) in (float, int) and 0 < remaining <= 100)
    until = min(started + 60, instant(quota["resetDate"]).timestamp())
    require(started <= clock() < until)
    return Observation("included", started, until)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def approve_scope(job, current, now):
    """Compare a separately approved snapshot with the authenticated host snapshot."""
    require(set(job) == {"bot", "from", "task", "run", "revision", "spec_sha256", "worktree",
                         "permissions_sha256", "routes", "expires"})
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
    routes = job["routes"]
    require([r["provider"] for r in routes] == [PRIMARY, ALTERNATIVE])
    for route in routes:
        require(set(route) == {"provider", "account_alias", "model"})
        require(route["provider"] in pricing_table()["subscription_providers"])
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
    primary, alternative = job["routes"]
    # Host must resolve aliases against a pinned session, never against job-supplied flags.
    account, read = host.codex_reader(primary["account_alias"])
    usage = codex_usage(read, account, primary["model"], clock)
    primary_usage = usage
    route = primary
    if usage.status == "limited":
        route = alternative
        login, client = host.copilot_reader(alternative["account_alias"])
        usage = copilot_usage(client, login, alternative["model"], clock)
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
    require(clock() < min(primary_usage.valid_until, usage.valid_until, instant(job["expires"]).timestamp()))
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
        require({"primary", "secondary", "planType", "rateLimitReachedType", "spendControlReached"}
                <= fields["definitions"]["RateLimitSnapshot"]["properties"].keys())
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
