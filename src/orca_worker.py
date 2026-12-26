"""Opt-in local Orca worker admission. No transcript access or provider calls."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import stat
import sys

import yaml

from .db import provider_switched_off
from .health import _row_to_provider_health
from .paths import POLICIES_ROOT, ROUTER_DB_PATH, STATE_ROOT
from .pricing import pricing_table
from .quota_policy import evaluate_provider_quota

AGENTS = {"openai-codex": "codex", "github-copilot": "copilot",
          "google-antigravity": "antigravity", "anthropic": "claude"}
LIMITS = {"quota", "rate_limit"}
STOP = {"status": "human_required"}


def require(condition):
    if not condition:
        raise ValueError("Invalid or unapproved worker request")


def instant(value):
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None)
    return stamp.astimezone(timezone.utc)


def availability(conn, provider, now, policy, fallback):
    control = conn.execute("SELECT * FROM providers WHERE provider=?", (provider,)).fetchone()
    row = conn.execute("SELECT * FROM provider_health_state WHERE provider=?", (provider,)).fetchone()
    if not control or not row:
        return "unknown"
    control, row = dict(control), dict(row)
    health = _row_to_provider_health(provider, row, control)
    if (provider_switched_off(control) or control["enabled"] != 1 or control["status"] != "enabled"
            or not (health.allow_fallback if fallback else health.allow_primary)
            or health.auth != "ok"):
        return "blocked"
    if not health.quota_updated_at or not health.last_check_at:
        return "unknown"
    for stamp in (health.quota_updated_at, health.last_check_at):
        if not 0 <= (now - instant(stamp)).total_seconds() <= 300:
            return "unknown"
    if (health.quota_reset_at
            and instant(health.quota_updated_at) <= instant(health.quota_reset_at) <= now):
        return "refresh"
    quota = evaluate_provider_quota(health, now, policy["scoring"]["quota_awareness"])
    ratio = health.quota_remaining_ratio
    if ratio is not None and not 0 <= ratio <= 1:
        return "unknown"
    if health.rate_limit_cooldown_until and instant(health.rate_limit_cooldown_until) > now:
        # A shared cooldown alone may mean a transport failure.
        event = conn.execute(
            "SELECT observed_at,http_status,error_type FROM provider_health_log "
            "WHERE provider=? ORDER BY observed_at DESC LIMIT 1", (provider,)
        ).fetchone()
        if (event and event["http_status"] == 429 and event["error_type"] == "rate_limit"
                and health.consecutive_rate_limits > 0
                and instant(health.last_check_at) <= instant(event["observed_at"]) <= now):
            return "rate_limit"
        return "cooldown"
    if quota["status"] == "exhausted":
        # Router also marks near-empty subscriptions exhausted.
        return "quota" if ratio == 0 else "low"
    if control["cooldown_until"] and instant(control["cooldown_until"]) > now:
        return "cooldown"
    if quota["status"] != "fresh" or health.quota not in ("healthy", "low"):
        return "unknown"
    return "ready" if health.health_score >= policy["cli_proxy"]["min_health_score"] else "blocked"


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def private_json(path):
    with path.open() as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                and not info.st_mode & 0o077 and info.st_size <= 65536)
        return json.load(stream, object_pairs_hook=unique)


def binding(job, approval):
    immutable = {k: v for k, v in job.items() if k not in ("retry", "expires")}
    # Earlier ledger rows could be marked ready without effective launch details.
    immutable.update(receipt_version=2, providers=approval["providers"], database=approval["database"])
    return hashlib.sha256(json.dumps(immutable, sort_keys=True).encode()).hexdigest()


def admissible(job, ledger, digest):
    retry = job.get("retry")
    columns = {row[1] for row in ledger.execute("PRAGMA table_info(starts)")}
    if "dispatch" not in columns:
        return False
    prior = ledger.execute("SELECT retry,provider,binding,ready,dispatch FROM starts WHERE task=?",
                           (job["task"],)).fetchall()
    if not retry:
        return not prior
    return prior == [(0, retry["provider"], digest, 1, retry["dispatch"])]


def authorization(job):
    """Validate the entire current approval independently of consumed attempts."""
    if job["bot"].casefold() == "ghabs" or job["approved"] is not True or any(os.environ.get(key) for key in (
            "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "ORCA_PAIRING_CODE")):
        return False
    require(re.fullmatch(r"orca_session_id:[a-zA-Z0-9-]+", job["from"]))
    require(re.fullmatch(r"(identity|id|path):[^\x00-\x1f]+", job["worktree"]))
    if "item" in job:
        require(type(job["item"]) is int and job["item"] > 0)
    approval = private_json(STATE_ROOT / "orca" / "approvals" / (job["task"] + ".json"))
    if (json.dumps(approval["job"], sort_keys=True) != json.dumps(job, sort_keys=True)
            or approval["database"] != str(ROUTER_DB_PATH.resolve())
            or approval["source"] != "direct_provider_structured"
            or approval["approvals_verified"] is not True):
        return False
    if "retry" in job and approval.get("settled_zero_effects_verified") is not True:
        return False
    for route in job["routes"]:
        proof = approval["providers"][route["provider"]]
        if (proof["model"] != route["model"] or proof["model_verified"] is not True
                or proof["no_overage"] is not True or proof["subscription_verified"] is not True
                or not isinstance(proof["account"], str) or not proof["account"].strip()
                or proof["account"] != proof["observation_account"]):
            return False
    return approval


def eligible(job):
    approval = authorization(job)
    if not approval:
        return False
    digest = binding(job, approval)
    database = STATE_ROOT / "orca" / "starts.sqlite"
    if not database.exists():
        return digest if "retry" not in job else None
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as ledger:
        return digest if admissible(job, ledger, digest) else None


def ready_dispatch(output, job, provider, model):
    # Orca 1.4.319 --full --json prints the RPC envelope, not the concise fields.
    require(isinstance(output, bytes) and 0 < len(output) <= 1048576)
    envelope = json.loads(output, object_pairs_hook=unique)
    require(isinstance(envelope, dict) and envelope.get("ok") is True
            and not {"error", "dispatchId", "taskId", "state"} & envelope.keys())
    result = envelope["result"]
    require(result["state"] == "ready" and result["taskId"] == job["task"])
    require(not any(result.get(key) for key in ("error", "failedStage", "lastError", "blockedReason")))
    for field in ("effects", "residualResources", "nextCommands"):
        require(result.get(field) is None or isinstance(result[field], list))
    require(not result.get("residualResources"))
    require(result.get("ok", True) is True)
    dispatch = result["dispatchId"]
    require(re.fullmatch(r"ctx_[a-zA-Z0-9_-]+", dispatch))
    previous = job.get("retry", {}).get("dispatch")
    require(dispatch != previous and result.get("retryOf") == previous)
    launch = result["launch"]
    for details in ("effective", "requested"):
        if details == "requested" and details not in launch:
            continue
        require(launch[details]["agent"] == AGENTS[provider] and launch[details]["model"] == model)
    return dispatch


def plan(job, now):
    require(set(job) <= {"project", "role", "bot", "task", "expires", "requires", "routes", "retry",
                         "approved", "from", "worktree", "item", "builder_bot", "builder_provider"})
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", job.get("project", "")))
    require(job["role"] in ("build", "review"))
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", job["bot"]))
    require(re.fullmatch(r"task_[a-zA-Z0-9_-]+", job["task"]))
    require(0 < (instant(job["expires"]) - now).total_seconds() <= 900)
    required = job["requires"]
    require(isinstance(required, list) and required and all(map(str.isidentifier, required)))
    routes = job["routes"]
    require(isinstance(routes, list) and 1 <= len(routes) <= len(AGENTS))
    policy = yaml.safe_load((POLICIES_ROOT / "routing.yaml").read_text())
    subscriptions = pricing_table()["subscription_providers"]
    states = {}
    selected = None
    retry = job.get("retry")
    if "retry" in job:
        require(isinstance(retry, dict) and set(retry) == {"provider", "state", "reason", "dispatch"})
        require(re.fullmatch(r"ctx_[a-zA-Z0-9_-]+", retry["dispatch"]))
        require(retry["state"] == "failed_before_execution" and retry["reason"] in LIMITS)
        require(retry["provider"] == routes[0]["provider"])
    with closing(sqlite3.connect(ROUTER_DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        for index, route in enumerate(routes):
            require(set(route) == {"provider", "model", "capabilities", "bot", "role", "subscription_only"})
            provider = route["provider"]
            require(provider in AGENTS and provider not in states)
            require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", route["model"]))
            require(isinstance(route["capabilities"], list))
            allowed = (provider in subscriptions and route["subscription_only"] is True
                       and route["bot"] == job["bot"] and route["role"] == job["role"]
                       and set(required) <= set(route["capabilities"]))
            if job["role"] == "review":
                allowed = (allowed and job["builder_provider"] in AGENTS
                           and provider != job["builder_provider"]
                           and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", job["builder_bot"])
                           and job["builder_bot"].casefold() != job["bot"].casefold())
            state = availability(conn, provider, now, policy, index > 0) if allowed else "blocked"
            states[provider] = state
            if index == 0 and retry is not None:
                require(allowed and state == retry["reason"])
            if state == "ready" and selected is None and (index or retry is None):
                selected = route
    primary = next(iter(states.values()))
    if primary not in LIMITS | {"ready"} or not eligible(job):
        selected = None
    return {"availability": states, "recommendation": selected["provider"] if selected else None}


def project_key(project):
    return "project-" + hashlib.sha256(json.dumps(project.casefold()).encode()).hexdigest()


def account_key(provider, alias):
    return "account-" + hashlib.sha256(json.dumps([provider, alias.casefold()]).encode()).hexdigest()


def reserve(root, binding, key):
    # Exclusive durable tombstone, even on lost acknowledgement or process death.
    name = root / (key + ".reserved")
    with os.fdopen(os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
        stream.write(binding)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def launch(job, result):
    if not result["recommendation"]:
        return STOP
    directory = STATE_ROOT / "orca"
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _launch(job, result)
    except (FileExistsError, FileNotFoundError):
        return STOP
    finally:
        os.close(fd)


def _launch(job, result):
    provider = result["recommendation"]
    approval = authorization(job)
    if not approval:
        return STOP
    digest = binding(job, approval)
    # Retry identity omits expiry and retry details. Pin the full authorization separately.
    approved = json.dumps(approval, sort_keys=True, allow_nan=False)

    def still_authorized():
        return json.dumps(authorization(job), sort_keys=True, allow_nan=False) == approved

    route = next(r for r in job["routes"] if r["provider"] == provider)
    args = ["orca", "orchestration", "worker-start", "--environment", "local",
            "--from", job["from"], "--task", job["task"], "--agent", AGENTS[provider],
            "--model", route["model"], "--json", "--full"]
    if "item" in job:
        args.extend(["--item", str(job["item"])])
    retry = job.get("retry")
    if retry is not None:
        args.extend(["--retry-of", retry["dispatch"]])
    else:
        args.extend(["--worktree", job["worktree"]])
    # Commit before spawning. Even a crash or ambiguous receipt consumes the attempt.
    directory = STATE_ROOT / "orca"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    database = directory / "starts.sqlite"
    with closing(sqlite3.connect(database)) as ledger, ledger:
        ledger.execute("CREATE TABLE IF NOT EXISTS starts(task TEXT, retry INTEGER, provider TEXT,"
                       " binding TEXT, ready INTEGER DEFAULT 0, dispatch TEXT UNIQUE, PRIMARY KEY(task,retry))")
        ledger.execute("BEGIN IMMEDIATE")
        if not admissible(job, ledger, digest):
            return STOP
        if plan(job, datetime.now(timezone.utc))["recommendation"] != provider or not still_authorized():
            return STOP
        project = project_key(job["project"])
        claim = directory / (project + ".reserved")
        occupied = os.path.lexists(claim)
        # Only a verified, settled retry may retain its own original project slot.
        if occupied and (not retry or claim.is_symlink() or claim.read_text() != digest):
            return STOP
        account = account_key(provider, approval["providers"][provider]["account"])
        if os.path.lexists(directory / (account + ".reserved")):
            return STOP
        if not retry:
            reserve(directory, digest, job["task"])
        if not occupied:
            reserve(directory, digest, project)
        reserve(directory, digest, account)
        key = (job["task"], int(bool(retry)))
        ledger.execute("INSERT INTO starts(task,retry,provider,binding) VALUES(?,?,?,?)",
                       (*key, provider, digest))
    if not still_authorized() or instant(job["expires"]) <= datetime.now(timezone.utc):
        return STOP
    receipt = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=90, check=False)
    if receipt.returncode != 0:
        return STOP
    try:
        dispatch = ready_dispatch(receipt.stdout, job, provider, route["model"])
        with closing(sqlite3.connect(database)) as ledger, ledger:
            updated = ledger.execute(
                "UPDATE starts SET ready=1,dispatch=? WHERE task=? AND retry=? AND provider=? "
                "AND binding=? AND ready=0 AND dispatch IS NULL",
                (dispatch, *key, provider, digest))
            require(updated.rowcount == 1)
    except (ValueError, KeyError, TypeError, AttributeError, sqlite3.Error):
        return STOP
    return {"status": "ready", "provider": provider}


def serve(read):
    tool = {"name": "orca_availability", "description": "Check the configured Orca job",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}}
    while line := sys.stdin.buffer.readline(65537):
        if len(line) > 65536:
            return
        response = {"jsonrpc": "2.0", "id": None}
        try:
            request = json.loads(line)
            if "id" not in request:
                continue
            response["id"] = request["id"]
            method = request["method"]
            if method == "initialize":
                data = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                        "serverInfo": {"name": "orca-router", "version": "1"}}
            elif method == "ping":
                data = {}
            elif method == "tools/list":
                data = {"tools": [tool]}
            else:
                params = request["params"]
                require(method == "tools/call" and params["name"] == tool["name"]
                        and params.get("arguments", {}) == {})
                data = {"content": [{"type": "text", "text": json.dumps(read())}]}
            response["result"] = data
        except Exception:
            response["error"] = {"code": -32602, "message": "Unavailable or invalid request"}
        print(json.dumps(response), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "mcp", "start"])
    parser.add_argument("job", type=Path)
    args = parser.parse_args()

    def read():
        job = private_json(args.job)
        result = plan(job, datetime.now(timezone.utc))
        return launch(job, result) if args.action == "start" else result

    if args.action == "mcp":
        return serve(read)
    try:
        result = read()
    except Exception:
        result = STOP
    print(json.dumps(result))
    return int(result == STOP)


if __name__ == "__main__":
    sys.exit(main())
