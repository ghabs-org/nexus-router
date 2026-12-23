"""Read models for the router's /dashboard: core, CLI and gateway traffic in one place.

Every field is allow-listed. Message text, session keys, principals, source tags and
raw upstream errors never leave this module, and search does not look at them.
"""

from __future__ import annotations

import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from . import cooldowns, db, pricing
from .diagnostics import STALE_HEALTH, _openclaw_plugin, _parse
from .health import load_provider_health

ASSETS = {
    "/dashboard": ("router_dashboard.html", "text/html"),
    "/dashboard.js": ("router_dashboard.js", "text/javascript"),
    "/dashboard.css": ("router_dashboard.css", "text/css"),
}
RANGES = (1, 7, 30, 90)
# Savings compare each turn with sending the same tokens to this one model instead.
DEFAULT_BASELINE = "anthropic/claude-opus-5-5"
# Shadow and off decisions record a pick that served no traffic.
LIVE = "COALESCE(mode, 'route') NOT IN ('shadow', 'off')"
UNHEALTHY = 0.3
MIN_OUTCOMES = 5  # fewer recorded outcomes than this say little about a model
MAX_PAGE = 100
OUTCOMES = ("success", "fallback", "failed", "unrecorded")

_CORE = ("id, created_at, source_type, COALESCE(original_task_type, task_type) AS asked_task, task_type, complexity, "
         "selected_model, selected_provider, fallback_used, fallback_model, outcome_success, latency_ms, "
         "input_tokens, output_tokens, route_mode")
_CLI = ("id, created_at, category, reason, target, failures_json, http_status, latency_ms, input_tokens, "
        "output_tokens, cache_pinned")


class BadQuery(ValueError):
    """A query parameter the dashboard does not accept."""


# ── Rows ─────────────────────────────────────────────────────────────────────

def _query(sql: str, args: tuple = ()) -> list[dict]:
    try:
        with closing(db._connect()) as conn:
            return [dict(row) for row in conn.execute(sql, args)]
    except sqlite3.OperationalError:  # table not created yet
        return []


def _core_row(row: dict) -> dict:
    fell_back = bool(row["fallback_used"])
    ran = row["fallback_model"] if fell_back and row["fallback_model"] else row["selected_model"]
    provider = row["selected_provider"] if ran == row["selected_model"] else (ran.split("/", 1)[0] if "/" in ran else None)
    if row["outcome_success"] is None:
        outcome = "unrecorded"
    elif not row["outcome_success"]:
        outcome = "failed"
    else:
        outcome = "fallback" if fell_back else "success"
    return {
        "id": row["id"], "at": row["created_at"], "path": "core", "caller": row["source_type"] or "unknown",
        "task": row["task_type"], "complexity": row["complexity"], "model": row["selected_model"], "ran": ran,
        "outcome": outcome, "latency_ms": row["latency_ms"], "input_tokens": row["input_tokens"],
        "output_tokens": row["output_tokens"], "route_mode": row["route_mode"],
        "cost_usd": pricing.estimate(ran, provider, row["input_tokens"], row["output_tokens"])[0],
    }


def _cli_row(row: dict) -> dict:
    provider, _, name = (row["target"] or "").partition(":")
    model = f"{provider}/{name}" if name else None
    ok = row["http_status"] is not None and 200 <= row["http_status"] < 300
    # "unhealthy_or_disabled" and missing keys are skipped before any attempt, so they are not fallbacks.
    tried = [f for f in _failures(row["failures_json"]) if f["reason"] not in {"unavailable", "no credential"}]
    return {
        "id": f"cli:{row['id']}", "at": datetime.fromtimestamp(row["created_at"], timezone.utc).isoformat(),
        "path": "cli", "caller": "cli-proxy", "task": row["category"], "complexity": None,
        "model": tried[0]["model"] if tried else model, "ran": model,
        "outcome": "failed" if not ok else "fallback" if tried else "success",
        "latency_ms": row["latency_ms"], "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
        "route_mode": "pinned" if row["cache_pinned"] else None,
        "cost_usd": pricing.estimate(model, provider, row["input_tokens"], row["output_tokens"])[0] if model else None,
    }


def _failures(raw: Optional[str]) -> list[dict]:
    """Failed CLI targets with a reason code. The upstream's own words are dropped."""
    found = []
    for item in _json(raw) or []:
        target, _, why = str(item).partition(": ")
        status = re.match(r"(?:HTTP )?([45]\d\d)\b", why)
        reason = (f"HTTP {status[1]}" if status else "unavailable" if why.startswith("unhealthy_or_disabled")
                  else "no credential" if "credential" in why.lower() else "cooling down" if "cooldown" in why.lower()
                  else "timeout" if "timeout" in why.lower() else "error")
        found.append({"model": target.replace(":", "/", 1)[:200], "reason": reason})
    return found


def _json(raw: Optional[str]) -> Any:
    try:
        return json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None


# ── Overview ─────────────────────────────────────────────────────────────────

def _performance(rows: list[dict]) -> dict:
    """Success, fallback, time and cost of a set of turns. None means nothing was recorded."""
    seen = Counter(r["outcome"] for r in rows)
    recorded = len(rows) - seen["unrecorded"]
    times = [r["latency_ms"] for r in rows if r["latency_ms"]]
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]

    def share(count):
        return round(count / recorded, 4) if recorded else None

    return {
        "turns": len(rows), "outcomes": recorded, "first_try_rate": share(seen["success"]),
        "answered_rate": share(seen["success"] + seen["fallback"]), "fallback_rate": share(seen["fallback"]),
        "median_ms": round(statistics.median(times)) if times else None,
        "cost_usd": round(sum(costs), 6) if costs else None, "priced_turns": len(costs),
    }


def _savings(rows: list[dict], baseline: str) -> dict:
    """The same tokens at the baseline's API tariff, minus what each turn cost.

    Only turns with recorded tokens and a known price count. Nothing is projected onto
    the turns that are left out, and the baseline is assumed to need the same tokens.
    """
    actual = reference = 0.0
    covered = 0
    for row in rows:
        if row["cost_usd"] is None or row["input_tokens"] is None or row["output_tokens"] is None:
            continue
        cost, _ = pricing.estimate(baseline, None, row["input_tokens"], row["output_tokens"])
        if cost is None:
            continue
        covered, actual, reference = covered + 1, actual + row["cost_usd"], reference + cost
    return {"baseline": baseline, "turns": covered, "actual_usd": round(actual, 6) if covered else None,
            "baseline_usd": round(reference, 6) if covered else None,
            "saved_usd": round(reference - actual, 6) if covered else None}


def _timeline(rows: list[dict], gateway: list[dict], since: datetime, now: datetime, days: int) -> list[dict]:
    step, form = (timedelta(hours=1), "%Y-%m-%dT%H:00Z") if days == 1 else (timedelta(days=1), "%Y-%m-%d")
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in rows + gateway:
        counts[_parse(row["at"]).astimezone(timezone.utc).strftime(form)][row["path"]] += 1
    buckets, cursor = [], since
    while cursor.strftime(form) <= now.strftime(form):
        key = cursor.strftime(form)
        buckets.append({"start": key, **{path: counts[key][path] for path in ("core", "cli", "gateway")}})
        cursor += step
    return buckets


def _providers(now: datetime) -> dict:
    controls = db.load_providers()
    enabled = []
    for name, health in sorted(load_provider_health().items()):
        control = controls.get(name, {})
        if not control.get("enabled"):
            continue
        checked = _parse(health.last_check_at)
        until = _parse(health.rate_limit_cooldown_until or control.get("cooldown_until"))
        enabled.append({
            "provider": name, "health_score": round(health.health_score, 4), "auth": health.auth, "quota": health.quota,
            "quota_remaining_ratio": health.quota_remaining_ratio, "quota_reset_at": health.quota_reset_at,
            "last_check_at": health.last_check_at, "stale": checked is None or now - checked > STALE_HEALTH,
            "cooldown_until": until.isoformat() if until and until > now else None,
            "state": "down" if health.health_score < UNHEALTHY else "degraded" if health.health_score < 0.8 else "healthy",
            "fallback_only": not control.get("allow_primary", 1),
        })
    order = {"down": 0, "degraded": 1, "healthy": 2}
    enabled.sort(key=lambda p: (order[p["state"]], p["provider"]))
    return {"enabled": enabled, "disabled": sum(not c.get("enabled") for c in controls.values())}


def overview(days: int = 7, caller: Optional[str] = None, baseline: Optional[str] = None,
             now: Optional[datetime] = None) -> dict:
    """Everything above the history table, for one time range and optionally one caller."""
    if days not in RANGES:
        raise BadQuery(f"days must be one of {', '.join(map(str, RANGES))}")
    baseline = baseline or DEFAULT_BASELINE
    if pricing.tariff(baseline) is None:
        raise BadQuery("baseline has no tariff in pricing.yaml")
    now = now or datetime.now(timezone.utc)
    if days == 1:
        since = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=23)
    else:
        since = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days - 1)

    core = [_core_row(r) for r in _query(
        f"SELECT {_CORE} FROM routing_decisions WHERE created_at >= ? AND {LIVE}", (since.isoformat(),))]
    cli = [_cli_row(r) for r in _query(f"SELECT {_CLI} FROM cli_proxy_turns WHERE created_at >= ?", (since.timestamp(),))]
    # Gateway callers are separate identities: totals only here, their rows stay on the gateway's own page.
    gateway = [{"at": datetime.fromtimestamp(r["created_at"], timezone.utc).isoformat(), "path": "gateway",
                "caller": "gateway", "profile": r["profile"]}
               for r in _query("SELECT created_at, profile FROM gateway_turns WHERE created_at >= ?", (since.timestamp(),))]
    callers = Counter(r["caller"] for r in core + cli + gateway)
    if caller:
        core, cli, gateway = ([r for r in group if r["caller"] == caller] for group in (core, cli, gateway))
    rows = core + cli

    def grouped(key):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key] or "none"].append(row)
        return sorted(({"name": name, **_performance(items)} for name, items in groups.items()),
                      key=lambda g: (-g["turns"], g["name"]))

    models = grouped("model")
    failing = [m for m in models if m["outcomes"] >= MIN_OUTCOMES and m["first_try_rate"] < 0.5]
    alerts = [alert["message"] for alert in _openclaw_plugin(now)["alerts"]]
    if failing:
        alerts.insert(0, "Failing more than half the time in this period: " + ", ".join(
            f"{m['name']} ({round(m['first_try_rate'] * m['outcomes'])} of {m['outcomes']} succeeded)" for m in failing) + ".")
    chains = Counter((r["model"], r["ran"]) for r in rows if r["outcome"] == "fallback" and r["model"] != r["ran"])
    shadow = _query("SELECT COUNT(*) AS n FROM routing_decisions WHERE created_at >= ? AND NOT "
                    f"({LIVE}) AND (? IS NULL OR source_type = ?)", (since.isoformat(), caller, caller))
    return {
        "generated_at": now.isoformat(), "since": since.isoformat(), "days": days, "caller": caller,
        "callers": [{"name": name, "turns": count} for name, count in callers.most_common()],
        "baselines": sorted(m for m, price in pricing.pricing_table()["models"].items()
                            if "*" not in m and price["output_per_mtok"] > 0),
        "totals": {**_performance(rows), "shadow": shadow[0]["n"] if shadow else 0,
                   "paths": {"core": len(core), "cli": len(cli), "gateway": len(gateway)}},
        "savings": _savings(rows, baseline),
        "timeline": _timeline(rows, gateway, since, now, days),
        "models": models, "tasks": grouped("task"),
        "fallbacks": [{"from": a, "to": b, "count": n} for (a, b), n in chains.most_common(10)],
        "gateway_profiles": [{"name": n, "turns": c} for n, c in Counter(r["profile"] for r in gateway).most_common()],
        "providers": _providers(now), "cooldowns": cooldowns.active(),
        "alerts": alerts,
    }


# ── History ──────────────────────────────────────────────────────────────────

def _like(text: str) -> str:
    return "%" + re.sub(r"([%_\\])", r"\\\1", text) + "%"


def history(q: str = "", caller: Optional[str] = None, outcome: Optional[str] = None, days: int = 7,
            before: Optional[str] = None, limit: int = 25, now: Optional[datetime] = None) -> dict:
    """Newest live turns, a page at a time. ``q`` matches ids, tasks and models, never message text."""
    if days not in RANGES:
        raise BadQuery(f"days must be one of {', '.join(map(str, RANGES))}")
    if outcome and outcome not in OUTCOMES:
        raise BadQuery(f"outcome must be one of {', '.join(OUTCOMES)}")
    cursor = _parse(before) if before else None
    if before and cursor is None:
        raise BadQuery("before must be an ISO-8601 time")
    now = now or datetime.now(timezone.utc)
    until = (cursor or now + timedelta(minutes=5)).astimezone(timezone.utc)
    since = now - timedelta(days=days)
    limit = max(1, min(MAX_PAGE, limit))
    q = q.strip()[:100]
    pattern = _like(q)

    def matching(columns):
        return "(? = '' OR " + " OR ".join(f"{c} LIKE ? ESCAPE '\\'" for c in columns) + ")", (q, *[pattern] * len(columns))

    core, cli = [], []
    if caller not in {"cli-proxy", "gateway"}:
        where, args = matching(("id", "task_type", "selected_model", "fallback_model"))
        state = {"unrecorded": "outcome_success IS NULL", "failed": "outcome_success = 0",
                 "fallback": "outcome_success = 1 AND fallback_used = 1",
                 "success": "outcome_success = 1 AND COALESCE(fallback_used, 0) = 0"}.get(outcome or "", "1")
        core = [_core_row(r) for r in _query(
            f"SELECT {_CORE} FROM routing_decisions WHERE {LIVE} AND created_at >= ? AND created_at < ? "
            f"AND (? IS NULL OR COALESCE(source_type, 'unknown') = ?) AND {state} AND {where} "
            "ORDER BY created_at DESC, id LIMIT ?",
            (since.isoformat(), until.isoformat(), caller, caller, *args, limit + 1))]
    if caller in {None, "cli-proxy"}:
        where, args = matching(("('cli:' || id)", "category", "REPLACE(target, ':', '/')"))
        # A CLI outcome is derived from its failures, so it is filtered after reading.
        cli = [row for row in map(_cli_row, _query(
            f"SELECT {_CLI} FROM cli_proxy_turns WHERE created_at >= ? AND ROUND(created_at, 6) < ? AND {where} "
            "ORDER BY created_at DESC, id DESC", (since.timestamp(), round(until.timestamp(), 6), *args)))
            if not outcome or row["outcome"] == outcome][:limit + 1]
    rows = sorted(core + cli, key=lambda r: _parse(r["at"]), reverse=True)
    page = rows[:limit]
    return {"items": page, "next_before": page[-1]["at"] if len(rows) > limit else None}


def decision(decision_id: str) -> Optional[dict]:
    """One turn with the reasons for its route, or None."""
    if decision_id.startswith("cli:"):
        number = decision_id[4:]
        found = _query(f"SELECT {_CLI} FROM cli_proxy_turns WHERE id = ?", (int(number),)) if number.isdecimal() else []
        if not found:
            return None
        return {**_cli_row(found[0]), "reasons": [f"routed as {found[0]['category']} ({found[0]['reason']})"],
                "skipped": _failures(found[0]["failures_json"]), "scores": [], "planned_fallbacks": [], "feedback": []}
    found = _query(f"SELECT {_CORE}, reason, fallbacks, explain_json FROM routing_decisions WHERE id = ? AND {LIVE}", (decision_id,))
    if not found:
        return None
    row = found[0]
    explain = _json(row["explain_json"]) or {}
    classifier = explain.get("classifier") or {}
    return {
        **_core_row(row), "asked_task": row["asked_task"], "reasons": _json(row["reason"]) or [],
        "planned_fallbacks": _json(row["fallbacks"]) or [], "skipped": [],
        "classifier": {key: classifier.get(key) for key in ("source", "confidence")},
        "rules": explain.get("rules_triggered") or [],
        "scores": [{key: item.get(key) for key in ("model", "total")} for item in explain.get("model_scores") or []],
        "excluded": explain.get("exclusions") or {},
        "feedback": _query("SELECT verdict, corrected_task, model_verdict, preferred_model FROM route_feedback "
                           "WHERE decision_id = ? ORDER BY created_at", (row["id"],)),
    }
