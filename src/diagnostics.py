"""GET /diagnostics: one read-only snapshot of everything that makes routing go wrong.

Used by the plugin's `/route doctor` and the Nexus Studio router panel.
Holds no prompt text, credentials or session keys.
"""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import yaml

from . import cooldowns, correction_memory, db
from .health import load_provider_health
from .paths import LOCAL_CLASSIFIER_DIR, POLICIES_ROOT, RAW_CATALOG_FILE

STALE_REGISTRY = timedelta(hours=48)
STALE_HEALTH = timedelta(hours=1)
PLUGIN_WINDOW = timedelta(hours=24)
# Latest consecutive failures before an alert. Two direct messages in a row without
# their text means OpenClaw stopped calling the plugin's message hook (a gateway
# restart fixes it); single card or route-call failures happen, so those need three.
PLUGIN_STREAKS = {"message": 2, "card": 3, "route": 3}
# A provider whose last turns all failed, within the window. On 60 days of history, three in
# a row flagged only real outages, and the 35-hour one of 2026-12-17 after 71 minutes.
OUTAGE_STREAK = 3
OUTAGE_WINDOW = timedelta(hours=24)
QUOTA_FEEDS = ("openai", "openai-codex")
STALE_QUOTA = timedelta(hours=2)
STALE_BENCHMARKS = timedelta(days=3)


def _mtime(path: Path):
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime, timezone.utc)
    except OSError:
        return None


def _iso(value):
    return value.isoformat() if value else None


def _parse(value):
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _database() -> dict:
    try:
        with closing(db._connect()) as conn:
            version = conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
            since = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
            row = conn.execute(
                "SELECT COUNT(*) AS total, MAX(created_at) AS last_at, "
                "SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS week, "
                "SUM(CASE WHEN created_at >= ? AND outcome_success IS NOT NULL THEN 1 ELSE 0 END) AS week_outcomes "
                "FROM routing_decisions",
                (since, since),
            ).fetchone()
        week = row["week"] or 0
        return {
            "path": str(db.DB_PATH),
            "schema_version": version["value"] if version else None,
            "decisions": row["total"],
            "last_decision_at": row["last_at"],
            "decisions_7d": week,
            "outcome_fill_7d": round((row["week_outcomes"] or 0) / week, 3) if week else None,
        }
    except sqlite3.Error as exc:
        return {"path": str(db.DB_PATH), "error": str(exc)}


def _policies() -> dict:
    status = {}
    for path in sorted(Path(POLICIES_ROOT).glob("*.yaml")):
        try:
            yaml.safe_load(path.read_text())
            status[path.name] = "ok"
        except (OSError, yaml.YAMLError) as exc:
            status[path.name] = f"error: {exc}"
    return status


def _classifier() -> dict:
    try:
        from .local_classifier import get_local_classifier

        error = get_local_classifier().load_error
    except Exception as exc:  # optional ML deps missing
        error = f"import_failed: {exc}"
    return {"local_available": not error, "local_error": error, "artifact_dir": str(LOCAL_CLASSIFIER_DIR)}


def _when(value) -> str:
    parsed = _parse(value)
    return parsed.strftime("%d %b %H:%M UTC") if parsed else "?"


def _plugin_alert(kind: str, streak: int, since, detail) -> str:
    if kind == "message":
        return (
            f"OpenClaw stopped passing your messages to the router plugin: the last {streak} direct "
            f"messages (since {_when(since)}) arrived without their text, so routing and feedback "
            "cards can be skipped. Restart the gateway: systemctl --user restart openclaw-gateway"
        )
    if kind == "card":
        return f"Feedback cards are failing: the last {streak} could not be sent ({detail or 'error'}). Check nexus-bridge."
    return (
        f"The OpenClaw plugin's last {streak} router calls failed ({detail or 'error'}); "
        "those messages kept their default model."
    )


def _openclaw_plugin(now: datetime) -> dict:
    """What the OpenClaw plugin reported over the last 24h, and alerts for failure streaks."""
    events = db.load_plugin_events(now - PLUGIN_WINDOW)  # newest first
    summary: dict = {"last_event_at": events[0]["created_at"] if events else None, "alerts": []}
    for kind, threshold in PLUGIN_STREAKS.items():
        rows = [e for e in events if e["kind"] == kind]
        streak = next((i for i, e in enumerate(rows) if e["ok"]), len(rows))
        failing = rows[:streak]
        summary[kind] = {
            "ok_24h": sum(1 for e in rows if e["ok"]),
            "failed_24h": sum(1 for e in rows if not e["ok"]),
            "failure_streak": streak,
            "failing_since": failing[-1]["created_at"] if failing else None,
            "last_failure": failing[0]["detail"] if failing else None,
            "last_ok_at": next((e["created_at"] for e in rows if e["ok"]), None),
        }
        if streak >= threshold:
            summary["alerts"].append({
                "code": kind,
                "since": failing[-1]["created_at"],
                "count": streak,
                "message": _plugin_alert(kind, streak, failing[-1]["created_at"], failing[0]["detail"]),
            })
    return summary


def _benchmarks_measured():
    """Newest day the main benchmark source scored a model, or None.

    Rows shared with another source are left out: that source renews their date too.
    """
    db.ensure_schema()
    with db._connect() as conn:
        row = conn.execute("SELECT MAX(updated_at) FROM benchmark_model_scores WHERE source = 'artificialanalysis'").fetchone()
    return _parse(f"{row[0]}T00:00:00+00:00") if row and row[0] else None


def _outages(now: datetime, offered: Optional[set] = None) -> list[dict]:
    """Providers whose most recent turns all failed, counted for the model that ran.

    Models the router no longer offers do not count: removing them was the fix.
    """
    try:
        with closing(db._connect()) as conn:
            rows = conn.execute(
                f"SELECT created_at, {db.MODEL_THAT_RAN} AS model, selected_provider, outcome_success "
                "FROM routing_decisions WHERE outcome_success IS NOT NULL "
                "AND COALESCE(NULLIF(mode, ''), 'route') = 'route' AND created_at >= ? ORDER BY created_at DESC",
                ((now - OUTAGE_WINDOW).isoformat(),)).fetchall()
    except sqlite3.Error:
        return []
    streaks, recovered = {}, set()
    for row in rows:
        if offered and row["model"] not in offered:
            continue
        provider = row["model"].split("/", 1)[0] if "/" in row["model"] else row["selected_provider"]
        if row["outcome_success"]:
            recovered.add(provider)
        elif provider not in recovered:
            streak = streaks.setdefault(provider, {"provider": provider, "failures": 0, "since": None})
            streak.update(failures=streak["failures"] + 1, since=row["created_at"])
    return [s for s in streaks.values() if s["failures"] >= OUTAGE_STREAK]


def _correction_memory(now: datetime) -> dict:
    summary = correction_memory.summary()
    try:
        with closing(db._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM routing_decisions WHERE classifier_source='memory' AND created_at >= ?",
                ((now - timedelta(days=7)).isoformat(),),
            ).fetchone()
        summary["applied_7d"] = row["n"]
    except sqlite3.Error:
        summary["applied_7d"] = None
    return summary


def collect(router=None, cli_proxy=None) -> dict:
    now = datetime.now(timezone.utc)
    warnings = []

    registry = {"path": None, "updated_at": None, "models": None, "authed_models": None}
    if router is not None:
        updated = _mtime(router.registry_path)
        registry = {
            "path": str(router.registry_path),
            "updated_at": _iso(updated),
            "models": len(router._registry),
            "authed_models": sum(1 for m in router._registry if (m.get("availability") or {}).get("authed")),
        }
        if updated is None or now - updated > STALE_REGISTRY:
            warnings.append("model registry is older than 48h; run the catalog/registry refresh")
    catalog_updated = _mtime(RAW_CATALOG_FILE)

    health = load_provider_health()
    controls = db.load_providers()
    providers = {}
    for name in sorted(set(health) | set(controls)):
        h, c = health.get(name), controls.get(name, {})
        providers[name] = {
            "enabled": bool(c.get("enabled")),
            "status": c.get("status"),
            "health_status": c.get("health_status"),
            "health_score": h.health_score if h else None,
            "auth": h.auth if h else None,
            "quota": h.quota if h else None,
            "cooldown_until": (h.rate_limit_cooldown_until if h else None) or c.get("cooldown_until"),
            "last_check_at": h.last_check_at if h else None,
        }
        if c.get("enabled") and h and h.health_score < 0.3:
            warnings.append(f"provider {name} is enabled but unhealthy ({h.health_score:.2f})")
    checks = [t for t in (_parse(p["last_check_at"]) for p in providers.values()) if t]
    last_check = max(checks) if checks else None
    if last_check is None or now - last_check > STALE_HEALTH:
        warnings.append("provider health/quota not refreshed in the last hour (quota-sync timer?)")

    outages = _outages(now, {m.get("id") for m in router._registry} if router is not None else None)
    warnings += [f"{o['provider']}: the last {o['failures']} turns all failed (since {_when(o['since'])})" for o in outages]
    for name in QUOTA_FEEDS:
        measured = _parse(health[name].quota_updated_at) if name in health else None
        if measured and now - measured > STALE_QUOTA:
            warnings.append(f"{name} quota was last measured {_when(measured.isoformat())} (quota-collect timer?)")

    scored = _benchmarks_measured()
    if scored and now - scored > STALE_BENCHMARKS:
        warnings.append(f"benchmark scores were last updated on {scored:%-d %b}; model ranking is out of date (benchmark-sync)")

    policies = _policies()
    warnings += [f"policy {name}: {state}" for name, state in policies.items() if state != "ok"]
    classifier = _classifier()
    if not classifier["local_available"]:
        warnings.append("local classifier unavailable; routing falls back to Jev/heuristics")
    database = _database()
    if "error" in database:
        warnings.append(f"database: {database['error']}")
    plugin = _openclaw_plugin(now)
    warnings += [alert["message"] for alert in plugin["alerts"]]

    experiment = ((router._routing if router is not None else {}) or {}).get("experiment") or {}
    return {
        "generated_at": now.isoformat(),
        "warnings": warnings,
        "registry": registry,
        "raw_catalog_updated_at": _iso(catalog_updated),
        "classifier": classifier,
        "database": database,
        "policies": policies,
        "providers": providers,
        "quota_sync_last_check_at": _iso(last_check),
        "model_cooldowns": cooldowns.active(),
        "experiment": {
            "id": experiment.get("id"),
            "split": experiment.get("split", 0.5) if experiment.get("id") else None,
            "variants": list(experiment.get("variants") or {})[:2],
        } if experiment.get("id") else None,
        "cli_proxy": cli_proxy.summary() if cli_proxy is not None else None,
        "openclaw_plugin": plugin,
        "outages": outages,
        "correction_memory": _correction_memory(now),
    }
