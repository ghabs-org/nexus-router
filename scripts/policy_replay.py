#!/usr/bin/env python3
"""Replay recorded routing inputs against two policies, without touching production state.

    python scripts/policy_replay.py snapshot --out snap.json [--db DB] [--registry FILE] [--days 30]
    python scripts/policy_replay.py snapshot --golden --out snap.json
    python scripts/policy_replay.py compare --snapshot snap.json --candidate routing-new.yaml
        [--baseline policies/routing.yaml] [--baseline-registry F] [--candidate-registry F] [--json] [--check]

A snapshot holds classifier results, numeric signals, outcomes, health and learned
statistics at one instant. It holds no message text and no decision, session or user id.

Outcomes were observed for the model that ran. When a policy picks another model the
outcome is reported as unavailable, never inferred. Cost, latency and quality for such
picks are estimates, labelled as such, over inputs where both sides have one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import db, health, pricing  # noqa: E402
from src.complexity import ComplexitySignal, assess  # noqa: E402
from src.escalation import is_correction  # noqa: E402
from src.paths import ARTIFACTS_ROOT, POLICIES_ROOT, REGISTRY_FILE, ROUTER_DB_PATH  # noqa: E402
from src.router import Router  # noqa: E402
from src.types import ClassifierOutput, PreSignals, ProviderHealth  # noqa: E402

VERSION = 1
# Advisory unless --check is given; see docs/policy-replay.md before enforcing them.
THRESHOLDS = {
    "new_unroutable": 0,        # inputs only the candidate cannot route
    "changed_share": 0.30,
    "quality_drop": 0.02,       # mean task benchmark, 0-1 scale, worst task
    "cost_increase": 0.10,      # relative, whole replay
    "latency_increase": 0.25,   # relative, whole replay
}
MIN_PAIRED = 20  # below this many paired estimates a threshold is "unknown", not passed
SIGNALS = ("has_image", "has_code", "has_diff", "has_logs", "estimated_tokens")
CLASSIFIER = ("task_type", "subtype", "complexity", "cost_profile", "detected_language")


# ── Snapshot ─────────────────────────────────────────────────────────────────

def _input(row: dict) -> dict:
    explain = json.loads(row.get("explain_json") or "{}") or {}
    correction = (explain.get("classifier") or {}).get("correction_memory") or {}
    text = row.get("message_text") or ""
    signals = PreSignals(**{k: int(row[k] or 0) if k == "estimated_tokens" else bool(row[k]) for k in SIGNALS},
                         message_length=len(text))  # not stored on the decision
    return {
        "classifier": {**{k: row[k] for k in CLASSIFIER}, "confidence": float(row["classifier_confidence"] or 0.0),
                       **{k: bool(row[k]) for k in ("needs_tools", "needs_vision", "needs_long_context")}},
        "source": correction.get("from_source") or row["classifier_source"],
        "route_mode": row["route_mode"],
        "pre_signals": asdict(signals),
        "signals": {**asdict(assess(text, signals)), "correction": is_correction(text)} if text else None,
        "observed": {
            "model": row["selected_model"], "success": row["outcome_success"], "fallback": bool(row["fallback_used"]),
            "latency_ms": row["latency_ms"], "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
        },
    }


def take_snapshot(db_path: Path, registry: Path, days: int, limit: int) -> dict:
    """Everything a replay needs, read from a private copy of the database."""
    now = datetime.now(timezone.utc)
    original = db.DB_PATH
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "router.sqlite"
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as live, closing(sqlite3.connect(copy)) as target:
            live.backup(target)
        try:
            # Loading health rewrites decayed scores: only ever into the copy.
            db.DB_PATH = copy
            providers = {k: asdict(v) for k, v in health.load_provider_health().items()}
            learned, metadata = db.load_model_stats(), db.load_model_metadata()
            with closing(db._connect()) as conn:
                rows = [dict(r) for r in conn.execute(
                    "SELECT * FROM routing_decisions WHERE julianday(created_at) >= julianday(?) "
                    "AND COALESCE(classifier_source, '') NOT IN ('hq_phone', 'unidentified_a2a') "
                    "ORDER BY created_at DESC, id LIMIT ?", ((now - timedelta(days=days)).isoformat(), limit))]
        finally:
            db.DB_PATH = original
    fitted = ARTIFACTS_ROOT / "scorer" / "fitted_weights.active.json"
    return {"version": VERSION, "now": now.isoformat(), "source": "routing_decisions", "days": days,
            "inputs": [_input(row) for row in reversed(rows)], "health": providers, "learned_stats": learned,
            "model_metadata": metadata, "fitted_weights": json.loads(fitted.read_text()) if fitted.exists() else None,
            "registry": json.loads(registry.read_text())["models"]}


def golden_snapshot() -> dict:
    """The committed golden prompts on their fixed lab models: no local state involved."""
    from scripts.golden_route_eval import GOLDEN_PATH, _health, _models

    inputs = []
    for row in json.loads(GOLDEN_PATH.read_text()):
        text = str(row.get("prompt") or "")
        inputs.append({
            "classifier": asdict(ClassifierOutput(
                task_type=str(row.get("expected_task") or "general_chat"), complexity=str(row.get("complexity") or "medium"),
                cost_profile=str(row.get("cost_profile") or "balanced"), confidence=float(row.get("confidence") or 0.82))),
            "source": "local", "route_mode": str(row.get("route_mode") or "auto"), "pre_signals": asdict(PreSignals()),
            "signals": {**asdict(assess(text)), "correction": is_correction(text)} if text else None, "observed": None,
        })
    return {"version": VERSION, "now": "2026-01-01T00:00:00+00:00", "source": "golden_route_set", "days": None,
            "inputs": inputs, "health": {k: asdict(v) for k, v in _health().items()}, "learned_stats": {},
            "model_metadata": {}, "fitted_weights": None, "registry": _models()}


# ── Replay ───────────────────────────────────────────────────────────────────

def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def replay(snapshot: dict, policy: Path, registry: list | None = None) -> list[dict]:
    """One pick per input. The router runs on the snapshot alone and cannot write."""
    if snapshot.get("version") != VERSION:
        raise ValueError(f"Unsupported snapshot version: {snapshot.get('version')}")
    if not policy.is_file():
        raise ValueError(f"Policy not found: {policy}")
    state = {"health": {k: ProviderHealth(**v) for k, v in snapshot["health"].items()},
             "learned_stats": snapshot["learned_stats"], "model_metadata": snapshot["model_metadata"],
             "fitted_weights": snapshot["fitted_weights"], "now": datetime.fromisoformat(snapshot["now"])}
    with tempfile.TemporaryDirectory() as folder:
        catalog = Path(folder) / "models.json"
        catalog.write_text(json.dumps({"models": snapshot["registry"] if registry is None else registry}))
        router = Router(registry_path=catalog, routing_path=policy, persist=False, snapshot=state)
        router._use_routing_policy = True  # the deployment enables it; a replay compares policies
        picks = []
        for index, item in enumerate(snapshot["inputs"]):
            signals = dict(item["signals"] or {})
            corrected = signals.pop("correction", False)
            signal = ComplexitySignal(**{**signals, "reasons": tuple(signals["reasons"])}) if signals else None
            try:
                decision = router.route(
                    ClassifierOutput(**item["classifier"]), PreSignals(**item["pre_signals"]),
                    route_mode=item["route_mode"], classifier_source=item["source"], dry_run=True,
                    experiment_key=f"replay:{index}", message_signals=(signal, corrected) if signal else None)
            except RuntimeError as exc:
                if not str(exc).startswith("No eligible "):
                    raise
                picks.append({"model": None})
                continue
            top = next(s for s in decision.all_scores if s.model_id == decision.selected_model and not s.excluded)
            picks.append({"model": decision.selected_model, "provider": decision.selected_provider,
                          "task": decision.task_type, "quality": top.benchmark_score})
    return picks


def _estimates(item: dict, pick: dict, learned: dict) -> dict:
    """What the catalog, tariffs and earlier turns say about a pick; None where they say nothing."""
    if pick["model"] is None:
        return {"cost_usd": None, "latency_ms": None, "quality": None}
    seen = item["observed"] or {}
    cost, _ = pricing.estimate(pick["model"], pick["provider"], seen.get("input_tokens"), seen.get("output_tokens"))
    if seen.get("input_tokens") is None and seen.get("output_tokens") is None:
        cost = None  # a subscription's zero says nothing about a turn without recorded usage
    latency = ((learned.get(pick["model"]) or {}).get("turn_latency") or {}).get(pick["task"]) or {}
    return {"cost_usd": cost, "latency_ms": latency.get("median_ms"), "quality": pick["quality"]}


def _observations(items: list[dict], picks: list[dict]) -> dict:
    """Recorded outcomes of the inputs where this policy picks the model that actually ran."""
    ran = [i["observed"] for i, p in zip(items, picks)
           if i["observed"] and i["observed"]["success"] is not None and i["observed"]["model"] == p["model"]]
    direct = [o for o in ran if not o["fallback"]]
    latencies = [o["latency_ms"] for o in direct if o["latency_ms"]]
    return {"available": len(ran), "unavailable": len(items) - len(ran),
            "success_rate": round(sum(bool(o["success"]) for o in direct) / len(direct), 4) if direct else None,
            "fallback_rate": round(sum(o["fallback"] for o in ran) / len(ran), 4) if ran else None,
            "median_latency_ms": statistics.median(latencies) if latencies else None}


def _summary(items: list[dict], before: list[dict], after: list[dict], learned: dict) -> dict:
    moves = Counter((b["model"], a["model"]) for b, a in zip(before, after) if b["model"] != a["model"])
    estimated = {}
    pairs = [(_estimates(i, b, learned), _estimates(i, a, learned)) for i, b, a in zip(items, before, after)]
    for key in ("cost_usd", "latency_ms", "quality"):
        both = [(b[key], a[key]) for b, a in pairs if b[key] is not None and a[key] is not None]
        estimated[key] = {
            "paired": len(both), "unavailable": len(items) - len(both),
            "baseline_mean": round(statistics.fmean(b for b, _ in both), 6) if both else None,
            "candidate_mean": round(statistics.fmean(a for _, a in both), 6) if both else None,
        }
    return {
        "inputs": len(items), "changed": sum(moves.values()),
        "unroutable": {"baseline": sum(p["model"] is None for p in before), "candidate": sum(p["model"] is None for p in after)},
        "changes": [{"from": b, "to": a, "count": n} for (b, a), n in sorted(moves.items(), key=lambda m: (-m[1], str(m[0])))[:10]],
        "estimated": estimated,
        "observed": {"baseline": _observations(items, before), "candidate": _observations(items, after)},
    }


def _verdicts(total: dict, tasks: dict, before: list[dict], after: list[dict]) -> dict:
    def relative(key):
        row = total["estimated"][key]
        if row["paired"] < MIN_PAIRED or not row["baseline_mean"]:
            return None
        return row["candidate_mean"] / row["baseline_mean"] - 1

    drops = [t["estimated"]["quality"]["baseline_mean"] - t["estimated"]["quality"]["candidate_mean"]
             for t in tasks.values() if t["estimated"]["quality"]["paired"] >= MIN_PAIRED]
    values = {
        "new_unroutable": sum(b["model"] is not None and a["model"] is None for b, a in zip(before, after)),
        "changed_share": total["changed"] / total["inputs"] if total["inputs"] else None,
        "quality_drop": max(drops) if drops else None,
        "cost_increase": relative("cost_usd"), "latency_increase": relative("latency_ms"),
    }
    return {key: {"value": None if value is None else round(value, 4), "limit": THRESHOLDS[key],
                  "verdict": "unknown" if value is None else "pass" if value <= THRESHOLDS[key] else "fail"}
            for key, value in values.items()}


def compare(snapshot: dict, baseline: Path, candidate: Path, baseline_registry: list | None = None,
            candidate_registry: list | None = None) -> dict:
    before = replay(snapshot, baseline, baseline_registry)
    after = replay(snapshot, candidate, candidate_registry)
    items = snapshot["inputs"]
    groups = defaultdict(list)
    for index, item in enumerate(items):
        groups[item["classifier"]["task_type"]].append(index)

    def summarize(indexes):
        return _summary([items[i] for i in indexes], [before[i] for i in indexes], [after[i] for i in indexes], snapshot["learned_stats"])

    total, tasks = summarize(range(len(items))), {task: summarize(ids) for task, ids in sorted(groups.items())}
    recorded = [(i["observed"]["model"], p["model"]) for i, p in zip(items, before) if i["observed"]]
    return {
        "snapshot": {"sha256": _digest(snapshot), "source": snapshot["source"], "now": snapshot["now"], "inputs": len(items)},
        "baseline": {"policy": hashlib.sha256(baseline.read_bytes()).hexdigest()[:16], "registry": _digest(baseline_registry or snapshot["registry"])},
        "candidate": {"policy": hashlib.sha256(candidate.read_bytes()).hexdigest()[:16], "registry": _digest(candidate_registry or snapshot["registry"])},
        # Callers may send their own catalog, which is not recorded, so this is rarely 1.0.
        "baseline_reproduces_recorded_pick": round(sum(a == b for a, b in recorded) / len(recorded), 4) if recorded else None,
        "total": total, "by_task": tasks, "thresholds": _verdicts(total, tasks, before, after),
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

def render(report: dict) -> str:
    def show(value):
        return "n/a" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)

    total = report["total"]
    lines = [f"Replayed {total['inputs']} inputs from {report['snapshot']['source']} (snapshot {report['snapshot']['sha256']})",
             f"Baseline repeats the recorded pick on {show(report['baseline_reproduces_recorded_pick'])} of them", ""]
    for name, row in [("all", total), *report["by_task"].items()]:
        lines.append(f"{name}: {row['changed']}/{row['inputs']} routes change")
        lines += [f"    {c['count']}x {c['from']} -> {c['to']}" for c in row["changes"][:3]] if name != "all" else []
        lines += [f"    estimated {key}: {show(e['baseline_mean'])} -> {show(e['candidate_mean'])}  ({e['paired']} paired, {e['unavailable']} unavailable)"
                  for key, e in row["estimated"].items()] if row["changed"] or name == "all" else []
        if name == "all":
            for side in ("baseline", "candidate"):
                o = row["observed"][side]
                lines.append(f"    observed, {side}: success {show(o['success_rate'])}, fallback {show(o['fallback_rate'])}, "
                             f"median {show(o['median_latency_ms'])} ms  ({o['available']} recorded, {o['unavailable']} unavailable)")
    lines.append("")
    lines += [f"{v['verdict']:8}{key}: {show(v['value'])} (limit {v['limit']})" for key, v in report["thresholds"].items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snapshot")
    snap.add_argument("--out", type=Path, required=True)
    snap.add_argument("--golden", action="store_true", help="use the committed golden set instead of the database")
    snap.add_argument("--db", type=Path, default=ROUTER_DB_PATH)
    snap.add_argument("--registry", type=Path, default=REGISTRY_FILE)
    snap.add_argument("--days", type=int, default=30)
    snap.add_argument("--limit", type=int, default=2000)
    comp = commands.add_parser("compare")
    comp.add_argument("--snapshot", type=Path, required=True)
    comp.add_argument("--baseline", type=Path, default=POLICIES_ROOT / "routing.yaml")
    comp.add_argument("--candidate", type=Path, required=True)
    comp.add_argument("--baseline-registry", type=Path)
    comp.add_argument("--candidate-registry", type=Path)
    comp.add_argument("--json", action="store_true")
    comp.add_argument("--check", action="store_true", help="exit 1 when a threshold fails")
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            snapshot = golden_snapshot() if args.golden else take_snapshot(args.db, args.registry, args.days, args.limit)
            with os.fdopen(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
                json.dump(snapshot, file, default=str)
            print(f"{len(snapshot['inputs'])} inputs, {len(snapshot['registry'])} models -> {args.out}")
            return 0
        registries = [json.loads(p.read_text())["models"] if p else None for p in (args.baseline_registry, args.candidate_registry)]
        report = compare(json.loads(args.snapshot.read_text()), args.baseline, args.candidate, *registries)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"policy replay failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else render(report))
    return int(args.check and any(v["verdict"] == "fail" for v in report["thresholds"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
