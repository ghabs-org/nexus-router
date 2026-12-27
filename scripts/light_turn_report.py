#!/usr/bin/env python3
"""Show how the lighter model did on short, plain messages (docs/light-turns.md). Read-only.

Compares turns moved by `scoring.light_turns` with the other turns of the same period:
turns, success, first-try success, average latency and your feedback on the model.

    python scripts/light_turn_report.py [--days 7] [--json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.paths import ROUTER_DB_PATH  # noqa: E402

LIGHT = "COALESCE(d.mechanisms, '') LIKE '%\"light_turn\"%'"
WHERE = "COALESCE(NULLIF(d.mode, ''), 'route') = 'route' AND d.source_type = 'raw-user' AND d.created_at >= ?"
VERDICTS = ("ok", "too_cheap", "too_powerful")


def report(conn: sqlite3.Connection, days: int) -> dict:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    result = {name: {"turns": 0, "finished": 0, "success_rate": None, "first_try_rate": None, "avg_seconds": None,
                     "feedback": dict.fromkeys(VERDICTS, 0)} for name in ("light", "other")}
    for light, turns, finished, ok, first, latency in conn.execute(
            f"SELECT {LIGHT}, COUNT(*), COUNT(d.outcome_success), AVG(d.outcome_success), "
            "AVG(CASE WHEN d.outcome_success IS NOT NULL THEN d.outcome_success = 1 AND COALESCE(d.fallback_used, 0) = 0 END), "
            f"AVG(d.latency_ms) FROM routing_decisions d WHERE {WHERE} GROUP BY 1", (since,)):
        result["light" if light else "other"].update(
            turns=turns, finished=finished, success_rate=None if ok is None else round(ok, 3),
            first_try_rate=None if first is None else round(first, 3),
            avg_seconds=None if latency is None else round(latency / 1000))
    # A corrected answer can have several feedback rows: the last one counts.
    for light, verdict, count in conn.execute(
            f"SELECT {LIGHT}, f.model_verdict, COUNT(*) FROM routing_decisions d JOIN route_feedback f ON f.rowid = "
            "(SELECT rowid FROM route_feedback WHERE decision_id = d.id AND model_verdict <> '' "
            f"ORDER BY created_at DESC, rowid DESC LIMIT 1) WHERE {WHERE} GROUP BY 1, 2", (since,)):
        if verdict in VERDICTS:
            result["light" if light else "other"]["feedback"][verdict] = count
    return result


def render(result: dict, days: int) -> str:
    def percent(value):
        return "n/a" if value is None else f"{value:.0%}"

    lines = [f"Short-message rule, last {days} days"]
    for name, title in (("light", "Moved to the lighter model"), ("other", "All other turns")):
        row, verdicts = result[name], result[name]["feedback"]
        lines.append(f"{title}: {row['turns']} turns, {percent(row['success_rate'])} succeeded, "
                     f"{percent(row['first_try_rate'])} at the first try, average {row['avg_seconds'] or 'n/a'} s")
        lines.append(f"  Your feedback: {verdicts['ok']} ok, {verdicts['too_cheap']} too cheap, "
                     f"{verdicts['too_powerful']} too powerful")
    rated = sum(result["light"]["feedback"].values())
    if rated < 10:
        lines.append(f"Only {rated} moved turns are rated: too few to judge the rule.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    with closing(sqlite3.connect(f"file:{ROUTER_DB_PATH}?mode=ro", uri=True)) as conn:
        result = report(conn, args.days)
    print(json.dumps(result, indent=2) if args.json else render(result, args.days))


if __name__ == "__main__":
    main()
