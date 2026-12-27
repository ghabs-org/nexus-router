"""Per-model circuit breaker, persisted in SQLite.

Provider-wide trouble (429, auth) stays in provider health. This catches one
model failing on one scope (advisory task type, or CLI call category) while
the rest of its provider is fine: N failures inside a window -> cooldown.

A model that fails every advisory turn, but hours apart, never fills that
window. `record_turn` therefore also counts failures in a row over all task
types, and blocks the model for hours once there are `repeat_failures` of them.
"""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import yaml

from . import db
from .paths import POLICIES_ROOT

DEFAULTS = {
    "failures": 3, "window_seconds": 60, "cooldown_seconds": 300,
    # 0 turns the repeat block off; routing.yaml opts in.
    "repeat_failures": 0, "repeat_block_seconds": 3600, "repeat_block_max_seconds": 86400,
}
ALL_TASKS = "*"  # scope of the repeat block's row


def config() -> dict:
    """Thresholds from routing.yaml's `cooldowns`, re-read when the file changes."""
    path = POLICIES_ROOT / "routing.yaml"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = None
    return _config(mtime)


@lru_cache(maxsize=4)
def _config(mtime) -> dict:
    try:
        with open(POLICIES_ROOT / "routing.yaml") as file:
            raw = (yaml.safe_load(file) or {}).get("cooldowns") or {}
    except (OSError, yaml.YAMLError):
        raw = {}
    return {key: float(raw.get(key, value)) for key, value in DEFAULTS.items()}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def record_failure(model: str, scope: str) -> bool:
    """Count one failure; returns True when this failure opened a cooldown."""
    cfg, now = config(), _now()
    with closing(db._connect()) as conn, conn:
        row = conn.execute(
            "SELECT failures, window_started_at FROM model_cooldowns WHERE model=? AND scope=?",
            (model, scope),
        ).fetchone()
        failures, started = 1, now
        if row and now - datetime.fromisoformat(row["window_started_at"]) <= timedelta(seconds=cfg["window_seconds"]):
            failures, started = row["failures"] + 1, datetime.fromisoformat(row["window_started_at"])
        tripped = failures >= cfg["failures"]
        conn.execute(
            """INSERT INTO model_cooldowns (model, scope, failures, window_started_at, cooldown_until)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(model, scope) DO UPDATE SET failures=excluded.failures,
                 window_started_at=excluded.window_started_at,
                 cooldown_until=COALESCE(excluded.cooldown_until, model_cooldowns.cooldown_until)""",
            (
                model, scope,
                0 if tripped else failures,  # after a trip the next window starts clean
                (now if tripped else started).isoformat(),
                (now + timedelta(seconds=cfg["cooldown_seconds"])).isoformat() if tripped else None,
            ),
        )
    return tripped


def record_success(model: str, scope: str) -> None:
    with closing(db._connect()) as conn, conn:
        conn.execute("DELETE FROM model_cooldowns WHERE model=? AND scope=?", (model, scope))


def record_turn(model: str, scope: str, success: bool) -> None:
    """One advisory turn: feeds the short cooldown and the repeat block."""
    if success:
        record_success(model, scope)
        record_success(model, ALL_TASKS)
        return
    record_failure(model, scope)
    cfg, now = config(), _now()
    limit = int(cfg["repeat_failures"])
    if limit <= 0:
        return
    with closing(db._connect()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")  # two failures at once must both count
        row = conn.execute(
            "SELECT failures, cooldown_until FROM model_cooldowns WHERE model=? AND scope=?", (model, ALL_TASKS),
        ).fetchone()
        if row and row["cooldown_until"] and datetime.fromisoformat(row["cooldown_until"]) > now:
            return  # a turn that began before the block says nothing new
        failures = (row["failures"] if row else 0) + 1
        until = None
        if failures >= limit:
            # Each failed retry after a block doubles the next one.
            seconds = min(cfg["repeat_block_seconds"] * 2 ** min(failures - limit, 30), cfg["repeat_block_max_seconds"])
            until = (now + timedelta(seconds=seconds)).isoformat()
        conn.execute(
            """INSERT INTO model_cooldowns (model, scope, failures, window_started_at, cooldown_until)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(model, scope) DO UPDATE SET failures=excluded.failures,
                 window_started_at=excluded.window_started_at, cooldown_until=excluded.cooldown_until""",
            (model, ALL_TASKS, failures, now.isoformat(), until),
        )


def active(scope: str | None = None) -> list[dict]:
    """Cooldowns still in force, optionally for one scope."""
    sql = "SELECT model, scope, cooldown_until FROM model_cooldowns WHERE cooldown_until IS NOT NULL AND julianday(cooldown_until) > julianday(?)"
    args: tuple = (_now().isoformat(),)
    if scope is not None:
        sql, args = sql + " AND scope=?", args + (scope,)
    try:
        with closing(db._connect()) as conn:
            return [dict(row) for row in conn.execute(sql + " ORDER BY julianday(cooldown_until)", args)]
    except sqlite3.OperationalError:  # schema not created yet: nothing is cooling
        return []


def cooling_models(scope: str) -> set[str]:
    return {row["model"] for row in active(scope)}


def blocked_models() -> set[str]:
    """Models set aside for failing repeatedly, whatever the task type."""
    if config()["repeat_failures"] <= 0:
        return set()
    return cooling_models(ALL_TASKS)


if __name__ == "__main__":  # self-check against a throwaway DB
    import tempfile
    from pathlib import Path

    db.DB_PATH = Path(tempfile.mkdtemp()) / "router.sqlite"
    db.ensure_schema()
    assert not record_failure("p/m", "coding") and not record_failure("p/m", "coding")
    assert record_failure("p/m", "coding") and cooling_models("coding") == {"p/m"}
    assert cooling_models("reasoning") == set()
    record_success("p/m", "coding")
    assert cooling_models("coding") == set()
    print("cooldowns ok")
