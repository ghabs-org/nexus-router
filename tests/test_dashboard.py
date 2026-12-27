"""Router dashboard: totals match the rows, callers stay apart, nothing private leaves."""

import json
import re
import shutil
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from src import cooldowns, dashboard, db, pricing, server

NOW = datetime(2026, 5, 20, 12, 30, tzinfo=timezone.utc)
TARIFFS = {"source": "test", "subscription_providers": ["flat"], "models": {
    "lab/paid": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
    "lab/reference": {"input_per_mtok": 10.0, "output_per_mtok": 20.0},
    "free/*": {"input_per_mtok": 0.0, "output_per_mtok": 0.0}}}
SECRET = "zanzibar-secret"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    monkeypatch.setattr(pricing, "pricing_table", lambda: TARIFFS)
    monkeypatch.setattr(dashboard, "DEFAULT_BASELINE", "lab/reference")
    db.ensure_schema()

    def core(ident, *, hours=1, caller="chat", model="lab/paid", success=1, fallback=None, tokens=(1_000_000, 0),
             latency=1000, mode="route", task="coding"):
        with db._connect() as conn:
            conn.execute(
                "INSERT INTO routing_decisions (id, created_at, source_type, source_tag, task_type, selected_model, "
                "selected_provider, outcome_success, fallback_used, fallback_model, latency_ms, input_tokens, output_tokens, "
                "mode, message_text, nexus_issue_id, reason, explain_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident, (NOW - timedelta(hours=hours)).isoformat(), caller, f"tag-{SECRET}", task, model, model.split("/")[0],
                 success, int(fallback is not None), fallback, latency, tokens[0], tokens[1], mode, f"text {SECRET}",
                 f"issue-{SECRET}", json.dumps(["because"]), json.dumps({"classifier": {"source": "local", "confidence": 0.9},
                 "model_scores": [{"model": model, "total": 0.5}], "exclusions": {"not_authed": 2}, "unlisted": SECRET})))

    def cli(target="flat:one", failures=(), status=200, hours=1):
        with db._connect() as conn:
            conn.execute(
                "INSERT INTO cli_proxy_turns (created_at, session, category, reason, target, failures_json, http_status, latency_ms, "
                "input_tokens, output_tokens) VALUES (?,?,?,?,?,?,?,?,?,?)",
                ((NOW - timedelta(hours=hours)).timestamp(), SECRET, "MAIN_EXECUTION", "stateful_default", target,
                 json.dumps(list(failures)), status, 3000, 500_000, 0))

    def gateway(principal, profile="standard"):
        with db._connect() as conn:
            conn.execute("INSERT INTO gateway_turns (created_at, principal, session, profile, target) VALUES (?,?,?,?,?)",
                         ((NOW - timedelta(hours=1)).timestamp(), principal, SECRET, profile, "lab:hidden-target"))

    store.core, store.cli, store.gateway = core, cli, gateway
    return store


def test_empty_database_is_unknown_not_zero(store):
    data = dashboard.overview(now=NOW)
    totals = data["totals"]
    assert totals["turns"] == 0
    assert [totals[k] for k in ("first_try_rate", "fallback_rate", "median_ms", "cost_usd")] == [None] * 4
    assert data["savings"]["saved_usd"] is None
    assert len(data["timeline"]) == 7 and not any(b["core"] for b in data["timeline"])
    assert dashboard.history(now=NOW) == {"items": [], "next_before": None}


def test_totals_match_the_fixture_rows(store):
    store.core("ok-1", latency=1000)
    store.core("ok-2", latency=3000, tokens=(None, None))
    store.core("rescued", fallback="free/backup", latency=9000)
    store.core("failed", success=0, latency=None)
    store.core("open", success=None, latency=None, tokens=(None, None))
    store.core("shadowed", mode="shadow")
    store.core("old", hours=24 * 8)
    store.cli()
    store.cli(failures=["flat:one: unhealthy_or_disabled"])
    store.cli(target="free:two", failures=["lab:paid: HTTP 529"])
    data = dashboard.overview(days=7, now=NOW)
    totals = data["totals"]
    assert (totals["turns"], totals["shadow"], totals["paths"]) == (8, 1, {"core": 5, "cli": 3, "gateway": 0})
    # Recorded: ok-1, ok-2, rescued, failed and three CLI turns. A skipped target is not a fallback.
    assert totals["outcomes"] == 7
    assert totals["first_try_rate"] == round(4 / 7, 4)
    assert totals["fallback_rate"] == round(2 / 7, 4)
    assert totals["answered_rate"] == round(6 / 7, 4)
    assert totals["median_ms"] == 3000
    # Paid: ok-1 and failed at $1. Free or flat: rescued and the CLI turns. Unknown: ok-2 and open.
    assert (totals["cost_usd"], totals["priced_turns"]) == (2.0, 6)
    assert {(f["from"], f["to"]): f["count"] for f in data["fallbacks"]} == {("lab/paid", "free/backup"): 1, ("lab/paid", "free/two"): 1}
    assert sum(b["core"] + b["cli"] for b in data["timeline"]) == totals["turns"]
    for group in ("models", "tasks"):
        assert sum(row["turns"] for row in data[group]) == totals["turns"]
        assert sum(row["cost_usd"] or 0 for row in data[group]) == totals["cost_usd"]


def test_savings_use_the_same_tokens_and_skip_unknown_prices(store):
    store.core("paid")
    store.core("free", model="free/a")
    store.core("unpriced", model="lab/unpriced")
    store.core("no-tokens", tokens=(None, None))
    saving = dashboard.overview(now=NOW)["savings"]
    assert saving == {"baseline": "lab/reference", "turns": 2, "actual_usd": 1.0, "baseline_usd": 20.0, "saved_usd": 19.0}
    assert dashboard.overview(baseline="lab/paid", now=NOW)["savings"]["saved_usd"] == 1.0
    with pytest.raises(dashboard.BadQuery):
        dashboard.overview(baseline="lab/unpriced", now=NOW)


def test_callers_do_not_mix(store):
    store.core("a-1", caller="alpha", model="lab/paid", task="coding")
    store.core("b-1", caller="beta", model="lab/beta-only", task="reasoning", fallback="lab/beta-backup")
    store.core("b-2", caller="beta", mode="shadow")
    store.cli(target="flat:cli-only")
    store.gateway("someone")
    alpha = dashboard.overview(caller="alpha", now=NOW)
    assert alpha["totals"]["paths"] == {"core": 1, "cli": 0, "gateway": 0} and alpha["totals"]["shadow"] == 0
    scoped = json.dumps({k: v for k, v in alpha.items() if k != "callers"})
    assert not re.search("beta|cli-only", scoped)
    assert [r["id"] for r in dashboard.history(caller="alpha", now=NOW)["items"]] == ["a-1"]
    assert dashboard.history(q="beta", caller="alpha", now=NOW)["items"] == []
    assert [r["caller"] for r in dashboard.history(caller="cli-proxy", now=NOW)["items"]] == ["cli-proxy"]
    assert dashboard.history(caller="gateway", now=NOW)["items"] == []


def test_nothing_private_is_returned_or_searchable(store):
    store.core("one")
    store.cli(failures=[f"lab:paid: upstream said {SECRET}"])
    store.gateway(f"principal-{SECRET}")
    page = dashboard.history(now=NOW)
    details = [dashboard.decision(row["id"]) for row in page["items"]]
    everything = json.dumps([dashboard.overview(now=NOW), page, details])
    assert SECRET not in everything and "hidden-target" not in everything
    assert details[0] and details[1] and {"model": "lab/paid", "reason": "error"} in [s for d in details for s in d["skipped"]]
    assert dashboard.history(q=SECRET, now=NOW)["items"] == []
    assert dashboard.overview(now=NOW)["gateway_profiles"] == [{"name": "standard", "turns": 1}]


def test_history_pages_filters_and_escapes(store):
    for index in range(7):
        store.core(f"row-{index}", hours=index + 1, success=index % 2)
    store.cli(hours=2.5)
    seen, before = [], None
    while True:
        page = dashboard.history(limit=3, before=before, now=NOW)
        seen += [r["id"] for r in page["items"]]
        before = page["next_before"]
        if not before:
            break
    assert seen == ["row-0", "row-1", "cli:1", "row-2", "row-3", "row-4", "row-5", "row-6"]
    assert {r["outcome"] for r in dashboard.history(outcome="failed", now=NOW)["items"]} == {"failed"}
    assert [r["id"] for r in dashboard.history(q="row-3", now=NOW)["items"]] == ["row-3"]
    assert [r["id"] for r in dashboard.history(q="flat/one", now=NOW)["items"]] == ["cli:1"]
    assert dashboard.history(q="%", now=NOW)["items"] == dashboard.history(q="row_", now=NOW)["items"] == []
    for bad in ({"days": 2}, {"outcome": "nope"}, {"before": "yesterday"}):
        with pytest.raises(dashboard.BadQuery):
            dashboard.history(now=NOW, **bad)


def test_old_health_is_marked_and_expired_cooldowns_are_gone(store):
    now = datetime.now(timezone.utc)
    with db._connect() as conn:
        conn.execute("DELETE FROM provider_health_state")
        conn.execute("UPDATE providers SET enabled=0, status='disabled'")
        for name, age, cooldown in (("nvidia", 0, 5), ("openrouter", 90, -5)):
            conn.execute("UPDATE providers SET enabled=1, status='enabled', auth_status='ok', quota_status='healthy', last_check_at=?, "
                         "cooldown_until=? WHERE provider=?", ((now - timedelta(minutes=age)).isoformat(),
                                                               (now + timedelta(minutes=cooldown)).isoformat(), name))
        conn.execute("INSERT INTO model_cooldowns VALUES ('lab/cooling','coding',0,?,?)", (now.isoformat(), (now + timedelta(minutes=1)).isoformat()))
        conn.execute("INSERT INTO model_cooldowns VALUES ('lab/recovered','coding',0,?,?)", (now.isoformat(), (now - timedelta(minutes=1)).isoformat()))
    data = dashboard.overview(now=now)
    rows = {p["provider"]: p for p in data["providers"]["enabled"]}
    assert set(rows) == {"nvidia", "openrouter"} and data["providers"]["disabled"] > 0
    assert (rows["nvidia"]["stale"], rows["openrouter"]["stale"]) == (False, True)
    assert rows["nvidia"]["cooldown_until"] and rows["openrouter"]["cooldown_until"] is None
    assert [c["model"] for c in data["cooldowns"]] == ["lab/cooling"]


@pytest.mark.parametrize("days,buckets", [(1, 24), (7, 7), (30, 30), (90, 90)])
def test_every_period_covers_its_whole_range(store, days, buckets):
    store.core("newest", hours=0)
    store.core("oldest", hours=(24 * (days - 1) + 12) if days > 1 else 23)
    timeline = dashboard.overview(days=days, now=NOW)["timeline"]
    assert len(timeline) == buckets
    assert timeline[0]["core"] == timeline[-1]["core"] == 1


def test_a_model_that_keeps_failing_is_named(store):
    for index in range(6):
        store.core(f"bad-{index}", model="lab/broken", success=int(index == 0))
        store.core(f"good-{index}", model="lab/fine")
    for index in range(4):
        store.core(f"few-{index}", model="lab/too-few", success=0)
    alerts = dashboard.overview(now=NOW)["alerts"]
    assert alerts == ["Failing more than half the time in this period: lab/broken (1 of 6 succeeded)."]


# ── HTTP ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def http(store):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.RouterHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    with httpx.Client(base_url=f"http://127.0.0.1:{httpd.server_port}", timeout=10) as client:
        yield client
    httpd.shutdown()
    httpd.server_close()


def test_page_is_open_but_data_needs_the_token(http, monkeypatch):
    monkeypatch.setattr(server, "ROUTER_TOKEN", "router-token")
    for path, kind in (("/dashboard", "text/html"), ("/dashboard.js", "text/javascript"), ("/dashboard.css", "text/css")):
        asset = http.get(path)
        assert asset.status_code == 200 and asset.headers["content-type"].startswith(kind)
        assert "script-src 'self'" in asset.headers["content-security-policy"] and asset.headers["cache-control"] == "no-store"
        assert "router-token" not in asset.text
    for path in ("/dashboard/data", "/dashboard/history", "/dashboard/decision?id=x"):
        assert http.get(path).status_code == 401
    allowed = {"Authorization": "Bearer router-token"}
    assert http.get("/dashboard/data", headers=allowed).json()["totals"]["turns"] == 0


def test_http_errors_are_specific(http):
    assert http.get("/dashboard/data?days=5").status_code == 400
    assert http.get("/dashboard/data?days=x").status_code == 400
    assert http.get("/dashboard/history?limit=x").status_code == 400
    assert http.get("/dashboard/decision?id=missing").status_code == 404
    assert http.get("/dashboard/decision?id=cli:1%20OR%201=1").status_code == 404
    assert http.post("/dashboard/data", json={}).status_code == 404


def test_script_never_builds_markup_from_data():
    script = (Path(__file__).parents[1] / "src/router_dashboard.js").read_text()
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|localStorage|sessionStorage|cookie", script)
    page = (Path(__file__).parents[1] / "src/router_dashboard.html").read_text()
    assert " style=" not in page and "<style" not in page and " onclick" not in page  # the page policy blocks inline code
    if shutil.which("node"):
        checked = subprocess.run(["node", "--check", str(Path(__file__).parents[1] / "src/router_dashboard.js")], capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr
