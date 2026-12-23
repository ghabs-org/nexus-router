"""Costs and outcomes are reported for the model that ran, at prices that apply here."""

from datetime import datetime, timezone

import pytest

from src import db, metrics, pricing


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    db.ensure_schema()
    with db._connect() as conn:
        for ident, used, ran, success, usd in [
                ("a", 0, None, 1, 1.0), ("b", 1, "lab/backup", 1, 4.0), ("c", 1, "bare-name", 0, 2.0)]:
            conn.execute("INSERT INTO routing_decisions (id, created_at, task_type, selected_model, selected_provider, "
                         "outcome_success, fallback_used, fallback_model, estimated_cost_usd) "
                         "VALUES (?, ?, 'coding', 'lab/first', 'lab', ?, ?, ?, ?)",
                         (ident, datetime.now(timezone.utc).isoformat(), success, used, ran, usd))


def test_daily_cost_belongs_to_the_model_that_ran(store):
    assert db.load_cost_24h() == {"lab/first": 3.0, "lab/backup": 4.0}


def test_metrics_count_the_model_that_ran(store):
    text = metrics.prometheus_text()
    assert 'nexus_router_outcomes_total{model="lab/backup",success="true"} 1' in text
    assert 'nexus_router_outcomes_total{model="lab/first",success="true"} 1' in text
    assert 'nexus_router_estimated_cost_usd_total{model="lab/backup"} 4.0' in text


def test_openai_turns_use_the_chatgpt_login_and_cost_nothing_per_call():
    assert pricing.estimate("openai/gpt-6.3-astra", "openai", 1_000_000, 1000) == (0.0, "subscription")


@pytest.mark.parametrize("model", ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"])
def test_models_in_use_have_a_tariff(model):
    price = pricing.tariff(f"openai/{model}")
    assert price and price["long_context"]["input_per_mtok"] == 2 * price["input_per_mtok"]
