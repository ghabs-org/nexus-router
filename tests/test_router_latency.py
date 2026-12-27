"""What keeps a route inside the caller's three seconds."""

from pathlib import Path

import pytest

from src import db

ROOT = Path(__file__).resolve().parents[1]


def test_provider_status_reads_no_full_health_history(monkeypatch, tmp_path):
    """This runs on every route: with 93,000 log rows, scans took most of the routing time."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    db.ensure_schema()
    statements = []
    with db._connect() as conn:
        conn.set_trace_callback(statements.append)
        db._seed_known_providers(conn)
        conn.set_trace_callback(None)
        [update] = [s for s in statements if "SET last_success_at" in s]
        plan = [row["detail"] for row in conn.execute("EXPLAIN QUERY PLAN " + update)]
    lookups = [line for line in plan if "phl" in line]
    assert [line.split("INDEX ")[1].split()[0] for line in lookups] == [
        "idx_phl_provider_time", "idx_phl_failed", "idx_phl_failed"]
    assert not any("TEMP B-TREE" in line for line in plan)


def test_provider_status_still_reports_the_latest_success_and_error(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    db.ensure_schema()
    with db._connect() as conn:
        for time, error, status, note in [("01", None, 200, "fine"), ("02", "timeout", None, "slow"), ("03", None, 500, "broken"),
                                          ("04", None, 200, "fine"), ("05", "auth", 401, "key")]:
            conn.execute("INSERT INTO provider_health_log (provider, observed_at, error_type, http_status, note) VALUES ('lab', ?, ?, ?, ?)",
                         (f"2026-12-23T{time}:00:00+00:00", error, status, note))
        db._seed_known_providers(conn)
        row = conn.execute("SELECT * FROM providers WHERE provider = 'lab'").fetchone()
    assert (row["last_success_at"][11:13], row["last_error_type"], row["last_error_message"]) == ("04", "auth", "key")


def test_the_router_container_keeps_a_swap_limit_of_one_megabyte():
    yaml = pytest.importorskip("yaml")
    service = yaml.safe_load((ROOT / "deploy/docker-compose.yml").read_text())["services"]["nexus-router"]
    memory, with_swap = (int(service[key].removesuffix("m")) for key in ("mem_limit", "memswap_limit"))
    assert with_swap - memory == 1  # 0 is lost when systemd reloads


def test_a_compact_classifier_answers_alike_and_can_be_compacted_twice(tmp_path):
    onnx = pytest.importorskip("onnx")  # in the classifier build environment
    import numpy as np
    import onnxruntime as ort

    from scripts.compact_router_classifier import compact

    weights = np.random.default_rng(0).normal(size=(64, 64)).astype(np.float32)
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["x", "w"], ["y"], name="m")], "g",
        [onnx.helper.make_tensor_value_info("x", 1, [1, 64])], [onnx.helper.make_tensor_value_info("y", 1, [1, 64])],
        [onnx.numpy_helper.from_array(weights, "w")])
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    onnx.save(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)], ir_version=10), source / "model.onnx")
    (source / "config.json").write_text("{}")

    result = compact(source, target)
    assert result["status"] == "compacted" and result["bytes_after"] < result["bytes_before"] / 2
    assert sorted(p.name for p in target.iterdir()) == ["config.json", "model.onnx"]
    x = np.ones((1, 64), np.float32)
    full, small = (ort.InferenceSession(str(d / "model.onnx")).run(None, {"x": x})[0] for d in (source, target))
    assert np.abs(full - small).max() < 0.2
    assert compact(target, target)["status"] == "already compact"
