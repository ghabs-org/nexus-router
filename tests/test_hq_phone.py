import io
import json
import sqlite3
import uuid
from contextlib import closing

import pytest

from scripts import export_classifier_training_data as training, policy_replay
from src import db, server


@pytest.fixture
def post(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "router.sqlite")
    monkeypatch.setattr(server, "_router", None)
    monkeypatch.setattr(server, "ROUTER_TOKEN", None)
    replies = []
    monkeypatch.setattr(server, "_json_response", lambda _, code, data: replies.append((code, data)))

    def send(path, **body):
        handler = object.__new__(server.RouterHandler)
        handler.path = path
        raw = json.dumps(body).encode()
        handler.headers = {"Content-Length": str(len(raw))}
        handler.rfile = io.BytesIO(raw)
        handler.do_POST()
        return replies[-1]

    return send


@pytest.fixture
def wal(post):
    # Keep one connection open so closing the request connection cannot truncate WAL.
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        conn.execute("BEGIN")
        conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
        yield conn


PRIVATE_SENDERS = [
    {"a2a_peer": name} for name in ("hq_phone", "HQ_PHONE", "Hq_Phone")
] + [{"channel": "a2a"}] + [
    {"channel": "a2a", "a2a_peer": peer} for peer in (None, "", "   ", 42, ["lampo"])
]


@pytest.mark.parametrize("sender", PRIVATE_SENDERS)
def test_phone(post, tmp_path, monkeypatch, capsys, caplog, wal, sender):
    user, memory, answer, error = markers = [uuid.uuid4().hex for _ in range(4)]
    for name in ("classify_with_model", "classify_with_local_model", "classify_with_jev"):
        monkeypatch.setattr(server, name, lambda *a, **kw: pytest.fail("classifier called"))
    monkeypatch.setattr(server.correction_memory, "lookup", lambda *a: pytest.fail("memory called"))
    body = dict(**sender, message=user, conversation_context=memory + answer,
                messages=[{"role": "tool", "content": memory}, {"role": "assistant", "content": answer}],
                source_tag=user, classifier={"subtype": memory}, use_llm_classifier=True,
                nexus_context={"nexus_project": answer}, experiment_key=user)
    results = []
    for mode in ("route", "shadow"):
        status, result = post("/route", mode=mode, **body)
        assert status == 200 and result["selected_model"]
        results.append(result)
        decision = result["decision_id"]
        assert post("/outcome", decision_id=decision, success=True, input_tokens=42, output_tokens=7,
                    latency_ms=51, fallback_model=user, provider=memory, error_type=error, **body)[0] == 200
        assert post("/outcome", decision_id=decision, fallback_model=user, user_override_model=memory,
                    total_tokens=49, provider=answer, error_type=error)[0] == 200
        assert post("/feedback", decision_id=decision, verdict="correct", metadata=body) == (403, {"error": "feedback_disabled"})
    for path in ("/feedback", "/observe", "/plugin-events", "/route-mode", "/probe",
                 "/v1/messages", "/v1/chat/completions", "/v1/responses", "/v1/messages/count_tokens"):
        assert post(path, **body)[0] == 403

    def fail(*args, **kwargs):
        raise RuntimeError(error)

    monkeypatch.setattr(server, "extract_pre_signals", fail)
    results.append(post("/route", **body))
    assert results[-1] == (500, {"error": "phone_route_failed"})
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        rows = conn.execute("SELECT created_at, selected_model, estimated_tokens, total_tokens, "
                            "message_text, explain_json FROM routing_decisions").fetchall()
        assert len(rows) == 2
        for stamp, model, estimate, tokens, preview, explanation in rows:
            assert stamp and model and estimate and tokens == 49 and preview is explanation is None
        dump = chr(10).join(conn.iterdump())
    wal.rollback()  # release the pinned snapshot to see the new rows
    assert wal.execute("SELECT COUNT(*) FROM routing_decisions WHERE message_text IS NULL "
                       "AND reason IS NULL AND explain_json IS NULL").fetchone()[0] == 2
    wal_path = db.DB_PATH.with_name(db.DB_PATH.name + "-wal")
    backup = tmp_path / "next-backup.db"
    with closing(sqlite3.connect(backup)) as target:
        wal.backup(target)
        assert target.execute("SELECT COUNT(*) FROM routing_decisions").fetchone()[0] == 2
    for path in (db.DB_PATH, wal_path, backup):
        raw = path.read_bytes()
        assert raw
        for marker in markers:
            assert raw.count(marker.encode()) == 0
    assert not db.load_labeled_feedback()
    export = training.export(str(tmp_path / "training.jsonl"), split_dir=tmp_path)
    assert export["rows_scanned"] == 0
    assert json.loads((tmp_path / training.ASSIGNMENTS_FILE).read_text()) == {}
    snapshot = policy_replay.take_snapshot(db.DB_PATH, server._router.registry_path, days=1, limit=10)
    assert not snapshot["inputs"]
    captured = repr((capsys.readouterr(), caplog.text, results, dump))
    for marker in markers + [training._text_key(value) for value in markers]:
        assert marker not in captured
        for file in tmp_path.rglob("*"):
            if file.is_file():
                assert marker.encode() not in file.read_bytes()


@pytest.mark.parametrize("sender", [{"source_tag": "telegram"}, {"source_tag": "watch"},
                                    {"a2a_peer": "other"}, {}, {"a2a_peer": ["hq_phone"]},
                                    {"a2a_peer": "hq_phone_extra"}, {"a2a_peer": " HQ_PHONE "},
                                    {"channel": "telegram"}, {"channel": "watch"}] + [
    {"channel": "a2a", "a2a_peer": peer} for peer in ("lampo", "claude_cowork", "codex", "antigravity")
])
def test_other_senders(post, sender):
    message = uuid.uuid4().hex * 20
    status, result = post("/route", message=message, classifier={"task_type": "general_chat"}, **sender)
    assert status == 200
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        preview, explanation = conn.execute("SELECT message_text, explain_json FROM routing_decisions").fetchone()
    assert preview == message[:512] and explanation
    assert post("/feedback", decision_id=result["decision_id"], verdict="correct")[0] == 200


@pytest.mark.parametrize("sender", PRIVATE_SENDERS)
def test_gateway_rejects_before_classification_or_proxy(monkeypatch, sender):
    from email.message import Message
    from types import SimpleNamespace
    from src import gateway

    handler = object.__new__(gateway.GatewayHandler)
    handler.authenticate = lambda: True
    handler.server = SimpleNamespace(gateway_config={})
    handler.path = "/v1/messages"
    raw = json.dumps({**sender, "messages": [uuid.uuid4().hex]}).encode()
    handler.headers = Message()
    handler.headers["Content-Length"] = str(len(raw))
    handler.rfile = io.BytesIO(raw)
    replies = []
    monkeypatch.setattr(gateway, "error_response", lambda _, code, text: replies.append((code, text)))
    handler.do_POST()
    assert replies == [(403, "Unsupported phone endpoint")]
