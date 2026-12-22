"""Local-mode upgrades: persisted pins/turns, usage capture, /v1/models, count_tokens,
keyless subscription backends, per-model cooldowns and learned ordering.

Reuses the real-HTTP harness from test_cli_proxy (real upstreams, real SQLite).
"""

import json
import time

import pytest

from src import cooldowns, db, server
from src.cli_classifier import CallCategory
from src.cli_proxy import CliProxy, Target, UsageTap
from test_cli_proxy import harness, payload  # noqa: F401  (fixture re-export)

MAIN = CallCategory.MAIN_EXECUTION


def turns():
    with db._connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM cli_proxy_turns ORDER BY id")]


def test_pins_and_turns_survive_restart(harness, monkeypatch):
    client, proxy, _ = harness
    headers = {"x-session-id": "persist-me"}
    assert client.post("/v1/messages", json=payload(), headers=headers).status_code == 200
    restarted = CliProxy(proxy.config)
    assert [p.target.label for p in restarted.pins.values()] == ["primary:main"]
    monkeypatch.setattr(server, "_cli_proxy", restarted)
    again = client.post("/v1/messages", json=payload(), headers=headers)
    assert again.headers["X-Nexus-Cache-Pinned"] == "true"
    status = client.get("/v1/nexus/cli-status").json()
    assert [d["target"] for d in status["recent_decisions"]] == ["primary:main", "primary:main"]
    assert status["recent_decisions"][0]["cache_pinned"] is True
    assert status["usage_24h"][0]["turns"] == 2


def test_restart_drops_pins_for_targets_no_longer_routed(harness):
    client, proxy, _ = harness
    assert client.post("/v1/messages", json=payload(), headers={"x-session-id": "s"}).status_code == 200
    config = {**proxy.config, "routes": {**proxy.config["routes"], "MAIN_EXECUTION": ["fallback:backup"]}}
    assert not CliProxy(config).pins


def test_expired_persisted_pins_are_not_loaded(harness):
    client, proxy, _ = harness
    assert client.post("/v1/messages", json=payload(), headers={"x-session-id": "old"}).status_code == 200
    with db._connect() as conn:
        conn.execute("UPDATE cli_proxy_pins SET touched_at = touched_at - ?", (proxy.pin_ttl + 5,))
    assert not CliProxy(proxy.config).pins


def test_streamed_usage_is_recorded_across_split_lines(harness):
    client, _, upstreams = harness
    def stream(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        start = 'data: {"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":5,"output_tokens":1}}}\n\n'
        handler.wfile.write(start[:40].encode())  # split mid-line
        handler.wfile.flush()
        time.sleep(.05)
        handler.wfile.write(start[40:].encode())
        handler.wfile.write(b'data: {"type":"message_delta","usage":{"output_tokens":7}}\n\ndata: {"type":"message_stop"}\n\n')
    upstreams[0].respond = stream
    with client.stream("POST", "/v1/messages", json={**payload(), "stream": True}) as response:
        assert b"message_stop" in b"".join(response.iter_bytes())
    row = turns()[-1]
    assert (row["input_tokens"], row["output_tokens"], row["http_status"]) == (15, 7, 200)


def test_non_streamed_usage_is_recorded(harness):
    client, _, upstreams = harness
    def answer(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps({"id": "r", "usage": {"input_tokens": 3, "output_tokens": 2}}).encode())
    upstreams[0].respond = answer
    assert client.post("/v1/messages", json=payload()).status_code == 200
    assert (turns()[-1]["input_tokens"], turns()[-1]["output_tokens"]) == (3, 2)


def test_usage_tap_reads_chat_and_responses_formats():
    chat = UsageTap(True)
    chat.feed(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":8,')
    chat.feed(b'"completion_tokens":4}}\n\ndata: [DONE]\n\n')
    assert chat.finish() == {"input_tokens": 8, "output_tokens": 4}
    responses = UsageTap(True)
    responses.feed(b'event: response.completed\ndata: {"type":"response.completed","response":{"usage":{"input_tokens":9,"output_tokens":1}}}')
    assert responses.finish() == {"input_tokens": 9, "output_tokens": 1}  # last line without trailing newline
    big = UsageTap(False)
    big.feed(b"x" * (UsageTap.MAX_BODY + 1))
    assert big.finish() == {}


def test_models_lists_configured_route_models(harness):
    client, _, _ = harness
    data = client.get("/v1/models").json()
    assert data["object"] == "list" and data["has_more"] is False
    assert [m["id"] for m in data["data"]] == ["small", "planner", "main", "backup"] or \
        {m["id"] for m in data["data"]} == {"main", "backup", "planner", "small"}
    assert all(m["type"] == "model" and m["object"] == "model" for m in data["data"])


def test_count_tokens_forwards_to_messages_native_target(harness):
    client, proxy, upstreams = harness
    def counted(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps({"input_tokens": 42}).encode())
    upstreams[0].respond = counted
    response = client.post("/v1/messages/count_tokens", json=payload(), headers={"Authorization": "Bearer client"})
    assert response.status_code == 200 and response.json() == {"input_tokens": 42}
    assert response.headers["X-Nexus-Routed-Model"] == "primary:main"
    path, headers, body = upstreams[0].requests[-1]
    assert path == "/v1/messages/count_tokens" and body["model"] == "main"
    assert "authorization" not in {k.lower() for k in headers}
    assert not turns()  # token counting is not a turn
    for name in proxy.providers:
        proxy.providers[name]["protocols"] = ["chat"]
    assert client.post("/v1/messages/count_tokens", json=payload()).status_code == 404


def test_keyless_chat_provider_serves_as_subscription_backend(harness):
    client, proxy, upstreams = harness
    config = {**proxy.config,
              "providers": {**proxy.config["providers"],
                            "subscription": {"base_url": proxy.config["providers"]["cheap"]["base_url"], "protocols": ["chat"]}},
              "routes": {**proxy.config["routes"], "STATELESS_HOUSEKEEPING": ["subscription:cc:sonnet"]}}
    sub = CliProxy(config)
    assert sub.routes[CallCategory.STATELESS_HOUSEKEEPING] == [Target("subscription", "cc:sonnet")]
    db.upsert_provider_health_state("subscription", {"auth": "ok", "quota": "healthy", "health_score": 1})
    with db._connect() as conn:
        conn.execute("INSERT INTO providers (provider, enabled, status) VALUES ('subscription', 1, 'enabled') "
                     "ON CONFLICT(provider) DO UPDATE SET enabled=1, status='enabled'")
    def chat(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps({"id": "c", "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
                                        "usage": {"prompt_tokens": 5, "completion_tokens": 1}}).encode())
    upstreams[2].respond = chat
    server._cli_proxy = sub
    body = {"model": "cli", "system": "Summarize the conversation", "messages": [{"role": "user", "content": "t"}], "max_tokens": 50}
    response = client.post("/v1/messages", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["X-Nexus-Routed-Model"] == "subscription:cc:sonnet"
    path, headers, received = upstreams[2].requests[-1]
    assert path == "/v1/chat/completions" and received["model"] == "cc:sonnet"
    assert not {"authorization", "x-api-key"} & {k.lower() for k in headers}
    assert turns()[-1]["converted"] == 1


def test_cooling_target_is_skipped_and_5xx_counts_against_the_model(harness):
    client, proxy, upstreams = harness
    for _ in range(int(cooldowns.config()["failures"])):
        cooldowns.record_failure("primary:main", MAIN.value)
    response = client.post("/v1/messages", json=payload())
    assert response.headers["X-Nexus-Routed-Model"] == "fallback:backup"
    status = client.get("/v1/nexus/cli-status").json()
    assert [c["model"] for c in status["model_cooldowns"]] == ["primary:main"]
    def fail(handler, body):
        handler.send_response(500)
        handler.end_headers()
    upstreams[1].respond = fail
    client.post("/v1/messages", json=payload(), headers={"x-session-id": "other"})
    with db._connect() as conn:
        row = conn.execute("SELECT failures FROM model_cooldowns WHERE model='fallback:backup'").fetchone()
    assert row["failures"] == 1


def record(target, status, n):
    with db._connect() as conn:
        for _ in range(n):
            conn.execute("INSERT INTO cli_proxy_turns (created_at, session, category, target, http_status, latency_ms) "
                         "VALUES (?, 's', 'MAIN_EXECUTION', ?, ?, 100)", (time.time(), target, status))


def test_learned_ordering_needs_the_margin_and_keeps_pins_first(harness):
    client, proxy, _ = harness
    assert client.post("/v1/messages", json=payload(), headers={"x-session-id": "pinned"}).status_code == 200
    record("primary:main", 500, 8)
    record("fallback:backup", 200, 8)
    assert [t.label for t in proxy._ordered(MAIN)[0]] == ["primary:main", "fallback:backup"]  # static default
    proxy.config["ordering"] = "learned"
    order, scores = proxy._ordered(MAIN)
    assert [t.label for t in order] == ["fallback:backup", "primary:main"]
    assert scores[Target("fallback", "backup")] > scores[Target("primary", "main")]
    proxy.config["learned_margin"] = 1.0
    assert [t.label for t in proxy._ordered(MAIN)[0]] == ["primary:main", "fallback:backup"]
    proxy.config["learned_margin"] = 0.15
    fresh = client.post("/v1/messages", json=payload(), headers={"x-session-id": "new"})
    assert fresh.headers["X-Nexus-Routed-Model"] == "fallback:backup"
    pinned = client.post("/v1/messages", json=payload(), headers={"x-session-id": "pinned"})
    assert pinned.headers["X-Nexus-Routed-Model"] == "primary:main"
    status = client.get("/v1/nexus/cli-status").json()
    assert status["ordering"] == "learned"
    assert status["applied_order"]["MAIN_EXECUTION"][0]["target"] == "fallback:backup"


def test_client_hangups_do_not_count_against_a_target(harness):
    _, proxy, _ = harness
    record("primary:main", 499, 20)
    record("fallback:backup", 200, 1)
    scores = proxy._target_scores(proxy.routes[MAIN])
    assert scores[Target("primary", "main")] == 0.5  # same as a target with no history


def test_invalid_ordering_is_rejected(harness):
    _, proxy, _ = harness
    with pytest.raises(ValueError, match="ordering"):
        CliProxy({**proxy.config, "ordering": "random"})


def test_routing_yaml_reload_keeps_valid_pins_and_survives_bad_edits(harness, tmp_path, monkeypatch):
    import os

    import yaml

    from src import cli_proxy as module

    client, proxy, _ = harness
    policies = tmp_path / "policies"
    policies.mkdir()
    config_file = policies / "routing.yaml"
    config_file.write_text(yaml.safe_dump({"cli_proxy": proxy.config}))
    monkeypatch.setattr(module, "POLICIES_ROOT", policies)
    live = CliProxy()
    monkeypatch.setattr(server, "_cli_proxy", live)
    assert client.post("/v1/messages", json=payload(), headers={"x-session-id": "keep"}).status_code == 200
    changed = dict(proxy.config, routes={**proxy.config["routes"], "MAIN_EXECUTION": ["primary:main"],
                                         "MAIN_PLANNING": ["fallback:planner"]})
    config_file.write_text(yaml.safe_dump({"cli_proxy": changed}))
    os.utime(config_file, (time.time() + 5, time.time() + 5))
    status = client.get("/v1/nexus/cli-status").json()
    assert [t["target"] for t in status["applied_order"]["MAIN_PLANNING"]] == ["fallback:planner"]
    assert [p["target"] for p in status["active_session_pins"]] == ["primary:main"]  # still routed: kept
    config_file.write_text("cli_proxy: {routes: {MAIN_EXECUTION: [nope]}}")
    os.utime(config_file, (time.time() + 10, time.time() + 10))
    assert client.post("/v1/messages", json=payload(), headers={"x-session-id": "keep"}).status_code == 200
    assert live.routes[MAIN] == [Target("primary", "main")]  # bad edit ignored


def _write_yaml_and_bump(path, content, bump):
    path.write_text(content)
    ts = time.time() + bump
    os.utime(path, (ts, ts))


import os


def test_atomic_reload_rejects_partial_invalid_configs_and_applies_later_valid_edit(harness, tmp_path, monkeypatch):
    import yaml

    from src import cli_proxy as module

    client, proxy, _ = harness
    policies = tmp_path / "policies"
    policies.mkdir()
    config_file = policies / "routing.yaml"
    base_cfg = {
        **proxy.config,
        "max_pins": 100,
        "pin_ttl_seconds": 3600.0,
    }
    config_file.write_text(yaml.safe_dump({"cli_proxy": base_cfg}))
    monkeypatch.setattr(module, "POLICIES_ROOT", policies)
    live = CliProxy()
    monkeypatch.setattr(server, "_cli_proxy", live)

    headers = {"x-session-id": "atomic-pin"}
    first = client.post("/v1/messages", json=payload(), headers=headers)
    assert first.status_code == 200
    assert first.headers["X-Nexus-Routed-Model"] == "primary:main"
    initial_pins = dict(live.pins)
    assert len(initial_pins) == 1

    changed_routes = {**base_cfg["routes"], "MAIN_EXECUTION": ["fallback:backup"]}
    invalid_yaml_docs = [
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "max_pins": "bad"}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "max_pins": 0}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "max_pins": -1}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "max_pins": True}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "max_pins": None}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "pin_ttl_seconds": "bad"}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "pin_ttl_seconds": 0}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "pin_ttl_seconds": -5}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "pin_ttl_seconds": True}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "pin_ttl_seconds": None}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": changed_routes, "pin_ttl_seconds": float("nan")}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": {**base_cfg["routes"], "MAIN_EXECUTION": [123]}}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": {**base_cfg["routes"], "MAIN_EXECUTION": ["nocolon"]}}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": {**base_cfg["routes"], "MAIN_EXECUTION": ["primary:"]}}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": {**base_cfg["routes"], "MAIN_EXECUTION": ["ghost:m"]}}}),
        yaml.safe_dump({"cli_proxy": {**base_cfg, "routes": {**base_cfg["routes"], "MAIN_EXECUTION": "primary:main"}}}),
        "- item\n",
    ]
    for idx, doc in enumerate(invalid_yaml_docs, start=1):
        _write_yaml_and_bump(config_file, doc, idx * 2)
        res = client.post("/v1/messages", json=payload(), headers=headers)
        assert res.status_code == 200
        assert res.headers["X-Nexus-Routed-Model"] == "primary:main"
        assert res.headers["X-Nexus-Cache-Pinned"] == "true"
        assert live.routes[MAIN] == [Target("primary", "main"), Target("fallback", "backup")]
        assert live.max_pins == 100
        assert live.pin_ttl == 3600.0
        assert list(live.pins.keys()) == list(initial_pins.keys())

    valid_cfg = {**base_cfg, "routes": changed_routes, "max_pins": 10, "pin_ttl_seconds": 120}
    _write_yaml_and_bump(config_file, yaml.safe_dump({"cli_proxy": valid_cfg}), 100)
    res = client.post("/v1/messages", json=payload(), headers=headers)
    assert res.status_code == 200
    assert res.headers["X-Nexus-Routed-Model"] == "fallback:backup"
    assert res.headers["X-Nexus-Cache-Pinned"] == "false"
    assert live.routes[MAIN] == [Target("fallback", "backup")]
    assert live.max_pins == 10
    assert live.pin_ttl == 120.0


def _health_logs():
    with db._connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM provider_health_log ORDER BY rowid")]


@pytest.mark.parametrize("bad_body", [
    {"choices": []},
    {},
    {"choices": [{}]},
])
def test_malformed_chat_200_falls_back_without_duplicate_records(harness, bad_body):
    client, proxy, upstreams = harness
    # Use housekeeping so configured order tries chat-only primary before messages-native backup.
    proxy.routes[CallCategory.STATELESS_HOUSEKEEPING] = [Target("primary", "main"), Target("fallback", "backup")]
    proxy.providers["primary"]["protocols"] = ["chat"]
    proxy.providers["fallback"]["protocols"] = ["messages"]

    def bad_primary(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps(bad_body).encode())

    upstreams[0].respond = bad_primary
    body = {"model": "cli", "system": "Summarize the conversation", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
    response = client.post("/v1/messages", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["X-Nexus-Routed-Model"] == "fallback:backup"
    turn_rows = turns()
    assert len(turn_rows) == 1
    assert turn_rows[0]["target"] == "fallback:backup"
    logs = _health_logs()
    primary_logs = [row for row in logs if row["provider"] == "primary"]
    fallback_logs = [row for row in logs if row["provider"] == "fallback"]
    assert len(primary_logs) == 1 and primary_logs[0]["error_type"] == "server"
    assert len(fallback_logs) == 1 and fallback_logs[0]["error_type"] is None


def test_all_candidates_malformed_returns_structured_503(harness):
    client, proxy, upstreams = harness
    proxy.providers["primary"]["protocols"] = ["chat"]
    proxy.providers["fallback"]["protocols"] = ["chat"]

    def empty_choices(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(b'{"choices":[]}')

    upstreams[0].respond = empty_choices
    upstreams[1].respond = empty_choices
    body = {"model": "cli", "system": "Do work", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
    response = client.post("/v1/messages", json=body)
    assert response.status_code == 503
    err = response.json()["error"]
    assert err["type"] == "overloaded_error"
    assert len(err["attempts"]) == 2
    assert any("primary:main" in a for a in err["attempts"])
    assert any("fallback:backup" in a for a in err["attempts"])
    turn_rows = turns()
    assert len(turn_rows) == 1
    assert turn_rows[0]["target"] is None
    logs = _health_logs()
    assert len([r for r in logs if r["provider"] == "primary"]) == 1
    assert len([r for r in logs if r["provider"] == "fallback"]) == 1


def test_partial_converted_stream_does_not_replay_or_duplicate_records(harness):
    client, proxy, upstreams = harness
    proxy.routes[CallCategory.STATELESS_HOUSEKEEPING] = [Target("primary", "main"), Target("fallback", "backup")]
    proxy.providers["primary"]["protocols"] = ["chat"]
    proxy.providers["fallback"]["protocols"] = ["messages"]

    def partial_stream(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n')
        handler.wfile.flush()
        handler.wfile.write(b'data: {"choices":"bad"}\n\n')

    upstreams[0].respond = partial_stream
    body = {"model": "cli", "system": "Summarize the conversation", "stream": True, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
    with client.stream("POST", "/v1/messages", json=body) as response:
        assert response.status_code == 200
        raw = b"".join(response.iter_bytes())
    assert b"message_start" in raw
    assert not upstreams[1].requests
    turn_rows = turns()
    assert len(turn_rows) == 1
    assert turn_rows[0]["http_status"] == 502
    primary_logs = [r for r in _health_logs() if r["provider"] == "primary"]
    assert len(primary_logs) == 1 and primary_logs[0]["error_type"] == "server"


def test_tool_only_and_explicit_upstream_error_do_not_fallback(harness):
    client, proxy, upstreams = harness
    proxy.routes[CallCategory.STATELESS_HOUSEKEEPING] = [Target("primary", "main"), Target("fallback", "backup")]
    proxy.providers["primary"]["protocols"] = ["chat"]
    proxy.providers["fallback"]["protocols"] = ["messages"]

    def tool_only(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps({
            "id": "chat-tool",
            "choices": [{
                "message": {"content": None, "tool_calls": [{"id": "t1", "function": {"name": "read", "arguments": '{"p":"a"}'}}]},
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }).encode())

    upstreams[0].respond = tool_only
    body = {"model": "cli", "system": "Summarize the conversation", "messages": [{"role": "user", "content": "read a"}], "max_tokens": 64}
    res1 = client.post("/v1/messages", json=body)
    assert res1.status_code == 200
    assert res1.headers["X-Nexus-Routed-Model"] == "primary:main"
    assert res1.json()["content"] == [{"type": "tool_use", "id": "t1", "name": "read", "input": {"p": "a"}}]
    assert not upstreams[1].requests

    def upstream_error(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps({"error": {"type": "invalid_request_error", "message": "bad"}}).encode())

    upstreams[0].respond = upstream_error
    res2 = client.post("/v1/messages", json=body)
    assert res2.status_code == 200
    assert res2.headers["X-Nexus-Routed-Model"] == "primary:main"
    assert res2.json() == {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
    assert not upstreams[1].requests
