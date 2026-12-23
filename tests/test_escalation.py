"""Escalation signals, and the opt-in promotion of CLI sessions over real HTTP."""

import copy
import time

import pytest

from src import db, escalation, gateway
from src.cli_proxy import CliProxy
from test_cli_proxy import harness, payload  # noqa: F401  (fixture re-export)
from test_gateway import harness as gateway_harness, payload as gateway_payload  # noqa: F401

SESSION = {"x-session-id": "escalating"}


def _call(n, error):
    return [{"role": "assistant", "content": [{"type": "tool_use", "id": f"t{n}", "name": "Bash", "input": {"command": "make deploy"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": "boom", "is_error": error}]}]


def failing(count=3, body=None):
    body = copy.deepcopy(body or payload())
    for n in range(count):
        body["messages"] += _call(n, True)
    return body


def said(*texts):
    body = payload()
    for text in texts:
        body["messages"] += [{"role": "assistant", "content": "Done."}, {"role": "user", "content": text}]
    return body


# ── Reading signals ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "no, still failing", "Still not working", "That's wrong", "it doesn't compile", "you broke the login page",
    "try again", "wrong, use tabs", "non funziona ancora", "Hai sbagliato file", "è ancora sbagliato",
    "<system-reminder>be nice</system-reminder>\nno, use the other table",
])
def test_corrections(text):
    assert escalation.is_correction(text)


@pytest.mark.parametrize("text", [
    "No problem, thanks", "no, that's fine", "No, thanks", "No worries", "there is no index on this table",
    "Fix the test that is still failing in CI", "Explain why it doesn't work on Windows", "wrong number formatting in the CSV",
    "non va toccato il file", "notify me when done", "now try the other one", "",
])
def test_not_corrections(text):
    assert not escalation.is_correction(text)


def test_tool_failures_count_only_the_unbroken_tail():
    assert escalation.read(failing(3)).tool_failures == 3
    recovered = failing(3)
    recovered["messages"] += _call(9, False)
    assert escalation.read(recovered).tool_failures == 0
    recovered["messages"] += _call(10, True)
    assert escalation.read(recovered).tool_failures == 1


def test_chat_and_responses_need_an_explicit_exit_code():
    chat = {"messages": [{"role": "user", "content": "go"}, {"role": "tool", "content": "Exit code: 2\nboom"},
                         {"role": "tool", "content": "Process exited with code 1"}]}
    assert escalation.read(chat).tool_failures == 2
    chat["messages"].append({"role": "tool", "content": "Error: this log line mentions exit code 1 but the tool succeeded"})
    assert escalation.read(chat).tool_failures == 0
    codex = {"input": [{"type": "function_call_output", "call_id": "a", "output": '{"output":"x","metadata":{"exit_code":1}}'},
                       {"type": "function_call_output", "call_id": "b", "output": "x", "status": "failed"}]}
    assert escalation.read(codex).tool_failures == 2
    codex["input"].append({"type": "function_call_output", "call_id": "c", "output": '{"metadata":null}'})
    assert escalation.read(codex).tool_failures == 0


def test_corrections_need_an_answer_a_recent_window_and_a_current_rejection():
    assert escalation.read(said("no, still failing", "still not working")).user_corrections == 2
    assert escalation.read(said("no, still failing", "still not working", "great, now add docs")).user_corrections == 0
    assert escalation.read(said("no, wrong", "ok", "ok", "ok", "ok", "still broken")).user_corrections == 1
    first = payload()
    first["messages"][0]["content"] = "still not working"
    assert escalation.read(first).user_corrections == 0  # nothing was answered yet


@pytest.mark.parametrize("body,bound", [
    ({"previous_response_id": "r1", "input": "go"}, True),
    ({"input": [{"type": "reasoning", "encrypted_content": "x"}]}, True),
    ({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "s"}]}]}, True),
    ({"messages": [{"role": "assistant", "content": "plain"}]}, False),
    ({"input": "go"}, False),
])
def test_provider_bound(body, bound):
    assert escalation.provider_bound(body) is bound


@pytest.mark.parametrize("raw", ["on", {"enabled": "true"}, {"max_turns": 0}, {"max_turns": True},
                                 {"max_extra_tokens": float("inf")}, {"unknown": 1}])
def test_bad_settings_are_rejected(raw):
    with pytest.raises(ValueError):
        escalation.resolve_config(raw)


# ── CLI proxy ────────────────────────────────────────────────────────────────

def enable(proxy, monkeypatch, **settings):
    """The running proxy with new settings, sharing its pins and database."""
    monkeypatch.setitem(proxy.config, "escalation", {"enabled": True, **settings})


def send(client, body, headers=SESSION):
    response = client.post("/v1/messages", json=body, headers=headers)
    assert response.status_code == 200, response.text
    return response.headers["X-Nexus-Routed-Model"], response.headers["X-Nexus-Call-Category"]


def reasons():
    with db._connect() as conn:
        return [r[0] for r in conn.execute("SELECT reason FROM cli_proxy_turns ORDER BY id")]


def test_off_by_default(harness):
    client, _, _ = harness
    hard = payload()
    hard["messages"][0]["content"] = "Debug the deadlock in the writer"
    assert send(client, hard) == ("primary:main", "MAIN_EXECUTION")
    assert send(client, failing(6, hard)) == ("primary:main", "MAIN_EXECUTION")
    assert set(reasons()) == {"stateful_default"}


def test_repeated_tool_failures_move_the_session_once_with_its_context(harness, monkeypatch):
    client, proxy, upstreams = harness
    enable(proxy, monkeypatch)
    assert send(client, payload())[0] == "primary:main"
    assert send(client, failing(2))[0] == "primary:main"  # below the threshold
    body = failing(3)
    assert send(client, body) == ("fallback:planner", "MAIN_PLANNING")
    # One upstream call carrying the client's own history: no tool call was run or repeated.
    assert len(upstreams[1].requests) == 1
    assert upstreams[1].requests[0][2] == {**body, "model": "planner"}
    # The next turn stays put although the failures are over.
    calm = failing(3)
    calm["messages"] += _call(9, False)
    assert send(client, calm) == ("fallback:planner", "MAIN_PLANNING")
    assert reasons() == ["stateful_default", "stateful_default", "escalation:tool_failures", "escalation:held"]


def test_user_corrections_escalate_and_ordinary_disagreement_does_not(harness, monkeypatch):
    client, proxy, _ = harness
    enable(proxy, monkeypatch)
    send(client, payload())
    assert send(client, said("no, that's fine", "No problem, thanks"))[0] == "primary:main"
    assert send(client, said("no, still failing", "still not working"))[0] == "fallback:planner"
    assert reasons()[-1] == "escalation:user_corrections"


@pytest.mark.parametrize("setting,age,usage", [
    ({"max_turns": 2}, 0, 0), ({"max_elapsed_seconds": 60}, 120, 0), ({"max_extra_tokens": 1000}, 0, 600),
])
def test_each_bound_ends_the_escalation_for_good(harness, monkeypatch, setting, age, usage):
    client, proxy, _ = harness
    enable(proxy, monkeypatch, **setting)
    send(client, payload())
    send(client, failing(3))
    assert send(client, failing(3))[0] == "fallback:planner"
    with db._connect() as conn:
        conn.execute("UPDATE cli_proxy_turns SET created_at=created_at-?, input_tokens=? WHERE reason LIKE 'escalation:%'", (age, usage))
    assert send(client, failing(6)) == ("primary:main", "MAIN_EXECUTION")
    assert send(client, failing(9)) == ("primary:main", "MAIN_EXECUTION")  # retries exhausted: never again


def test_provider_bound_sessions_do_not_move(harness, monkeypatch):
    client, proxy, upstreams = harness
    enable(proxy, monkeypatch)
    send(client, payload())
    signed = failing(4)
    signed["messages"][1]["content"].insert(0, {"type": "thinking", "thinking": "", "signature": "sig"})
    assert send(client, signed)[0] == "primary:main"
    headers = {"x-session-id": "responses"}
    assert client.post("/v1/responses", json={"model": "cli", "input": "start"}, headers=headers).status_code == 200
    follow = {"model": "cli", "previous_response_id": "r1", "input": [
        {"type": "function_call_output", "call_id": str(n), "output": "x", "status": "failed"} for n in range(4)]}
    response = client.post("/v1/responses", json=follow, headers=headers)
    assert response.status_code == 200 and response.headers["X-Nexus-Routed-Model"] == "primary:main"
    assert not upstreams[1].requests


def test_continuation_made_on_the_stronger_route_stays_there_past_the_bounds(harness, monkeypatch):
    client, proxy, _ = harness
    enable(proxy, monkeypatch, max_turns=1)
    send(client, payload())
    assert send(client, failing(3))[0] == "fallback:planner"
    signed = failing(3)
    signed["messages"].append({"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "sig"}]})
    assert send(client, signed)[0] == "fallback:planner"
    assert reasons()[-1] == "escalation:held_provider_bound"


def test_no_escalation_without_a_healthy_stronger_target(harness, monkeypatch):
    client, proxy, _ = harness
    enable(proxy, monkeypatch)
    send(client, payload())
    db.upsert_provider_health_state("fallback", {"auth": "ok", "quota": "exhausted", "health_score": 0})
    # Only primary:planner is left. It is on the planning route, so it still counts as stronger.
    assert send(client, failing(3))[0] == "primary:planner"

    monkeypatch.setitem(proxy.routes, proxy.classifier.classify(payload(), {}).category.MAIN_PLANNING, proxy.routes["MAIN_EXECUTION"])
    other = {"x-session-id": "already-on-top"}
    send(client, payload(), other)
    assert send(client, failing(3), other) == ("primary:main", "MAIN_EXECUTION")


def test_demanding_first_message_starts_on_the_planning_route(harness, monkeypatch):
    client, proxy, _ = harness
    monkeypatch.setitem(proxy.config, "complexity_routing", {"enabled": True})
    hard = payload()
    hard["messages"][0]["content"] = "Debug the deadlock in the writer"
    assert send(client, hard) == ("fallback:planner", "MAIN_PLANNING")
    hard["messages"] += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "thanks, continue"}]
    assert send(client, hard) == ("fallback:planner", "MAIN_PLANNING")
    assert reasons() == ["complexity:high", "complexity:held"]
    # A session that already runs elsewhere keeps its cache: only new sessions are placed.
    simple = {"x-session-id": "simple"}
    assert send(client, payload(), simple)[0] == "primary:main"
    assert send(client, hard, simple)[0] == "primary:main"


def test_leaving_an_explicit_planning_phase_is_unchanged(harness, monkeypatch):
    client, proxy, _ = harness
    enable(proxy, monkeypatch)
    monkeypatch.setitem(proxy.config, "complexity_routing", {"enabled": True})
    planning = {**payload(), "thinking": {"type": "adaptive"}}
    assert send(client, planning) == ("fallback:planner", "MAIN_PLANNING")
    assert send(client, payload()) == ("primary:main", "MAIN_EXECUTION")


@pytest.mark.parametrize("section", [
    {"escalation": {"max_turns": -1}}, {"escalation": {"enabled": "yes"}}, {"complexity_routing": {"enabled": "yes"}},
    {"complexity_routing": True},
])
def test_bad_config_never_replaces_a_running_one(harness, section):
    _, proxy, _ = harness
    before = proxy.config
    with pytest.raises(ValueError):
        proxy._apply({**proxy.config, **section})
    assert proxy.config is before
    with pytest.raises(ValueError):
        CliProxy({**before, **section})


# ── Gateway: advice only ─────────────────────────────────────────────────────

def test_gateway_suggests_but_never_moves_the_pin(gateway_harness):
    client, server, upstream, config = gateway_harness
    body = gateway_payload()
    headers = {"x-session-id": "advice"}
    assert client.post("/v1/messages", json=body, headers=headers).status_code == 200
    stuck = failing(3, body)
    response = client.post("/v1/messages", json=stuck, headers=headers)
    assert "x-nexus-escalation-suggested" not in response.headers  # off by default

    config["escalation_signals"] = {"enabled": True}
    server.gateway = gateway.GatewayProxy(config)
    response = client.post("/v1/messages", json=stuck, headers=headers)
    assert response.headers["x-nexus-escalation-suggested"] == "tool_failures"
    assert response.headers["x-nexus-profile"] == "standard"
    stuck["messages"] += _call(9, False)
    response = client.post("/v1/messages", json=stuck, headers=headers)
    assert "x-nexus-escalation-suggested" not in response.headers  # advice does not stick to the pin
    assert len(upstream.requests) == 4
    with pytest.raises(ValueError):
        gateway.GatewayProxy({**config, "escalation_signals": {"enabled": "yes"}})
