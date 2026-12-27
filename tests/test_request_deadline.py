"""End-to-end request deadline, against real slow upstreams over HTTP."""

import json
import threading
import time

import pytest

from src import db
from src.deadline import Deadline, DeadlineExceeded
from src.health import load_provider_health

from tests.test_cli_proxy import answer, harness, payload  # noqa: F401
from tests.test_gateway import harness as gateway_harness, payload as gateway_payload  # noqa: F401

LIMIT = 0.6
SLACK = 1.0  # SQLite and HTTP overhead on a busy test host
ANSWERED = threading.Event()  # lets a hanging upstream stop once the client has its reply
PATHS = ["/v1/messages", "/v1/chat/completions"]


def slow(seconds, then=answer):
    def respond(handler, body):
        ANSWERED.wait(seconds)
        try:
            then(handler, body)
        except OSError:
            pass  # the proxy gave up and closed the connection
    return respond


def headers_then_silence(handler, body):
    """HTTP 200 at once, as some hosts send it, and no answer for a long time."""
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
    handler.end_headers()
    handler.wfile.flush()
    ANSWERED.wait(3)


def reject(status):
    def respond(handler, body):
        handler.send_response(status)
        handler.send_header("Content-Length", "0")
        handler.end_headers()
    return respond


def timed(client, body, path="/v1/messages", **kwargs):
    ANSWERED.clear()
    started = time.monotonic()
    response = client.post(path, json=body, **kwargs)
    elapsed = time.monotonic() - started
    ANSWERED.set()
    return response, elapsed


def failures(provider):
    with db._connect() as conn:
        return [row["error_type"] for row in conn.execute(
            "SELECT error_type FROM provider_health_log WHERE provider=? AND error_type IS NOT NULL", (provider,))]


@pytest.fixture
def limited(harness):  # noqa: F811
    client, proxy, upstreams = harness
    proxy.config["request_deadline_seconds"] = LIMIT
    proxy.config["read_timeout_seconds"] = 5
    return client, proxy, upstreams


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("respond", [slow(3), headers_then_silence], ids=["no-headers", "headers-only"])
def test_a_hanging_target_ends_in_a_bounded_504(limited, respond, stream):
    client, _, upstreams = limited
    upstreams[0].respond = respond
    response, elapsed = timed(client, {**payload(), "stream": stream})
    error = response.json()["error"]
    assert (response.status_code, error["type"]) == (504, "timeout_error")
    assert error["attempts"] == ["primary:main: deadline_exceeded"]
    assert LIMIT <= elapsed < LIMIT + SLACK
    assert not upstreams[1].requests
    assert failures("primary") == ["timeout"]
    # The slow target is now cooling, so the next request goes straight to the backup.
    assert client.post("/v1/messages", json=payload()).headers["x-nexus-routed-model"] == "fallback:backup"


def test_a_later_attempt_gets_only_the_time_left_and_no_blame(limited):
    client, proxy, upstreams = limited
    limit = proxy.config["request_deadline_seconds"] = 2  # room for a busy host before the first cut
    upstreams[0].respond = slow(limit * 0.55, reject(500))
    upstreams[1].respond = slow(4)
    response, elapsed = timed(client, payload())
    assert response.status_code == 504
    assert response.json()["error"]["attempts"] == ["primary:main: HTTP 500", "fallback:backup: deadline_exceeded"]
    assert elapsed < limit + SLACK
    assert failures("primary") == ["server"] and failures("fallback") == []


def test_read_timeout_still_moves_on_within_the_deadline(limited):
    client, proxy, upstreams = limited
    proxy.config.update(read_timeout_seconds=0.15, request_deadline_seconds=3)
    upstreams[0].respond = slow(1)
    response, elapsed = timed(client, payload())
    assert response.headers["x-nexus-routed-model"] == "fallback:backup" and elapsed < 1


def test_all_targets_failing_in_time_is_still_a_503(limited):
    client, _, upstreams = limited
    upstreams[0].respond = upstreams[1].respond = reject(500)
    response, _ = timed(client, payload())
    assert (response.status_code, response.json()["error"]["type"]) == (503, "overloaded_error")


@pytest.mark.parametrize("path", PATHS)
def test_a_started_stream_outlives_the_deadline(limited, path):
    client, _, upstreams = limited
    upstreams[0].release.clear()
    threading.Timer(LIMIT * 2, upstreams[0].release.set).start()
    started = time.monotonic()
    with client.stream("POST", path, json={**payload(), "stream": True}) as response:
        arrived, chunks = None, []
        for chunk in response.iter_bytes():
            arrived = arrived or time.monotonic() - started
            chunks.append(chunk)
    assert arrived < LIMIT  # the first bytes were not held back
    assert time.monotonic() - started > LIMIT
    assert b"".join(chunks) == b'data: {"part":1}\n\ndata: {"part":2}\n\ndata: [DONE]\n\n'
    assert len(upstreams[0].requests) == 1 and not upstreams[1].requests


def test_a_stream_that_breaks_after_the_first_bytes_is_not_replayed(limited):
    client, _, upstreams = limited

    def breaks(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", "999")
        handler.end_headers()
        handler.wfile.write(b'data: {"part":1}\n\n')
        handler.close_connection = True

    upstreams[0].respond = breaks
    response, _ = timed(client, {**payload(), "stream": True})
    assert response.content == b'data: {"part":1}\n\n'
    assert len(upstreams[0].requests) == 1 and not upstreams[1].requests


def test_a_body_cut_off_before_the_answer_moves_on(limited):
    client, _, upstreams = limited

    def cut(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", "999")
        handler.end_headers()
        handler.wfile.write(b'{"id":')
        handler.close_connection = True

    upstreams[0].respond = cut
    response, _ = timed(client, payload())
    assert response.json()["ok"] and response.headers["x-nexus-routed-model"] == "fallback:backup"


def test_waiting_for_the_same_session_counts(limited):
    client, proxy, upstreams = limited
    upstreams[0].release.clear()
    headers = {"x-session-id": "busy"}
    with client.stream("POST", "/v1/messages", json={**payload(), "stream": True}, headers=headers) as first:
        next(first.iter_bytes())
        response, elapsed = timed(client, payload(), headers=headers)
        upstreams[0].release.set()
    assert (response.status_code, response.json()["error"]["type"]) == (504, "timeout_error")
    assert LIMIT <= elapsed < LIMIT + SLACK and len(upstreams[0].requests) == 1
    assert client.post("/v1/messages", json=payload(), headers=headers).status_code == 200  # the lock was released


def test_no_deadline_by_default(harness):  # noqa: F811
    client, proxy, upstreams = harness
    assert not proxy._deadline()
    upstreams[0].respond = slow(LIMIT * 1.5)
    assert timed(client, payload())[0].headers["x-nexus-routed-model"] == "primary:main"


@pytest.mark.parametrize("value", [-1, True, None, "soon", float("inf")])
def test_a_bad_setting_is_rejected(harness, value):  # noqa: F811
    _, proxy, _ = harness
    with pytest.raises((ValueError, TypeError)):
        proxy._apply({**proxy.config, "request_deadline_seconds": value})


def test_token_counting_is_bounded(limited):
    client, _, upstreams = limited
    upstreams[0].respond = upstreams[1].respond = headers_then_silence
    response, elapsed = timed(client, payload(), "/v1/messages/count_tokens")
    assert response.status_code == 404 and elapsed < LIMIT + SLACK


def test_the_gateway_keeps_the_same_deadline(gateway_harness):  # noqa: F811
    client, server, upstream, _ = gateway_harness
    server.gateway.config["request_deadline_seconds"] = LIMIT
    normal = upstream.respond
    upstream.respond = slow(3)
    response, elapsed = timed(client, gateway_payload(), headers={"x-session-id": "slow"})
    assert (response.status_code, response.json()["error"]["type"]) == (504, "timeout_error")
    assert elapsed < LIMIT + SLACK and len(upstream.requests) == 1
    assert "Summarize" not in json.dumps(response.json())

    upstream.respond = normal
    db.upsert_provider_health_state("vertex", {"auth": "ok", "quota": "healthy", "health_score": 1})
    assert load_provider_health(["vertex"])["vertex"].health_score > 0.8
    upstream.release.clear()
    threading.Timer(LIMIT * 2, upstream.release.set).start()
    response, elapsed = timed(client, {**gateway_payload(), "stream": True}, headers={"x-session-id": "long"})
    assert response.status_code == 200 and b"message_stop" in response.content and elapsed > LIMIT


def test_deadline_counts_down_and_releases_the_lock():
    deadline, lock = Deadline(0.05), threading.Lock()
    assert 0 < deadline.remaining() <= 0.05 and not deadline.expired
    with pytest.raises(ZeroDivisionError), deadline.holding(lock):
        1 / 0
    assert not lock.locked()
    with lock, pytest.raises(DeadlineExceeded), deadline.holding(lock):
        pass
    assert deadline.expired and deadline.remaining() == 0
    assert not Deadline(0) and Deadline(0).remaining() is None and not Deadline(0).expired
