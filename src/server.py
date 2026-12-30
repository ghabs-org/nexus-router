"""
server.py — Lightweight HTTP API server for Nexus Router.

Exposes the router over HTTP so the OpenClaw plugin (Node.js) can call it.
Runs on localhost only. Not intended for external exposure.

Endpoints:
  POST /route         → route a turn, returns RoutingDecision (+ explain)
  POST /outcome       → record turn outcome (feeds per-model cooldowns)
  GET  /route-info    → ?id=<decision_id>: stored decision, explain, outcome, feedback
  GET  /diagnostics   → registry/classifier/DB/policy/provider/cooldown/CLI state
  GET  /health        → server + provider health check
  GET  /stats         → model stats summary
  GET  /route-mode    → saved route-mode preference
  POST /probe         → probe all provider auth status
  POST /feedback      → record routing feedback
  POST /plugin-events → OpenClaw plugin observations (no message text) for /diagnostics
  POST /route-mode    → save route-mode preference
  POST /v1/messages | /v1/chat/completions | /v1/responses → CLI wire proxy
  POST /v1/messages/count_tokens, GET /v1/models, GET /v1/nexus/cli-status

Usage:
  python -m src.server [--port 7771]
"""

import argparse
import hmac
import json
import os
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse

from .router import Router
from .classifier import extract_pre_signals, heuristic_classify, classify_with_model
from .types import ClassifierOutput, PreSignals

try:
    from .local_classifier import classify_with_local_model, get_local_classifier
except Exception:  # pragma: no cover - optional local ML deps
    class _LocalClassifierUnavailable:
        load_error = "import_failed"

    def get_local_classifier():
        return _LocalClassifierUnavailable()

    def classify_with_local_model(*args, **kwargs):
        return None

try:
    from .jev_classifier import classify_with_jev
except Exception:  # pragma: no cover - never optional in practice (stdlib only)
    def classify_with_jev(*args, **kwargs):
        return None
from . import dashboard
from .health import load_provider_health
from .http_helpers import asset_response
from .health_updater import probe_all_providers, observe_turn_outcome
from . import cooldowns, correction_memory
from .privacy import private_request
from .db import PhoneFeedbackDisabled, ensure_schema, update_outcome, load_model_stats, record_feedback, record_plugin_event, set_route_mode_preference, get_route_mode_preference, load_decision_info


_ClassifierResult = TypeVar("_ClassifierResult")
_CLASSIFIER_WORKERS = 4
_classifier_pool = ThreadPoolExecutor(max_workers=_CLASSIFIER_WORKERS)
_classifier_slots = threading.BoundedSemaphore(_CLASSIFIER_WORKERS)


def _classify_before(
    deadline: float | None,
    classify: Callable[[], _ClassifierResult | None],
) -> _ClassifierResult | None:
    if deadline is None:
        return classify()
    if deadline <= time.monotonic() or not _classifier_slots.acquire(blocking=False):
        return None

    try:
        result = _classifier_pool.submit(classify)
    except Exception:
        _classifier_slots.release()
        raise
    # Keep the slot occupied until the classifier finishes, even when the caller leaves.
    result.add_done_callback(lambda _: _classifier_slots.release())
    try:
        return result.result(timeout=max(0.0, deadline - time.monotonic()))
    except TimeoutError:
        result.cancel()
        return None


def _is_tiny_prompt(message: str) -> bool:
    text = (message or "").strip()
    if len(text) <= 24:
        return True
    if len(text.split()) <= 5 and len(text) <= 48:
        return True
    return False


def should_reclassify_with_llm(
    classifier: ClassifierOutput | None,
    use_llm: bool,
    conversation_context: str | None,
    message: str | None = None,
) -> bool:
    return bool(
        use_llm
        and classifier is not None
        and classifier.task_type in {"general_chat", "fast_utility"}
        and conversation_context
        and conversation_context.strip()
        and (message is None or not _is_tiny_prompt(message))
    )


def _has_rich_signals(pre_signals: PreSignals) -> bool:
    return any([
        pre_signals.has_image,
        pre_signals.has_code,
        pre_signals.has_diff,
        pre_signals.has_logs,
        pre_signals.has_url,
        pre_signals.has_file_refs,
    ])


def _apply_low_signal_guardrail(
    classifier: ClassifierOutput | None,
    *,
    classifier_source: str,
    pre_signals: PreSignals,
    message: str,
    mode: str | None,
    route_mode: str | None,
) -> tuple[ClassifierOutput | None, str | None]:
    """
    Guardrail for tiny/low-signal turns during shadow/off routing.

    Prevent obviously wrong labels like vision/long_context/coding for short
    confirmations or meta-chat when there is no supporting structural evidence.
    """
    if classifier is None:
        return None, None
    if classifier_source == 'explicit':
        return classifier, None

    normalized_mode = (mode or '').strip().lower()
    normalized_route_mode = (route_mode or '').strip().lower()

    if normalized_mode != 'shadow' and normalized_route_mode != 'off':
        return classifier, None

    if _has_rich_signals(pre_signals):
        return classifier, None

    low_signal = (
        _is_tiny_prompt(message)
        or (pre_signals.estimated_tokens <= 80 and pre_signals.message_length <= 240)
    )
    if not low_signal:
        return classifier, None

    if classifier.confidence >= DEFAULT_LOW_SIGNAL_GUARDRAIL_MIN_CONFIDENCE:
        return classifier, None

    if classifier.task_type not in {'vision', 'long_context', 'coding', 'code_review'}:
        return classifier, None

    original = classifier.task_type
    classifier.task_type = 'general_chat'
    classifier.subtype = None
    classifier.needs_tools = False
    classifier.needs_vision = False
    classifier.needs_long_context = False
    classifier.cost_profile = 'balanced'
    classifier.complexity = 'low'
    return classifier, f'low_signal_guardrail:{original}->general_chat'

DEFAULT_PORT = 7771
DEFAULT_CLASSIFIER_TIMEOUT_SECONDS = int(os.environ.get("NEXUS_ROUTER_CLASSIFIER_TIMEOUT_SECONDS", "6"))
DEFAULT_LOW_SIGNAL_GUARDRAIL_MIN_CONFIDENCE = float(
    os.environ.get("NEXUS_ROUTER_LOW_SIGNAL_GUARDRAIL_MIN_CONFIDENCE", "0.45")
)

PLUGIN_EVENT_KINDS = {"message", "card", "route"}
PLUGIN_EVENT_CODE = re.compile(r"[a-z0-9_.:-]{1,64}")
# Explicit modes force their own task, and attachments bring needs the text cannot show.
CORRECTION_MEMORY_ROUTE_MODES = {"auto", "balanced", "off"}

# Lazy-init router
_router: Router | None = None
_cli_proxy = None
_cli_proxy_lock = threading.Lock()


def _get_cli_proxy():
    global _cli_proxy
    with _cli_proxy_lock:
        if _cli_proxy is None:
            from .cli_proxy import CliProxy
            _cli_proxy = CliProxy()
    return _cli_proxy


def _get_router() -> Router:
    global _router
    if _router is None:
        _router = Router(persist=True)
    return _router


def _valid_catalog(items) -> bool:
    if not isinstance(items, list) or len(items) > 200:
        return False
    for item in items:
        if isinstance(item, dict):
            if set(item) - {"id", "context_window", "vision"}:
                return False
            if item.get("context_window") is not None and (
                type(item["context_window"]) is not int or not 0 < item["context_window"] <= 10_000_000
            ):
                return False
            if "vision" in item and not isinstance(item["vision"], bool):
                return False
            item = item.get("id")
        if not isinstance(item, str) or "/" not in item or len(item) > 200:
            return False
    return True


def _observe_model_outcome(decision_id: str, success: bool, selected_skipped: bool = False) -> None:
    """Feed the per-model circuit breaker from an advisory outcome.

    ``selected_skipped``: the caller never ran the router's pick, so it earns no verdict.
    """
    info = load_decision_info(decision_id)
    if not info or not info.get("selected_model"):
        return
    explain = info.get("explain") if isinstance(info.get("explain"), dict) else {}
    scope = (explain.get("classifier") or {}).get("effective_task_type") or info.get("task_type") or "general_chat"
    if info.get("fallback_used") and info.get("fallback_model"):
        # The turn's result belongs to the fallback; the primary failed.
        if not selected_skipped:
            cooldowns.record_turn(info["selected_model"], scope, False)
        model = info["fallback_model"]
    elif selected_skipped:
        return
    else:
        model = info["selected_model"]
    cooldowns.record_turn(model, scope, success)


# Optional shared secret. Unset = open (loopback-only deployments, tests). The desktop
# app's built-in router sets this attribute per launch instead of the environment.
ROUTER_TOKEN: str | None = os.getenv("NEXUS_ROUTER_TOKEN", "").strip() or None
OPEN_PATHS = {"/health"}


def _authorized(handler: BaseHTTPRequestHandler, path: str) -> bool:
    """Bearer token on every endpoint but /health; CLI wire paths also take it as x-api-key."""
    token = ROUTER_TOKEN
    if not token or path in OPEN_PATHS:
        return True
    header = handler.headers.get("Authorization", "")
    supplied = header[7:].strip() if header[:7].lower() == "bearer " else ""
    if not supplied and path.startswith("/v1/"):
        # Claude Code sends ANTHROPIC_API_KEY as x-api-key; Codex sends OPENAI_API_KEY as Bearer.
        supplied = handler.headers.get("x-api-key", "").strip()
    return bool(supplied) and hmac.compare_digest(supplied.encode(), token.encode())


def _json_response(handler: BaseHTTPRequestHandler, status: int, data: Any):
    body = json.dumps(data, default=str).encode()
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
    except BrokenPipeError:
        pass  # Client disconnected before response was sent — benign


def _read_body(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", 0))
    if length == 0:
        return {}
    return json.loads(handler.rfile.read(length))


def _private_route(body: dict) -> dict:
    """Only the structural classifier sees the prompt. Never trust free-form hints."""
    message = body.get("message", "")
    if not isinstance(message, str):
        raise ValueError("invalid private message")
    mode = body.get("route_mode")
    profile = body.get("cost_profile")
    return {
        "message": message,
        "a2a_peer": body.get("a2a_peer"),
        "channel": "a2a",
        "mode": "shadow" if body.get("mode") == "shadow" else "route",
        "route_mode": mode if mode in ("auto", "balanced", "fast", "reasoning", "eco", "free", "off") else "auto",
        "cost_profile": profile if profile in ("cheap", "balanced", "premium") else "balanced",
        "has_image": body.get("has_image") is True,
        "free_only": body.get("free_only") is True,
        "dry_run": body.get("dry_run") is True,
        "allowed_providers": body.get("allowed_providers"),
    }


class RouterHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        # Suppress default Apache-style logs; use print for important events only
        pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path in dashboard.ASSETS:
            asset_response(self, *dashboard.ASSETS[path])
            return
        if not _authorized(self, path):
            _json_response(self, 401, {"error": "unauthorized"})
            return

        try:
            if path == "/v1/nexus/cli-status":
                _json_response(self, 200, _get_cli_proxy().status(self.server.server_port))

            elif path == "/v1/models":
                _json_response(self, 200, _get_cli_proxy().models())

            elif path == "/health":
                provider_health = load_provider_health()
                _json_response(self, 200, {
                    "status": "ok",
                    "providers": {
                        p: {
                            "auth": ph.auth,
                            "quota": ph.quota,
                            "quota_remaining_ratio": ph.quota_remaining_ratio,
                            "health_score": ph.health_score,
                            "last_check_at": ph.last_check_at,
                        }
                        for p, ph in provider_health.items()
                    },
                })

            elif path == "/stats":
                from .db import load_cost_24h

                stats = load_model_stats()
                cost = load_cost_24h()
                _json_response(self, 200, {
                    "total_models": len(stats),
                    "models": [
                        {
                            "model": m,
                            "total_selected": s.get("total_selected", 0),
                            "success_rate": s.get("success_rate"),
                            "avg_latency_ms": s.get("avg_latency_ms"),
                            "total_override": s.get("total_override", 0),
                            "estimated_cost_usd_24h": cost.get(m),
                        }
                        for m, s in sorted(stats.items(), key=lambda x: -(x[1].get("total_selected") or 0))
                    ],
                })

            elif path == "/diagnostics":
                from .diagnostics import collect
                try:
                    router = _get_router()
                except FileNotFoundError:  # missing registry is itself a diagnostic
                    router = None
                _json_response(self, 200, collect(router, _get_cli_proxy()))

            elif path == "/decisions":
                from urllib.parse import parse_qs
                from .db import load_recent_decisions

                query = parse_qs(urlparse(self.path).query or "")
                first = lambda key: (query.get(key) or [None])[0]
                try:
                    limit = max(1, min(200, int(first("limit") or 50)))
                except ValueError:
                    limit = 50
                _json_response(self, 200, {"items": load_recent_decisions(
                    source_type=first("source_type"), nexus_project=first("nexus_project"), limit=limit)})

            elif path in {"/dashboard/data", "/dashboard/history", "/dashboard/decision"}:
                self._dashboard(path)

            elif path == "/pricing":
                from .pricing import pricing_table
                _json_response(self, 200, pricing_table())

            elif path == "/metrics":
                from .metrics import prometheus_text
                text = prometheus_text().encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(text)))
                self.end_headers()
                self.wfile.write(text)

            elif path == "/route-info":
                from urllib.parse import parse_qs
                decision_id = str((parse_qs(urlparse(self.path).query or "").get("id") or [""])[0]).strip()
                info = load_decision_info(decision_id) if decision_id else None
                if info is None:
                    _json_response(self, 404 if decision_id else 400,
                                   {"error": "decision_not_found" if decision_id else "id required"})
                else:
                    _json_response(self, 200, info)

            elif path == "/route-mode":
                from urllib.parse import parse_qs
                query = parse_qs(urlparse(self.path).query or "")
                key = str((query.get("key") or [""])[0]).strip()
                scope = str((query.get("scope") or ["conversation"])[0]).strip().lower()
                if not key:
                    _json_response(self, 400, {"error": "key required"})
                    return
                pref = get_route_mode_preference(key, scope)
                _json_response(self, 200, {"preference": pref})

            else:
                _json_response(self, 404, {"error": "not_found"})

        except Exception as e:
            print(f"[router] GET {path} error: {e}")
            traceback.print_exc()
            _json_response(self, 500, {"error": str(e)})

    def _dashboard(self, path: str) -> None:
        from urllib.parse import parse_qs

        query = {key: values[0] for key, values in parse_qs(urlparse(self.path).query or "").items()}
        try:
            if path == "/dashboard/decision":
                found = dashboard.decision(query.get("id", ""))
                _json_response(self, 200 if found else 404, found or {"error": "decision_not_found"})
                return
            try:
                days, limit = int(query.get("days", 7)), int(query.get("limit", 25))
            except ValueError:
                raise dashboard.BadQuery("days and limit must be whole numbers") from None
            caller = query.get("caller") or None
            if path == "/dashboard/data":
                data = dashboard.overview(days, caller, query.get("baseline") or None)
            else:
                data = dashboard.history(query.get("q", ""), caller, query.get("outcome") or None, days,
                                         query.get("before") or None, limit)
            _json_response(self, 200, data)
        except dashboard.BadQuery as exc:
            _json_response(self, 400, {"error": str(exc)})

    def do_POST(self):
        path = urlparse(self.path).path
        if not _authorized(self, path):
            _json_response(self, 401, {"error": "unauthorized"})
            return

        try:
            body = _read_body(self)
        except Exception as e:
            _json_response(self, 400, {"error": f"invalid_body: {e}"})
            return

        if private_request(body) and path not in ("/route", "/outcome"):
            # In particular, never dispatch private content to a CLI or feedback store.
            _json_response(self, 403, {"error": "unsupported_phone_endpoint"})
            return

        if path in {"/v1/messages", "/v1/chat/completions", "/v1/responses"}:
            _get_cli_proxy().handle(self, body, path)
        elif path == "/v1/messages/count_tokens":
            _get_cli_proxy().count_tokens(self, body)
        elif path == "/route":
            self._handle_route(body)
        elif path == "/outcome":
            self._handle_outcome(body)
        elif path == "/probe":
            self._handle_probe(body)
        elif path == "/feedback":
            self._handle_feedback(body)
        elif path == "/route-mode":
            self._handle_route_mode(body)
        elif path == "/observe":
            self._handle_observe(body)
        elif path == "/plugin-events":
            self._handle_plugin_event(body)
        else:
            _json_response(self, 404, {"error": "not_found"})

    def _handle_route(self, body: dict):
        private = private_request(body)
        try:
            if private:
                body = _private_route(body)
            classifier_budget_ms = body.get("classifier_budget_ms")
            if classifier_budget_ms is not None and (
                type(classifier_budget_ms) is not int or not 0 <= classifier_budget_ms <= 60_000
            ):
                _json_response(self, 400, {"error": "classifier_budget_ms must be an integer from 0 to 60000"})
                return
            classifier_deadline = (
                None if classifier_budget_ms is None else time.monotonic() + classifier_budget_ms / 1000
            )
            message = body.get("message", "")
            has_image = bool(body.get("has_image", body.get("has_image_attachment", False)))
            cost_profile = body.get("cost_profile", "balanced")
            use_llm = bool(body.get("use_llm_classifier", False))
            classifier_model = body.get("classifier_model")
            raw_classifier_context = body.get("conversation_context")
            if raw_classifier_context is None:
                classifier_context = None
            elif isinstance(raw_classifier_context, str):
                classifier_context = raw_classifier_context
            else:
                _json_response(self, 400, {"error": "invalid_conversation_context_type"})
                return
            nexus_context = body.get("nexus_context")
            route_mode = body.get("route_mode")
            source_type = body.get("source_type") or "standalone"
            source_tag = body.get("source_tag")
            a2a_peer = body.get("a2a_peer")
            mode = body.get("mode")
            allowed_providers = body.get("allowed_providers")
            if allowed_providers is not None and (
                not isinstance(allowed_providers, list)
                or len(allowed_providers) > 64
                or any(not isinstance(p, str) or not p or len(p) > 64 for p in allowed_providers)
            ):
                _json_response(self, 400, {"error": "allowed_providers must be a list of provider ids"})
                return
            experiment_key = body.get("experiment_key")
            if experiment_key is not None and not isinstance(experiment_key, str):
                _json_response(self, 400, {"error": "experiment_key must be a string"})
                return
            dry_run = body.get("dry_run", False)
            available_models = body.get("available_models")
            if not isinstance(dry_run, bool) or (
                available_models is not None and not _valid_catalog(available_models)
            ):
                _json_response(self, 400, {"error": "dry_run must be boolean; available_models a list "
                                           "of provider/model ids or {id, context_window, vision}"})
                return
            provenance_mode = body.get("provenance_mode")
            if mode is None:
                mode = provenance_mode
            if mode is None:
                mode = "route"

            # Extract pre-signals
            pre_signals = extract_pre_signals(message, has_image_attachment=has_image)
            provider_health = load_provider_health()
            registry = _get_router()._registry

            # Classify — explicit classifier hint always wins. Otherwise prefer the
            # local classifier when available, then fall back through heuristic/LLM.
            raw_cls = body.get("classifier")
            classifier = None
            classifier_source = "fallback"
            classifier_debug: dict[str, Any] = {}

            if private:
                classifier = heuristic_classify(message, pre_signals) or ClassifierOutput(
                    task_type="general_chat", cost_profile=cost_profile, confidence=0.60,
                )
                classifier_source = "heuristic"
            elif raw_cls:
                classifier = ClassifierOutput(
                    task_type=raw_cls.get("task_type", "general_chat"),
                    subtype=raw_cls.get("subtype"),
                    complexity=raw_cls.get("complexity", "medium"),
                    needs_tools=bool(raw_cls.get("needs_tools", True)),
                    needs_vision=bool(raw_cls.get("needs_vision", False)),
                    needs_long_context=bool(raw_cls.get("needs_long_context", False)),
                    cost_profile=raw_cls.get("cost_profile", "balanced"),
                    confidence=float(raw_cls.get("confidence", 0.75)),
                    detected_language=raw_cls.get("detected_language"),
                )
                classifier_source = "explicit"

            if classifier is None:
                local_result = _classify_before(
                    classifier_deadline,
                    lambda: classify_with_local_model(message, pre_signals, conversation_context=classifier_context),
                )
                if local_result is not None:
                    classifier = local_result.classifier
                    classifier_source = "local"
                    classifier_debug["local_confidence"] = round(local_result.confidence, 4)
                    classifier_debug["local_margin"] = round(local_result.margin, 4)
                    classifier_debug["local_top2"] = [
                        {"label": label, "confidence": round(score, 4)}
                        for label, score in local_result.top2
                    ]
                    classifier_debug["local_artifact_dir"] = local_result.artifact_dir
                else:
                    local_classifier = get_local_classifier()
                    if local_classifier.load_error:
                        classifier_debug["local_unavailable"] = local_classifier.load_error

            # Jev decision model: typed Choice with calibrated confidence.
            # Runs when nothing classified yet, or when the local model is
            # weak (below JEV_LOCAL_FLOOR) — Jev wins ties and up. Low
            # Jev confidence or any failure returns None -> keep local,
            # then heuristic/LLM next as before.
            _local_conf = getattr(local_result, "confidence", 1.0) if classifier_source == "local" else 1.0
            if not private and (classifier is None or _local_conf < float(os.getenv("JEV_LOCAL_FLOOR", "0.6"))):
                jev_result = _classify_before(
                    classifier_deadline,
                    lambda: classify_with_jev(message, pre_signals, conversation_context=classifier_context),
                )
                if jev_result is not None and (classifier is None or jev_result.confidence >= _local_conf):
                    classifier = jev_result.classifier
                    classifier_source = "jev"
                    classifier_debug["jev_confidence"] = round(jev_result.confidence, 4)
                    classifier_debug["jev_top2"] = sorted(
                        jev_result.probabilities.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )[:2]

            if classifier is None:
                # Heuristic fallback — only for unambiguous structural signals
                # (image attachment, token count). Named task heuristics (coding,
                # fast_utility, etc.) are intentionally removed so the LLM classifier
                # can read context and make the call.
                # Reason is logged so routing debug shows why heuristic was used.
                local_classifier = get_local_classifier()
                _local_err = getattr(local_classifier, "load_error", None)
                heuristic_reason = f"local_classifier_unavailable:{_local_err}" if _local_err else "local_classifier_no_result"
                classifier = heuristic_classify(message, pre_signals)
                if classifier is not None:
                    classifier_source = "heuristic"
                    classifier_debug["heuristic_reason"] = heuristic_reason

            # Keep the earlier result so a failed LLM pass can't discard it.
            pre_llm_classifier = classifier
            pre_llm_source = classifier_source
            if should_reclassify_with_llm(classifier, use_llm, classifier_context, message):
                classifier = None
                classifier_source = "fallback"

            if classifier is None and use_llm:
                classifier = _classify_before(
                    classifier_deadline,
                    lambda: classify_with_model(
                        message=message,
                        pre_signals=pre_signals,
                        conversation_context=classifier_context,
                        model=classifier_model,
                        registry=registry,
                        provider_health=provider_health,
                        timeout_seconds=DEFAULT_CLASSIFIER_TIMEOUT_SECONDS,
                    ),
                )
                if classifier is not None:
                    classifier_source = "llm"
                elif pre_llm_classifier is not None:
                    classifier = pre_llm_classifier
                    classifier_source = pre_llm_source

            reply_context_used = (
                classifier_source == "llm"
                and bool(classifier_context and classifier_context.strip())
            )

            normalized_route_mode = str(route_mode or "auto").strip().lower()

            # Apply free-only filter: when the plugin sends free_only=true, override
            # route_mode to 'free' so the scorer hard-filters to is_free==true models.
            free_only = bool(body.get('free_only') or False)
            if free_only and normalized_route_mode not in {'off', 'free', 'reasoning', 'fast', 'eco'}:
                route_mode = 'free'
                normalized_route_mode = 'free'

            if classifier is None:
                classifier = ClassifierOutput(
                    task_type="general_chat",
                    cost_profile=cost_profile,
                    confidence=0.60,
                )
                classifier_source = "fallback"
            else:
                classifier, guardrail_reason = _apply_low_signal_guardrail(
                    classifier,
                    classifier_source=classifier_source,
                    pre_signals=pre_signals,
                    message=message,
                    mode=str(mode).strip() if mode is not None else None,
                    route_mode=route_mode,
                )
                if guardrail_reason:
                    classifier_debug["guardrail_reason"] = guardrail_reason
                if normalized_route_mode != "auto":
                    # Explicit modes may override cost posture; auto should preserve
                    # the classifier's own cost/profile signal.
                    classifier.cost_profile = cost_profile

            # A task the user already gave similar messages through feedback wins
            # over the classifier until the next retrain learns it.
            correction = None
            if (
                not private and classifier_source != "explicit"
                and normalized_route_mode in CORRECTION_MEMORY_ROUTE_MODES
                and not (pre_signals.has_image or classifier.needs_vision)
            ):
                try:
                    match = correction_memory.lookup(message)
                except Exception as exc:  # the classifier's answer stands
                    print(f"[router] correction memory unavailable: {exc}", flush=True)
                    match = None
                if match is not None and match.task_type != classifier.task_type:
                    correction = match.explain(classifier.task_type, classifier_source)
                    correction["from_confidence"] = classifier.confidence
                    classifier.task_type = match.task_type
                    classifier.subtype = None
                    classifier.confidence = max(classifier.confidence, correction_memory.CONFIDENCE)
                    classifier_debug["correction_memory"] = correction
                    # Unreviewed decisions only become training data when the local
                    # model chose them, so a memory pick never trains on itself.
                    classifier_source = "memory"

            decision = _get_router().route(
                classifier=classifier,
                pre_signals=pre_signals,
                nexus_context=nexus_context or {},
                route_mode=route_mode,
                mode=str(mode).strip() if mode is not None else None,
                source_type=str(source_type).strip() if source_type is not None else "standalone",
                source_tag=str(source_tag).strip() if source_tag is not None else None,
                message_text=None if private else message,
                classifier_source=classifier_source,
                free_only=free_only,
                allowed_providers=allowed_providers,
                experiment_key=experiment_key,
                dry_run=dry_run,
                available_models=available_models,
                correction=correction,
                a2a_peer=a2a_peer if isinstance(a2a_peer, str) else None,
                channel=body.get("channel"),
            )

            local_bits = ""
            if classifier_debug.get("local_confidence") is not None:
                local_bits += (
                    f" local_confidence={classifier_debug['local_confidence']:.4f}"
                    f" local_margin={classifier_debug['local_margin']:.4f}"
                )
            elif classifier_debug.get("local_unavailable"):
                local_bits += f" local_unavailable={classifier_debug['local_unavailable']}"
            if classifier_debug.get("guardrail_reason"):
                local_bits += f" guardrail={classifier_debug['guardrail_reason']}"
            if correction:
                local_bits += f" correction_memory={correction['from_task']}->{correction['task_type']}"

            print(
                "route"
                f" mode={route_mode or 'balanced'}"
                f" profile={cost_profile}"
                f" classifier={classifier_source}"
                f" task={decision.task_type}"
                f" complexity={classifier.complexity}"
                f" confidence={decision.confidence:.2f}"
                f" model={decision.selected_model}"
                f" provider={decision.selected_provider}"
                f" score={decision.score:.3f}"
                f" prompt_len={len(message)}"
                f" est_tokens={pre_signals.estimated_tokens}"
                f"{local_bits}",
                flush=True,
            )

            _json_response(self, 200, {
                "decision_id": decision.decision_id,
                "task_type": decision.task_type,
                "confidence": decision.confidence,
                "selected_model": decision.selected_model,
                "selected_provider": decision.selected_provider,
                "fallbacks": decision.fallbacks,
                "excluded_models": decision.excluded_models,
                "score": decision.score,
                "reason": decision.reason,
                "mechanisms": decision.mechanisms,
                "confidence_gate_triggered": decision.confidence_gate_triggered,
                "confidence_gate_threshold": decision.confidence_gate_threshold,
                "selected_component_scores": decision.selected_component_scores,
                "selected_component_contributions": decision.selected_component_contributions,
                "classifier_source": classifier_source,
                "reply_context_used": reply_context_used,
                "classifier_provider": getattr(classifier, "classifier_provider", None),
                "classifier_model": getattr(classifier, "classifier_model", None),
                "classifier_debug": classifier_debug,
                "explain": {} if private else decision.explain,
                "policy_id": decision.policy_id,
                "pre_signals": {
                    "has_image": pre_signals.has_image,
                    "has_code": pre_signals.has_code,
                    "has_diff": pre_signals.has_diff,
                    "has_logs": pre_signals.has_logs,
                    "estimated_tokens": pre_signals.estimated_tokens,
                },
            })

        except Exception as e:
            # No eligible model (e.g. none for the caller's allowed providers) is a
            # conflict the caller can act on, not a server fault.
            no_model = isinstance(e, RuntimeError) and str(e).startswith("No eligible ")
            if private:
                _json_response(self, 409 if no_model else 500, {"error": "phone_route_failed"})
                return
            if not no_model:
                traceback.print_exc()
            _json_response(self, 409 if no_model else 500, {"error": str(e)})

    def _handle_outcome(self, body: dict):
        try:
            decision_id = body.get("decision_id")
            if not decision_id:
                _json_response(self, 400, {"error": "decision_id required"})
                return
            if private_request(body):
                body = {key: body[key] for key in (
                    "success", "selected_skipped", "latency_ms", "input_tokens", "output_tokens", "total_tokens",
                ) if type(body.get(key)) in (bool, int, float)}
            skipped = body.get("selected_skipped") is True

            private_outcome = update_outcome(
                decision_id=decision_id,
                success=bool(body.get("success", True)),
                latency_ms=body.get("latency_ms"),
                fallback_used=bool(body.get("fallback_used", False)),
                fallback_model=body.get("fallback_model"),
                selected_skipped=skipped,
                user_override=bool(body.get("user_override", False)),
                user_override_model=body.get("user_override_model"),
                input_tokens=body.get("input_tokens"),
                output_tokens=body.get("output_tokens"),
                total_tokens=body.get("total_tokens"),
            )
            if private_outcome:
                _json_response(self, 200, {"ok": True})
                return
            try:
                _observe_model_outcome(decision_id, bool(body.get("success", True)), skipped)
            except Exception as exc:  # advisory accounting must not fail the outcome
                print(f"[router] model cooldown update failed: {exc}", flush=True)

            provider = body.get("provider")
            if provider:
                observe_turn_outcome(
                    provider=provider,
                    http_status=body.get("http_status", 200 if body.get("success") else 500),
                    latency_ms=body.get("latency_ms"),
                    error_type=body.get("error_type"),
                    quota_hint=body.get("quota_hint"),
                    quota_remaining_ratio=body.get("quota_remaining_ratio"),
                )

            _json_response(self, 200, {"ok": True})

        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_observe(self, body: dict):
        """A caller saw a provider succeed or fail outside a routed turn (e.g. a usage limit)."""
        provider = body.get("provider")
        status = body.get("http_status")
        error_type = body.get("error_type")
        if not isinstance(provider, str) or not provider or len(provider) > 64:
            _json_response(self, 400, {"error": "provider required"})
            return
        if status is not None and (type(status) is not int or not 100 <= status <= 599):
            _json_response(self, 400, {"error": "http_status must be an HTTP status code"})
            return
        if error_type not in {None, "rate_limit", "auth", "server", "timeout", "rate_limit_exhausted"}:
            _json_response(self, 400, {"error": "unknown error_type"})
            return
        latency = body.get("latency_ms")
        observe_turn_outcome(
            provider=provider,
            http_status=status,
            latency_ms=latency if type(latency) is int and latency >= 0 else None,
            error_type=error_type,
            quota_hint=body.get("quota_hint") if isinstance(body.get("quota_hint"), str) else None,
        )
        _json_response(self, 200, {"ok": True})

    def _handle_plugin_event(self, body: dict):
        """The OpenClaw plugin reports one observation; /diagnostics warns on failure streaks."""
        kind, ok = body.get("kind"), body.get("ok")
        channel, detail = body.get("channel"), body.get("detail")
        if kind not in PLUGIN_EVENT_KINDS or not isinstance(ok, bool):
            _json_response(self, 400, {"error": "kind must be message|card|route and ok a boolean"})
            return
        if any(v is not None and not (isinstance(v, str) and PLUGIN_EVENT_CODE.fullmatch(v)) for v in (channel, detail)):
            _json_response(self, 400, {"error": "channel and detail must be short lowercase codes"})
            return
        try:
            record_plugin_event(kind, ok, channel, detail)
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})
            return
        _json_response(self, 200, {"ok": True})

    def _handle_probe(self, body: dict):
        try:
            providers = body.get("providers")
            results = probe_all_providers(providers)
            _json_response(self, 200, {"results": results})
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_feedback(self, body: dict):
        try:
            decision_id = body.get("decision_id")
            if not decision_id:
                _json_response(self, 400, {"error": "decision_id required"})
                return
            verdict = str(body.get("verdict") or "").strip().lower()
            if verdict not in {"correct", "wrong"}:
                _json_response(self, 400, {"error": "verdict must be correct|wrong"})
                return

            feedback_id = record_feedback(
                decision_id=decision_id,
                verdict=verdict,
                corrected_task=body.get("corrected_task"),
                model_verdict=body.get("model_verdict"),
                preferred_model=body.get("preferred_model"),
                reason_tag=body.get("reason_tag"),
                source_surface=body.get("source_surface"),
                source_channel=body.get("source_channel"),
                source_message_id=body.get("source_message_id"),
                source_user_id=body.get("source_user_id"),
                metadata=body.get("metadata") if isinstance(body.get("metadata"), dict) else None,
            )
            correction_memory.invalidate()
            _json_response(self, 200, {"ok": True, "feedback_id": feedback_id})
        except PhoneFeedbackDisabled:
            _json_response(self, 403, {"error": "feedback_disabled"})
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_route_mode(self, body: dict):
        try:
            key = str(body.get("key") or "").strip()
            mode = str(body.get("mode") or "").strip().lower()
            scope = str(body.get("scope") or "conversation").strip().lower()
            free_filter = bool(body.get("free_filter") or False)
            if not key:
                _json_response(self, 400, {"error": "key required"})
                return
            if mode not in {"auto", "balanced", "fast", "reasoning", "eco", "free", "off"}:
                _json_response(self, 400, {"error": "mode must be auto|balanced|fast|reasoning|eco|free|off"})
                return
            set_route_mode_preference(key, mode, scope, free_filter)
            pref = get_route_mode_preference(key, scope)
            _json_response(self, 200, {"ok": True, "preference": pref})
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})


def run(port: int = DEFAULT_PORT, host: str = "127.0.0.1"):
    router = _get_router()
    _get_cli_proxy()  # Validate interception configuration before accepting traffic.
    # Warm local inference and scoring before the health endpoint admits traffic.
    classify_with_local_model("Router startup warmup", PreSignals())
    router.route(ClassifierOutput(task_type="general_chat"), dry_run=True)
    # Docker explicitly opts into 0.0.0.0; its published port stays loopback.
    server = ThreadingHTTPServer((host, port), RouterHandler)
    print(f"Nexus Router server listening on http://127.0.0.1:{port}")
    print("Endpoints: /route /outcome /feedback /plugin-events /route-info /diagnostics /health /stats; "
          "CLI proxy: /v1/messages /v1/chat/completions /v1/responses /v1/models /v1/nexus/cli-status")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nexus Router HTTP server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default=os.environ.get("NEXUS_ROUTER_HOST", "127.0.0.1"))
    args = parser.parse_args()
    run(args.port, args.host)
