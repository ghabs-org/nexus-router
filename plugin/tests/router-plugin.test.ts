import test from "node:test";
import assert from "node:assert/strict";

import { __testHelpers } from "../src/index.ts";

const {
  rememberRouteMode,
  rememberLastDecision,
  rememberFailedOverride,
  rememberRecentConversationText,
  takeRecentConversationContext,
  rememberConversationContextForSession,
  resolveRouteModeDetailsFromContext,
  shouldUseContextualLlmClassifier,
  shouldBypassCompiledRetryRouting,
  classifySessionKind,
  isShortFollowUpForContextualRouting,
  inferFailureFromRuntime,
  getFailedOverrideBlock,
  chooseUnblockedFallback,
  shouldAutoEscalate,
  resetInMemoryRoutingState,
  normalizeAgentEndEvent,
  toModelRef,
  isConfiguredOwner,
  formatRouteInfo,
  formatDiagnostics,
  a2aPeer,
  routerHeaders,
  setRouterToken,
  enqueuePendingOutcome,
  peekPendingOutcome,
  shiftPendingOutcome,
} = __testHelpers;

test("explicit auto mode stays sticky beyond the recent-message TTL", async () => {
  const realNow = Date.now;
  let now = 1_700_000_000_000;

  try {
    Date.now = () => now;
    resetInMemoryRoutingState();
    rememberRouteMode("session:test", "auto");

    now += 10 * 60 * 1000;

    const resolved = await resolveRouteModeDetailsFromContext(undefined, {
      sessionKey: "session:test",
    });

    assert.equal(resolved.mode, "auto");
    assert.equal(resolved.source, "session");
  } finally {
    Date.now = realNow;
    resetInMemoryRoutingState();
  }
});

test("short contextual follow-ups do not trigger the contextual LLM classifier", () => {
  assert.equal(isShortFollowUpForContextualRouting("Did you read this?"), true);
  assert.equal(
    shouldUseContextualLlmClassifier(
      "balanced",
      "We were discussing why the router was timing out.",
      "Did you read this?",
    ),
    false,
  );
  assert.equal(
    shouldUseContextualLlmClassifier(
      "auto",
      "We were discussing why the router was timing out.",
      "Can you compare the trade-offs between these two routing strategies?",
    ),
    true,
  );
});

test("longer ambiguous follow-ups can still opt into contextual LLM classification outside auto/fast", () => {
  assert.equal(
    shouldUseContextualLlmClassifier(
      "balanced",
      "We were discussing why the router was timing out.",
      "Can you compare the trade-offs between these two routing strategies?",
    ),
    true,
  );
  assert.equal(
    shouldUseContextualLlmClassifier(
      "reasoning",
      "We were discussing why the router was timing out.",
      "What architecture would you choose and why?",
    ),
    true,
  );
});

test("recent conversation text provides previous-turn context without current message", () => {
  resetInMemoryRoutingState();
  try {
    const key = "telegram:default:direct:";

    assert.equal(
      rememberRecentConversationText(key, "Please check Biome Backoffice improvements."),
      null,
    );

    const previous = rememberRecentConversationText(key, "Can you complete the BO tasks?");
    assert.equal(previous, "Please check Biome Backoffice improvements.");

    rememberConversationContextForSession("session:test", previous ?? "");
    assert.equal(takeRecentConversationContext("session:test"), "Please check Biome Backoffice improvements.");
  } finally {
    resetInMemoryRoutingState();
  }
});

test("compiled retry prompts for user-triggered retries are bypassed after a recent route decision", () => {
  resetInMemoryRoutingState();
  try {
    rememberLastDecision("session:test", {
      at: Date.now(),
      requestedRouteMode: "auto",
      routeMode: "balanced",
      source: "raw-user",
      sourceTag: "user",
      promptLen: 67,
      promptText: "Yes please, if not maybe gemini 3 flash",
      replyContextUsed: false,
      classifierSource: "heuristic",
      costProfile: "cheap",
      taskType: "fast_utility",
      confidence: 0.72,
      selectedModel: "google-gemini-cli/gemini-3-flash-preview",
      selectedProvider: "google-gemini-cli",
      fallbacks: [],
      excludedModels: [],
      score: 0.93,
      reason: [],
      autoEscalated: true,
    });

    assert.equal(
      shouldBypassCompiledRetryRouting({ trigger: "user" }, "compiled-prompt", "session:test"),
      true,
    );
    assert.equal(
      shouldBypassCompiledRetryRouting({ trigger: "heartbeat" }, "compiled-prompt", "session:test"),
      false,
    );
    assert.equal(
      shouldBypassCompiledRetryRouting({ trigger: "user" }, "raw-user", "session:test"),
      false,
    );
  } finally {
    resetInMemoryRoutingState();
  }
});

test("dreaming narrative sessions are classified as background memory work", () => {
  assert.equal(classifySessionKind("dreaming-narrative-rem-4aec231fb4d0"), "dreaming");
  assert.equal(classifySessionKind("agent:main:dreaming-narrative-light-4aec231fb4d0"), "dreaming");
  assert.equal(classifySessionKind("agent:main:telegram:direct:47168736"), "direct");
});


test("runtime capacity failures are inferred as rate-limit exhaustion", () => {
  const failure = inferFailureFromRuntime({
    success: false,
    error: "google-gemini-cli failed: HTTP 429 No capacity available",
  });

  assert.equal(failure.httpStatus, 429);
  assert.equal(failure.errorType, "rate_limit");
  assert.equal(failure.quotaHint, "exhausted");
  assert.equal(failure.quotaRemainingRatio, 0);
  assert.equal(failure.shouldCooldownOverride, true);
});

test("recent failed overrides block immediate re-selection and permit unblocked fallbacks", () => {
  resetInMemoryRoutingState();
  try {
    rememberFailedOverride(
      "session:test",
      "conversation:test",
      "google-gemini-cli/gemini-3-flash-preview",
      "google-gemini-cli",
      "rate_limit",
    );

    const blocked = getFailedOverrideBlock(
      "session:test",
      "conversation:test",
      "google-gemini-cli/gemini-3-flash-preview",
      "google-gemini-cli",
    );
    assert.ok(blocked);

    const fallback = chooseUnblockedFallback(
      [
        "google-gemini-cli/gemini-3-flash-preview",
        "github-copilot/gpt-5.4",
      ],
      "session:test",
      "conversation:test",
    );

    assert.equal(fallback, "github-copilot/gpt-5.4");
  } finally {
    resetInMemoryRoutingState();
  }
});

test("timeout failed overrides only block the timed-out model, not provider siblings", () => {
  resetInMemoryRoutingState();
  try {
    rememberFailedOverride(
      "session:test",
      "conversation:test",
      "nvidia/deepseek-ai/deepseek-v4-flash",
      "nvidia",
      "timeout",
    );

    assert.ok(
      getFailedOverrideBlock(
        "session:test",
        "conversation:test",
        "nvidia/deepseek-ai/deepseek-v4-flash",
        "nvidia",
      ),
    );

    assert.equal(
      getFailedOverrideBlock(
        "session:test",
        "conversation:test",
        "nvidia/qwen/qwen3-coder-480b-a35b-instruct",
        "nvidia",
      ),
      null,
    );

    const fallback = chooseUnblockedFallback(
      [
        "nvidia/deepseek-ai/deepseek-v4-flash",
        "nvidia/qwen/qwen3-coder-480b-a35b-instruct",
      ],
      "session:test",
      "conversation:test",
    );

    assert.equal(fallback, "nvidia/qwen/qwen3-coder-480b-a35b-instruct");
  } finally {
    resetInMemoryRoutingState();
  }
});

test("auto escalation threshold is calibrated to avoid escalating ordinary 0.72 confidence routes", () => {
  assert.equal(shouldAutoEscalate(0.60), true);
  assert.equal(shouldAutoEscalate(0.69), true);
  assert.equal(shouldAutoEscalate(0.70), false);
  assert.equal(shouldAutoEscalate(0.72), false);
});

test("route command evidence lines record channel and session so probes cannot pass as Telegram", () => {
  const receipt = __testHelpers.routeCommandLogLine("telegram", "agent:main:telegram:direct:1", "/route status");
  assert.equal(receipt, "[hook-command] source=command channel=telegram session=agent:main:telegram:direct:1 cmd=/route status");
  assert.match(__testHelpers.routeCommandLogLine(undefined, "", "/route"), /channel=unknown session=unknown cmd=\/route$/);
  assert.match(__testHelpers.routeCommandLogLine("web chat", "s", "/route"), /channel=web_chat /);

  const reply = __testHelpers.routeReplyLogLine("telegram", "s1", "set", "auto", "3/3");
  assert.equal(reply, "[route-command] channel=telegram session=s1 action=set mode=auto persisted=3/3 replied");
  assert.equal(__testHelpers.routeReplyLogLine("telegram", "s1", "status", "off"), "[route-command] channel=telegram session=s1 action=status mode=off replied");
});

test("provider errors on the last assistant message count as failures", () => {
  const event = normalizeAgentEndEvent({
    success: true,
    messages: [
      { role: "user", content: "hi" },
      { role: "assistant", stopReason: "error", errorMessage: "429 Provider returned error" },
    ],
  });
  assert.equal(event.success, false);
  const failure = inferFailureFromRuntime(event);
  assert.equal(failure.httpStatus, 429);
  assert.equal(failure.shouldCooldownOverride, true);

  const ok = { success: true, messages: [{ role: "assistant", stopReason: "stop" }] };
  assert.equal(normalizeAgentEndEvent(ok).success, true);
});

test("model refs compare with the provider prefix", () => {
  assert.equal(toModelRef("openrouter", "google/gemma:free"), "openrouter/google/gemma:free");
  assert.equal(toModelRef("openai", "openai/gpt"), "openai/gpt");
  assert.equal(toModelRef("openai", undefined), undefined);
});

test("the /route shortcut only accepts configured owners", () => {
  const config = { commands: { ownerAllowFrom: ["telegram:123"] } };
  assert.equal(isConfiguredOwner(config, "telegram", "123"), true);
  assert.equal(isConfiguredOwner(config, "telegram", "999"), false);
  assert.equal(isConfiguredOwner(config, "webchat", "123"), false);
  assert.equal(isConfiguredOwner(config, "telegram", "telegram:123"), true);
  assert.equal(isConfiguredOwner(config, "webchat", "telegram:123"), false);
  assert.equal(isConfiguredOwner(config, "telegram", ""), false);
  assert.equal(isConfiguredOwner({}, "telegram", "123"), false);
});

test("system wake-ups skip routing but real user turns do not", () => {
  const { isBackgroundTrigger } = __testHelpers;
  assert.equal(isBackgroundTrigger("event", "compiled-prompt"), true);
  assert.equal(isBackgroundTrigger("heartbeat", "compiled-prompt"), true);
  assert.equal(isBackgroundTrigger("memory", "compiled-prompt"), true);
  assert.equal(isBackgroundTrigger("event", "raw-user"), false);
  assert.equal(isBackgroundTrigger("user", "compiled-prompt"), false);
  assert.equal(isBackgroundTrigger(undefined, "compiled-prompt"), false);
});


test("/route info formats explain, outcome and feedback", () => {
  const text = formatRouteInfo({
    id: "dec-1", created_at: "2026-11-08T10:00:00Z", selected_model: "openai-codex/gpt-6.1-sol", routing_score: 0.8123,
    task_type: "coding", fallbacks: ["anthropic/claude-opus-5-5"], outcome_success: 0, latency_ms: 900,
    fallback_used: 1, fallback_model: "anthropic/claude-opus-5-5", input_tokens: 10, output_tokens: 5,
    explain: {
      rules_triggered: ["static_weights", "provider_filter"], policy_id: "exp:candidate",
      classifier: { task_type: "coding", effective_task_type: "coding", source: "local", confidence: 0.91 },
      model_scores: [{ model: "openai-codex/gpt-6.1-sol", total: 0.8123 }],
      exclusions: { model_cooldown: 1, not_authed: 3 },
    },
    feedback: [{ verdict: "wrong", reason_tag: "quality", corrected_task: "reasoning" }],
  });
  assert.match(text, /Selected: openai-codex\/gpt-6.1-sol \(score 0.812\)/);
  assert.match(text, /Rules: static_weights, provider_filter/);
  assert.match(text, /Policy: exp:candidate/);
  assert.match(text, /Exclusions: model_cooldown=1, not_authed=3/);
  assert.match(text, /Outcome: failure \(900ms\) via fallback anthropic\/claude-opus-5-5; tokens: 10\/5/);
  assert.match(text, /Feedback: wrong:quality→reasoning/);
});

test("/route doctor lists warnings, providers and cooldowns", () => {
  const text = formatDiagnostics({
    warnings: ["model registry is older than 48h"],
    registry: { models: 10, authed_models: 4, updated_at: "2026-11-01" },
    classifier: { local_available: false, local_error: "missing artifact" },
    database: { decisions: 50, decisions_7d: 7, outcome_fill_7d: 0.5 },
    providers: { nvidia: { enabled: true, health_score: 0.9, auth: "ok", quota: "healthy" } },
    model_cooldowns: [{ model: "nvidia/x", scope: "coding", cooldown_until: "2026-11-08T10:05:00Z" }],
    cli_proxy: { active_pins: 2, turns_24h: 9, ordering: "learned" },
  });
  assert.match(text, /1 warning\(s\)/);
  assert.match(text, /4\/10 authed models/);
  assert.match(text, /local unavailable \(missing artifact\)/);
  assert.match(text, /nvidia: on health=0.9/);
  assert.match(text, /nvidia\/x \[coding\]/);
  assert.match(text, /CLI proxy: 2 pins, 9 turns\/24h, ordering=learned/);
  assert.match(formatDiagnostics({ warnings: [] }), /No warnings/);
});


test("router calls carry the configured token and nothing when unset", () => {
  setRouterToken(undefined);
  assert.deepEqual(routerHeaders({ "Content-Type": "application/json" }), { "Content-Type": "application/json" });
  setRouterToken("  secret-token  ");
  assert.deepEqual(routerHeaders(), { Authorization: "Bearer secret-token" });
  setRouterToken("   ");
  assert.deepEqual(routerHeaders(), {});
});

test("a model the account cannot use is a model failure, not a provider failure", () => {
  for (const error of [
    '404 copilot:fable-5.2: Execution failed: Model "claude-fable-5.2" is not available.',
    "404 model_not_found",
  ]) {
    const failure = inferFailureFromRuntime({ success: false, error });
    assert.deepEqual([failure.httpStatus, failure.errorType], [404, "model_not_found"], error);
  }
  assert.equal(inferFailureFromRuntime({ success: false, error: "503 service unavailable" }).errorType, "server");
});

const turn = (decisionId: string, runId?: string) =>
  ({ decisionId, runId, selectedModel: "lab/a", selectedProvider: "lab" }) as any;

test("a run that never ended does not pass its place on to later turns", () => {
  resetInMemoryRoutingState();
  enqueuePendingOutcome("s", turn("lost", "run-1"));
  enqueuePendingOutcome("s", turn("second", "run-2"));
  enqueuePendingOutcome("s", turn("third", "run-3"));
  assert.equal(peekPendingOutcome("s", "run-2")?.decisionId, "second");
  assert.equal(shiftPendingOutcome("s", "run-2")?.decisionId, "second");
  assert.equal(shiftPendingOutcome("s", "run-3")?.decisionId, "third");
  assert.equal(shiftPendingOutcome("s", "run-1"), undefined);
});

test("a run that was not routed takes no other turn's place", () => {
  resetInMemoryRoutingState();
  enqueuePendingOutcome("s", turn("first", "run-1"));
  assert.equal(shiftPendingOutcome("s", "run-1")?.decisionId, "first");
  enqueuePendingOutcome("s", turn("waiting", "run-2"));
  assert.equal(shiftPendingOutcome("s", "heartbeat"), undefined);
  assert.equal(shiftPendingOutcome("s", "run-2")?.decisionId, "waiting");
});

test("without usable run ids, results follow the order of the turns", () => {
  resetInMemoryRoutingState();
  for (const id of ["a", "b"]) enqueuePendingOutcome("s", turn(id));
  assert.equal(shiftPendingOutcome("s")?.decisionId, "a");
  assert.equal(shiftPendingOutcome("s", "run-9")?.decisionId, "b");
  enqueuePendingOutcome("s", turn("c", "id-from-one-hook"));
  assert.equal(shiftPendingOutcome("s", "id-from-the-other")?.decisionId, "c");
});

test("only sessions of an A2A agent name one", () => {
  assert.equal(a2aPeer("agent:main:a2a:default:direct:Lampo:ctx-1"), "lampo");
  assert.equal(a2aPeer("agent:main:telegram:direct:123"), undefined);
  assert.equal(a2aPeer("agent:main:telegram:default:direct:lampo"), undefined);
  assert.equal(a2aPeer(undefined), undefined);
});
