import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs, { appendFile } from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";

import plugin, { __testHelpers } from "../src/index.ts";

// This test worker exercises real hooks. Never put synthetic hook entries in the
// live plugin log used by the host's route checker.
const realAppend = fs.appendFile;
fs.appendFile = async (file, ...opts) => {
  if (file !== "/tmp/nexus-router-hook.log") await realAppend(file, ...opts);
};
syncBuiltinESMExports();
assert.notEqual(appendFile, realAppend);
after(() => { fs.appendFile = realAppend; syncBuiltinESMExports(); });

const pinned = {
  sessionKey: "agent:test:telegram:direct:123456",
  sessionId: "test-session",
  agentId: "test",
  trigger: "user",
  modelProviderId: "openai",
  modelId: "pinned-model",
};
const route = {
  decision_id: "test-decision",
  task_type: "reasoning",
  selected_model: "nvidia/suggested-model",
  selected_provider: "nvidia",
  confidence: 0.91,
  fallbacks: [],
  score: 0.9,
  reason: [],
  classifier_source: "local",
};

type MockRouteResponse = typeof route & {
  explain?: { classifier?: { task_type?: string; effective_task_type?: string } };
};

function fixture(t, routeMode?: string, opts: {
  bridgeStatus?: number;
  pluginConfig?: { timeoutMs: number };
  routeResponse?: MockRouteResponse;
  telegram?: boolean;
} = {}) {
  __testHelpers.resetInMemoryRoutingState();
  const hooks = new Map();
  const calls: { path: string; body: any }[] = [];
  const events: any[] = [];
  const telegramMessages: string[] = [];
  let command: any;
  t.mock.method(globalThis, "fetch", async (url, init) => {
    const path = new URL(String(url)).pathname;
    if (init?.method !== "POST") {
      return path === "/route-mode" && routeMode
        ? Response.json({ preference: { mode: routeMode, updated_at: new Date().toISOString() } })
        : Response.json({}, { status: 404 });
    }
    if (path === "/plugin-events") {
      events.push(JSON.parse(String(init.body)));
      return Response.json({ ok: true });
    }
    calls.push({ path, body: JSON.parse(String(init.body)) });
    if (path === "/api/v1/router/feedback-card" && opts.bridgeStatus) {
      return Response.json({ ok: false }, { status: opts.bridgeStatus });
    }
    return Response.json(path === "/route" ? (opts.routeResponse ?? route) : { ok: true });
  });
  plugin.register({
    config: { agents: { defaults: { model: "nvidia/default" } } },
    pluginConfig: opts.pluginConfig,
    runtime: opts.telegram ? {
      telegram: {
        sendMessageTelegram: async (_sender: string, text: string) => {
          telegramMessages.push(text);
          return { messageId: "test-message" };
        },
      },
    } : undefined,
    on: (name, cb) => hooks.set(name, cb),
    registerCommand: (registered) => { command = registered.handler; },
  });
  return {
    calls,
    events,
    telegramMessages,
    invoke: (name: string, event: any, ctx = pinned) => hooks.get(name)(event, ctx),
    command: (args: string, sessionKey = pinned.sessionKey) => command({ args, sessionKey, channelId: "telegram" }),
    dispatch: async (senderId = "telegram:123456", ctx = pinned) => {
      await hooks.get("before_dispatch")(
        { body: "Compare the two approaches." },
        { channelId: "telegram", sessionKey: ctx.sessionKey, senderId, conversationId: senderId },
      );
    },
  };
}

const successfulReply = { success: true, messages: [{ role: "assistant", stopReason: "stop" }] };

test("auto overrides a non-default chat model once and leaves retries alone", async (t) => {
  const f = fixture(t, "auto");
  await f.dispatch();
  assert.deepEqual(await f.invoke("before_model_resolve", { prompt: "compiled" }), {
    providerOverride: "nvidia", modelOverride: "suggested-model",
  });
  assert.equal(await f.invoke("before_model_resolve", { prompt: "retry" }), undefined);
  await f.invoke("llm_output", { sessionId: pinned.sessionId, model: "suggested-model", provider: "nvidia" });
  await f.invoke("agent_end", successfulReply);
  assert.deepEqual(f.calls.map(({ path }) => path), ["/route", "/api/v1/router/feedback-card", "/outcome"]);
  assert.equal(f.calls[0].body.mode, "route");
  assert.equal(f.calls[1].body.provenance_mode, "route");
  assert.equal(f.calls[2].body.fallback_used, false);
});

test("feedback off keeps routing active with a non-default chat model", async (t) => {
  const f = fixture(t);
  try {
    await f.command("feedback off");
    await f.dispatch();
    assert.deepEqual(await f.invoke("before_model_resolve", { prompt: "compiled" }), {
      providerOverride: "nvidia", modelOverride: "suggested-model",
    });
    await f.invoke("agent_end", successfulReply);
    assert.deepEqual(f.calls.map(({ path }) => path), ["/route", "/outcome"]);
  } finally {
    await f.command("feedback on");
  }
});

test("ordinary auto routing still overrides and logs an actual outcome", async (t) => {
  const f = fixture(t);
  const unpinned = { ...pinned, modelProviderId: "nvidia", modelId: "default" };
  await f.dispatch();
  assert.deepEqual(await f.invoke("before_model_resolve", { prompt: "compiled" }, unpinned), {
    providerOverride: "nvidia", modelOverride: "suggested-model",
  });
  await f.invoke("agent_end", successfulReply, unpinned);
  assert.deepEqual(f.calls.map(({ path }) => path), ["/route", "/api/v1/router/feedback-card", "/outcome"]);
  assert.equal(f.calls[0].body.mode, "route");
});

test("Telegram routing budgets hosted classification from the configured plugin timeout", async (t) => {
  const f = fixture(t, "eco", { pluginConfig: { timeoutMs: 3000 } });
  const unpinned = { ...pinned, modelProviderId: "nvidia", modelId: "default" };
  await f.dispatch();
  await f.invoke("before_model_resolve", { prompt: "compiled" }, unpinned);
  assert.deepEqual(f.calls.map(({ path }) => path), ["/route", "/api/v1/router/feedback-card"]);
  assert.equal(f.calls[0].body.classifier_budget_ms, 1500);
});

const ecoDecision = {
  ...route,
  task_type: "eco",
  explain: { classifier: { task_type: "coding", effective_task_type: "eco" } },
};

for (const telegram of [false, true]) {
  const delivery = telegram ? "Telegram runtime" : "bridge";
  test(`eco routing keeps its mode and uses the classifier task on ${delivery} feedback cards`, async (t) => {
    const f = fixture(t, "eco", { routeResponse: ecoDecision, telegram });
    const unpinned = { ...pinned, modelProviderId: "nvidia", modelId: "default" };
    await f.dispatch();
    assert.deepEqual(await f.invoke("before_model_resolve", { prompt: "compiled" }, unpinned), {
      providerOverride: "nvidia", modelOverride: "suggested-model",
    });
    assert.equal(f.calls[0].path, "/route");
    assert.equal(f.calls[0].body.route_mode, "eco");
    if (telegram) {
      assert.deepEqual(f.calls.map(({ path }) => path), ["/route"]);
      assert.deepEqual(f.telegramMessages.map((text) => text.split("\n")[0]), [
        "🧭 coding · nvidia/suggested-model · 0.91",
      ]);
    } else {
      assert.deepEqual(f.calls.map(({ path }) => path), ["/route", "/api/v1/router/feedback-card"]);
      assert.equal(f.calls[1].body.task_type, "coding");
      assert.equal(f.calls[1].body.selected_model, "nvidia/suggested-model");
    }
  });
}

test("route off still records a shadow decision and does not override the model", async (t) => {
  const f = fixture(t, "off");
  await f.dispatch();
  assert.equal(await f.invoke("before_model_resolve", { prompt: "compiled" }), undefined);
  assert.deepEqual(f.calls.map(({ path }) => path), ["/route"]);
  await f.invoke("agent_end", successfulReply);
  assert.deepEqual(f.calls.map(({ path }) => path), ["/route", "/outcome", "/api/v1/router/feedback-card"]);
  assert.equal(f.calls[1].body.success, true);
  assert.equal(f.calls[2].body.provenance_mode, "shadow");
});

test("direct-message turns report whether their text came through, never the text", async (t) => {
  const f = fixture(t);
  await f.dispatch();
  await f.invoke("before_model_resolve", { prompt: "Compare the two approaches." });
  // A retry repeats the prompt and a continuation carries a long compiled one: not messages.
  await f.invoke("before_model_resolve", { prompt: "Compare the two approaches." });
  await f.invoke("before_model_resolve", { prompt: "x".repeat(400) });
  // Fresh messages that reach model resolution without before_dispatch.
  await f.invoke("before_model_resolve", { prompt: "Please check the failed backup" });
  await f.invoke("before_model_resolve", { prompt: "And the logs?" });
  await f.invoke("before_model_resolve", { prompt: "And the logs?" });
  // Scheduled and group turns are not direct messages from the user.
  await f.invoke("before_model_resolve", { prompt: "cron prompt" }, { ...pinned, trigger: "cron" });
  await f.invoke("before_model_resolve", { prompt: "group chat" }, { ...pinned, sessionKey: "agent:test:telegram:group:42" });
  // OpenClaw's own follow-up runs (memory, side effects) have their own session keys.
  await f.invoke("before_model_resolve", { prompt: "effects run" },
    { ...pinned, sessionKey: "agent:test:internal-session-effects:run-1-abc" });
  assert.deepEqual(f.events.filter((e) => e.kind === "message"), [
    { kind: "message", ok: true, channel: "telegram" },
    { kind: "message", ok: false, channel: "telegram", detail: "uncaptured" },
    { kind: "message", ok: false, channel: "telegram", detail: "uncaptured" },
  ]);
  assert.ok(!JSON.stringify(f.events).match(/Compare|backup|logs/));
});

test("route calls and feedback cards report their outcome", async (t) => {
  const ok = fixture(t);
  await ok.dispatch();
  await ok.invoke("before_model_resolve", { prompt: "compiled" });
  await ok.invoke("agent_end", successfulReply);
  assert.deepEqual(ok.events.filter((e) => e.kind !== "message"), [
    { kind: "route", ok: true },
    { kind: "card", ok: true, channel: "telegram" },
  ]);

  const failing = fixture(t, undefined, { bridgeStatus: 502 });
  await failing.dispatch();
  await failing.invoke("before_model_resolve", { prompt: "compiled" });
  await failing.invoke("agent_end", successfulReply);
  assert.deepEqual(failing.events.filter((e) => e.kind === "card"), [
    { kind: "card", ok: false, channel: "telegram", detail: "bridge_http_502" },
  ]);
});

const backup = "cli-proxy/codex:gpt-6.3-astra";
const failedReply = (errorMessage: string) => ({ success: true, messages: [{ role: "assistant", stopReason: "error", errorMessage }] });
const outcomes = (f) => f.calls.filter(({ path }) => path === "/outcome").map(({ body }) => body);

test("a model swapped out after a failure is reported as skipped, with the model that ran", async (t) => {
  const f = fixture(t, "auto", { routeResponse: { ...route, fallbacks: [backup] } as MockRouteResponse });
  await f.dispatch();
  await f.invoke("before_model_resolve", { prompt: "compiled" });
  await f.invoke("agent_end", failedReply("502 Bad Gateway"));

  await f.dispatch();
  assert.deepEqual(await f.invoke("before_model_resolve", { prompt: "second turn" }), {
    providerOverride: "cli-proxy", modelOverride: "codex:gpt-6.3-astra",
  });
  await f.invoke("llm_output", { sessionId: pinned.sessionId, provider: "cli-proxy", model: "codex:gpt-6.3-astra" });
  await f.invoke("agent_end", successfulReply);

  const [first, second] = outcomes(f);
  assert.deepEqual([first.success, first.fallback_used, first.selected_skipped], [false, false, undefined]);
  assert.deepEqual([second.success, second.fallback_used, second.fallback_model, second.selected_skipped],
    [true, true, backup, true]);
});

test("a runtime fallback is reported with its provider and not as skipped", async (t) => {
  const f = fixture(t, "auto");
  await f.dispatch();
  await f.invoke("before_model_resolve", { prompt: "compiled" });
  await f.invoke("llm_output", { sessionId: pinned.sessionId, provider: "openai", model: "gpt-6.3-astra" });
  await f.invoke("agent_end", successfulReply);
  const [outcome] = outcomes(f);
  assert.deepEqual([outcome.fallback_used, outcome.fallback_model, outcome.selected_skipped],
    [true, "openai/gpt-6.3-astra", undefined]);
});

test("a missing model blocks only itself, not its provider's other models", async (t) => {
  const f = fixture(t, "auto", { routeResponse: {
    ...route, selected_model: "cli-proxy/copilot:fable-5.2", selected_provider: "cli-proxy", fallbacks: [backup],
  } as MockRouteResponse });
  await f.dispatch();
  await f.invoke("before_model_resolve", { prompt: "compiled" });
  await f.invoke("agent_end", failedReply('404 Model "claude-fable-5.2" is not available.'));
  await f.dispatch();
  assert.deepEqual(await f.invoke("before_model_resolve", { prompt: "second turn" }), {
    providerOverride: "cli-proxy", modelOverride: "codex:gpt-6.3-astra",
  });
});

test("a shadow pick never ran, so its outcome is marked skipped", async (t) => {
  const f = fixture(t, "off");
  await f.dispatch();
  await f.invoke("before_model_resolve", { prompt: "compiled" });
  await f.invoke("agent_end", failedReply("502 Bad Gateway"));
  assert.equal(outcomes(f)[0].selected_skipped, true);
});

test("an agent peer gets no Telegram card and no failure is reported", async (t) => {
  const f = fixture(t, "auto", { telegram: true });
  const peer = { ...pinned, sessionKey: "agent:test:a2a:default:peer-1", senderId: "lampo", channelId: "a2a" } as typeof pinned;
  await f.invoke("before_model_resolve", { prompt: "Compare the two approaches." }, peer);
  await f.invoke("agent_end", successfulReply, peer);
  assert.deepEqual(f.calls.map(({ path }) => path), ["/route", "/outcome"]);
  assert.deepEqual(f.telegramMessages, []);
  assert.deepEqual(f.events.filter((e) => e.kind === "card"), []);
});
