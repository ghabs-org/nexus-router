import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import plugin, { __testHelpers } from "../src/index.ts";

// Capture synthetic evidence in memory only, never in the live checker log.
const original = fs.appendFile;
const lines: string[] = [];
fs.appendFile = async (path, data, ...rest) => {
  if (path === "/tmp/nexus-router-hook.log") { lines.push(String(data)); return; }
  return original(path, data, ...rest);
};
syncBuiltinESMExports();
after(() => { fs.appendFile = original; syncBuiltinESMExports(); });

test("native route command logs receipt and help reply without before_dispatch", async () => {
  __testHelpers.resetInMemoryRoutingState();
  let command: any;
  plugin.register({
    config: {}, pluginConfig: {},
    on() {},
    registerCommand(c: any) { command = c; },
    registerInteractiveHandler() {},
  });
  for (const channel of ["telegram", "webchat"]) {
    lines.length = 0;
    const reply = await command.handler({ channel, sessionKey: `test:${channel}`, args: "" });
    assert.ok(reply.text);
    assert.ok(lines.some(line => line.includes(`[hook-command] source=command channel=${channel} session=test:${channel} cmd=/route`)));
    assert.ok(lines.some(line => line.includes(`[route-command] channel=${channel} session=test:${channel} action=help`) && line.includes(" replied")));
  }
});

test("private A2A routes and shadows with identity, no cached compare, card, runtime error or text log", async (t) => {
  let requestedMode = "auto";
  const calls: any[] = [];
  const hooks: any = {};
  let command: any;
  const markers = Array.from({ length: 4 }, () => crypto.randomUUID());
  const [user, memory, answer, error] = markers;
  t.mock.method(globalThis, "fetch", async (url: string, init: any) => {
    const body = JSON.parse(init?.body ?? "{}");
    calls.push({ url, body });
    if (url.includes("/route-mode?")) {
      return Response.json({ preference: { mode: requestedMode, updated_at: new Date().toISOString() } });
    }
    return Response.json(url.endsWith("/route") ? {
      decision_id: "synthetic", selected_model: "example/model", selected_provider: "example",
    } : {});
  });
  const logs: unknown[] = [];
  for (const method of ["log", "warn", "error"] as const) {
    t.mock.method(console, method, (...args: any[]) => logs.push(args));
  }
  plugin.register({
    config: {}, pluginConfig: { debugMode: true },
    on(name: string, fn: any) { hooks[name] = fn; },
    registerCommand(c: any) { command = c; },
    registerInteractiveHandler() {},
  });
  for (const identity of [
    { sessionKey: "agent:main:a2a:default:direct:hq_phone:week" },
    { channel: "a2a" },
    { messageProvider: "a2a", channelId: "conversation-id" },
    { channelId: "a2a" },
    { sessionKey: "agent:main:a2a:default:direct::week" },
    { sessionKey: "agent:main:a2a:default:direct:   :week" },
  ]) for (const mode of ["auto", "balanced", "fast", "reasoning", "eco", "free", "off"] as const) {
    requestedMode = mode;
    const identified = identity.sessionKey?.includes("hq_phone");
    __testHelpers.resetInMemoryRoutingState();
    const ctx = { ...identity, sessionId: "test", trigger: "user" };
    if (ctx.sessionKey) __testHelpers.rememberRouteMode(ctx.sessionKey, mode);
    await hooks.before_dispatch({ body: user }, ctx);
    const messages = [{ role: "tool", content: memory }, { role: "assistant", content: answer }];
    await hooks.before_prompt_build({ messages }, ctx);
    assert.equal(__testHelpers.takeRecentConversationContext(ctx.sessionKey), null);
    const pick = await hooks.before_model_resolve({ prompt: user }, ctx);
    assert.equal(pick, undefined);
    await hooks.llm_output({ sessionId: ctx.sessionId, text: answer, usage: { total: 37 } }, ctx);
    assert.equal(JSON.stringify(__testHelpers.peekPendingOutcome(ctx.sessionId)).includes(user), false);
    await hooks.agent_end({ messages, error, success: false }, ctx);
    await command.handler({ ...ctx, args: "compare fast eco " + user });
    const routes = calls.filter(c => c.url.endsWith("/route"));
    assert.equal(routes.length, 1);
    assert.equal(routes[0].body.a2a_peer, identified ? "hq_phone" : undefined);
    if (!identified) assert.equal(routes[0].body.channel, "a2a");
    assert.equal(routes[0].body.mode, mode === "off" ? "shadow" : "route");
    assert.equal(routes[0].body.message, identified ? user : "");
    delete routes[0].body.message;
    const outcome = calls.find(c => c.url.endsWith("/outcome")).body;
    assert.equal(outcome.a2a_peer, identified ? "hq_phone" : undefined);
    if (!identified) assert.equal(outcome.channel, "a2a");
    assert.equal(outcome.total_tokens, 37);
    assert.equal(outcome.selected_skipped, true);
    assert.equal(__testHelpers.peekPendingOutcome(ctx.sessionId), undefined);
    for (const marker of markers) assert.ok(!JSON.stringify([calls, lines, logs]).includes(marker));
    calls.length = 0;
  }
});

test("ordinary channels and named A2A peers keep their existing hook paths", () => {
  for (const channel of ["telegram", "watch", undefined]) {
    assert.equal(__testHelpers.privatePeer({ channel }), undefined);
  }
  assert.equal(__testHelpers.privatePeer({ channel: "telegram", channelId: "a2a" }), undefined);
  for (const peer of ["lampo", "claude_cowork", "codex", "antigravity"]) {
    const sessionKey = `agent:main:a2a:default:direct:${peer}:ctx`;
    assert.equal(__testHelpers.privatePeer({ channel: "a2a", sessionKey }), undefined);
    assert.equal(__testHelpers.a2aPeer(sessionKey), peer);
  }
});

test("ordinary turns still route captured text with the original peer field", async (t) => {
  const requests: any[] = [];
  const hooks: any = {};
  t.mock.method(globalThis, "fetch", async (url: string, init: any) => {
    if (url.endsWith("/route")) {
      requests.push(JSON.parse(init.body));
      return Response.json({
        selected_model: "example/model", selected_provider: "example",
        task_type: "general_chat", confidence: 0.99, score: 0.9, reason: [], fallbacks: [],
      });
    }
    return Response.json({});
  });
  plugin.register({
    config: {}, pluginConfig: {},
    on(name: string, fn: any) { hooks[name] = fn; },
    registerCommand() {}, registerInteractiveHandler() {},
  });
  for (const sender of ["telegram", "watch", "unmarked", "lampo", "claude_cowork", "codex", "antigravity"]) {
    __testHelpers.resetInMemoryRoutingState();
    const peer = ["telegram", "watch", "unmarked"].includes(sender) ? undefined : sender;
    const channel = peer ? "a2a" : sender;
    const sessionKey = peer ? `agent:main:a2a:default:direct:${peer}:ctx` : `agent:main:${sender}:direct:42`;
    const ctx = sender === "unmarked"
      ? { sessionId: sender, trigger: "user" }
      : { channel, channelId: channel, sessionKey, sessionId: sender, trigger: "user" };
    const body = crypto.randomUUID();
    await hooks.before_dispatch({ body }, ctx);
    const pick = await hooks.before_model_resolve({ prompt: "compiled fallback" }, ctx);
    assert.deepEqual(pick, { providerOverride: "example", modelOverride: "model" });
    assert.equal(requests.length, 1);
    const route = requests.pop();
    assert.equal(route.message, sender === "unmarked" ? "compiled fallback" : body);
    assert.equal(route.a2a_peer, peer);
    assert.equal(route.channel, undefined);
  }
});
