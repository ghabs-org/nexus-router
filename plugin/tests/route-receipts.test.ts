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

test("phone routes and shadows with identity, no cached compare, card, runtime error or text log", async (t) => {
  const calls: any[] = [];
  const hooks: any = {};
  let command: any;
  const markers = Array.from({ length: 4 }, () => crypto.randomUUID());
  const [user, memory, answer, error] = markers;
  t.mock.method(globalThis, "fetch", async (url: string, init: any) => {
    const body = JSON.parse(init?.body ?? "{}");
    calls.push({ url, body });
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
  for (const mode of ["auto", "off"] as const) {
    __testHelpers.resetInMemoryRoutingState();
    const ctx = { sessionKey: "agent:main:a2a:default:direct:hq_phone:week", sessionId: "test", trigger: "user" };
    __testHelpers.rememberRouteMode(ctx.sessionKey, mode);
    await hooks.before_dispatch({ body: user }, ctx);
    const messages = [{ role: "tool", content: memory }, { role: "assistant", content: answer }];
    await hooks.before_prompt_build({ messages }, ctx);
    assert.equal(__testHelpers.takeRecentConversationContext(ctx.sessionKey), null);
    const pick = await hooks.before_model_resolve({ prompt: user }, ctx);
    assert.equal(pick?.modelOverride, mode === "auto" ? "model" : undefined);
    await hooks.llm_output({ sessionId: ctx.sessionId, text: answer, usage: { total: 37 } }, ctx);
    assert.equal(JSON.stringify(__testHelpers.peekPendingOutcome(ctx.sessionId)).includes(user), false);
    await hooks.agent_end({ messages, error, success: false }, ctx);
    await command.handler({ ...ctx, args: "compare fast eco " + user });
    const routes = calls.filter(c => c.url.endsWith("/route"));
    assert.equal(routes.length, 1);
    assert.equal(routes[0].body.a2a_peer, "hq_phone");
    assert.equal(routes[0].body.mode, mode === "auto" ? "route" : "shadow");
    assert.equal(routes[0].body.message, user);
    delete routes[0].body.message;
    const outcome = calls.find(c => c.url.endsWith("/outcome")).body;
    assert.equal(outcome.a2a_peer, "hq_phone");
    assert.equal(outcome.total_tokens, 37);
    for (const marker of markers) assert.ok(!JSON.stringify([calls, lines, logs]).includes(marker));
    calls.length = 0;
  }
});
