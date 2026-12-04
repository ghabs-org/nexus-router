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
