// index.ts — Nexus Router OpenClaw Plugin
//
// Hooks into `before_model_resolve` to route each chat turn to the best
// available model via the Nexus Router HTTP service.
//
// Flow:
//   1. before_model_resolve fires with the user prompt
//   2. Plugin calls POST http://127.0.0.1:7771/route
//   3. Router returns selected_model + fallbacks + reason
//   4. Plugin returns { modelOverride: selected_model }
//   5. OpenClaw uses that model for this turn
import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";
import { appendFile } from "node:fs/promises";
// ── Defaults ──────────────────────────────────────────────────────────────────
const DEFAULT_URL = "http://127.0.0.1:7771";
const DEFAULT_BRIDGE_URL = "http://127.0.0.1:8091";
const DEFAULT_CONFIDENCE = 0.60;
const DEFAULT_TIMEOUT_MS = 10000;
const SHADOW_TIMEOUT_MS = 60000;
const DEFAULT_COST = "balanced";
const PLUGIN_VERSION = "0.1.0";
const RECENT_MESSAGE_TTL_MS = 5 * 60 * 1000;
const AUTO_ESCALATE_CONFIDENCE = 0.70;
const ROUTE_MODES = new Set(["auto", "balanced", "fast", "reasoning", "eco", "off"]);
const ROUTE_DEDUPE_WINDOW_MS = 20_000;
const ROUTE_BURST_WINDOW_MS = 5_000;
const ROUTE_BURST_MAX_CALLS = 4;
const ROUTE_BURST_BLOCK_MS = 60_000;
const STARTUP_BYPASS_WINDOW_MS = 30_000;
const COMPILED_RETRY_BYPASS_WINDOW_MS = 15 * 60 * 1000;
const FAILED_OVERRIDE_COOLDOWN_MS = 15 * 60 * 1000;
function splitSelectedModelRef(selectedModel) {
    const trimmed = selectedModel.trim();
    const slashIndex = trimmed.indexOf("/");
    if (slashIndex <= 0 || slashIndex === trimmed.length - 1) {
        return { modelOverride: trimmed };
    }
    return {
        providerOverride: trimmed.slice(0, slashIndex),
        modelOverride: trimmed.slice(slashIndex + 1),
    };
}
// ── HTTP helper ───────────────────────────────────────────────────────────────
// Shared secret for a router started with NEXUS_ROUTER_TOKEN; set once at register.
let routerToken;
function setRouterToken(token) {
    routerToken = token && token.trim() ? token.trim() : undefined;
}
function routerHeaders(extra = {}) {
    return routerToken ? { ...extra, Authorization: `Bearer ${routerToken}` } : { ...extra };
}
// ── Plugin health reports ─────────────────────────────────────────────────────
// One short record per direct-message turn, feedback card and route call goes to
// the router (POST /plugin-events), never message text. Its /diagnostics turns
// failure streaks into warnings shown by /route doctor, Studio and Nexus alerts.
const CAPTURE_CHECK_MAX_CHARS = 300;
let pluginEventsUrl;
const lastDirectTurnTextBySession = new Map();
function setPluginEventsUrl(routerUrl) {
    pluginEventsUrl = routerUrl ? `${routerUrl.replace(/\/+$/, "")}/plugin-events` : undefined;
}
function reportPluginEvent(kind, ok, detail, channel) {
    if (!pluginEventsUrl)
        return;
    const body = JSON.stringify({ kind, ok, ...(channel ? { channel } : {}), ...(detail ? { detail } : {}) });
    // Fire and forget: health reporting must never slow down or break a turn.
    void fetch(pluginEventsUrl, {
        method: "POST",
        headers: routerHeaders({ "Content-Type": "application/json" }),
        body,
        signal: AbortSignal.timeout(3000),
    }).catch(() => undefined);
}
function directMessageChannel(sessionKey) {
    return /^agent:[^:]+:([a-z0-9_-]+):direct:/i.exec(sessionKey ?? "")?.[1]?.toLowerCase();
}
/** The A2A agent a session belongs to, from keys like `agent:main:a2a:default:direct:lampo:ctx-1`. */
function a2aPeer(sessionKey) {
    return /^agent:[^:]+:a2a:[^:]+:direct:([^:]+)/i.exec(sessionKey ?? "")?.[1]?.toLowerCase();
}
function privatePeer(ctx, event) {
    const key = ctx?.sessionKey ?? event?.sessionKey;
    const peer = a2aPeer(key);
    if (peer === "hq_phone")
        return peer;
    if (peer?.trim())
        return undefined;
    // Agent hooks use channelId for the conversation in newer OpenClaw releases.
    // Prefer the channel/provider, then the dispatch event or older hook field.
    const channel = ctx?.channel ?? ctx?.messageProvider ?? event?.channel ?? ctx?.channelId;
    if (/^agent:[^:]+:a2a(?::|$)/i.test(key ?? "") || channel === "a2a")
        return "unidentified";
    return undefined;
}
/**
 * Whether a direct-message turn arrived with the user's text, or null when the turn
 * says nothing about it. OpenClaw normally hands the text over in before_dispatch;
 * when it stops calling that hook, fresh messages reach model resolution with only
 * the compiled prompt. Retries repeat the previous prompt and continuations carry
 * long compiled prompts, so neither counts as a message.
 */
function directTurnCapture(ctx, source, prompt, sourceTag) {
    const sessionKey = String(ctx?.sessionKey ?? "");
    if (ctx?.trigger !== "user" || !directMessageChannel(sessionKey))
        return null;
    if (sourceTag !== "user" && sourceTag !== "compiled")
        return null;
    const text = stripOpenClawMetadataEnvelope(prompt).trim();
    if (source === "raw-user") {
        lastDirectTurnTextBySession.set(sessionKey, text);
        return true;
    }
    if (!text || text.length > CAPTURE_CHECK_MAX_CHARS || lastDirectTurnTextBySession.get(sessionKey) === text) {
        return null;
    }
    lastDirectTurnTextBySession.set(sessionKey, text);
    return false;
}
async function debugLog(line) {
    try {
        await appendFile("/tmp/nexus-router-hook.log", `${new Date().toISOString()} ${line}\n`);
    }
    catch {
        // ignore debug logging failures
    }
}
async function routeRequest(url, prompt, costProfile, timeoutMs, routeMode, conversationContext, useLlmClassifier, sourceType, sourceTag, provenanceMode, freeFilter, experimentKey, sessionKey, unidentifiedA2A = false) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const res = await fetch(`${url}/route`, {
            method: "POST",
            headers: routerHeaders({
                "Content-Type": "application/json",
                "Editor-Version": PLUGIN_VERSION,
                "Connection": "close",
            }),
            body: JSON.stringify({
                message: prompt,
                cost_profile: costProfile,
                route_mode: routeMode,
                mode: provenanceMode ?? "route",
                provenance_mode: provenanceMode ?? "route",
                source_type: sourceType,
                source_tag: sourceTag,
                conversation_context: conversationContext,
                use_llm_classifier: useLlmClassifier ?? false,
                // Leave half of the request window for scoring, persistence, and transport.
                classifier_budget_ms: Math.min(60_000, Math.floor(timeoutMs / 2)),
                free_only: freeFilter ?? false,
                // Stable A/B assignment per conversation (router `experiment` config).
                experiment_key: experimentKey || undefined,
                a2a_peer: unidentifiedA2A ? undefined : a2aPeer(sessionKey),
                channel: unidentifiedA2A ? "a2a" : undefined,
            }),
            signal: controller.signal,
        });
        if (!res.ok) {
            reportPluginEvent("route", false, `http_${res.status}`);
            return { decision: null, error: "http_error", status: res.status };
        }
        const decision = (await res.json());
        reportPluginEvent("route", true);
        return { decision };
    }
    catch (error) {
        if (error?.name === "AbortError") {
            reportPluginEvent("route", false, "timeout");
            return { decision: null, error: "timeout" };
        }
        reportPluginEvent("route", false, "network_error");
        return { decision: null, error: "network_error" };
    }
    finally {
        clearTimeout(timer);
    }
}
function describeRouteRequestFailure(result, timeoutMs) {
    if (result.error === "timeout") {
        return `router_timeout timeout_ms=${timeoutMs}`;
    }
    if (result.error === "http_error") {
        return `router_http_error status=${result.status ?? "?"}`;
    }
    if (result.error === "network_error") {
        return "router_network_error";
    }
    return "router_unavailable";
}
// ── Plugin entry ──────────────────────────────────────────────────────────────
const recentUserMessages = new Map();
const recentRouteModes = new Map();
const recentConversationRouteModes = new Map();
const recentConversationKeyBySession = new Map();
const recentSessionKeyByConversation = new Map();
const recentConversationContextBySession = new Map();
const recentConversationTextsByConversation = new Map();
const recentLastDecisionBySession = new Map();
const recentLastDecisionByConversation = new Map();
const recentLastDecisionByDecisionId = new Map();
const pendingOutcomeQueueBySessionId = new Map();
const recentRouteCacheBySession = new Map();
const recentSenderBySession = new Map();
const recentSenderByConversation = new Map();
const recentFeedbackPromptByDecisionId = new Map();
const recentFeedbackSuppressedBySession = new Map();
function rememberFeedbackSuppressed(sessionKey, suppressed) {
    if (!sessionKey)
        return;
    recentFeedbackSuppressedBySession.set(sessionKey, { at: Date.now(), suppressed });
}
function isFeedbackSuppressed(sessionKey) {
    if (!sessionKey)
        return false;
    const entry = recentFeedbackSuppressedBySession.get(sessionKey);
    if (!entry)
        return false;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentFeedbackSuppressedBySession.delete(sessionKey);
        return false;
    }
    return entry.suppressed;
}
const routeBurstBySession = new Map();
const recentSlashCommandBySession = new Map();
const recentStartupBySession = new Map();
const recentFailedOverrides = new Map();
const RECENT_COMMAND_GUARD_MS = 15_000;
let recentLastDecisionGlobal = null;
function rememberRecentUserMessage(sessionKey, text) {
    const trimmed = stripOpenClawMetadataEnvelope(text);
    if (!sessionKey || !trimmed)
        return;
    recentUserMessages.set(sessionKey, { text: trimmed, at: Date.now() });
}
function rememberRecentConversationText(conversationKey, text) {
    const trimmed = stripOpenClawMetadataEnvelope(text).trim();
    if (!conversationKey || !trimmed)
        return null;
    const now = Date.now();
    const existing = recentConversationTextsByConversation.get(conversationKey);
    const previousTexts = existing && now - existing.at <= RECENT_MESSAGE_TTL_MS
        ? existing.texts
        : [];
    const previousContext = previousTexts.join("\n").slice(-2000) || null;
    const nextTexts = [...previousTexts, trimmed].slice(-8);
    recentConversationTextsByConversation.set(conversationKey, { texts: nextTexts, at: now });
    return previousContext;
}
// Route mode is an explicit user preference. Keep it sticky for the life of the
// session/conversation instead of silently expiring back to the default.
const STICKY_ROUTE_MODES = new Set(["auto", "balanced", "fast", "reasoning", "eco", "off"]);
export function isShortFollowUpForContextualRouting(text) {
    const trimmed = (text ?? "").trim();
    if (!trimmed)
        return true;
    const words = trimmed.split(/\s+/).filter(Boolean);
    if (trimmed.length <= 24)
        return true;
    if (words.length <= 5 && trimmed.length <= 48)
        return true;
    return false;
}
export function shouldUseContextualLlmClassifier(routeMode, conversationContext, routingText) {
    if (!conversationContext?.trim())
        return false;
    if (!routingText?.trim())
        return false;
    if (routeMode === "fast")
        return false;
    if (isShortFollowUpForContextualRouting(routingText))
        return false;
    return true;
}
function rememberRouteMode(sessionKey, mode, freeFilter) {
    if (!sessionKey || !ROUTE_MODES.has(mode))
        return;
    recentRouteModes.set(sessionKey, {
        mode,
        at: Date.now(),
        sticky: STICKY_ROUTE_MODES.has(mode),
        freeFilter: freeFilter ?? false,
    });
}
function rememberConversationRouteMode(conversationKey, mode, freeFilter) {
    if (!conversationKey || !ROUTE_MODES.has(mode))
        return;
    recentConversationRouteModes.set(conversationKey, {
        mode,
        at: Date.now(),
        sticky: STICKY_ROUTE_MODES.has(mode),
        freeFilter: freeFilter ?? false,
    });
}
async function persistRouteModePreference(routerUrl, key, mode, scope = "conversation", freeFilter = false) {
    const trimmedKey = key.trim();
    if (!trimmedKey)
        return false;
    try {
        const res = await fetch(`${routerUrl}/route-mode`, {
            method: "POST",
            headers: routerHeaders({
                "Content-Type": "application/json",
                "Editor-Version": PLUGIN_VERSION,
            }),
            body: JSON.stringify({ key: trimmedKey, mode, scope, free_filter: freeFilter }),
        });
        if (!res.ok)
            await debugLog(`[route-persist] scope=${scope} status=${res.status} failed`);
        return res.ok;
    }
    catch (e) {
        // best-effort only; in-memory sticky mode remains as fallback
        await debugLog(`[route-persist] scope=${scope} error=${e?.message ?? String(e)}`);
        return false;
    }
}
// Live-path evidence: the checker reads these lines, so a /route command must
// leave a trace even when no model turn follows it. Channel and session are
// recorded so a synthetic probe can never stand in for a real Telegram command.
function logField(value) {
    return String(value ?? "unknown").replace(/\s+/g, "_") || "unknown";
}
function routeCommandLogLine(channel, sessionKey, rawText) {
    return `[hook-command] source=command channel=${logField(channel)} session=${logField(sessionKey)} cmd=${rawText.slice(0, 80)}`;
}
function routeReplyLogLine(channel, sessionKey, action, mode, persisted) {
    const suffix = persisted ? ` persisted=${persisted}` : "";
    return `[route-command] channel=${logField(channel)} session=${logField(sessionKey)} action=${action} mode=${mode}${suffix} replied`;
}
async function loadPersistedRouteModePreference(routerUrl, key, scope = "conversation") {
    const trimmedKey = key.trim();
    if (!trimmedKey)
        return null;
    try {
        const res = await fetch(`${routerUrl}/route-mode?key=${encodeURIComponent(trimmedKey)}&scope=${encodeURIComponent(scope)}`, {
            headers: routerHeaders({
                "Editor-Version": PLUGIN_VERSION,
            }),
        });
        if (!res.ok)
            return null;
        const payload = await res.json();
        return payload.preference ?? null;
    }
    catch {
        return null;
    }
}
function rememberConversationKeyForSession(sessionKey, conversationKey) {
    if (!sessionKey || !conversationKey)
        return;
    const at = Date.now();
    recentConversationKeyBySession.set(sessionKey, { conversationKey, at });
    recentSessionKeyByConversation.set(conversationKey, { sessionKey, at });
}
function rememberConversationContextForSession(sessionKey, context) {
    if (!sessionKey || !context.trim())
        return;
    recentConversationContextBySession.set(sessionKey, { context: context.trim(), at: Date.now() });
}
function rememberSenderForSession(sessionKey, senderId, channelId, conversationKey) {
    const trimmedSender = String(senderId ?? "").trim();
    if (!sessionKey || !trimmedSender)
        return;
    const payload = { senderId: trimmedSender, channelId: channelId?.trim() || undefined, at: Date.now() };
    recentSenderBySession.set(sessionKey, payload);
    if (conversationKey?.trim()) {
        recentSenderByConversation.set(conversationKey.trim(), payload);
    }
}
function resolveSenderForSession(sessionKey) {
    if (!sessionKey)
        return null;
    const entry = recentSenderBySession.get(sessionKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentSenderBySession.delete(sessionKey);
        return null;
    }
    return { senderId: entry.senderId, channelId: entry.channelId };
}
function resolveSenderForConversation(conversationKey) {
    if (!conversationKey)
        return null;
    const entry = recentSenderByConversation.get(conversationKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentSenderByConversation.delete(conversationKey);
        return null;
    }
    return { senderId: entry.senderId, channelId: entry.channelId };
}
function resolveSenderIdFromContext(ctx, event) {
    const candidates = [
        ctx?.senderId,
        event?.senderId,
        ctx?.from,
        event?.from,
        ctx?.userId,
        event?.userId,
        ctx?.telegramUserId,
        event?.telegramUserId,
        event?.telegram_user_id,
    ];
    for (const candidate of candidates) {
        const trimmed = String(candidate ?? "").trim();
        if (trimmed)
            return trimmed;
    }
    return undefined;
}
function resolveFeedbackSender(ctx, event, sessionKey, conversationKey) {
    return (resolveSenderForSession(sessionKey)
        ?? resolveSenderForSession(ctx?.sessionKey)
        ?? resolveSenderForConversation(conversationKey ?? undefined)
        ?? (resolveSenderIdFromContext(ctx, event)
            ? { senderId: String(resolveSenderIdFromContext(ctx, event)), channelId: ctx?.channelId ? String(ctx.channelId) : undefined }
            : null));
}
function rememberFeedbackPrompt(decisionId) {
    const trimmed = String(decisionId ?? "").trim();
    if (!trimmed)
        return;
    recentFeedbackPromptByDecisionId.set(trimmed, { at: Date.now() });
}
function hasRecentFeedbackPrompt(decisionId) {
    const trimmed = String(decisionId ?? "").trim();
    if (!trimmed)
        return false;
    const entry = recentFeedbackPromptByDecisionId.get(trimmed);
    if (!entry)
        return false;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentFeedbackPromptByDecisionId.delete(trimmed);
        return false;
    }
    return true;
}
function buildFeedbackKeyboard(decisionId) {
    // Initial card only asks Correct/Wrong — Wrong triggers a follow-up prompt
    // asking for the correct task and model verdict (matches nexus-arc service).
    return [
        [
            { text: "✅ Correct", callback_data: `routefb:ok:${decisionId}` },
            { text: "❌ Wrong", callback_data: `routefb:wrong:${decisionId}` },
        ],
    ];
}
const FEEDBACK_TASK_LABELS = ["coding", "code_review", "reasoning", "general_chat"];
const FEEDBACK_MODEL_VERDICTS = {
    too_cheap: "🔼 Too cheap/fast",
    ok: "✅ Model OK",
    too_powerful: "🔽 Too powerful/slow",
};
function buildWrongTaskKeyboard(decisionId) {
    const buttons = [];
    let row = [];
    for (const label of FEEDBACK_TASK_LABELS) {
        row.push({ text: label, callback_data: `routefb:wrong_task:${decisionId}:${label}` });
        if (row.length === 2) {
            buttons.push(row);
            row = [];
        }
    }
    if (row.length)
        buttons.push(row);
    buttons.push([
        { text: "⬅️ Back", callback_data: `routefb:back:${decisionId}:initial` },
        { text: "⏭ Skip", callback_data: `routefb:wrong_task:${decisionId}:skip` },
    ]);
    return buttons;
}
function buildWrongModelKeyboard(decisionId, taskSlot) {
    const slot = taskSlot || "skip";
    return [
        Object.entries(FEEDBACK_MODEL_VERDICTS).map(([key, label]) => ({
            text: label,
            callback_data: `routefb:wrong_model:${decisionId}:${slot}:${key}`,
        })),
        [
            { text: "⬅️ Back", callback_data: `routefb:back:${decisionId}:wrong_task` },
            { text: "⏭ Skip", callback_data: `routefb:wrong_model:${decisionId}:${slot}:skip` },
        ],
    ];
}
function summarizeExcludedModels(excludedModels, limit = 3) {
    const items = (excludedModels ?? [])
        .filter((item) => String(item?.model ?? "").trim())
        .map((item) => ({
        model: String(item.model).trim(),
        reason: String(item.reason ?? "").trim(),
    }));
    if (!items.length)
        return "none";
    const codexItems = items.filter((item) => /\b(?:codex|openai)\//i.test(item.model));
    const selected = (codexItems.length ? codexItems : items).slice(0, limit);
    return selected
        .map((item) => item.reason ? `${item.model} (${item.reason})` : item.model)
        .join(", ");
}
/**
 * Strip OpenClaw injected metadata envelopes from a raw user message before
 * routing. These blocks are injected by the runtime and should never reach
 * the classifier or appear in feedback-card previews.
 *
 * Strips:
 *   - Conversation info (untrusted metadata): ```json ... ```
 *   - Sender (untrusted metadata): ```json ... ```
 *   - Replied message (untrusted, for context): ```json ... ```
 *   - Any leading/trailing whitespace after stripping.
 */
export function stripOpenClawMetadataEnvelope(text) {
    // Remove all fenced-json blocks that follow an OpenClaw envelope header
    // Pattern: optional header line + ```json ... ``` block
    let stripped = text
        .replace(/(?:^|\n)(?:Conversation info|Sender|Replied message|Inbound Context|Group Chat Context)\s*\([^)]*\):[^\n]*\n```json[\s\S]*?```/gi, "")
        // Also strip bare ```json blocks that look like openclaw metadata (heuristic: contain "message_id", "sender_id", "schema")
        .replace(/```json\s*\{[\s\S]*?(?:"message_id"|"sender_id"|"schema":\s*"openclaw)[\s\S]*?```/gi, "");
    // Collapse runs of blank lines
    stripped = stripped.replace(/\n{3,}/g, "\n\n").trim();
    return stripped;
}
function shouldSuppressFeedbackCardForText(messagePreview) {
    const text = String(messagePreview ?? "").trim();
    if (!text)
        return false;
    const lowered = text.toLowerCase();
    const internalMarkers = [
        "<<<begin_openclaw_internal_context>>>",
        "<<<end_openclaw_internal_context>>>",
        "[subagent context]",
        "[subagent task]",
        "requester session:",
        "requester channel:",
        "results auto-announce to your requester",
        "completion is push-based",
        "do not busy-poll for status",
        // OpenClaw injected metadata envelopes
        "conversation info (untrusted metadata)",
        "sender (untrusted metadata)",
        "replied message (untrusted",
        "inbound context (trusted metadata)",
    ];
    if (internalMarkers.some((marker) => lowered.includes(marker))) {
        return true;
    }
    const looksLikeApprovalRelay = lowered.includes("/approve")
        || lowered.includes("approval-pending")
        || lowered.includes("approval required")
        || lowered.includes("allow-once")
        || lowered.includes("approve what will actually run")
        || lowered.includes("native approval card")
        || lowered.includes("chat approvals are unavailable");
    if (looksLikeApprovalRelay) {
        return true;
    }
    return false;
}
// Agent peers and web chat also have sender ids, but no Telegram chat to send a card to.
function isTelegramUserId(senderId) {
    return /^(?:telegram:)?\d+$/.test(String(senderId ?? "").trim());
}
async function sendTelegramFeedbackCard(api, targetSenderId, decision, sourceTag, opts) {
    const sessionKey = opts?.sessionKey;
    if (sessionKey && isFeedbackSuppressed(sessionKey)) {
        await debugLog('[feedback-card] suppressed by /route feedback off');
        return false;
    }
    const decisionId = String(decision.decision_id || "").trim();
    if (!decisionId || hasRecentFeedbackPrompt(decisionId)) {
        return false;
    }
    if (shouldSuppressFeedbackCardForText(opts?.messagePreview)) {
        return false;
    }
    if (!isTelegramUserId(targetSenderId)) {
        await debugLog(`[feedback-card] skipped decision=${decisionId} reason=not_a_telegram_user`);
        return false;
    }
    const rawTask = decision.explain?.classifier?.task_type;
    const task = rawTask && rawTask !== "eco" ? rawTask : String(decision.task_type || "unknown");
    const model = String(decision.selected_model || "unknown");
    const classifierSource = String(decision.classifier_source || "").toLowerCase();
    const confidence = classifierSource === "memory"
        ? "based on your feedback"
        : (classifierSource === "fallback" || classifierSource === "heuristic")
            ? "fallback"
            : (Number.isFinite(decision.confidence) ? decision.confidence.toFixed(2) : "?");
    const shadowMode = Boolean(opts?.shadowMode);
    const actualModel = String(opts?.actualModel || "").trim();
    const excludedSummary = summarizeExcludedModels(decision.excluded_models, 2);
    const lines = shadowMode
        ? [
            `🧭 shadow ${task} · proposed ${model} · ${classifierSource === "memory" ? "" : "conf "}${confidence}`,
            `Actual reply model: ${actualModel || "unknown"}`,
            ...(excludedSummary !== "none" ? [`Excluded: ${excludedSummary}`] : []),
            `Source: ${sourceTag}`,
            `Feedback?`,
        ]
        : [
            `🧭 ${task} · ${model} · ${confidence}`,
            ...(excludedSummary !== "none" ? [`Excluded: ${excludedSummary}`] : []),
            `Source: ${sourceTag}`,
            `Feedback?`,
        ];
    const correction = classifierSource === "memory" ? decision.explain?.classifier?.correction_memory : undefined;
    const originalTask = correction?.from_task;
    const originalConfidence = correction?.from_confidence;
    if (typeof originalTask === "string" && originalTask.trim()) {
        const pct = Number.isFinite(originalConfidence) && originalConfidence >= 0 && originalConfidence <= 1
            ? ` (${(100 * originalConfidence).toFixed(1)}%)` : "";
        lines.splice(1, 0, `Classifier originally suggested: ${originalTask}${pct}`);
    }
    const text = lines.join("\n");
    try {
        const telegram = api?.runtime?.telegram;
        if (targetSenderId && telegram?.sendMessageTelegram) {
            try {
                const result = await telegram.sendMessageTelegram(targetSenderId, text, {
                    buttons: buildFeedbackKeyboard(decisionId),
                    textMode: "plain",
                    cfg: api?.config?.loadConfig?.(),
                });
                rememberFeedbackPrompt(decisionId);
                reportPluginEvent("card", true, undefined, "telegram");
                await debugLog(`[feedback-card] sent decision=${decisionId} to=${targetSenderId} message_id=${result?.messageId ?? "?"} via=telegram_runtime`);
                return true;
            }
            catch (err) {
                await debugLog(`[feedback-card] telegram_runtime failed decision=${decisionId} to=${targetSenderId} error=${err?.message ?? String(err)}; falling back to bridge`);
                // fall through to bridge path
            }
        }
        const bridgePayload = {
            telegram_user_id: targetSenderId,
            decision_id: decisionId,
            task_type: task,
            selected_model: model,
            confidence: Number.isFinite(decision.confidence) ? decision.confidence : undefined,
            classifier_source: decision.classifier_source,
            original_task: originalTask,
            original_confidence: originalConfidence,
            excluded_models: decision.excluded_models,
            provenance_mode: shadowMode ? "shadow" : "route",
            shadow_mode: shadowMode,
            actual_model: actualModel || undefined,
            source_channel: "telegram",
            source_message_preview: opts?.messagePreview,
            session_key: opts?.sessionKey,
        };
        const runtimePluginConfig = (api?.config?.plugins?.entries?.["nexus-router"]?.config ?? {});
        const loadedConfig = api?.config?.loadConfig?.();
        const livePluginConfig = (loadedConfig?.plugins?.entries?.["nexus-router"]?.config ?? {});
        const bridgeBearerToken = livePluginConfig.bridgeBearerToken ?? runtimePluginConfig.bridgeBearerToken;
        const bridgeHeaders = {
            "Content-Type": "application/json",
        };
        if (bridgeBearerToken) {
            bridgeHeaders["Authorization"] = `Bearer ${bridgeBearerToken}`;
        }
        const bridgeBaseUrl = livePluginConfig.bridgeUrl ?? runtimePluginConfig.bridgeUrl ?? DEFAULT_BRIDGE_URL;
        const bridgeRes = await fetch(`${bridgeBaseUrl}/api/v1/router/feedback-card`, {
            method: "POST",
            headers: bridgeHeaders,
            body: JSON.stringify(bridgePayload),
        });
        if (!bridgeRes.ok) {
            reportPluginEvent("card", false, `bridge_http_${bridgeRes.status}`, "telegram");
            await debugLog(`[feedback-card] failed decision=${decisionId} to=${targetSenderId} error=bridge_http_${bridgeRes.status}`);
            return false;
        }
        const bridgeJson = await bridgeRes.json().catch(() => ({}));
        if (!bridgeJson?.ok) {
            reportPluginEvent("card", false, "bridge_not_ok", "telegram");
            await debugLog(`[feedback-card] failed decision=${decisionId} to=${targetSenderId} error=bridge_not_ok`);
            return false;
        }
        rememberFeedbackPrompt(decisionId);
        reportPluginEvent("card", true, undefined, "telegram");
        await debugLog(`[feedback-card] sent decision=${decisionId} to=${targetSenderId} via=bridge`);
        return true;
    }
    catch (error) {
        reportPluginEvent("card", false, "bridge_unreachable", "telegram");
        await debugLog(`[feedback-card] failed decision=${decisionId} to=${targetSenderId} error=${error?.message ?? String(error)}`);
        return false;
    }
}
function markRecentStartup(sessionKey, reason = "startup") {
    if (!sessionKey)
        return;
    recentStartupBySession.set(sessionKey, { at: Date.now(), reason });
}
function takeRecentStartupReason(sessionKey) {
    if (!sessionKey)
        return null;
    const entry = recentStartupBySession.get(sessionKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > STARTUP_BYPASS_WINDOW_MS) {
        recentStartupBySession.delete(sessionKey);
        return null;
    }
    recentStartupBySession.delete(sessionKey);
    return entry.reason;
}
function classifySessionKind(sessionKey) {
    const key = (sessionKey ?? "").toLowerCase();
    if (!key)
        return "other";
    if (key.startsWith("cron:") || key.includes(":cron:"))
        return "cron";
    if (key.startsWith("dreaming-narrative-") || key.includes(":dreaming-narrative-"))
        return "dreaming";
    if (key.includes(":subagent:"))
        return "subagent";
    if (key.includes(":direct:"))
        return "direct";
    if (key.includes(":slash:"))
        return "slash";
    if (key.endsWith(":main"))
        return "main";
    return "other";
}
function shouldDefaultRouteOff(sessionKey) {
    const kind = classifySessionKind(sessionKey);
    return kind === "direct" || kind === "slash" || kind === "main";
}
function inferCronLabel(prompt) {
    const lowered = prompt.toLowerCase();
    if (lowered.includes("self_heal_alerts.py") || lowered.includes("self-heal incident"))
        return "self-heal";
    if (lowered.includes("morning-brief.sh") || lowered.includes("morning brief"))
        return "morning-brief";
    if (lowered.includes("backup status"))
        return "backup-status";
    return "job";
}
// System wake-ups (exec completions, memory flushes) stay on the configured
// default instead of spending a routed model on an acknowledgement.
function isBackgroundTrigger(trigger, source) {
    if (trigger === "heartbeat")
        return true;
    return (trigger === "memory" || trigger === "event") && source !== "raw-user";
}
function buildSourceTag(ctx, source, prompt, startupReason) {
    if (ctx?.trigger === "cron" || classifySessionKind(ctx?.sessionKey) === "cron") {
        return `cron:${inferCronLabel(prompt)}`;
    }
    if (classifySessionKind(ctx?.sessionKey) === "dreaming") {
        return "memory:dreaming";
    }
    if (startupReason) {
        return "startup";
    }
    if (source === "raw-user") {
        return "user";
    }
    if (ctx?.trigger === "heartbeat") {
        return "heartbeat";
    }
    if (ctx?.trigger === "memory") {
        return "memory";
    }
    return "compiled";
}
function clearRecentRoutingState(sessionKey) {
    if (!sessionKey)
        return;
    recentUserMessages.delete(sessionKey);
    recentConversationContextBySession.delete(sessionKey);
    recentRouteCacheBySession.delete(sessionKey);
    recentSlashCommandBySession.delete(sessionKey);
    recentStartupBySession.delete(sessionKey);
    recentLastDecisionBySession.delete(sessionKey);
    recentSenderBySession.delete(sessionKey);
    const conversationKey = resolveConversationKeyForSession(sessionKey);
    if (conversationKey) {
        recentSenderByConversation.delete(conversationKey);
    }
}
function resetInMemoryRoutingState() {
    recentUserMessages.clear();
    recentRouteModes.clear();
    recentConversationRouteModes.clear();
    recentConversationKeyBySession.clear();
    recentSessionKeyByConversation.clear();
    recentConversationContextBySession.clear();
    recentConversationTextsByConversation.clear();
    recentLastDecisionBySession.clear();
    recentLastDecisionByConversation.clear();
    recentLastDecisionByDecisionId.clear();
    pendingOutcomeQueueBySessionId.clear();
    runIdsMatch = false;
    recentRouteCacheBySession.clear();
    recentSenderBySession.clear();
    recentSenderByConversation.clear();
    recentFeedbackPromptByDecisionId.clear();
    routeBurstBySession.clear();
    recentSlashCommandBySession.clear();
    recentStartupBySession.clear();
    recentFailedOverrides.clear();
    lastDirectTurnTextBySession.clear();
    recentLastDecisionGlobal = null;
}
function buildFailedOverrideKeys(sessionKey, conversationKey, selectedModel, selectedProvider, scope = "both") {
    const keys = new Set();
    const model = selectedModel.trim();
    const provider = selectedProvider.trim();
    if (sessionKey) {
        if (scope === "model" || scope === "both")
            keys.add(`session:${sessionKey}:model:${model}`);
        if (scope === "provider" || scope === "both")
            keys.add(`session:${sessionKey}:provider:${provider}`);
    }
    if (conversationKey) {
        if (scope === "model" || scope === "both")
            keys.add(`conversation:${conversationKey}:model:${model}`);
        if (scope === "provider" || scope === "both")
            keys.add(`conversation:${conversationKey}:provider:${provider}`);
    }
    return Array.from(keys);
}
function failedOverrideScopeForReason(reason) {
    return reason === "timeout" || reason === "model_not_found" ? "model" : "both";
}
function rememberFailedOverride(sessionKey, conversationKey, selectedModel, selectedProvider, reason) {
    const now = Date.now();
    const blockedUntil = now + FAILED_OVERRIDE_COOLDOWN_MS;
    const scope = failedOverrideScopeForReason(reason);
    for (const key of buildFailedOverrideKeys(sessionKey, conversationKey, selectedModel, selectedProvider, scope)) {
        recentFailedOverrides.set(key, { at: now, blockedUntil, reason });
    }
}
function getFailedOverrideBlock(sessionKey, conversationKey, selectedModel, selectedProvider) {
    const now = Date.now();
    for (const key of buildFailedOverrideKeys(sessionKey, conversationKey, selectedModel, selectedProvider)) {
        const entry = recentFailedOverrides.get(key);
        if (!entry)
            continue;
        if (now >= entry.blockedUntil) {
            recentFailedOverrides.delete(key);
            continue;
        }
        return entry;
    }
    return null;
}
function chooseUnblockedFallback(fallbacks, sessionKey, conversationKey) {
    for (const fallback of fallbacks) {
        const parsed = splitSelectedModelRef(fallback);
        const provider = parsed.providerOverride;
        if (!provider) {
            return fallback;
        }
        if (!getFailedOverrideBlock(sessionKey, conversationKey, fallback, provider)) {
            return fallback;
        }
    }
    return null;
}
// A provider error ends the run with success=true and leaves the failure on the
// final assistant message, so read it from there as well.
function normalizeAgentEndEvent(event) {
    const messages = Array.isArray(event?.messages) ? event.messages : [];
    const lastAssistant = [...messages].reverse().find((m) => m?.role === "assistant");
    if (!event?.success || lastAssistant?.stopReason !== "error")
        return event;
    return { ...event, success: false, error: event.error ?? String(lastAssistant.errorMessage ?? "provider error") };
}
function toModelRef(provider, model) {
    if (!model)
        return undefined;
    return provider && !model.startsWith(`${provider}/`) ? `${provider}/${model}` : model;
}
// Only configured owners may use the before_dispatch shortcut; anyone else goes
// through core's normal command authorization.
function isConfiguredOwner(config, channel, senderId) {
    const sender = String(senderId ?? "").trim();
    if (!sender)
        return false;
    const owners = config?.commands?.ownerAllowFrom;
    if (!Array.isArray(owners))
        return false;
    // Never trust a channel prefix in the sender id: it must match the real channel.
    const prefix = `${String(channel ?? "")}:`;
    const qualified = sender.startsWith(prefix) ? sender : `${prefix}${sender}`;
    return owners.map(String).includes(qualified);
}
function inferFailureFromRuntime(event) {
    const errorText = typeof event?.error === "string" ? event.error.trim() : "";
    const lowered = errorText.toLowerCase();
    if (event?.success) {
        return { shouldCooldownOverride: false };
    }
    // First, because the message quotes a model name that may contain any of the words below.
    if (/\bmodel_not_found\b|\bmodel "[^"]+" is not available\b/.test(lowered)) {
        return { httpStatus: 404, errorType: "model_not_found", shouldCooldownOverride: true };
    }
    if (lowered.includes("429") || lowered.includes("rate limit") || lowered.includes("too many requests") || lowered.includes("quota") || lowered.includes("capacity") || lowered.includes("no capacity available")) {
        const exhausted = lowered.includes("quota exceeded")
            || lowered.includes("quota exhausted")
            || lowered.includes("exhausted")
            || lowered.includes("no capacity available")
            || lowered.includes("capacity exhausted");
        return {
            httpStatus: 429,
            errorType: "rate_limit",
            quotaHint: exhausted ? "exhausted" : "low",
            quotaRemainingRatio: exhausted ? 0 : undefined,
            shouldCooldownOverride: true,
        };
    }
    if (lowered.includes("401") || lowered.includes("403") || lowered.includes("unauthorized") || lowered.includes("forbidden") || lowered.includes("auth")) {
        return {
            httpStatus: lowered.includes("403") || lowered.includes("forbidden") ? 403 : 401,
            errorType: "auth",
            shouldCooldownOverride: true,
        };
    }
    if (lowered.includes("timeout") || lowered.includes("timed out")) {
        return {
            errorType: "timeout",
            shouldCooldownOverride: true,
        };
    }
    if (lowered.includes("500") || lowered.includes("502") || lowered.includes("503") || lowered.includes("server error") || lowered.includes("bad gateway") || lowered.includes("service unavailable")) {
        return {
            httpStatus: lowered.includes("503") || lowered.includes("service unavailable") ? 503 : lowered.includes("502") || lowered.includes("bad gateway") ? 502 : 500,
            errorType: "server",
            shouldCooldownOverride: true,
        };
    }
    return {
        errorType: "unknown",
        shouldCooldownOverride: true,
    };
}
function takeRecentConversationContext(sessionKey) {
    if (!sessionKey)
        return null;
    const entry = recentConversationContextBySession.get(sessionKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentConversationContextBySession.delete(sessionKey);
        return null;
    }
    recentConversationContextBySession.delete(sessionKey);
    return entry.context;
}
function resolveConversationKeyForSession(sessionKey) {
    if (!sessionKey)
        return null;
    const entry = recentConversationKeyBySession.get(sessionKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentConversationKeyBySession.delete(sessionKey);
        return null;
    }
    return entry.conversationKey;
}
function resolveSessionKeyForConversation(conversationKey) {
    const entry = recentSessionKeyByConversation.get(conversationKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentSessionKeyByConversation.delete(conversationKey);
        return null;
    }
    return entry.sessionKey;
}
function shouldBypassCompiledRetryRouting(ctx, source, sessionKey) {
    if (source !== "compiled-prompt")
        return false;
    if (ctx?.trigger !== "user")
        return false;
    if (!sessionKey)
        return false;
    const last = recentLastDecisionBySession.get(sessionKey);
    if (!last)
        return false;
    if (Date.now() - last.at > COMPILED_RETRY_BYPASS_WINDOW_MS) {
        recentLastDecisionBySession.delete(sessionKey);
        return false;
    }
    return true;
}
function shouldBlockRoutingForBurst(sessionRef) {
    if (!sessionRef)
        return false;
    const now = Date.now();
    const current = routeBurstBySession.get(sessionRef) ?? { windowStart: now, count: 0 };
    if (current.blockedUntil && now < current.blockedUntil) {
        routeBurstBySession.set(sessionRef, current);
        return true;
    }
    if (now - current.windowStart > ROUTE_BURST_WINDOW_MS) {
        current.windowStart = now;
        current.count = 0;
        current.blockedUntil = undefined;
    }
    current.count += 1;
    if (current.count > ROUTE_BURST_MAX_CALLS) {
        current.blockedUntil = now + ROUTE_BURST_BLOCK_MS;
        routeBurstBySession.set(sessionRef, current);
        return true;
    }
    routeBurstBySession.set(sessionRef, current);
    return false;
}
function buildConversationKeyFromContext(ctx) {
    const channel = ctx?.channelId ?? ctx?.channel;
    const account = ctx?.accountId ?? "default";
    const fromTo = ctx?.from ?? ctx?.to ?? "";
    const thread = ctx?.messageThreadId ?? "";
    if (!channel && !fromTo && !thread)
        return null;
    return [channel ?? "unknown", account, fromTo, thread].join(":");
}
function takeRecentUserMessage(sessionKey) {
    if (!sessionKey)
        return null;
    const entry = recentUserMessages.get(sessionKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentUserMessages.delete(sessionKey);
        return null;
    }
    recentUserMessages.delete(sessionKey);
    return entry.text;
}
function getRecentRouteModeEntry(sessionKey) {
    if (!sessionKey)
        return null;
    const entry = recentRouteModes.get(sessionKey);
    if (!entry)
        return null;
    if (!entry.sticky && Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentRouteModes.delete(sessionKey);
        return null;
    }
    return entry;
}
function takeRecentRouteMode(sessionKey) {
    return getRecentRouteModeEntry(sessionKey)?.mode ?? null;
}
function getRecentConversationRouteModeEntry(conversationKey) {
    if (!conversationKey)
        return null;
    const entry = recentConversationRouteModes.get(conversationKey);
    if (!entry)
        return null;
    if (!entry.sticky && Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentConversationRouteModes.delete(conversationKey);
        return null;
    }
    return entry;
}
function takeRecentConversationRouteMode(conversationKey) {
    return getRecentConversationRouteModeEntry(conversationKey)?.mode ?? null;
}
function parseRouteModeFromText(text) {
    const lowered = text.trim().toLowerCase();
    const match = lowered.match(/^(?:⚙️\s*)?routing mode(?:\s*(?:set to|:|=)\s*|\s+)(auto|balanced|fast|reasoning|eco|free|off)(?:\s*\([^)]*\))?\.?$/i);
    if (match?.[1]) {
        const mode = match[1].toLowerCase();
        if (ROUTE_MODES.has(mode)) {
            return mode;
        }
    }
    return null;
}
function rememberLastDecision(sessionKey, decision) {
    if (sessionKey) {
        recentLastDecisionBySession.set(sessionKey, decision);
        const conversationKey = resolveConversationKeyForSession(sessionKey);
        if (conversationKey) {
            recentLastDecisionByConversation.set(conversationKey, decision);
        }
    }
    if (decision.decisionId) {
        recentLastDecisionByDecisionId.set(decision.decisionId, decision);
    }
    recentLastDecisionGlobal = decision;
}
function enqueuePendingOutcome(sessionId, pending) {
    const queue = pendingOutcomeQueueBySessionId.get(sessionId) ?? [];
    queue.push(pending);
    pendingOutcomeQueueBySessionId.set(sessionId, queue);
}
// Set once a run id has matched, so an OpenClaw version that sends different ids to the
// two hooks still gets its outcomes by queue order.
let runIdsMatch = false;
/** The queued turn a finished or running agent run belongs to. */
function findPendingOutcome(queue, runId) {
    if (!runId)
        return 0;
    const index = queue.findIndex((pending) => pending.runId === runId);
    if (index >= 0) {
        runIdsMatch = true;
        return index;
    }
    // This run was not routed: another turn's entry must not take its result.
    return runIdsMatch && queue[0]?.runId ? -1 : 0;
}
function peekPendingOutcome(sessionId, runId) {
    const queue = pendingOutcomeQueueBySessionId.get(sessionId);
    if (!queue?.length)
        return undefined;
    return queue[findPendingOutcome(queue, runId)];
}
/** Take the run's turn. Runs of one session follow each other, so older turns never ended. */
function shiftPendingOutcome(sessionId, runId) {
    const queue = pendingOutcomeQueueBySessionId.get(sessionId);
    if (!queue?.length)
        return undefined;
    const index = findPendingOutcome(queue, runId);
    if (index < 0)
        return undefined;
    const pending = queue[index];
    const rest = queue.slice(index + 1);
    if (rest.length === 0) {
        pendingOutcomeQueueBySessionId.delete(sessionId);
    }
    else {
        pendingOutcomeQueueBySessionId.set(sessionId, rest);
    }
    return pending;
}
function takeLastDecisionForConversation(conversationKey) {
    const entry = recentLastDecisionByConversation.get(conversationKey);
    if (!entry)
        return null;
    if (Date.now() - entry.at > RECENT_MESSAGE_TTL_MS) {
        recentLastDecisionByConversation.delete(conversationKey);
        return null;
    }
    return entry;
}
function extractEffectiveTaskType(reason) {
    for (const item of reason) {
        const m = item.match(/adapted to '([^']+)'/i);
        if (m)
            return m[1];
    }
    return undefined;
}
function buildRouteLastReply(last) {
    if (!last) {
        return {
            text: "No recent routing decision found yet for this conversation.",
        };
    }
    const fallbacks = last.fallbacks.length ? last.fallbacks.join(", ") : "none";
    const excluded = summarizeExcludedModels(last.excludedModels);
    const reason = last.reason.length ? last.reason.slice(0, 3).join("; ") : "n/a";
    const contextLabel = last.replyContextUsed ? "reply-context used: yes" : "reply-context used: no";
    const escalationLabel = last.autoEscalated ? `${last.requestedRouteMode} → ${last.routeMode}` : last.routeMode;
    const lines = [
        `Routing: ${escalationLabel}`,
        `Applied: ${last.applied === false ? "no" : "yes"}`,
        ...(last.applied === false && last.skippedReason ? [`Skip reason: ${last.skippedReason}`] : []),
        `Input: ${last.source}`,
        `Source tag: ${last.sourceTag}`,
        `Context: ${contextLabel}`,
        `Classifier: ${last.classifierSource}`,
        `Classifier task: ${last.taskType}`,
        `Effective route task: ${last.effectiveTaskType ?? last.taskType}`,
        `Confidence: ${last.confidence.toFixed(2)}`,
        `First pass: ${last.firstPassModel ?? last.selectedModel}`,
        `Selected: ${last.selectedModel}`,
        `Fallbacks: ${fallbacks}`,
        `Excluded: ${excluded}`,
        `Reason: ${reason}`,
    ];
    return { text: lines.join("\n") };
}
function buildRouteExplainReply(last) {
    if (!last) {
        return {
            text: "No recent routing decision found yet for this conversation.",
        };
    }
    const fallbacks = last.fallbacks.length ? last.fallbacks.join(", ") : "none";
    const excluded = summarizeExcludedModels(last.excludedModels, 6);
    const reason = last.reason.length ? last.reason.join("; ") : "n/a";
    const actual = last.actualModel ? `${last.actualProvider ?? "unknown"}/${last.actualModel}` : "not recorded yet";
    const usageBits = last.usage
        ? ` in=${last.usage.input ?? "?"} out=${last.usage.output ?? "?"} total=${last.usage.total ?? "?"}`
        : "";
    const contextLabel = last.replyContextUsed ? "reply-context used: yes" : "reply-context used: no";
    const escalationLabel = last.autoEscalated ? `${last.requestedRouteMode} → ${last.routeMode}` : last.routeMode;
    const overrideDetected = !!(last.actualModel && last.actualModel !== last.selectedModel);
    const runtimeStatus = last.runtimeSuccess === undefined
        ? "not recorded yet"
        : (last.runtimeSuccess ? "success" : "error");
    const runtimeDuration = last.runtimeDurationMs === undefined ? "" : ` (${last.runtimeDurationMs}ms)`;
    const lines = [
        `Routing: ${escalationLabel}`,
        `Applied: ${last.applied === false ? "no" : "yes"}`,
        ...(last.applied === false && last.skippedReason ? [`Skip reason: ${last.skippedReason}`] : []),
        `Input: ${last.source}`,
        `Source tag: ${last.sourceTag}`,
        `Context: ${contextLabel}`,
        `Classifier: ${last.classifierSource}`,
        `Classifier task: ${last.taskType}`,
        `Effective route task: ${last.effectiveTaskType ?? last.taskType}`,
        `Confidence: ${last.confidence.toFixed(2)}`,
        `First pass: ${last.firstPassModel ?? last.selectedModel}`,
        `Selected: ${last.selectedModel}`,
        `Inspected turn model: ${actual}${usageBits}`,
        `Execution override detected: ${overrideDetected ? "yes" : "no"}`,
        `Runtime status: ${runtimeStatus}${runtimeDuration}`,
        `Fallbacks: ${fallbacks}`,
        `Excluded: ${excluded}`,
        `Reason: ${reason}`,
        `Decision id: ${last.decisionId ?? "n/a"}${last.decisionId ? " (full record: /route info)" : ""}`,
    ];
    lines.push("Note: the message footer may still show the current session/base model for the /route command itself, not the inspected turn model above.");
    if (last.runtimeError?.trim()) {
        lines.push(`Runtime error: ${last.runtimeError.trim()}`);
    }
    return { text: lines.join("\n") };
}
async function fetchRouterJson(url, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const res = await fetch(url, { headers: routerHeaders({ "Connection": "close" }), signal: controller.signal });
        const data = await res.json().catch(() => null);
        return res.ok ? { data } : { data, status: res.status, error: data?.error ?? `HTTP ${res.status}` };
    }
    catch (error) {
        return { data: null, error: error?.name === "AbortError" ? "timeout" : "network_error" };
    }
    finally {
        clearTimeout(timer);
    }
}
function formatRouteInfo(info) {
    const explain = info?.explain ?? {};
    const classifier = explain.classifier ?? {};
    const scores = Array.isArray(explain.model_scores) ? explain.model_scores : [];
    const exclusions = Object.entries(explain.exclusions ?? {}).map(([reason, n]) => `${reason}=${n}`).join(", ") || "none";
    const outcome = info.outcome_success === null || info.outcome_success === undefined
        ? "not recorded"
        : `${info.outcome_success ? "success" : "failure"}${info.latency_ms ? ` (${info.latency_ms}ms)` : ""}`
            + (info.fallback_used ? ` via fallback ${info.fallback_model ?? "?"}` : "");
    const tokens = info.total_tokens ?? (info.input_tokens || info.output_tokens ? `${info.input_tokens ?? "?"}/${info.output_tokens ?? "?"}` : "n/a");
    const feedback = Array.isArray(info.feedback) && info.feedback.length
        ? info.feedback.map((f) => `${f.verdict}${f.reason_tag ? `:${f.reason_tag}` : ""}${f.corrected_task ? `→${f.corrected_task}` : ""}`).join(", ")
        : "none";
    return [
        `Decision ${info.id} at ${info.created_at}`,
        `Selected: ${info.selected_model} (score ${Number(info.routing_score ?? 0).toFixed(3)})`,
        `Task: ${classifier.task_type ?? info.task_type} → ${classifier.effective_task_type ?? info.task_type} via ${classifier.source ?? info.classifier_source ?? "?"} (confidence ${Number(classifier.confidence ?? info.classifier_confidence ?? 0).toFixed(2)})`,
        `Rules: ${(explain.rules_triggered ?? info.mechanisms ?? []).join(", ") || "none"}`,
        ...(explain.policy_id || info.policy_id ? [`Policy: ${explain.policy_id ?? info.policy_id}`] : []),
        `Top candidates:`,
        ...scores.map((m) => `  - ${m.model} ${Number(m.total ?? 0).toFixed(3)}`),
        `Exclusions: ${exclusions}`,
        `Fallbacks: ${(info.fallbacks ?? []).join(", ") || "none"}`,
        `Outcome: ${outcome}; tokens: ${tokens}`,
        `Feedback: ${feedback}`,
    ].join("\n");
}
function formatDiagnostics(d) {
    const warnings = Array.isArray(d?.warnings) ? d.warnings : [];
    const providers = Object.entries(d?.providers ?? {}).map(([name, p]) => `  - ${name}: ${p.enabled ? "on" : "off"} health=${p.health_score ?? "?"} auth=${p.auth ?? "?"} quota=${p.quota ?? "?"}${p.cooldown_until ? ` cooldown→${p.cooldown_until}` : ""}`);
    const cooling = (d?.model_cooldowns ?? []).map((c) => `  - ${c.model} [${c.scope}] until ${c.cooldown_until}`);
    const cli = d?.cli_proxy;
    return [
        warnings.length ? `⚠️ ${warnings.length} warning(s):` : "✅ No warnings",
        ...warnings.map((w) => `  - ${w}`),
        `Registry: ${d?.registry?.authed_models ?? "?"}/${d?.registry?.models ?? "?"} authed models, updated ${d?.registry?.updated_at ?? "never"}`,
        `Classifier: ${d?.classifier?.local_available ? "local ONNX ready" : `local unavailable (${d?.classifier?.local_error ?? "?"})`}`,
        `Decisions: ${d?.database?.decisions ?? "?"} total, ${d?.database?.decisions_7d ?? "?"} in 7d, outcome fill ${d?.database?.outcome_fill_7d ?? "n/a"}`,
        `Quota sync: last ${d?.quota_sync_last_check_at ?? "never"}`,
        ...(d?.experiment ? [`Experiment: ${d.experiment.id} split=${d.experiment.split} (${(d.experiment.variants ?? []).join(" vs ")})`] : []),
        `Providers:`,
        ...providers,
        `Model cooldowns: ${cooling.length ? "" : "none"}`,
        ...cooling,
        ...(cli ? [`CLI proxy: ${cli.active_pins ?? 0} pins${cli.turns_24h !== undefined ? `, ${cli.turns_24h} turns/24h` : ""}${cli.ordering ? `, ordering=${cli.ordering}` : ""}`] : []),
    ].join("\n");
}
async function buildRouteInfoReply(routerUrl, decisionId, timeoutMs) {
    const id = String(decisionId ?? "").trim();
    if (!id) {
        return { text: "No decision id. Use /route info <decision_id>, or route a message first." };
    }
    const result = await fetchRouterJson(`${routerUrl}/route-info?id=${encodeURIComponent(id)}`, timeoutMs);
    if (!result.data || result.error) {
        return { text: `Router could not return decision ${id}: ${result.error ?? "no data"}` };
    }
    return { text: formatRouteInfo(result.data) };
}
async function buildRouteDoctorReply(routerUrl, timeoutMs) {
    const result = await fetchRouterJson(`${routerUrl}/diagnostics`, Math.max(timeoutMs, 5000));
    if (!result.data || result.error) {
        return { text: `Router diagnostics unavailable at ${routerUrl}: ${result.error ?? "no data"}` };
    }
    return { text: formatDiagnostics(result.data) };
}
async function buildRouteCompareReply(routerUrl, last, modes, timeoutMs) {
    if (!last?.promptText?.trim()) {
        return {
            text: "No recent prompt found to compare. Send a normal message first, then run /route compare.",
        };
    }
    const uniqueModes = Array.from(new Set(modes.filter((mode) => ROUTE_MODES.has(mode))));
    const results = await Promise.all(uniqueModes.map(async (mode) => {
        const costProfile = resolveCostProfileForRouteMode(mode, last.costProfile);
        const result = await routeRequest(routerUrl, last.promptText ?? "", costProfile, timeoutMs, mode);
        return { mode, costProfile, decision: result.decision, error: result.error, status: result.status };
    }));
    const lines = [
        `Prompt: ${last.promptText.slice(0, 120)}${last.promptText.length > 120 ? "…" : ""}`,
        `Task hint: ${last.taskType} · source=${last.source}`,
        "",
    ];
    for (const row of results) {
        if (!row.decision) {
            if (row.error === "timeout") {
                lines.push(`${row.mode}: timeout (${timeoutMs}ms)`);
            }
            else if (row.error === "http_error") {
                lines.push(`${row.mode}: http error (${row.status ?? "?"})`);
            }
            else if (row.error === "network_error") {
                lines.push(`${row.mode}: network error`);
            }
            else {
                lines.push(`${row.mode}: unavailable`);
            }
            continue;
        }
        lines.push(`${row.mode}: ${row.decision.selected_model} ` +
            `(task=${row.decision.task_type}, conf=${row.decision.confidence.toFixed(2)}, score=${row.decision.score.toFixed(3)}, profile=${row.costProfile})`);
    }
    return { text: lines.join("\n") };
}
function resolveCostProfileForRouteMode(mode, defaultProfile) {
    switch (mode) {
        case "auto":
            return defaultProfile;
        case "balanced":
            return defaultProfile;
        case "fast":
            return "cheap";
        case "reasoning":
            return "premium";
        case "eco":
            return "cheap";
        case "free":
            return "cheap";
        case "off":
            return defaultProfile;
    }
}
function buildRouteInteractiveReply(mode, scopeLabel = "this conversation", freeFilter, includeInteractive = true) {
    const label = `${mode ?? "auto"}${freeFilter && mode !== "free" ? " free" : ""}`;
    return {
        text: `⚙️ Routing mode: ${label} (${scopeLabel}).`,
        ...(includeInteractive
            ? {
                interactive: {
                    blocks: [
                        { type: "text", text: `Choose a routing mode (current: ${label}, persisted in router state):` },
                        {
                            type: "buttons",
                            buttons: [
                                { label: "Auto", value: "tgcmd:/route auto", style: "primary" },
                                { label: "Balanced", value: "tgcmd:/route balanced", style: "secondary" },
                                { label: "Fast", value: "tgcmd:/route fast", style: "success" },
                                { label: "Reasoning", value: "tgcmd:/route reasoning", style: "secondary" },
                                { label: "Eco", value: "tgcmd:/route eco", style: "secondary" },
                                { label: "Free", value: "tgcmd:/route free", style: "secondary" },
                                { label: "Off", value: "tgcmd:/route off", style: "danger" },
                            ],
                        },
                    ],
                },
            }
            : {}),
    };
}
function resolveLastDecisionForContext(ctx, conversationKey) {
    const bySession = ctx?.sessionKey ? recentLastDecisionBySession.get(ctx.sessionKey) ?? null : null;
    return bySession ?? takeLastDecisionForConversation(conversationKey) ?? recentLastDecisionGlobal;
}
function buildRouteHelpText(currentMode) {
    return [
        `⚙️ Nexus Router help`,
        `Current session mode: ${currentMode} (persisted until changed)`,
        ``,
        `Modes:`,
        `- auto: cheap-first routing; escalates to balanced when confidence is weak`,
        `- balanced: quality-first default`,
        `- fast: stronger cost bias; prefers cheaper/faster models`,
        `- reasoning: stronger-model bias for planning/trade-off tasks`,
        `- eco: bias toward more efficient/lower-footprint models`,
        `Modifiers:`,
        `- free: only consider models marked is_free=true (combine with any mode)`,
        `- off: bypass router overrides`,
        ``,
        `Commands:`,
        `- /route status → show current session mode`,
        `- /route last → show last routing decision (short form)`,
        `- /route explain → show richer diagnostics (context + escalation + classifier source)`,
        `- /route feedback → request a feedback card for the last routing decision`,
        `- /route feedback on|off → enable/disable feedback cards for this session`,
        `- /route compare [fast balanced reasoning eco] → compare modes on the last prompt`,
        `- /route info [decision_id] → stored decision: scores, rules, outcome, feedback (default: last)`,
        `- /route doctor → router health check (registry, classifier, providers, cooldowns)`,
        ``,
        `Examples:`,
        `- /route fast`,
        `- /route reasoning`,
        `- /route eco`,
        `- /route auto free`,
        `- /route free`,
        `  (shorthand for /route auto free)`,
        `- /route compare`,
    ].join("\n");
}
function collectTextFragments(value, output, seen = new WeakSet()) {
    if (typeof value === "string") {
        output.push(value);
        return;
    }
    if (!value || typeof value !== "object") {
        return;
    }
    const obj = value;
    if (seen.has(obj))
        return;
    seen.add(obj);
    if (Array.isArray(value)) {
        for (const item of value)
            collectTextFragments(item, output, seen);
        return;
    }
    for (const entry of Object.values(obj)) {
        collectTextFragments(entry, output, seen);
    }
}
function buildConversationContextFromMessages(messages) {
    const fragments = [];
    for (const message of messages.slice(-8)) {
        collectTextFragments(message, fragments);
    }
    return fragments
        .map((frag) => frag.trim())
        .filter(Boolean)
        .slice(-12)
        .join("\n")
        .slice(0, 2000);
}
async function resolveRouteModeFromSession(api, sessionKey) {
    return (await resolveRouteModeDetailsFromContext(api, { sessionKey })).mode;
}
async function resolveRouteModeDetailsFromContext(api, ctx) {
    const candidates = [];
    const seen = new Set();
    const routerUrl = (api?.config ?? {}).routerUrl ?? DEFAULT_URL;
    const addConversationCandidate = (key, source) => {
        if (!key || seen.has(`${source}:${key}`))
            return;
        seen.add(`${source}:${key}`);
        const entry = getRecentConversationRouteModeEntry(key);
        if (!entry)
            return;
        candidates.push({ mode: entry.mode, source, key, at: entry.at, freeFilter: entry.freeFilter });
    };
    const addSessionCandidate = (key) => {
        if (!key || seen.has(`session:${key}`))
            return;
        seen.add(`session:${key}`);
        const entry = getRecentRouteModeEntry(key);
        if (!entry)
            return;
        candidates.push({ mode: entry.mode, source: "session", key, at: entry.at, freeFilter: entry.freeFilter });
    };
    addSessionCandidate(ctx?.sessionKey);
    const conversationKey = buildConversationKeyFromContext(ctx);
    addConversationCandidate(conversationKey, "conversation");
    const mappedConversationKey = resolveConversationKeyForSession(ctx?.sessionKey);
    if (mappedConversationKey && mappedConversationKey !== conversationKey) {
        addConversationCandidate(mappedConversationKey, "conversation");
    }
    const conversationIdKey = (ctx?.channelId ?? ctx?.channel)
        ? [ctx.channelId ?? ctx.channel, ctx.accountId ?? "default", ctx.conversationId ?? "", ""].join(":")
        : null;
    if (conversationIdKey && conversationIdKey !== conversationKey) {
        addConversationCandidate(conversationIdKey, "conversation");
    }
    const channelKey = ctx?.channelId ?? ctx?.channel ?? "";
    if (channelKey) {
        addConversationCandidate(channelKey, "channel");
    }
    if (conversationKey) {
        const persistedConversation = await loadPersistedRouteModePreference(routerUrl, conversationKey, "conversation");
        if (persistedConversation) {
            candidates.push({ mode: persistedConversation.mode, source: "conversation", key: conversationKey, at: Date.parse(persistedConversation.updated_at) || 0, freeFilter: Boolean(persistedConversation.free_filter) });
        }
    }
    if (ctx?.sessionKey) {
        const persistedSession = await loadPersistedRouteModePreference(routerUrl, ctx.sessionKey, "session");
        if (persistedSession) {
            candidates.push({ mode: persistedSession.mode, source: "session", key: ctx.sessionKey, at: Date.parse(persistedSession.updated_at) || 0, freeFilter: Boolean(persistedSession.free_filter) });
        }
    }
    if (channelKey) {
        const persistedChannel = await loadPersistedRouteModePreference(routerUrl, channelKey, "channel");
        if (persistedChannel) {
            candidates.push({ mode: persistedChannel.mode, source: "channel", key: channelKey, at: Date.parse(persistedChannel.updated_at) || 0, freeFilter: Boolean(persistedChannel.free_filter) });
        }
    }
    candidates.sort((a, b) => b.at - a.at);
    const resolved = candidates[0];
    if (!resolved) {
        return { mode: "auto", source: "default" };
    }
    if (ctx?.sessionKey && resolved.source !== "session") {
        rememberRouteMode(ctx.sessionKey, resolved.mode, resolved.freeFilter);
    }
    return {
        mode: resolved.mode,
        source: resolved.source,
        key: resolved.key,
        freeFilter: resolved.freeFilter,
    };
}
function resolveFreeFilterFromContext(ctx) {
    const sessionEntry = ctx?.sessionKey ? getRecentRouteModeEntry(ctx.sessionKey) : null;
    if (sessionEntry?.freeFilter)
        return true;
    const conversationKey = buildConversationKeyFromContext(ctx);
    if (conversationKey) {
        const convEntry = getRecentConversationRouteModeEntry(conversationKey);
        if (convEntry?.freeFilter)
            return true;
    }
    return false;
}
async function resolveRouteModeFromContext(api, ctx) {
    return (await resolveRouteModeDetailsFromContext(api, ctx)).mode;
}
function shouldAutoEscalate(confidence) {
    return confidence < AUTO_ESCALATE_CONFIDENCE;
}
export const __testHelpers = {
    enqueuePendingOutcome,
    peekPendingOutcome,
    shiftPendingOutcome,
    a2aPeer,
    privatePeer,
    routerHeaders,
    setRouterToken,
    formatRouteInfo,
    formatDiagnostics,
    normalizeAgentEndEvent,
    toModelRef,
    isConfiguredOwner,
    routeCommandLogLine,
    routeReplyLogLine,
    rememberRouteMode,
    rememberLastDecision,
    rememberFailedOverride,
    rememberRecentConversationText,
    takeRecentConversationContext,
    rememberConversationContextForSession,
    resolveRouteModeDetailsFromContext,
    shouldUseContextualLlmClassifier,
    isBackgroundTrigger,
    shouldBypassCompiledRetryRouting,
    classifySessionKind,
    isShortFollowUpForContextualRouting,
    inferFailureFromRuntime,
    getFailedOverrideBlock,
    chooseUnblockedFallback,
    shouldAutoEscalate,
    resetInMemoryRoutingState,
    directTurnCapture,
};
export default definePluginEntry({
    id: "nexus-router",
    name: "Nexus Router",
    description: "Routes each chat turn to the best model via the Nexus Router service",
    register(api) {
        const cfg = (api.pluginConfig ?? api.config?.plugins?.entries?.["nexus-router"]?.config ?? {});
        const routerUrl = cfg.routerUrl ?? DEFAULT_URL;
        setRouterToken(cfg.routerToken);
        setPluginEventsUrl(routerUrl);
        const enabled = cfg.enabled ?? true;
        const costProfile = cfg.costProfile ?? DEFAULT_COST;
        const debugMode = cfg.debugMode ?? false;
        const minConfidence = cfg.minConfidence ?? DEFAULT_CONFIDENCE;
        const timeoutMs = cfg.timeoutMs ?? DEFAULT_TIMEOUT_MS;
        if (!enabled) {
            if (debugMode)
                console.log("[nexus-router] disabled via config");
            return;
        }
        api.on("session_start", (event, ctx) => {
            markRecentStartup(event.sessionKey ?? ctx.sessionKey, event.resumedFrom ? "resume" : "session-start");
        });
        api.on("before_reset", async (event, ctx) => {
            if (privatePeer(ctx, event))
                return;
            const sessionKey = ctx.sessionKey;
            clearRecentRoutingState(sessionKey);
            markRecentStartup(sessionKey, `reset:${event.reason ?? "unknown"}`);
            await debugLog(`[route-reset] session=${sessionKey ?? "unknown"} cleared-ephemeral-state reason=${event.reason ?? "unknown"}`);
        });
        const handleRouteCommand = async (ctx) => {
            // Compare would replay cached text, and command receipts include raw arguments.
            if (privatePeer(ctx))
                return { text: "Route commands unavailable for this peer." };
            const rawArgs = ctx.args?.trim() ?? "";
            // Native registered commands bypass before_dispatch. Record receipt here
            // as well, at the handler boundary, rather than inferring it from a reply.
            await debugLog(routeCommandLogLine(ctx.channelId ?? ctx.channel, ctx.sessionKey, `/route${rawArgs ? ` ${rawArgs}` : ""}`));
            const loweredArgs = rawArgs.toLowerCase();
            const tokens = loweredArgs.split(/\s+/).filter(Boolean);
            const firstToken = tokens[0] ?? "";
            const secondToken = tokens[1] ?? "";
            // Parse: /route [mode] [free] or /route feedback on|off
            const hasFreeModifier = tokens.includes('free');
            const modeToken = tokens.find((t) => ROUTE_MODES.has(t)) ?? '';
            const arg = firstToken; // Keep for compatibility with existing checks
            const conversationKey = buildConversationKeyFromContext(ctx) ?? [ctx.channelId ?? ctx.channel, ctx.accountId ?? "default", ctx.from ?? ctx.to ?? "", ctx.messageThreadId ?? ""].join(":");
            const sessionKeyForConversation = conversationKey ? resolveSessionKeyForConversation(conversationKey) ?? undefined : undefined;
            const modeResolution = await resolveRouteModeDetailsFromContext(api, ctx);
            const currentMode = modeResolution.mode;
            // Handle /route feedback on|off FIRST
            if (firstToken === 'feedback' && (secondToken === 'on' || secondToken === 'off')) {
                const suppressed = secondToken === 'off';
                rememberFeedbackSuppressed(ctx.sessionKey, suppressed);
                const currentState = isFeedbackSuppressed(ctx.sessionKey) ? 'OFF' : 'ON';
                return { text: (suppressed ? '⛔ Feedback cards disabled for this session.' : '✅ Feedback cards enabled for this session.') + ` Current: ${currentState}.` };
            }
            if (!firstToken || firstToken === "help" || firstToken === "?") {
                await debugLog(routeReplyLogLine(ctx.channelId ?? ctx.channel, ctx.sessionKey, "help", currentMode));
                return { text: buildRouteHelpText(currentMode), interactive: buildRouteInteractiveReply(currentMode, "this conversation", modeResolution.freeFilter).interactive };
            }
            if (firstToken === "status") {
                const scopeLabel = modeResolution.source === "default" ? "default" : `resolved from ${modeResolution.source}`;
                await debugLog(routeReplyLogLine(ctx.channelId ?? ctx.channel, ctx.sessionKey, "status", currentMode));
                return buildRouteInteractiveReply(currentMode, scopeLabel, modeResolution.freeFilter);
            }
            // Handle /route free as shorthand for /route auto free
            const effectiveMode = hasFreeModifier && !modeToken ? 'auto' : modeToken;
            const normalized = effectiveMode && ROUTE_MODES.has(effectiveMode) ? effectiveMode : undefined;
            if (arg === "last") {
                const last = resolveLastDecisionForContext(ctx, conversationKey);
                return buildRouteLastReply(last);
            }
            if (arg === "feedback") {
                const last = resolveLastDecisionForContext(ctx, conversationKey);
                const suppressed = isFeedbackSuppressed(ctx.sessionKey);
                const statusText = suppressed ? 'Feedback cards are currently OFF for this session.' : 'Feedback cards are currently ON for this session.';
                if (!last || !last.decisionId) {
                    return { text: `No recent routing decision found. ${statusText} Send a message first, then use /route feedback to request a feedback card (or /route feedback on|off to toggle).` };
                }
                const sender = resolveFeedbackSender(ctx, event, ctx.sessionKey, conversationKey);
                const syntheticDecision = {
                    decision_id: last.decisionId,
                    task_type: last.taskType,
                    confidence: last.confidence,
                    selected_model: last.selectedModel,
                    selected_provider: last.selectedProvider,
                    fallbacks: last.fallbacks,
                    score: last.score,
                    reason: last.reason,
                    explain: last.explain,
                    classifier_source: last.classifierSource,
                    reply_context_used: last.replyContextUsed,
                };
                const sent = await sendTelegramFeedbackCard(api, sender?.senderId, syntheticDecision, last.sourceTag, {
                    messagePreview: last.promptText,
                    sessionKey: ctx.sessionKey,
                });
                const currentState = suppressed ? 'OFF' : 'ON';
                return { text: (sent ? `Feedback card sent.` : `Failed to send feedback card (rate limited or bridge error).`) + ` Current: ${currentState}.` };
            }
            if (arg === "explain") {
                const last = resolveLastDecisionForContext(ctx, conversationKey);
                return buildRouteExplainReply(last);
            }
            if (arg === "info") {
                const explicitId = rawArgs.split(/\s+/)[1];
                const last = explicitId ? null : resolveLastDecisionForContext(ctx, conversationKey);
                return buildRouteInfoReply(routerUrl, explicitId ?? last?.decisionId, timeoutMs);
            }
            if (arg === "doctor") {
                return buildRouteDoctorReply(routerUrl, timeoutMs);
            }
            if (arg.startsWith("compare")) {
                const last = resolveLastDecisionForContext(ctx, conversationKey);
                const modeList = rawArgs.split(/\s+/).slice(1).map((m) => m.toLowerCase()).filter(Boolean);
                const compareModes = modeList.length ? modeList : ["fast", "balanced", "reasoning", "eco", "free"];
                return buildRouteCompareReply(routerUrl, last, compareModes, timeoutMs);
            }
            if (!normalized) {
                return {
                    text: buildRouteHelpText(currentMode),
                    interactive: buildRouteInteractiveReply("auto").interactive,
                };
            }
            const routeModeSessionKey = sessionKeyForConversation ?? ctx.conversationId ?? ctx.sessionKey ?? ctx.channelId ?? ctx.senderId ?? "";
            rememberRouteMode(routeModeSessionKey, normalized, hasFreeModifier);
            if (ctx.sessionKey && ctx.sessionKey !== routeModeSessionKey)
                rememberRouteMode(ctx.sessionKey, normalized, hasFreeModifier);
            rememberConversationRouteMode(conversationKey, normalized, hasFreeModifier);
            // Also store with a channel-only key so before_model_resolve can find the mode
            // even when its hook ctx does not carry the full from/to/thread fields.
            const channelOnlyKey = ctx.channelId ?? ctx.channel ?? "";
            if (channelOnlyKey && channelOnlyKey !== conversationKey) {
                rememberConversationRouteMode(channelOnlyKey, normalized, hasFreeModifier);
            }
            const persisted = [];
            if (conversationKey)
                persisted.push(await persistRouteModePreference(routerUrl, conversationKey, normalized, "conversation", hasFreeModifier));
            if (ctx.sessionKey)
                persisted.push(await persistRouteModePreference(routerUrl, ctx.sessionKey, normalized, "session", hasFreeModifier));
            if (channelOnlyKey)
                persisted.push(await persistRouteModePreference(routerUrl, channelOnlyKey, normalized, "channel", hasFreeModifier));
            const persistedLabel = `${persisted.filter(Boolean).length}/${persisted.length}`;
            await debugLog(routeReplyLogLine(channelOnlyKey, ctx.sessionKey, "set", hasFreeModifier ? `${normalized}+free` : normalized, persistedLabel));
            return buildRouteInteractiveReply(normalized, "this conversation", hasFreeModifier, false);
        };
        api.registerCommand({
            name: "route",
            description: "Choose routing mode for model selection.",
            acceptsArgs: true,
            requireAuth: true,
            handler: handleRouteCommand,
        });
        // ── Feedback card interactive handler ─────────────────────────────────────
        // Handles `routefb:*` callbacks so that clicking "Wrong" does NOT
        // immediately record `wrong` but instead asks for the correct task and
        // model verdict (Step 1/2 → Step 2/2). This matches the expected UX:
        // Wrong → Which task was it? → Was the model right? → recorded.
        try {
            const registerInteractive = api.registerInteractiveHandler?.bind(api);
            if (typeof registerInteractive === "function") {
                registerInteractive({
                    channel: "telegram",
                    namespace: "routefb",
                    handler: async (ctx) => {
                        const rawPayload = String(ctx?.callback?.payload ?? ctx?.callback?.data ?? "").trim();
                        let payload = rawPayload;
                        // Gateway may pass full `routefb:...` string as payload in some versions;
                        // our registration is for namespace `routefb`, so payload should be the
                        // suffix after `routefb:`. Handle both forms defensively.
                        if (payload.startsWith("routefb:")) {
                            payload = payload.slice("routefb:".length);
                        }
                        const parts = payload.split(":");
                        const action = (parts[0] ?? "").trim();
                        const decisionId = (parts[1] ?? "").trim();
                        const extra1 = parts[2] != null ? String(parts[2]).trim() : undefined;
                        const extra2 = parts[3] != null ? String(parts[3]).trim() : undefined;
                        const routerUrlResolved = api?.config?.routerUrl ?? cfg.routerUrl ?? DEFAULT_URL;
                        const postFeedback = async (body) => {
                            try {
                                const res = await fetch(`${routerUrlResolved}/feedback`, {
                                    method: "POST",
                                    headers: routerHeaders({ "Content-Type": "application/json" }),
                                    body: JSON.stringify(body),
                                });
                                return res.ok;
                            }
                            catch {
                                return false;
                            }
                        };
                        // Helper to safely edit the original feedback message
                        const safeEdit = async (text, buttons) => {
                            try {
                                if (typeof ctx?.respond?.editMessage === "function") {
                                    await ctx.respond.editMessage({ text, buttons });
                                }
                                else if (typeof ctx?.editMessage === "function") {
                                    await ctx.editMessage({ text, buttons });
                                }
                            }
                            catch {
                                // best-effort; Telegram edit may fail if message was deleted
                            }
                        };
                        if (action === "ok" && decisionId) {
                            const ok = await postFeedback({
                                decision_id: decisionId,
                                verdict: "correct",
                                source_surface: "telegram_feedback_card",
                                source_channel: "telegram",
                                source_user_id: ctx?.senderId ? String(ctx.senderId) : undefined,
                                source_message_id: ctx?.callback?.messageId ? String(ctx.callback.messageId) : undefined,
                            });
                            if (ok) {
                                await safeEdit("✅ Feedback recorded.", []);
                            }
                            else {
                                await safeEdit("⚠️ Could not record feedback. Please try again.", buildFeedbackKeyboard(decisionId));
                            }
                            return { handled: true };
                        }
                        if (action === "wrong" && decisionId) {
                            await safeEdit("❌ Step 1/2 — Which task was it?", buildWrongTaskKeyboard(decisionId));
                            return { handled: true };
                        }
                        if (action === "wrong_task" && decisionId) {
                            const taskSlot = (extra1 ?? "skip").trim();
                            await safeEdit("❌ Step 2/2 — Was the model right?", buildWrongModelKeyboard(decisionId, taskSlot));
                            return { handled: true };
                        }
                        if (action === "wrong_model" && decisionId) {
                            const taskSlot = (extra1 ?? "skip").trim();
                            const modelVerdictRaw = (extra2 ?? "skip").trim();
                            const correctedTask = taskSlot && taskSlot !== "skip" && FEEDBACK_TASK_LABELS.includes(taskSlot)
                                ? taskSlot
                                : null;
                            const modelVerdict = modelVerdictRaw && modelVerdictRaw !== "skip" && Object.prototype.hasOwnProperty.call(FEEDBACK_MODEL_VERDICTS, modelVerdictRaw)
                                ? modelVerdictRaw
                                : null;
                            const ok = await postFeedback({
                                decision_id: decisionId,
                                verdict: "wrong",
                                corrected_task: correctedTask,
                                model_verdict: modelVerdict,
                                source_surface: "telegram_feedback_card",
                                source_channel: "telegram",
                                source_user_id: ctx?.senderId ? String(ctx.senderId) : undefined,
                                source_message_id: ctx?.callback?.messageId ? String(ctx.callback.messageId) : undefined,
                            });
                            if (ok) {
                                const bits = [];
                                if (correctedTask)
                                    bits.push(`task→${correctedTask}`);
                                if (modelVerdict)
                                    bits.push(`model→${modelVerdict}`);
                                const summary = bits.length ? `✅ Marked wrong (${bits.join(", ")}).` : "✅ Marked wrong.";
                                await safeEdit(summary, []);
                            }
                            else {
                                await safeEdit("⚠️ Feedback service unreachable. Please try again.", []);
                            }
                            return { handled: true };
                        }
                        if (action === "fix" && decisionId) {
                            const rawTask = extra1 ?? "";
                            // `skip` means user chose to mark wrong without specifying task
                            if (!rawTask || rawTask === "skip") {
                                const ok = await postFeedback({
                                    decision_id: decisionId,
                                    verdict: "wrong",
                                    corrected_task: null,
                                    source_surface: "telegram_feedback_card",
                                    source_channel: "telegram",
                                    source_user_id: ctx?.senderId ? String(ctx.senderId) : undefined,
                                    source_message_id: ctx?.callback?.messageId ? String(ctx.callback.messageId) : undefined,
                                });
                                await safeEdit(ok ? "✅ Marked wrong." : "⚠️ Could not record feedback.", []);
                                return { handled: true };
                            }
                            const correctedTask = FEEDBACK_TASK_LABELS.includes(rawTask) ? rawTask : null;
                            if (!correctedTask) {
                                await safeEdit("⚠️ Invalid task.", buildWrongTaskKeyboard(decisionId));
                                return { handled: true };
                            }
                            const ok = await postFeedback({
                                decision_id: decisionId,
                                verdict: "wrong",
                                corrected_task: correctedTask,
                                source_surface: "telegram_feedback_card",
                                source_channel: "telegram",
                                source_user_id: ctx?.senderId ? String(ctx.senderId) : undefined,
                                source_message_id: ctx?.callback?.messageId ? String(ctx.callback.messageId) : undefined,
                            });
                            await safeEdit(ok ? `✅ Marked wrong → ${correctedTask}.` : "⚠️ Could not record feedback.", []);
                            return { handled: true };
                        }
                        if (action === "back" && decisionId) {
                            const target = (extra1 ?? "initial").trim();
                            if (target === "initial") {
                                await safeEdit("Feedback?", buildFeedbackKeyboard(decisionId));
                            }
                            else if (target === "wrong_task") {
                                await safeEdit("❌ Step 1/2 — Which task was it?", buildWrongTaskKeyboard(decisionId));
                            }
                            else {
                                await safeEdit("Feedback?", buildFeedbackKeyboard(decisionId));
                            }
                            return { handled: true };
                        }
                        if (action === "cancel" && decisionId) {
                            await safeEdit("❌ Cancelled.", []);
                            return { handled: true };
                        }
                        return { handled: false };
                    },
                });
                void debugLog("[feedback-handler] registered interactive handler for routefb:telegram");
            }
            else {
                void debugLog("[feedback-handler] registerInteractiveHandler not available");
            }
        }
        catch (e) {
            void debugLog(`[feedback-handler] failed to register: ${e?.message ?? String(e)}`);
        }
        api.on("before_dispatch", async (event, ctx) => {
            if (privatePeer(ctx, event))
                return;
            const rawText = (event.body ?? event.content ?? "").trim();
            const sessionKey = ctx.sessionKey ?? event.sessionKey;
            const channel = ctx.channelId ?? event.channel ?? "unknown";
            const conversationKey = [channel, ctx.accountId ?? "default", ctx.conversationId ?? "", ""].join(":");
            // Skip slash commands — they are not user prompts and should not be routed.
            const isSlashCommand = rawText.startsWith("/");
            const routeCommand = /^\/route(?:\s+([\s\S]*))?$/i.exec(rawText);
            if (routeCommand) {
                void debugLog(routeCommandLogLine(channel, sessionKey, rawText));
                // Telegram text commands can reach this hook and then miss the registered
                // command, which hands "/route off" to the agent as a plain message.
                if (isConfiguredOwner(api.config, channel, resolveSenderIdFromContext(ctx, event))) {
                    const reply = await handleRouteCommand({
                        ...ctx,
                        channel,
                        sessionKey,
                        args: routeCommand[1] ?? "",
                        isAuthorizedSender: true,
                    });
                    return { handled: true, text: reply?.text ?? "Route command applied." };
                }
            }
            if (sessionKey && rawText && isSlashCommand) {
                recentSlashCommandBySession.set(sessionKey, { at: Date.now(), cmd: rawText });
            }
            if (sessionKey && rawText && !isSlashCommand) {
                const previousConversationContext = rememberRecentConversationText(conversationKey, rawText);
                if (previousConversationContext) {
                    rememberConversationContextForSession(sessionKey, previousConversationContext);
                }
                rememberRecentUserMessage(sessionKey, rawText);
            }
            if (sessionKey && ctx.conversationId) {
                rememberConversationKeyForSession(sessionKey, conversationKey);
            }
            const resolvedSenderId = resolveSenderIdFromContext(ctx, event);
            if (sessionKey && resolvedSenderId) {
                rememberSenderForSession(sessionKey, resolvedSenderId, String(ctx.channelId ?? event.channel ?? ""), conversationKey);
            }
            if (debugMode && sessionKey && rawText) {
                console.log(`[nexus-router] captured inbound text for ${sessionKey} (${rawText.length} chars)`);
            }
            return;
        });
        api.on("before_prompt_build", async (event, ctx) => {
            if (privatePeer(ctx, event))
                return;
            const sessionKey = ctx.sessionKey;
            if (!sessionKey)
                return;
            const context = buildConversationContextFromMessages(Array.isArray(event.messages) ? event.messages : []);
            if (context) {
                rememberConversationContextForSession(sessionKey, context);
            }
        });
        // Register the pre-model-resolve hook
        // Classifier prompt sentinels — used to detect recursive classifier calls.
        // We match multiple markers because prompt compilation can reformat text.
        const CLASSIFIER_SENTINELS = [
            "return only a json object",
            "message to classify",
            "task_type",
            "needs_tools",
            "needs_vision",
            "needs_long_context",
        ];
        api.on("before_model_resolve", async (event, ctx) => {
            const prompt = String(event.prompt ?? "");
            const normalizedPrompt = prompt.toLowerCase();
            // Guard: skip routing when this turn IS the classifier call itself.
            // Without this guard, codex exec triggers before_model_resolve → recursion loop.
            if (CLASSIFIER_SENTINELS.every((m) => normalizedPrompt.includes(m))) {
                return;
            }
            // Never enter the capture, dedupe, last-decision or feedback-card paths.
            const privacy = privatePeer(ctx, event);
            if (privacy) {
                const phoneSession = ctx.sessionKey ?? event.sessionKey;
                const { mode, freeFilter } = await resolveRouteModeDetailsFromContext(api, ctx);
                const shadow = mode === "off";
                const { decision } = await routeRequest(routerUrl, privacy === "unidentified" ? "" : prompt, resolveCostProfileForRouteMode(mode, costProfile), timeoutMs, mode, undefined, false, "compiled-prompt", undefined, shadow ? "shadow" : "route", freeFilter, undefined, phoneSession, privacy === "unidentified");
                if (!decision)
                    return;
                if (ctx.sessionId && decision.decision_id) {
                    enqueuePendingOutcome(ctx.sessionId, {
                        privatePeer: privacy, runId: ctx.runId, decisionId: decision.decision_id, sessionKey: phoneSession,
                        selectedModel: decision.selected_model, selectedProvider: decision.selected_provider,
                        shadowMode: shadow,
                    });
                }
                return shadow ? undefined : splitSelectedModelRef(decision.selected_model);
            }
            const sessionForCommandGuard = String(ctx?.sessionKey ?? "");
            if (sessionForCommandGuard) {
                const cmd = recentSlashCommandBySession.get(sessionForCommandGuard);
                if (cmd && Date.now() - cmd.at < RECENT_COMMAND_GUARD_MS) {
                    await debugLog(`[hook-result] source=command route=skipped cmd=${cmd.cmd.slice(0, 80)}`);
                    recentSlashCommandBySession.delete(sessionForCommandGuard);
                    return;
                }
            }
            const rawUserText = takeRecentUserMessage(ctx.sessionKey) ?? "";
            const conversationContext = takeRecentConversationContext(ctx.sessionKey) ?? "";
            const routingText = rawUserText || prompt;
            const source = rawUserText ? "raw-user" : "compiled-prompt";
            const startupReason = source === "compiled-prompt" ? takeRecentStartupReason(ctx.sessionKey) : null;
            const sourceTag = buildSourceTag(ctx, source, routingText, startupReason);
            const captured = directTurnCapture(ctx, source, prompt, sourceTag);
            if (captured !== null) {
                reportPluginEvent("message", captured, captured ? undefined : "uncaptured", directMessageChannel(ctx?.sessionKey));
            }
            const modeResolution = await resolveRouteModeDetailsFromContext(api, ctx);
            const routeMode = modeResolution.mode;
            const freeFilter = Boolean(modeResolution.freeFilter);
            const shouldEnforceConfidenceGate = modeResolution.source === "default" && routeMode === "auto" && !freeFilter;
            const firstPassCostProfile = resolveCostProfileForRouteMode(routeMode, costProfile);
            const sessionRef = String(ctx?.sessionKey ?? ctx?.sessionId ?? ctx?.conversationId ?? "");
            const dedupeText = routingText.trim();
            const shouldUseLlmClassifier = shouldUseContextualLlmClassifier(routeMode, conversationContext, routingText);
            await debugLog(`[hook-enter] source=${source} source_tag=${sourceTag} trigger=${ctx?.trigger ?? "unknown"} route=${routeMode} prompt_len=${routingText.length} profile=${firstPassCostProfile}`);
            const sessionKind = classifySessionKind(ctx?.sessionKey);
            // Hoisted: the route=off shadow branch below resolves the feedback sender
            // with this key; declaring it here avoids a TDZ ReferenceError that
            // silently killed every shadow observation (no card, no outcome).
            const conversationKey = buildConversationKeyFromContext(ctx) ?? resolveConversationKeyForSession(ctx.sessionKey);
            if (ctx?.trigger === "cron" || sessionKind === "cron") {
                if (sessionRef) {
                    recentRouteCacheBySession.set(sessionRef, { text: dedupeText, mode: routeMode, at: Date.now() });
                }
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} bypassed reason=cron`);
                return;
            }
            if (sessionKind === "dreaming") {
                if (sessionRef) {
                    recentRouteCacheBySession.set(sessionRef, { text: dedupeText, mode: routeMode, at: Date.now() });
                }
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} bypassed reason=dreaming`);
                return;
            }
            if (isBackgroundTrigger(ctx?.trigger, source)) {
                if (sessionRef) {
                    recentRouteCacheBySession.set(sessionRef, { text: dedupeText, mode: routeMode, at: Date.now() });
                }
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} bypassed reason=${ctx?.trigger}`);
                return;
            }
            if (routeMode === "off") {
                const shadowTimeoutMs = Math.max(timeoutMs, SHADOW_TIMEOUT_MS);
                const shadowResult = await routeRequest(routerUrl, routingText, firstPassCostProfile, shadowTimeoutMs, routeMode, conversationContext, shouldUseLlmClassifier, source, sourceTag, "shadow", freeFilter, conversationKey ?? undefined);
                const shadowDecision = shadowResult.decision;
                if (!shadowDecision) {
                    const failure = describeRouteRequestFailure(shadowResult, shadowTimeoutMs);
                    await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} shadow_failed ${failure}`);
                    return;
                }
                if (sessionRef) {
                    recentRouteCacheBySession.set(sessionRef, {
                        text: dedupeText,
                        mode: routeMode,
                        at: Date.now(),
                        selectedModel: shadowDecision.selected_model,
                    });
                }
                const lastDecision = {
                    at: Date.now(),
                    decisionId: shadowDecision.decision_id,
                    requestedRouteMode: routeMode,
                    routeMode,
                    source,
                    sourceTag,
                    promptLen: routingText.length,
                    promptText: routingText,
                    replyContextUsed: shadowDecision.reply_context_used ?? Boolean(conversationContext.trim()),
                    explain: shadowDecision.explain,
                    classifierSource: (shadowDecision.classifier_source ?? (shouldUseLlmClassifier ? "llm" : "heuristic")),
                    costProfile: firstPassCostProfile,
                    taskType: shadowDecision.task_type,
                    effectiveTaskType: extractEffectiveTaskType(shadowDecision.reason),
                    confidence: shadowDecision.confidence,
                    firstPassModel: shadowDecision.selected_model,
                    firstPassProvider: shadowDecision.selected_provider,
                    selectedModel: shadowDecision.selected_model,
                    selectedProvider: shadowDecision.selected_provider,
                    fallbacks: shadowDecision.fallbacks,
                    excludedModels: shadowDecision.excluded_models ?? [],
                    score: shadowDecision.score,
                    reason: [...shadowDecision.reason, "route_off"],
                    autoEscalated: false,
                };
                rememberLastDecision(ctx.sessionKey, lastDecision);
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} shadow decision=${shadowDecision.selected_model} task=${shadowDecision.task_type} confidence=${shadowDecision.confidence.toFixed(2)} score=${shadowDecision.score.toFixed(3)}`);
                if (!ctx.sessionId || !shadowDecision.decision_id)
                    return;
                enqueuePendingOutcome(ctx.sessionId, {
                    runId: ctx.runId,
                    decisionId: shadowDecision.decision_id,
                    selectedModel: shadowDecision.selected_model,
                    selectedProvider: shadowDecision.selected_provider,
                    sessionKey: ctx.sessionKey,
                    shadowMode: true,
                    targetSenderId: resolveFeedbackSender(ctx, event, ctx.sessionKey ?? sessionRef, conversationKey)?.senderId,
                });
                return;
            }
            // Bypass routing on startup only when no explicit mode was set (auto = default).
            // If the user persisted an explicit mode (fast/reasoning/balanced), honor it even on the first post-startup turn.
            if (startupReason && routeMode === "auto") {
                if (sessionRef) {
                    recentRouteCacheBySession.set(sessionRef, { text: dedupeText, mode: routeMode, at: Date.now() });
                }
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} bypassed reason=${startupReason}`);
                return;
            }
            if (shouldBypassCompiledRetryRouting(ctx, source, ctx.sessionKey ?? sessionRef)) {
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} bypassed reason=compiled-retry`);
                return;
            }
            if (sessionRef && shouldBlockRoutingForBurst(sessionRef)) {
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=blocked burst session=${sessionRef}`);
                return;
            }
            const cached = sessionRef ? recentRouteCacheBySession.get(sessionRef) : undefined;
            if (sessionRef &&
                cached &&
                Date.now() - cached.at < ROUTE_DEDUPE_WINDOW_MS &&
                cached.mode === routeMode &&
                cached.text === dedupeText) {
                if (cached.selectedModel) {
                    const cachedOverride = splitSelectedModelRef(cached.selectedModel);
                    const cachedProvider = cachedOverride.providerOverride;
                    if (cachedProvider && getFailedOverrideBlock(ctx.sessionKey ?? sessionRef, conversationKey, cached.selectedModel, cachedProvider)) {
                        recentRouteCacheBySession.delete(sessionRef);
                        await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} dedupe-bypass blocked_model=${cached.selectedModel}`);
                    }
                    else {
                        await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} dedupe-hit model=${cached.selectedModel}`);
                        // Ensure feedback card is still offered for cached overrides when possible.
                        // In queued/busy session cases the main routing decision may have already
                        // been recorded earlier; try to reuse the last recorded decision for this
                        // session or conversation to send a feedback card. This addresses cases
                        // where before_model_resolve returns early due to dedupe but a feedback
                        // card was expected for the follow-up message.
                        try {
                            const lastDecision = (ctx.sessionKey && recentLastDecisionBySession.get(ctx.sessionKey))
                                || (conversationKey && takeLastDecisionForConversation(conversationKey))
                                || recentLastDecisionGlobal;
                            const sender = resolveFeedbackSender(ctx, event, ctx.sessionKey ?? sessionRef, conversationKey);
                            if (lastDecision && lastDecision.decisionId) {
                                // Build a minimal RouteResponse-like object from LastRouteDecision
                                const syntheticDecision = {
                                    decision_id: lastDecision.decisionId,
                                    task_type: lastDecision.taskType,
                                    confidence: lastDecision.confidence,
                                    selected_model: lastDecision.selectedModel,
                                    selected_provider: lastDecision.selectedProvider,
                                    fallbacks: lastDecision.fallbacks,
                                    excluded_models: lastDecision.excludedModels,
                                    score: lastDecision.score,
                                    reason: lastDecision.reason,
                                    explain: lastDecision.explain,
                                    classifier_source: lastDecision.classifierSource,
                                    reply_context_used: lastDecision.replyContextUsed,
                                };
                                // Fire-and-forget; do not block routing on notification success
                                void sendTelegramFeedbackCard(api, sender?.senderId, syntheticDecision, sourceTag, {
                                    messagePreview: routingText,
                                    sessionKey: ctx.sessionKey,
                                });
                            }
                        }
                        catch (err) {
                            // best-effort only
                        }
                        recentRouteCacheBySession.set(sessionRef, {
                            text: dedupeText,
                            mode: routeMode,
                            at: Date.now(),
                        });
                        return cachedOverride;
                    }
                }
                else {
                    await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} dedupe-hit bypass`);
                    return;
                }
            }
            let decision = null;
            let finalMode = routeMode;
            let finalCostProfile = firstPassCostProfile;
            if (routeMode === "auto") {
                const autoResult = await routeRequest(routerUrl, routingText, firstPassCostProfile, timeoutMs, routeMode, conversationContext, shouldUseLlmClassifier, source, sourceTag, "route", freeFilter, conversationKey ?? undefined, ctx?.sessionKey);
                decision = autoResult.decision;
                if (!decision) {
                    const failure = describeRouteRequestFailure(autoResult, timeoutMs);
                    await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} ${failure}`);
                    if (debugMode)
                        console.warn(`[nexus-router] ${failure}, using default model`);
                    return;
                }
            }
            else {
                const directResult = await routeRequest(routerUrl, routingText, firstPassCostProfile, timeoutMs, routeMode, conversationContext, shouldUseLlmClassifier, source, sourceTag, "route", freeFilter, conversationKey ?? undefined, ctx?.sessionKey);
                decision = directResult.decision;
                if (!decision) {
                    const failure = describeRouteRequestFailure(directResult, timeoutMs);
                    await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} ${failure}`);
                    if (debugMode)
                        console.warn(`[nexus-router] ${failure}, using default model`);
                    return;
                }
            }
            if (!decision) {
                if (sessionRef) {
                    recentRouteCacheBySession.set(sessionRef, { text: dedupeText, mode: routeMode, at: Date.now() });
                }
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${routeMode} router_unavailable`);
                if (debugMode)
                    console.warn("[nexus-router] router unavailable, using default model");
                return;
            }
            let skippedModel;
            const blockedOverride = getFailedOverrideBlock(ctx.sessionKey ?? sessionRef, conversationKey, decision.selected_model, decision.selected_provider);
            if (blockedOverride) {
                const fallbackModel = chooseUnblockedFallback(decision.fallbacks, ctx.sessionKey ?? sessionRef, conversationKey);
                if (fallbackModel) {
                    const fallbackOverride = splitSelectedModelRef(fallbackModel);
                    await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${finalMode} blocked model=${decision.selected_model} fallback=${fallbackModel} reason=${blockedOverride.reason}`);
                    skippedModel = decision.selected_model;
                    decision = {
                        ...decision,
                        selected_model: fallbackModel,
                        selected_provider: fallbackOverride.providerOverride ?? decision.selected_provider,
                        reason: [...decision.reason, `blocked recent failed override ${blockedOverride.reason}`],
                    };
                }
                else {
                    if (sessionRef) {
                        recentRouteCacheBySession.set(sessionRef, { text: dedupeText, mode: routeMode, at: Date.now() });
                    }
                    await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${finalMode} blocked model=${decision.selected_model} fallback=none reason=${blockedOverride.reason}`);
                    return;
                }
            }
            if (sessionRef) {
                recentRouteCacheBySession.set(sessionRef, {
                    text: dedupeText,
                    mode: routeMode,
                    at: Date.now(),
                    selectedModel: decision.selected_model,
                });
            }
            const sender = resolveFeedbackSender(ctx, event, ctx.sessionKey ?? sessionRef, conversationKey);
            if (decision.decision_id) {
                const sent = await sendTelegramFeedbackCard(api, sender?.senderId, decision, sourceTag, {
                    messagePreview: routingText,
                    sessionKey: ctx.sessionKey,
                });
                if (!sent) {
                    await debugLog(`[feedback-card] not sent decision=${decision.decision_id} sender=${sender?.senderId ?? "bridge_only"}`);
                }
            }
            const lastDecision = {
                at: Date.now(),
                decisionId: decision.decision_id,
                requestedRouteMode: routeMode,
                routeMode: finalMode,
                source,
                sourceTag,
                promptLen: routingText.length,
                promptText: routingText,
                replyContextUsed: decision.reply_context_used ?? Boolean(conversationContext.trim()),
                explain: decision.explain,
                classifierSource: (decision.classifier_source ?? (shouldUseLlmClassifier ? "llm" : "heuristic")),
                costProfile: finalCostProfile,
                taskType: decision.task_type,
                effectiveTaskType: extractEffectiveTaskType(decision.reason),
                confidence: decision.confidence,
                firstPassModel: routeMode === "auto" ? (decision?.selected_model) : decision.selected_model,
                firstPassProvider: routeMode === "auto" ? (decision?.selected_provider) : decision.selected_provider,
                selectedModel: decision.selected_model,
                selectedProvider: decision.selected_provider,
                fallbacks: decision.fallbacks,
                excludedModels: decision.excluded_models ?? [],
                score: decision.score,
                reason: decision.reason,
                autoEscalated: routeMode === "auto" && finalMode === "balanced",
                applied: !shouldEnforceConfidenceGate || decision.confidence >= minConfidence,
            };
            rememberLastDecision(ctx.sessionKey, lastDecision);
            if (shouldEnforceConfidenceGate && decision.confidence < minConfidence) {
                lastDecision.skippedReason = `confidence ${decision.confidence.toFixed(2)} below threshold ${minConfidence} in default auto mode`;
                await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} skipped confidence=${decision.confidence.toFixed(2)} threshold=${minConfidence}`);
                if (debugMode) {
                    console.log(`[nexus-router] confidence ${decision.confidence.toFixed(2)} < ${minConfidence}, skipping`);
                }
                return;
            }
            if (ctx.sessionId && decision.decision_id) {
                enqueuePendingOutcome(ctx.sessionId, {
                    runId: ctx.runId,
                    decisionId: decision.decision_id,
                    selectedModel: decision.selected_model,
                    selectedProvider: decision.selected_provider,
                    skippedModel,
                    sessionKey: ctx.sessionKey,
                });
            }
            await debugLog(`[hook-result] source=${source} source_tag=${sourceTag} route=${finalMode} override model=${decision.selected_model} task=${decision.task_type} confidence=${decision.confidence.toFixed(2)} score=${decision.score.toFixed(3)}`);
            if (debugMode) {
                console.log(`[nexus-router] ${decision.task_type} → ${decision.selected_model}` +
                    ` (score=${decision.score.toFixed(3)}, confidence=${decision.confidence.toFixed(2)}, mode=${finalMode})`);
                console.log(`[nexus-router] reason: ${decision.reason.join("; ")}`);
            }
            return splitSelectedModelRef(decision.selected_model);
        });
        api.on("llm_output", async (event, ctx) => {
            const pending = peekPendingOutcome(event.sessionId, event.runId ?? ctx?.runId);
            if (pending?.privatePeer || privatePeer(ctx, event)) {
                if (pending) {
                    const count = (n) => typeof n === "number" && Number.isSafeInteger(n) ? n : undefined;
                    pending.phoneUsage = {
                        input: count(event.usage?.input), output: count(event.usage?.output), total: count(event.usage?.total),
                    };
                }
                return;
            }
            const byDecisionId = pending?.decisionId
                ? recentLastDecisionByDecisionId.get(pending.decisionId)
                : undefined;
            const bySessionKey = (pending?.sessionKey ?? ctx.sessionKey)
                ? recentLastDecisionBySession.get((pending?.sessionKey ?? ctx.sessionKey))
                : undefined;
            const last = byDecisionId ?? bySessionKey ?? recentLastDecisionGlobal;
            if (!last)
                return;
            last.actualProvider = event.provider;
            last.actualModel = event.model;
            last.usage = {
                input: event.usage?.input,
                output: event.usage?.output,
                total: event.usage?.total,
            };
        });
        api.on("agent_end", async (rawEvent, ctx) => {
            const event = normalizeAgentEndEvent(rawEvent);
            const pending = ctx.sessionId ? shiftPendingOutcome(ctx.sessionId, rawEvent?.runId ?? ctx.runId) : undefined;
            if (pending?.privatePeer || privatePeer(ctx, event)) {
                if (!pending)
                    return;
                await fetch(`${routerUrl}/outcome`, {
                    method: "POST", headers: routerHeaders({ "Content-Type": "application/json" }),
                    signal: AbortSignal.timeout(timeoutMs),
                    body: JSON.stringify({
                        ...(pending.privatePeer === "unidentified" ? { channel: "a2a" } : { a2a_peer: "hq_phone" }),
                        decision_id: pending.decisionId,
                        success: Boolean(event.success), selected_skipped: pending.shadowMode,
                        latency_ms: typeof event.durationMs === "number" ? event.durationMs : undefined,
                        input_tokens: pending.phoneUsage?.input, output_tokens: pending.phoneUsage?.output,
                        total_tokens: pending.phoneUsage?.total,
                    }),
                }).catch(() => undefined);
                return;
            }
            await debugLog(`[hook-agent-end] sessionId=${String(ctx?.sessionId ?? "none")} pending=${pending ? pending.decisionId : "none"}`);
            if (!pending)
                return;
            try {
                const byDecisionId = recentLastDecisionByDecisionId.get(pending.decisionId);
                const bySessionKey = (pending.sessionKey ?? ctx.sessionKey)
                    ? recentLastDecisionBySession.get((pending.sessionKey ?? ctx.sessionKey))
                    : undefined;
                const last = byDecisionId ?? bySessionKey ?? recentLastDecisionGlobal;
                if (last) {
                    last.runtimeSuccess = Boolean(event.success);
                    last.runtimeDurationMs = event.durationMs;
                    last.runtimeError = typeof event.error === "string" ? event.error : undefined;
                }
                const actualModel = last?.actualModel;
                const actualProvider = last?.actualProvider;
                const actualRef = toModelRef(actualProvider, actualModel);
                const ranModel = actualRef ?? pending.selectedModel;
                const fallbackUsed = ranModel !== (pending.skippedModel ?? pending.selectedModel);
                const failure = inferFailureFromRuntime(event);
                const outcomeProvider = actualProvider ?? pending.selectedProvider;
                const failedConversationKey = resolveConversationKeyForSession(pending.sessionKey)
                    ?? (pending.sessionKey ? buildConversationKeyFromContext({ sessionKey: pending.sessionKey }) : null);
                if (failure.shouldCooldownOverride && !event.success) {
                    rememberFailedOverride(pending.sessionKey ?? ctx.sessionKey, failedConversationKey, ranModel, outcomeProvider, failure.errorType ?? "unknown");
                }
                await fetch(`${routerUrl}/outcome`, {
                    method: "POST",
                    headers: routerHeaders({ "Content-Type": "application/json" }),
                    body: JSON.stringify({
                        decision_id: pending.decisionId,
                        success: event.success,
                        latency_ms: event.durationMs,
                        fallback_used: fallbackUsed,
                        fallback_model: fallbackUsed ? ranModel : undefined,
                        // The router's pick never ran, so this turn says nothing about it.
                        selected_skipped: pending.shadowMode || (fallbackUsed && pending.skippedModel) ? true : undefined,
                        provider: outcomeProvider,
                        http_status: failure.httpStatus,
                        error_type: failure.errorType,
                        quota_hint: failure.quotaHint,
                        quota_remaining_ratio: failure.quotaRemainingRatio,
                        input_tokens: last?.usage?.input,
                        output_tokens: last?.usage?.output,
                        total_tokens: last?.usage?.total,
                    }),
                });
                if (pending.shadowMode) {
                    const decision = last;
                    const sender = pending.targetSenderId
                        ? { senderId: pending.targetSenderId }
                        : resolveFeedbackSender(ctx, event, pending.sessionKey ?? ctx.sessionKey, resolveConversationKeyForSession(pending.sessionKey ?? ctx.sessionKey));
                    if (decision?.decisionId) {
                        const sent = await sendTelegramFeedbackCard(api, sender?.senderId, {
                            decision_id: decision.decisionId,
                            task_type: decision.taskType,
                            confidence: decision.confidence,
                            selected_model: decision.selectedModel,
                            selected_provider: decision.selectedProvider,
                            fallbacks: decision.fallbacks,
                            score: decision.score,
                            reason: decision.reason,
                            explain: decision.explain,
                            classifier_source: decision.classifierSource,
                            reply_context_used: decision.replyContextUsed,
                        }, decision.sourceTag, { shadowMode: true, actualModel: actualModel ?? pending.selectedModel, messagePreview: decision.promptText, sessionKey: pending.sessionKey ?? ctx.sessionKey });
                        if (!sent) {
                            await debugLog(`[feedback-card] shadow failed decision=${pending.decisionId} sender=${sender?.senderId ?? "bridge_only"}`);
                        }
                    }
                    else {
                        await debugLog(`[feedback-card] shadow skipped decision=${pending.decisionId} reason=missing_decision`);
                    }
                }
            }
            catch {
                // best effort; keep routing path non-blocking
            }
        });
        if (debugMode) {
            console.log(`[nexus-router] registered, router=${routerUrl}, profile=${costProfile}`);
        }
    },
});
