// Magpie provider plugin: Devin Cloud models.
//
// Signs in to Devin with browser OAuth (PKCE) under the `devin-cloud` provider
// and serves Devin Cloud models through the Devin Cloud ACP WebSocket with:
//   - preset/inferred model context & output limits & native Anthropic route for Claude
//   - dynamic model catalog discovery from Devin Cloud configOptions
//   - native multimodal image input via ACP prompt image blocks
//   - per-conversation cloud session reuse, account-scoped disk persistence across
//     restarts, reusable plain worker session, incremental tool diffs, and
//     zero-truncation chunked delivery
//   - WebSocket session heartbeats & SSE keepalive pings
//   - structured local tool-call bridging, /messages/count_tokens & usage estimation

import {
  ACP_URL,
  CLOUD_MODELS,
  DevinCloudClient,
  classifyErrorStatus,
  clearScopedModels,
  getKnownCloudModels,
  readDevinPluginAuth,
  resolveCloudModel,
} from "./cloud-client.mjs";
import { browserSignIn, fetchDevinUsage, v2Credential } from "./devin-oauth.mjs";
import {
  createTraceContext,
  estimateCanonicalInputTokens,
  estimateOutputTokens,
  extractSafeHeaderNames,
  extractSessionHint,
  flushTraceContext,
  normalizeAiSdkRequest,
  normalizeAnthropicRequest,
  normalizeOpenAIRequest,
  sha256,
  toolsEnabled,
  traceContentEnabled,
} from "./tool-bridge.mjs";

const PROVIDER_ID = "devin-cloud";
const SSE_KEEPALIVE_MS = 10_000;

let pluginContext = null;
let activeClient = null;
let activeClientKey = "";
let currentConnection = undefined;

function authFromResolved(value) {
  if (!value) return null;
  if (typeof value === "string") return { key: value, metadata: {} };
  if (typeof value !== "object") return null;
  let key;
  if (value.type === "oauth") key = value.access;
  else if (value.type === "key") key = value.key;
  else key = value.key || value.access || value.token;
  if (typeof key !== "string" || !key) return null;
  return { key, metadata: value.metadata && typeof value.metadata === "object" ? value.metadata : {} };
}

async function credentialFromIntegration(ctx, integrationID) {
  if (!ctx?.integration?.connection?.active) return null;
  try {
    const connection = await ctx.integration.connection.active(integrationID);
    if (!connection) return null;
    const value = await ctx.integration.connection.resolve(connection).catch(() => null);
    return authFromResolved(value);
  } catch {
    return null;
  }
}

export async function resolveCredential(ctx = pluginContext) {
  const envToken = (process.env.MAGPIE_DEVIN_CLOUD_TOKEN || "").trim();
  const envOrgId = (process.env.MAGPIE_DEVIN_CLOUD_ORG_ID || "").trim();

  // Never mix an explicit environment token with a stale orgId from local
  // plugin-auth.json; require paired env credentials when overriding by token.
  if (envToken) {
    if (!envOrgId) {
      const err = new Error(
        "Devin Cloud: MAGPIE_DEVIN_CLOUD_TOKEN is set without MAGPIE_DEVIN_CLOUD_ORG_ID. Set both environment variables together instead of mixing with a stored sign-in.",
      );
      err.httpStatus = 401;
      throw err;
    }
    return { key: envToken, orgId: envOrgId, metadata: { orgId: envOrgId } };
  }

  const file = readDevinPluginAuth();
  const fileMeta = file?.metadata || {};
  let key = "";
  let orgId = envOrgId;
  let metadata = { ...fileMeta };

  const auth = await credentialFromIntegration(ctx, PROVIDER_ID);
  if (auth) {
    key = auth.key;
    metadata = { ...fileMeta, ...auth.metadata };
    if (!orgId && auth.metadata.orgId) orgId = auth.metadata.orgId;
  }

  if (!key && file) {
    key = file.key;
    metadata = { ...fileMeta, ...metadata };
  }
  if (!orgId) orgId = metadata.orgId || fileMeta.orgId || "";

  if (!key) {
    const err = new Error(
      "Devin Cloud: sign in with `magpie plugin login devin-cloud` (browser OAuth), or set MAGPIE_DEVIN_CLOUD_TOKEN and MAGPIE_DEVIN_CLOUD_ORG_ID.",
    );
    err.httpStatus = 401;
    throw err;
  }
  if (!orgId) {
    const err = new Error(
      "Devin Cloud: no Devin organization id was found in the stored Devin sign-in. Set MAGPIE_DEVIN_CLOUD_ORG_ID.",
    );
    err.httpStatus = 401;
    throw err;
  }
  return { key, orgId, metadata };
}

function invalidateClient() {
  try {
    if (activeClient?._scopeFingerprint) {
      clearScopedModels(activeClient._scopeFingerprint);
    }
    activeClient?.close();
  } catch {
    // ignore
  }
  activeClient = null;
  activeClientKey = "";
}

function getClient(credential) {
  const url = process.env.MAGPIE_DEVIN_CLOUD_URL || ACP_URL;
  const key = `${credential.orgId}\u0000${credential.key}\u0000${url}`;
  if (!activeClient || activeClientKey !== key) {
    invalidateClient();
    activeClient = new DevinCloudClient({
      token: credential.key,
      orgId: credential.orgId,
      url,
    });
    activeClientKey = key;
  }
  return activeClient;
}

export function thinkingExposureMode() {
  const raw = String(process.env.MAGPIE_DEVIN_CLOUD_THINKING || "auto").trim().toLowerCase();
  if (raw === "0" || raw === "false" || raw === "off" || raw === "never") return "off";
  if (raw === "1" || raw === "true" || raw === "always" || raw === "on") return "always";
  return "auto";
}

export function shouldExposeThinking({ api, request } = {}) {
  const mode = thinkingExposureMode();
  if (mode === "off") return false;
  if (mode === "always") return true;

  if (api === "anthropic") {
    const thinking = request?.thinking;
    if (thinking === true) return true;
    if (thinking && typeof thinking === "object") {
      const type = String(thinking.type || "").toLowerCase();
      if (type === "disabled" || type === "none" || type === "off") return false;
      if (type === "enabled" || type === "adaptive") return true;
      return Number(thinking.budget_tokens) > 0;
    }
    return false;
  }

  if (api === "openai") {
    if (request?.include_reasoning === false) return false;
    const effort = String(request?.reasoning_effort || "").trim().toLowerCase();
    if (effort === "none" || effort === "off" || effort === "disabled") return false;
    if (request?.include_reasoning === true) return true;
    if (effort) return true;
    const reasoning = request?.reasoning;
    if (reasoning === true) return true;
    if (reasoning && typeof reasoning === "object") {
      if (reasoning.enabled === false) return false;
      const rEffort = String(reasoning.effort || "").trim().toLowerCase();
      if (rEffort === "none" || rEffort === "off" || rEffort === "disabled") return false;
      return reasoning.enabled === true || Boolean(rEffort);
    }
    return false;
  }

  if (api === "aisdk") {
    const po = request?.providerOptions;
    if (!po || typeof po !== "object") return false;
    const anthThinking = po.anthropic?.thinking;
    if (anthThinking === true) return true;
    if (anthThinking && typeof anthThinking === "object") {
      const type = String(anthThinking.type || "").toLowerCase();
      if (type === "enabled" || type === "adaptive") return true;
      if (type !== "disabled" && Number(anthThinking.budgetTokens ?? anthThinking.budget_tokens) > 0) {
        return true;
      }
    }
    const oaiEffort = String(po.openai?.reasoningEffort || "").trim().toLowerCase();
    if (oaiEffort && oaiEffort !== "none" && oaiEffort !== "off") return true;
    const dcThinking = po["devin-cloud"]?.thinking ?? po.devinCloud?.thinking;
    if (dcThinking === true || dcThinking === "enabled" || dcThinking?.type === "enabled") return true;
    return false;
  }

  return false;
}

function timeoutMs() {
  const configured = Number(process.env.MAGPIE_DEVIN_CLOUD_TIMEOUT_MS);
  // Default 15 minutes inactivity watchdog (matching Claude Code / Claude Desktop
  // X-Stainless-Timeout: 900); set 0 to disable inactivity timeout completely.
  return Number.isFinite(configured) && configured >= 0 ? configured : 900_000;
}

function archiveEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0";
}

function estimateUsageEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_ESTIMATE_USAGE !== "0";
}

function aiSdkUsage(inputTokens = 0, outputTokens = 0) {
  if (!estimateUsageEnabled()) {
    return {
      inputTokens: {
        total: undefined,
        noCache: undefined,
        cacheRead: undefined,
        cacheWrite: undefined,
      },
      outputTokens: { total: undefined, text: undefined, reasoning: undefined },
    };
  }
  return {
    inputTokens: {
      total: inputTokens,
      noCache: inputTokens,
      cacheRead: 0,
      cacheWrite: 0,
    },
    outputTokens: { total: outputTokens, text: outputTokens, reasoning: 0 },
  };
}

function unifiedFinish(stopReason, hasToolCalls = false) {
  if (hasToolCalls) return "tool-calls";
  if (stopReason === "max_tokens") return "length";
  if (stopReason === "cancelled" || stopReason === "canceled") return "other";
  return "stop";
}

function openAiFinish(stopReason, hasToolCalls = false) {
  if (hasToolCalls) return "tool_calls";
  if (stopReason === "max_tokens") return "length";
  if (stopReason === "cancelled" || stopReason === "canceled") return "stop";
  return "stop";
}

function anthropicFinish(stopReason, hasToolCalls = false) {
  if (hasToolCalls) return "tool_use";
  if (stopReason === "max_tokens") return "max_tokens";
  if (stopReason === "refusal") return "refusal";
  return "end_turn";
}

function modelInfos(models = activeClient ? getKnownCloudModels(activeClient._scopeFingerprint) : CLOUD_MODELS) {
  const allowTools = toolsEnabled();
  return models.map((model) => ({
    id: model.id,
    modelID: model.id,
    providerID: PROVIDER_ID,
    name: model.name,
    limit: {
      context: model.context || 200_000,
      output: model.output || 65_536,
    },
    capabilities: {
      tools: allowTools,
      reasoning: Boolean(model.reasoning),
      attachment: Boolean(model.image),
      input: model.image ? ["text", "image"] : ["text"],
      output: ["text"],
      temperature: true,
    },
    variants: [],
    time: { released: 0 },
    cost: [
      {
        input: 0,
        output: 0,
        cache: { read: 0, write: 0 },
      },
    ],
    status: "active",
    enabled: true,
  }));
}

function createCloudLanguageModel(modelID) {
  const initialSpec = resolveCloudModel(modelID, activeClient?._scopeFingerprint || "");

  return {
    specificationVersion: "v3",
    provider: PROVIDER_ID,
    modelId: initialSpec.id,
    supportedUrls: {},

    async doGenerate(options) {
      const credential = await resolveCredential();
      const client = getClient(credential);
      const spec = resolveCloudModel(modelID, client._scopeFingerprint);
      const canonical = normalizeAiSdkRequest(options);
      const estInput = estimateCanonicalInputTokens(canonical);
      const exposeThinking = shouldExposeThinking({ api: "aisdk", request: options });
      const result = await client.chatBridged({
        model: spec,
        canonical,
        signal: options.abortSignal,
        timeoutMs: timeoutMs(),
        archive: archiveEnabled(),
      });
      const content = [];
      if (exposeThinking && result.thought) {
        content.push({ type: "reasoning", text: result.thought });
      }
      if (result.text) {
        content.push({ type: "text", text: result.text });
      }
      for (const tc of result.toolCalls) {
        content.push({
          type: "tool-call",
          toolCallId: tc.id,
          toolName: tc.name,
          input: tc.argumentsJson,
        });
      }
      const hasToolCalls = result.toolCalls.length > 0;
      const estOutput = estimateOutputTokens(result);
      return {
        content,
        finishReason: {
          unified: unifiedFinish(result.stopReason, hasToolCalls),
          raw: hasToolCalls ? "tool_calls" : result.stopReason,
        },
        usage: aiSdkUsage(estInput, estOutput),
        warnings: [],
      };
    },

    async doStream(options) {
      const controller = new AbortController();
      const forwardAbort = () => controller.abort();
      if (options.abortSignal) {
        if (options.abortSignal.aborted) controller.abort();
        else options.abortSignal.addEventListener("abort", forwardAbort, { once: true });
      }

      const exposeThinking = shouldExposeThinking({ api: "aisdk", request: options });
      let closed = false;
      const stream = new ReadableStream({
        start: async (ctl) => {
          const safeEnqueue = (chunk) => {
            if (closed) return;
            try {
              ctl.enqueue(chunk);
            } catch {
              closed = true;
            }
          };
          const safeClose = () => {
            if (closed) return;
            closed = true;
            try {
              ctl.close();
            } catch {
              // Stream may already be closed/cancelled by the consumer.
            }
          };

          safeEnqueue({ type: "stream-start", warnings: [] });
          let textOpen = false;
          let reasoningOpen = false;
          const openReasoning = () => {
            if (reasoningOpen) return;
            reasoningOpen = true;
            safeEnqueue({ type: "reasoning-start", id: "r1" });
          };
          const closeReasoning = () => {
            if (!reasoningOpen) return;
            reasoningOpen = false;
            safeEnqueue({ type: "reasoning-end", id: "r1" });
          };
          const openText = () => {
            closeReasoning();
            if (textOpen) return;
            textOpen = true;
            safeEnqueue({ type: "text-start", id: "t1" });
          };
          const closeText = () => {
            if (!textOpen) return;
            textOpen = false;
            safeEnqueue({ type: "text-end", id: "t1" });
          };

          try {
            const credential = await resolveCredential();
            const client = getClient(credential);
            const spec = resolveCloudModel(modelID, client._scopeFingerprint);
            const canonical = normalizeAiSdkRequest(options);
            const estInput = estimateCanonicalInputTokens(canonical);
            const result = await client.chatBridged({
              model: spec,
              canonical,
              signal: controller.signal,
              timeoutMs: timeoutMs(),
              archive: archiveEnabled(),
              onThought: exposeThinking
                ? (delta) => {
                    if (!delta) return;
                    openReasoning();
                    safeEnqueue({ type: "reasoning-delta", id: "r1", delta });
                  }
                : null,
              onText: (delta) => {
                if (!delta) return;
                openText();
                safeEnqueue({ type: "text-delta", id: "t1", delta });
              },
              onToolCall: (call) => {
                closeReasoning();
                closeText();
                safeEnqueue({
                  type: "tool-input-start",
                  id: call.id,
                  toolName: call.name,
                });
                safeEnqueue({
                  type: "tool-input-delta",
                  id: call.id,
                  delta: call.argumentsJson,
                });
                safeEnqueue({ type: "tool-input-end", id: call.id });
                safeEnqueue({
                  type: "tool-call",
                  toolCallId: call.id,
                  toolName: call.name,
                  input: call.argumentsJson,
                });
              },
            });
            closeReasoning();
            closeText();
            const hasToolCalls = result.toolCalls.length > 0;
            const estOutput = estimateOutputTokens(result);
            safeEnqueue({
              type: "finish",
              finishReason: {
                unified: unifiedFinish(result.stopReason, hasToolCalls),
                raw: hasToolCalls ? "tool_calls" : result.stopReason,
              },
              usage: aiSdkUsage(estInput, estOutput),
            });
            safeClose();
          } catch (error) {
            if (!closed) {
              safeEnqueue({
                type: "error",
                error: error instanceof Error ? error : new Error(String(error)),
              });
            }
            safeClose();
          } finally {
            options.abortSignal?.removeEventListener("abort", forwardAbort);
          }
        },
        cancel() {
          closed = true;
          controller.abort();
        },
      });

      return { stream };
    },
  };
}

async function refreshConnection(ctx) {
  currentConnection = undefined;
  try {
    const connection = await ctx.integration.connection.active(PROVIDER_ID);
    if (connection) currentConnection = connection;
  } catch {
    // No active devin-cloud connection yet.
  }
  try {
    await ctx.provider.reload?.();
    await ctx.model?.reload?.();
  } catch {
    // Reload is best effort; the provider is already usable through the SDK hook.
  }
}

// ---- classic OpenCode / Magpie provider hook -------------------------------

function classicModelInfo(model) {
  const allowTools = toolsEnabled();
  const isAnthropicModel = model.provider === "anthropic";
  const npm = isAnthropicModel ? "@ai-sdk/anthropic" : "@ai-sdk/openai-compatible";
  const allowImage = Boolean(model.image);
  return {
    id: model.id,
    name: model.name,
    providerID: PROVIDER_ID,
    api: {
      id: model.id,
      url: "https://app.devin.ai/api/v1",
      npm,
    },
    status: "active",
    headers: {},
    options: {},
    cost: {
      input: 0,
      output: 0,
      cache: { read: 0, write: 0 },
    },
    limit: {
      context: model.context || 200_000,
      output: model.output || 65_536,
    },
    capabilities: {
      temperature: true,
      reasoning: Boolean(model.reasoning),
      attachment: allowImage,
      toolcall: allowTools,
      input: { text: true, image: allowImage, audio: false, video: false, pdf: false },
      output: { text: true, image: false, audio: false, video: false, pdf: false },
      interleaved: Boolean(model.reasoning),
    },
    release_date: "",
    variants: {},
  };
}

function classicModels(models = CLOUD_MODELS) {
  const out = {};
  for (const model of models) out[model.id] = classicModelInfo(model);
  return out;
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

function anthropicErrorType(status) {
  if (status === 400) return "invalid_request_error";
  if (status === 401) return "authentication_error";
  if (status === 429) return "rate_limit_error";
  if (status === 503 || status === 504) return "overloaded_error";
  return "api_error";
}

function errorResponse(status, message, isAnthropic = false) {
  if (isAnthropic) {
    return jsonResponse(
      {
        type: "error",
        error: { type: anthropicErrorType(status), message },
      },
      status,
    );
  }
  return jsonResponse({ error: { message, type: "devin_cloud_error", code: status } }, status);
}

function thinkingSignature(text) {
  return Buffer.from(`dc:${sha256(String(text || "")).slice(0, 24)}`).toString("base64");
}

export async function classicFetch(input, init = {}) {
  const url =
    typeof input === "string" ? input : input instanceof URL ? input.href : input?.url;
  let pathname = "";
  try {
    pathname = new URL(url).pathname;
  } catch {
    return errorResponse(400, "invalid request URL");
  }
  const isAnthropicCountTokens = /\/messages\/count_tokens$/.test(pathname);
  const isAnthropic = /\/messages$/.test(pathname);
  const isOpenAI = /\/chat\/completions$/.test(pathname);
  if (!isAnthropic && !isOpenAI && !isAnthropicCountTokens) {
    return errorResponse(404, "only chat completions, messages, and count_tokens are served", /\/messages\//.test(pathname));
  }

  let chat;
  try {
    const raw =
      init.body !== undefined && init.body !== null
        ? init.body
        : input instanceof Request
          ? await input.clone().text()
          : undefined;
    const text =
      typeof raw === "string"
        ? raw
        : raw instanceof Uint8Array
          ? new TextDecoder().decode(raw)
          : raw
            ? String(raw)
            : "";
    chat = JSON.parse(text || "{}");
  } catch {
    return errorResponse(400, "request body is not valid JSON", isAnthropic || isAnthropicCountTokens);
  }

  if (isAnthropicCountTokens) {
    const canonical = normalizeAnthropicRequest(chat);
    const est = estimateCanonicalInputTokens(canonical);
    const trace = createTraceContext(`cnt_${Date.now().toString(36)}`);
    if (trace) {
      trace.layer1_inbound = {
        endpoint: pathname,
        model: chat?.model || "",
        messagesCount: canonical.messages.length,
        toolsCount: canonical.tools.length,
        estInputTokens: est,
      };
      trace.layer4_outbound = { input_tokens: est };
      flushTraceContext(trace);
    }
    return jsonResponse({ input_tokens: est });
  }

  let credential;
  let client;
  try {
    credential = await resolveCredential();
    client = getClient(credential);
  } catch (error) {
    return errorResponse(401, error.message, isAnthropic);
  }

  let model;
  try {
    model = resolveCloudModel(chat?.model, client._scopeFingerprint);
  } catch (error) {
    return errorResponse(400, error.message, isAnthropic);
  }

  const sessionHint = extractSessionHint(
    init.headers,
    input instanceof Request ? input.headers : undefined,
  );
  const canonical = isAnthropic
    ? normalizeAnthropicRequest(chat, sessionHint)
    : normalizeOpenAIRequest(chat, sessionHint);
  const estInputTokens = estimateUsageEnabled() ? estimateCanonicalInputTokens(canonical) : 0;
  const exposeThinking = shouldExposeThinking({
    api: isAnthropic ? "anthropic" : "openai",
    request: chat,
  });
  const stream = chat?.stream === true;
  const signal =
    init.signal instanceof AbortSignal
      ? init.signal
      : input instanceof Request
        ? input.signal
        : undefined;
  const createdAt = Math.floor(Date.now() / 1000);
  const requestId =
    (isAnthropic ? "msg_" : "chatcmpl-") +
    Math.random().toString(36).slice(2, 14) +
    Date.now().toString(36);

  const trace = createTraceContext(requestId);
  if (trace) {
    const rawSystemText = isAnthropic
      ? typeof chat?.system === "string"
        ? chat.system
        : Array.isArray(chat?.system)
          ? chat.system.map((b) => (typeof b === "string" ? b : b?.text || "")).join("\n\n")
          : ""
      : (chat?.messages || [])
          .filter((m) => m?.role === "system" || m?.role === "developer")
          .map((m) => (typeof m.content === "string" ? m.content : JSON.stringify(m.content || "")))
          .join("\n\n");
    const rawSystemBytes = Buffer.byteLength(rawSystemText, "utf8");
    const filteredSystemBytes = Buffer.byteLength(canonical.system || "", "utf8");
    const rawToolsBytes = Buffer.byteLength(JSON.stringify(chat?.tools || chat?.functions || []), "utf8");
    const roleCounts = {};
    let imagesCount = 0;
    for (const m of canonical.messages) {
      roleCounts[m.role] = (roleCounts[m.role] || 0) + 1;
      if (Array.isArray(m.images)) imagesCount += m.images.length;
    }
    const lastUser = [...canonical.messages].reverse().find((m) => m.role === "user");
    trace.layer1_inbound = {
      endpoint: pathname,
      requestedModel: chat?.model || "",
      resolvedModel: model.value,
      stream,
      exposeThinking,
      sessionHint,
      headersPresent: extractSafeHeaderNames(init.headers, input instanceof Request ? input.headers : undefined),
      rawSystemBytes,
      filteredSystemBytes,
      systemSavedBytes: rawSystemBytes - filteredSystemBytes,
      rawToolsCount: Array.isArray(chat?.tools) ? chat.tools.length : 0,
      filteredToolsCount: canonical.tools.length,
      rawToolsBytes,
      toolNames: canonical.tools.map((t) => t.name),
      toolChoice: canonical.toolChoice,
      messagesCount: canonical.messages.length,
      roleCounts,
      imagesCount,
      estInputTokens,
      lastUserChars: String(lastUser?.text || "").length,
      ...(traceContentEnabled()
        ? { lastUserPreview: String(lastUser?.text || "").slice(0, 300) }
        : {}),
    };
  }

  if (!stream) {
    try {
      const result = await client.chatBridged({
        model,
        canonical,
        signal,
        timeoutMs: timeoutMs(),
        archive: archiveEnabled(),
        trace,
      });
      const hasToolCalls = result.toolCalls.length > 0;
      const estOutputTokens = estimateUsageEnabled() ? estimateOutputTokens(result) : 0;
      if (trace) {
        trace.layer4_outbound = {
          emittedTextChars: (result.text || "").length,
          emittedThoughtChars: exposeThinking ? (result.thought || "").length : 0,
          toolCalls: result.toolCalls.map((tc) => ({
            name: tc.name,
            argsBytes: Buffer.byteLength(tc.argumentsJson || "", "utf8"),
            ...(traceContentEnabled()
              ? { argsPreview: String(tc.argumentsJson || "").slice(0, 200) }
              : {}),
          })),
          finishReason: isAnthropic
            ? anthropicFinish(result.stopReason, hasToolCalls)
            : openAiFinish(result.stopReason, hasToolCalls),
          estOutputTokens,
        };
        flushTraceContext(trace);
      }
      if (isAnthropic) {
        const content = [];
        if (exposeThinking && result.thought) {
          content.push({
            type: "thinking",
            thinking: result.thought,
            signature: thinkingSignature(result.thought),
          });
        }
        if (result.text) content.push({ type: "text", text: result.text });
        for (const tc of result.toolCalls) {
          content.push({
            type: "tool_use",
            id: tc.id,
            name: tc.name,
            input: tc.argumentsObj,
          });
        }
        return jsonResponse({
          id: requestId,
          type: "message",
          role: "assistant",
          model: chat.model || model.id,
          content,
          stop_reason: anthropicFinish(result.stopReason, hasToolCalls),
          stop_sequence: null,
          usage: { input_tokens: estInputTokens, output_tokens: estOutputTokens },
        });
      }
      const message = {
        role: "assistant",
        content: result.text || (hasToolCalls ? null : ""),
      };
      if (exposeThinking && result.thought) {
        message.reasoning_content = result.thought;
      }
      if (hasToolCalls) {
        message.tool_calls = result.toolCalls.map((tc) => ({
          id: tc.id,
          type: "function",
          function: {
            name: tc.name,
            arguments: tc.argumentsJson,
          },
        }));
      }
      return jsonResponse({
        id: requestId,
        object: "chat.completion",
        created: createdAt,
        model: chat.model || model.id,
        choices: [
          {
            index: 0,
            message,
            finish_reason: openAiFinish(result.stopReason, hasToolCalls),
          },
        ],
        usage: {
          prompt_tokens: estInputTokens,
          completion_tokens: estOutputTokens,
          total_tokens: estInputTokens + estOutputTokens,
        },
      });
    } catch (error) {
      const status = classifyErrorStatus(error);
      if (trace) {
        trace.layer4_outbound = { error: error?.message || String(error), httpStatus: status };
        flushTraceContext(trace);
      }
      return errorResponse(status, error.message || String(error), isAnthropic);
    }
  }

  const abortController = new AbortController();
  const forwardAbort = () => abortController.abort();
  if (signal) {
    if (signal.aborted) abortController.abort();
    else signal.addEventListener("abort", forwardAbort, { once: true });
  }
  const encoder = new TextEncoder();
  let closed = false;
  const responseStream = new ReadableStream({
    start: async (controller) => {
      let lastWriteAt = Date.now();
      const safeEnqueue = (str) => {
        if (closed) return;
        try {
          controller.enqueue(encoder.encode(str));
          lastWriteAt = Date.now();
        } catch {
          closed = true;
        }
      };
      const safeClose = () => {
        if (closed) return;
        closed = true;
        try {
          controller.close();
        } catch {
          // Stream may already be closed/cancelled by the client.
        }
      };
      const send = (event, data) => {
        const line = isAnthropic
          ? `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
          : `data: ${JSON.stringify(data)}\n\n`;
        safeEnqueue(line);
      };

      // Periodic SSE keepalive while waiting for Devin Cloud to think or
      // buffer a tool call, preventing client/gateway idle timeouts (499).
      const keepaliveTimer = setInterval(() => {
        if (closed || Date.now() - lastWriteAt < SSE_KEEPALIVE_MS - 500) return;
        if (isAnthropic) {
          send("ping", { type: "ping" });
        } else {
          safeEnqueue(": keepalive\n\n");
        }
      }, SSE_KEEPALIVE_MS);
      keepaliveTimer.unref?.();

      // Anthropic block state tracking (ensures thinking, text & tool_use never overlap)
      let blockIndex = -1;
      let openAnthropicThinking = false;
      let openAnthropicText = false;
      let currentThinkingText = "";
      const closeAnthropicThinking = () => {
        if (!openAnthropicThinking) return;
        openAnthropicThinking = false;
        send("content_block_delta", {
          type: "content_block_delta",
          index: blockIndex,
          delta: {
            type: "signature_delta",
            signature: thinkingSignature(currentThinkingText),
          },
        });
        currentThinkingText = "";
        send("content_block_stop", { type: "content_block_stop", index: blockIndex });
      };
      const closeAnthropicText = () => {
        if (!openAnthropicText) return;
        openAnthropicText = false;
        send("content_block_stop", { type: "content_block_stop", index: blockIndex });
      };

      try {
        if (isAnthropic) {
          send("message_start", {
            type: "message_start",
            message: {
              id: requestId,
              type: "message",
              role: "assistant",
              model: chat.model || model.id,
              content: [],
              stop_reason: null,
              stop_sequence: null,
              usage: { input_tokens: estInputTokens, output_tokens: 0 },
            },
          });
        } else {
          send("", {
            id: requestId,
            object: "chat.completion.chunk",
            created: createdAt,
            model: chat.model || model.id,
            choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
          });
        }

        const result = await client.chatBridged({
          model,
          canonical,
          signal: abortController.signal,
          timeoutMs: timeoutMs(),
          archive: archiveEnabled(),
          trace,
          onThought: exposeThinking
            ? (delta) => {
                if (!delta) return;
                if (isAnthropic) {
                  closeAnthropicText();
                  if (!openAnthropicThinking) {
                    blockIndex += 1;
                    openAnthropicThinking = true;
                    currentThinkingText = "";
                    send("content_block_start", {
                      type: "content_block_start",
                      index: blockIndex,
                      content_block: { type: "thinking", thinking: "" },
                    });
                  }
                  currentThinkingText += delta;
                  send("content_block_delta", {
                    type: "content_block_delta",
                    index: blockIndex,
                    delta: { type: "thinking_delta", thinking: delta },
                  });
                } else {
                  send("", {
                    id: requestId,
                    object: "chat.completion.chunk",
                    created: createdAt,
                    model: chat.model || model.id,
                    choices: [{ index: 0, delta: { reasoning_content: delta }, finish_reason: null }],
                  });
                }
              }
            : null,
          onText: (delta) => {
            if (!delta) return;
            if (isAnthropic) {
              closeAnthropicThinking();
              if (!openAnthropicText) {
                blockIndex += 1;
                openAnthropicText = true;
                send("content_block_start", {
                  type: "content_block_start",
                  index: blockIndex,
                  content_block: { type: "text", text: "" },
                });
              }
              send("content_block_delta", {
                type: "content_block_delta",
                index: blockIndex,
                delta: { type: "text_delta", text: delta },
              });
            } else {
              send("", {
                id: requestId,
                object: "chat.completion.chunk",
                created: createdAt,
                model: chat.model || model.id,
                choices: [{ index: 0, delta: { content: delta }, finish_reason: null }],
              });
            }
          },
          onToolCall: (call) => {
            if (isAnthropic) {
              closeAnthropicThinking();
              closeAnthropicText();
              blockIndex += 1;
              send("content_block_start", {
                type: "content_block_start",
                index: blockIndex,
                content_block: {
                  type: "tool_use",
                  id: call.id,
                  name: call.name,
                  input: {},
                },
              });
              send("content_block_delta", {
                type: "content_block_delta",
                index: blockIndex,
                delta: {
                  type: "input_json_delta",
                  partial_json: call.argumentsJson,
                },
              });
              send("content_block_stop", {
                type: "content_block_stop",
                index: blockIndex,
              });
            } else {
              send("", {
                id: requestId,
                object: "chat.completion.chunk",
                created: createdAt,
                model: chat.model || model.id,
                choices: [
                  {
                    index: 0,
                    delta: {
                      tool_calls: [
                        {
                          index: call.index,
                          id: call.id,
                          type: "function",
                          function: {
                            name: call.name,
                            arguments: call.argumentsJson,
                          },
                        },
                      ],
                    },
                    finish_reason: null,
                  },
                ],
              });
            }
          },
        });

        const hasToolCalls = result.toolCalls.length > 0;
        const estOutputTokens = estimateUsageEnabled() ? estimateOutputTokens(result) : 0;
        if (trace) {
          trace.layer4_outbound = {
            emittedTextChars: (result.text || "").length,
            emittedThoughtChars: exposeThinking ? (result.thought || "").length : 0,
            toolCalls: result.toolCalls.map((tc) => ({
              name: tc.name,
              argsBytes: Buffer.byteLength(tc.argumentsJson || "", "utf8"),
              ...(traceContentEnabled()
                ? { argsPreview: String(tc.argumentsJson || "").slice(0, 200) }
                : {}),
            })),
            finishReason: isAnthropic
              ? anthropicFinish(result.stopReason, hasToolCalls)
              : openAiFinish(result.stopReason, hasToolCalls),
            estOutputTokens,
          };
          flushTraceContext(trace);
        }
        if (isAnthropic) {
          closeAnthropicThinking();
          closeAnthropicText();
          send("message_delta", {
            type: "message_delta",
            delta: {
              stop_reason: anthropicFinish(result.stopReason, hasToolCalls),
              stop_sequence: null,
            },
            usage: { output_tokens: estOutputTokens },
          });
          send("message_stop", { type: "message_stop" });
        } else {
          send("", {
            id: requestId,
            object: "chat.completion.chunk",
            created: createdAt,
            model: chat.model || model.id,
            choices: [
              {
                index: 0,
                delta: {},
                finish_reason: openAiFinish(result.stopReason, hasToolCalls),
              },
            ],
            usage: {
              prompt_tokens: estInputTokens,
              completion_tokens: estOutputTokens,
              total_tokens: estInputTokens + estOutputTokens,
            },
          });
          safeEnqueue("data: [DONE]\n\n");
        }
        safeClose();
      } catch (error) {
        const message = error?.message || String(error);
        const status = classifyErrorStatus(error);
        if (trace) {
          trace.layer4_outbound = { error: message, httpStatus: status };
          flushTraceContext(trace);
        }
        if (!closed) {
          if (isAnthropic) {
            send("error", {
              type: "error",
              error: { type: anthropicErrorType(status), message },
            });
          } else {
            safeEnqueue(
              `data: ${JSON.stringify({ error: { message, type: "devin_cloud_error", code: status } })}\n\n`,
            );
            safeEnqueue("data: [DONE]\n\n");
          }
        }
        safeClose();
      } finally {
        clearInterval(keepaliveTimer);
        signal?.removeEventListener("abort", forwardAbort);
      }
    },
    cancel() {
      closed = true;
      abortController.abort();
    },
  });

  return new Response(responseStream, {
    status: 200,
    headers: {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache",
      connection: "keep-alive",
    },
  });
}

async function resolveClassicModels() {
  try {
    const credential = await resolveCredential();
    const client = getClient(credential);
    const live = await client.listModels();
    if (Array.isArray(live) && live.length > 0) {
      return classicModels(live);
    }
  } catch {
    // Not signed in or offline — return fallback model list cleanly.
  }
  return classicModels(CLOUD_MODELS);
}

async function classicPlugin(_input = {}, _options = {}) {
  return {
    auth: {
      provider: PROVIDER_ID,
      async loader(getAuth) {
        let credential = null;
        try {
          credential = await resolveCredential();
        } catch {
          credential = null;
        }
        if (!credential?.key || !credential?.orgId) {
          try {
            const stored = await getAuth();
            const key =
              stored?.type === "oauth"
                ? stored.access
                : stored?.type === "key"
                  ? stored.key
                  : stored?.key || stored?.access;
            if (key) {
              const file = readDevinPluginAuth();
              credential = {
                key,
                orgId: stored?.metadata?.orgId || file?.metadata?.orgId,
              };
            }
          } catch {
            // Fall through to Magpie's existing Devin sign-in.
          }
        }
        if (!credential?.key || !credential?.orgId) credential = await resolveCredential();
        if (!credential?.key || !credential?.orgId) return {};
        return {
          baseURL: "https://app.devin.ai/api/v1",
          apiKey: credential.key,
          async fetch(input, init = {}) {
            return classicFetch(input, init);
          },
        };
      },
      async usage(getAuth) {
        try {
          const stored = await getAuth?.().catch(() => null);
          let key =
            stored?.type === "oauth"
              ? stored.access
              : stored?.type === "key"
                ? stored.key
                : stored?.key || stored?.access || "";
          if (!key) {
            const cred = await resolveCredential().catch(() => null);
            key = cred?.key || "";
          }
          return await fetchDevinUsage(key);
        } catch (error) {
          return {
            error: error instanceof Error ? error.message : String(error),
            windows: [],
            signIn: "kept",
          };
        }
      },
      methods: [
        {
          type: "oauth",
          label: "Devin (browser)",
          authorize: browserSignIn,
        },
        {
          type: "api",
          label: "Devin Cloud session token (devin-session-token$…)",
          placeholder: "devin-session-token$…",
        },
      ],
    },
    provider: {
      id: PROVIDER_ID,
      async models() {
        return resolveClassicModels();
      },
    },
  };
}

export default {
  id: PROVIDER_ID,

  async setup(ctx) {
    pluginContext = ctx;

    await ctx.integration.transform((editor) => {
      editor.method.update({
        integrationID: PROVIDER_ID,
        method: { id: "browser", type: "oauth", label: "Devin (browser)" },
        async authorize() {
          const auth = await browserSignIn();
          return {
            url: auth.url,
            instructions: auth.instructions,
            mode: "auto",
            callback: auth.callback().then((result) => {
              if (result?.type !== "success") {
                throw new Error(result?.error || "the sign-in failed");
              }
              return v2Credential("browser", result);
            }),
          };
        },
        label: (credential) => credential?.metadata?.email || "Devin Cloud",
      });
      editor.method.update({
        integrationID: PROVIDER_ID,
        method: {
          type: "key",
          label: "Devin session token (devin-session-token$…)",
        },
      });
    });

    await ctx.provider.transform((editor) => {
      editor.add({
        info: {
          id: PROVIDER_ID,
          integrationID: PROVIDER_ID,
          name: "Devin Cloud",
          activation: "auto",
          package: "aisdk:@ai-sdk/openai-compatible@2.0.41",
          settings: { baseURL: "https://app.devin.ai/api" },
        },
        models: modelInfos(),
        sourceConnection: currentConnection,
      });
    });

    await ctx.aisdk.hook(
      "sdk",
      (event) => {
        event.sdk = {
          languageModel: (id) => createCloudLanguageModel(id),
        };
      },
      { providerID: PROVIDER_ID },
    );

    await refreshConnection(ctx);

    if (ctx.event?.subscribe) {
      void (async () => {
        try {
          for await (const event of ctx.event.subscribe()) {
            if (
              event?.type === "credential.switched" &&
              event?.data?.integrationID === PROVIDER_ID
            ) {
              invalidateClient();
              await refreshConnection(ctx);
            }
          }
        } catch {
          // The event stream is optional.
        }
      })();
    }
  },

  async server(input, options) {
    return classicPlugin(input, options);
  },
};
