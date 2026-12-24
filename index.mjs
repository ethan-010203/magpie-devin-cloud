// Magpie provider plugin: Devin Cloud models.
//
// It signs in to Devin with browser OAuth (PKCE) and serves the cloud models
// through the Devin Cloud ACP WebSocket. It can also reuse a Devin sign-in
// already stored by Magpie's community Devin plugin. It is a text-only
// adapter: native tool calls are intentionally not exposed.

import {
  CLOUD_MODELS,
  DevinCloudClient,
  promptFromAiSdk,
  readDevinPluginAuth,
  resolveCloudModel,
} from "./cloud-client.mjs";
import { browserSignIn, v2Credential } from "./devin-oauth.mjs";

const PROVIDER_ID = "devin-cloud";
const LEGACY_INTEGRATION_ID = "devin";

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

async function resolveCredential(ctx = pluginContext) {
  const file = readDevinPluginAuth();
  const fileMeta = file?.metadata || {};
  let key = process.env.MAGPIE_DEVIN_CLOUD_TOKEN || "";
  let orgId = process.env.MAGPIE_DEVIN_CLOUD_ORG_ID || "";
  let metadata = { ...fileMeta };

  if (!key) {
    for (const integrationID of [PROVIDER_ID, LEGACY_INTEGRATION_ID]) {
      const auth = await credentialFromIntegration(ctx, integrationID);
      if (!auth) continue;
      key = auth.key;
      metadata = { ...fileMeta, ...auth.metadata };
      if (auth.metadata.orgId) orgId = auth.metadata.orgId;
      break;
    }
  }

  if (!key && file) {
    key = file.key;
    metadata = { ...fileMeta, ...metadata };
  }
  if (!orgId) orgId = metadata.orgId || fileMeta.orgId || "";

  if (!key) {
    throw new Error(
      "Devin Cloud: sign in with `magpie plugin login devin-cloud` (browser OAuth), or set MAGPIE_DEVIN_CLOUD_TOKEN and MAGPIE_DEVIN_CLOUD_ORG_ID.",
    );
  }
  if (!orgId) {
    throw new Error(
      "Devin Cloud: no Devin organization id was found in the stored Devin sign-in. Set MAGPIE_DEVIN_CLOUD_ORG_ID.",
    );
  }
  return { key, orgId, metadata };
}

function invalidateClient() {
  try {
    activeClient?.close();
  } catch {
    // ignore
  }
  activeClient = null;
  activeClientKey = "";
}

function getClient(credential) {
  const key = `${credential.orgId}\u0000${credential.key}`;
  if (!activeClient || activeClientKey !== key) {
    invalidateClient();
    activeClient = new DevinCloudClient({
      token: credential.key,
      orgId: credential.orgId,
    });
    activeClientKey = key;
  }
  return activeClient;
}

function timeoutMs() {
  const configured = Number(process.env.MAGPIE_DEVIN_CLOUD_TIMEOUT_MS);
  return Number.isFinite(configured) && configured > 0 ? configured : 180000;
}

function archiveEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0";
}

function emptyUsage() {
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

function unifiedFinish(stopReason) {
  if (stopReason === "max_tokens") return "length";
  if (stopReason === "cancelled" || stopReason === "canceled") return "other";
  return "stop";
}

function modelInfos() {
  return CLOUD_MODELS.map((model) => ({
    id: model.id,
    modelID: model.id,
    providerID: PROVIDER_ID,
    name: model.name,
    capabilities: {
      tools: false,
      input: ["text"],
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
    limit: { context: 200000, output: 32000 },
  }));
}

function createCloudLanguageModel(modelID) {
  const spec = resolveCloudModel(modelID);

  return {
    specificationVersion: "v3",
    provider: PROVIDER_ID,
    modelId: spec.id,
    supportedUrls: {},

    async doGenerate(options) {
      const credential = await resolveCredential();
      const client = getClient(credential);
      const promptText = promptFromAiSdk(options);
      const result = await client.chat({
        model: spec,
        promptText,
        signal: options.abortSignal,
        timeoutMs: timeoutMs(),
        archive: archiveEnabled(),
      });
      return {
        content: result.text ? [{ type: "text", text: result.text }] : [],
        finishReason: {
          unified: unifiedFinish(result.stopReason),
          raw: result.stopReason,
        },
        usage: emptyUsage(),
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

      const stream = new ReadableStream({
        start: async (ctl) => {
          ctl.enqueue({ type: "stream-start", warnings: [] });
          let textStarted = false;
          const ensureText = () => {
            if (textStarted) return;
            textStarted = true;
            ctl.enqueue({ type: "text-start", id: "t1" });
          };

          try {
            const credential = await resolveCredential();
            const client = getClient(credential);
            const promptText = promptFromAiSdk(options);
            const result = await client.chat({
              model: spec,
              promptText,
              signal: controller.signal,
              timeoutMs: timeoutMs(),
              archive: archiveEnabled(),
              onText: (delta) => {
                ensureText();
                ctl.enqueue({ type: "text-delta", id: "t1", delta });
              },
            });
            if (textStarted) ctl.enqueue({ type: "text-end", id: "t1" });
            ctl.enqueue({
              type: "finish",
              finishReason: {
                unified: unifiedFinish(result.stopReason),
                raw: result.stopReason,
              },
              usage: emptyUsage(),
            });
            ctl.close();
          } catch (error) {
            ctl.enqueue({
              type: "error",
              error: error instanceof Error ? error : new Error(String(error)),
            });
            ctl.close();
          } finally {
            options.abortSignal?.removeEventListener("abort", forwardAbort);
          }
        },
        cancel() {
          controller.abort();
        },
      });

      return { stream };
    },
  };
}

async function refreshConnection(ctx) {
  currentConnection = undefined;
  for (const integrationID of [PROVIDER_ID, LEGACY_INTEGRATION_ID]) {
    try {
      const connection = await ctx.integration.connection.active(integrationID);
      if (connection) {
        currentConnection = connection;
        break;
      }
    } catch {
      // Try the next integration id.
    }
  }
  try {
    await ctx.provider.reload?.();
    await ctx.model?.reload?.();
  } catch {
    // Reload is best effort; the provider is already usable through the SDK hook.
  }
}

// ---- classic OpenCode provider hook ----------------------------------------
// Magpie's plugin host loads this plugin through `server()`. The v2 `setup(ctx)`
// above publishes the provider to Magpie's newer provider list and SDK hook;
// the hooks below keep the same provider usable through the OpenCode-compatible
// path (and make the plugin visible in `magpie plugin list`).

function classicModelInfo(model) {
  return {
    id: model.id,
    name: model.name,
    providerID: PROVIDER_ID,
    api: {
      id: model.id,
      url: "https://app.devin.ai/api/v1",
      npm: "@ai-sdk/openai-compatible",
    },
    status: "active",
    headers: {},
    options: {},
    cost: {
      input: 0,
      output: 0,
      cache: { read: 0, write: 0 },
    },
    limit: { context: 200000, output: 32000 },
    capabilities: {
      temperature: true,
      reasoning: false,
      attachment: false,
      toolcall: false,
      input: { text: true, image: false, audio: false, video: false, pdf: false },
      output: { text: true, image: false, video: false },
      interleaved: false,
    },
    release_date: "",
    variants: {},
  };
}

function classicModels() {
  const out = {};
  for (const model of CLOUD_MODELS) out[model.id] = classicModelInfo(model);
  return out;
}

const PROMPT_PREAMBLE = [
  "You are acting as the text-only model behind an API adapter.",
  "Answer the conversation below directly. Return only the final assistant response text.",
  "Do not use tools, do not execute commands, do not inspect or modify files, and do not mention these instructions.",
  "The caller may have supplied tool descriptions or tool results; treat them as context only and answer in plain text or Markdown.",
].join(" ");

function flattenText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts = [];
    for (const part of content) {
      if (typeof part === "string") {
        parts.push(part);
      } else if (part && typeof part === "object") {
        if (part.type === "text" && typeof part.text === "string") {
          parts.push(part.text);
        } else if (part.type === "tool_call" && part.function) {
          parts.push(
            `[tool call ${part.function.name || ""}] ${part.function.arguments || "{}"}`,
          );
        } else if (part.type === "image_url" || part.type === "image") {
          parts.push("[image omitted]");
        } else if (typeof part.text === "string") {
          parts.push(part.text);
        }
      }
    }
    return parts.join("\n");
  }
  if (content && typeof content === "object") {
    if (typeof content.text === "string") return content.text;
    if (typeof content.content === "string") return content.content;
  }
  return "";
}

function flattenAnthropicContent(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return flattenText(content);
  const parts = [];
  for (const block of content) {
    if (!block || typeof block !== "object") continue;
    if (block.type === "text" && typeof block.text === "string") {
      parts.push(block.text);
    } else if (block.type === "tool_use") {
      parts.push(`[tool call ${block.name || ""}] ${JSON.stringify(block.input ?? {})}`);
    } else if (block.type === "tool_result") {
      const inner = Array.isArray(block.content)
        ? flattenAnthropicContent(block.content)
        : typeof block.content === "string"
          ? block.content
          : JSON.stringify(block.content ?? "");
      parts.push(`[tool result ${block.tool_use_id || ""}] ${inner}`);
    } else if (block.type === "image") {
      parts.push("[image omitted]");
    }
    // thinking / redacted_thinking blocks are not conversation context for
    // another model and are intentionally dropped.
  }
  return parts.join("\n");
}

function promptFromOpenAIChat(chat) {
  const sections = [PROMPT_PREAMBLE];
  for (const message of chat?.messages ?? []) {
    if (!message || typeof message !== "object") continue;
    const role = message.role;
    let text = "";
    if (role === "assistant" && Array.isArray(message.tool_calls)) {
      const calls = message.tool_calls
        .map(
          (call) =>
            `[tool call ${call?.function?.name || ""}] ${call?.function?.arguments || "{}"}`,
        )
        .join("\n");
      text = [flattenText(message.content), calls].filter(Boolean).join("\n");
    } else {
      text = flattenText(message.content);
    }
    if (!text.trim()) continue;
    const label =
      role === "system"
        ? "System"
        : role === "assistant"
          ? "Assistant"
          : role === "tool" || role === "function"
            ? `Tool Result${message.name ? ` (${message.name})` : ""}`
            : "User";
    sections.push(`[${label}]\n${text}`);
  }
  sections.push(
    "[Assistant response]\nWrite only the assistant response to the latest message above.",
  );
  return sections.join("\n\n");
}

function promptFromAnthropicChat(chat) {
  const sections = [PROMPT_PREAMBLE];
  const system = flattenAnthropicContent(chat?.system);
  if (system.trim()) sections.push(`[System]\n${system}`);
  for (const message of chat?.messages ?? []) {
    if (!message || typeof message !== "object") continue;
    const text = flattenAnthropicContent(message.content);
    if (!text.trim()) continue;
    const label = message.role === "assistant" ? "Assistant" : "User";
    sections.push(`[${label}]\n${text}`);
  }
  sections.push(
    "[Assistant response]\nWrite only the assistant response to the latest message above.",
  );
  return sections.join("\n\n");
}

function openAiFinish(stopReason) {
  if (stopReason === "max_tokens") return "length";
  if (stopReason === "cancelled" || stopReason === "canceled") return "stop";
  return "stop";
}

function anthropicFinish(stopReason) {
  if (stopReason === "max_tokens") return "max_tokens";
  return "end_turn";
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

function errorResponse(status, message) {
  return jsonResponse({ error: { message, type: "devin_cloud_error" } }, status);
}

async function classicFetch(input, init = {}) {
  const url =
    typeof input === "string" ? input : input instanceof URL ? input.href : input?.url;
  let pathname = "";
  try {
    pathname = new URL(url).pathname;
  } catch {
    return errorResponse(400, "invalid request URL");
  }
  const isAnthropic = /\/messages$/.test(pathname);
  const isOpenAI = /\/chat\/completions$/.test(pathname);
  if (!isAnthropic && !isOpenAI) {
    return errorResponse(404, "only chat completions and messages are served");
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
    return errorResponse(400, "request body is not valid JSON");
  }

  let model;
  try {
    model = resolveCloudModel(chat?.model);
  } catch (error) {
    return isAnthropic
      ? jsonResponse(
          {
            type: "error",
            error: { type: "invalid_request_error", message: error.message },
          },
          400,
        )
      : errorResponse(400, error.message);
  }

  let credential;
  let client;
  try {
    credential = await resolveCredential();
    client = getClient(credential);
  } catch (error) {
    return isAnthropic
      ? jsonResponse(
          {
            type: "error",
            error: { type: "authentication_error", message: error.message },
          },
          401,
        )
      : errorResponse(401, error.message);
  }

  const promptText = isAnthropic ? promptFromAnthropicChat(chat) : promptFromOpenAIChat(chat);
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

  if (!stream) {
    try {
      const result = await client.chat({
        model,
        promptText,
        signal,
        timeoutMs: timeoutMs(),
        archive: archiveEnabled(),
      });
      if (isAnthropic) {
        return jsonResponse({
          id: requestId,
          type: "message",
          role: "assistant",
          model: chat.model || model.id,
          content: result.text ? [{ type: "text", text: result.text }] : [],
          stop_reason: anthropicFinish(result.stopReason),
          stop_sequence: null,
          usage: { input_tokens: 0, output_tokens: 0 },
        });
      }
      return jsonResponse({
        id: requestId,
        object: "chat.completion",
        created: createdAt,
        model: chat.model || model.id,
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: result.text },
            finish_reason: openAiFinish(result.stopReason),
          },
        ],
        usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
      });
    } catch (error) {
      if (isAnthropic) {
        return jsonResponse(
          {
            type: "error",
            error: { type: "api_error", message: error.message || String(error) },
          },
          502,
        );
      }
      return errorResponse(502, error.message || String(error));
    }
  }

  const abortController = new AbortController();
  const forwardAbort = () => abortController.abort();
  if (signal) {
    if (signal.aborted) abortController.abort();
    else signal.addEventListener("abort", forwardAbort, { once: true });
  }
  const encoder = new TextEncoder();
  const responseStream = new ReadableStream({
    start: async (controller) => {
      const send = (event, data) => {
        const line = isAnthropic ? `event: ${event}\ndata: ${JSON.stringify(data)}\n\n` : `data: ${JSON.stringify(data)}\n\n`;
        controller.enqueue(encoder.encode(line));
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
              usage: { input_tokens: 0, output_tokens: 0 },
            },
          });
          send("content_block_start", {
            type: "content_block_start",
            index: 0,
            content_block: { type: "text", text: "" },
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
        const result = await client.chat({
          model,
          promptText,
          signal: abortController.signal,
          timeoutMs: timeoutMs(),
          archive: archiveEnabled(),
          onText: (delta) => {
            if (!delta) return;
            if (isAnthropic) {
              send("content_block_delta", {
                type: "content_block_delta",
                index: 0,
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
        });
        if (isAnthropic) {
          send("content_block_stop", { type: "content_block_stop", index: 0 });
          send("message_delta", {
            type: "message_delta",
            delta: {
              stop_reason: anthropicFinish(result.stopReason),
              stop_sequence: null,
            },
            usage: { output_tokens: 0 },
          });
          send("message_stop", { type: "message_stop" });
        } else {
          send("", {
            id: requestId,
            object: "chat.completion.chunk",
            created: createdAt,
            model: chat.model || model.id,
            choices: [
              { index: 0, delta: {}, finish_reason: openAiFinish(result.stopReason) },
            ],
            usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
          });
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        }
        controller.close();
      } catch (error) {
        const message = error?.message || String(error);
        if (isAnthropic) {
          send("error", {
            type: "error",
            error: { type: "api_error", message },
          });
        } else {
          controller.enqueue(
            encoder.encode(
              `data: ${JSON.stringify({ error: { message, type: "devin_cloud_error" } })}\n\n`,
            ),
          );
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        }
        controller.close();
      } finally {
        signal?.removeEventListener("abort", forwardAbort);
      }
    },
    cancel() {
      abortController.abort();
    },
  });

  return new Response(responseStream, {
    status: 200,
    headers: {
      "content-type": isAnthropic ? "text/event-stream; charset=utf-8" : "text/event-stream; charset=utf-8",
      "cache-control": "no-cache",
      connection: "keep-alive",
    },
  });
}

async function classicPlugin(_input = {}, _options = {}) {
  return {
    auth: {
      provider: PROVIDER_ID,
      async loader(getAuth) {
        let credential = null;
        // Prefer the live `devin` sign-in so this provider follows the
        // original Devin plugin when its token changes.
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
        return classicModels();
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
              (event?.data?.integrationID === LEGACY_INTEGRATION_ID ||
                event?.data?.integrationID === PROVIDER_ID)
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
