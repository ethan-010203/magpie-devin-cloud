// Devin Cloud ACP WebSocket client.
//
// The Devin desktop app talks to Devin Cloud through an Agent Client Protocol
// (ACP) WebSocket at wss://app.devin.ai/api/acp/live. This module turns one
// cloud session turn into a text response for a language-model adapter.
// It has no dependencies beyond WebSocket and node: built-ins.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export const ACP_URL =
  process.env.MAGPIE_DEVIN_CLOUD_URL || "wss://app.devin.ai/api/acp/live";
export const MODEL_CONFIG_ID = "devin_version";

// The fresh-session `devin_version` picker returns these options. A value is
// the server's config value; `id` is the friendlier Magpie model id.
export const CLOUD_MODELS = Object.freeze([
  // Capability modes (能力)
  { id: "fusion", value: "devin-auto", name: "Fusion" },
  { id: "ultra", value: "devin-ultra", name: "Ultra" },
  { id: "ultra-fast", value: "devin-fast-ultra", name: "Ultra Fast" },
  { id: "normal", value: "devin-2-5", name: "Normal" },
  { id: "fast", value: "devin-fast-opus", name: "Fast" },
  { id: "lite", value: "devin_lite", name: "Lite" },

  // SWE-2.1 preview
  { id: "swe-2.1-low", value: "devin-swe21-low", name: "SWE-2.1 Low" },
  { id: "swe-2.1-medium", value: "devin-swe21-medium", name: "SWE-2.1 Medium" },
  { id: "swe-2.1-high", value: "devin-swe21-high", name: "SWE-2.1 High" },
  { id: "swe-2.1-xhigh", value: "devin-swe21-xhigh", name: "SWE-2.1 XHigh" },
  { id: "swe-2.1-max", value: "devin-swe21-max", name: "SWE-2.1 Max" },
  {
    id: "swe-2.1-lightning-low",
    value: "devin-swe21-lightning-low",
    name: "SWE-2.1 Low (Ultrafast)",
  },
  {
    id: "swe-2.1-lightning-medium",
    value: "devin-swe21-lightning-medium",
    name: "SWE-2.1 Medium (Ultrafast)",
  },
  {
    id: "swe-2.1-lightning-high",
    value: "devin-swe21-lightning-high",
    name: "SWE-2.1 High (Ultrafast)",
  },
  {
    id: "swe-2.1-lightning-xhigh",
    value: "devin-swe21-lightning-xhigh",
    name: "SWE-2.1 XHigh (Ultrafast)",
  },
  {
    id: "swe-2.1-lightning-max",
    value: "devin-swe21-lightning-max",
    name: "SWE-2.1 Max (Ultrafast)",
  },

  // Preview frontier models
  { id: "claude-opus-5.6", value: "devin-opus-5-6", name: "Claude Opus 5.6" },
  {
    id: "claude-opus-5.6-fast",
    value: "devin-opus-5-6-fast",
    name: "Claude Opus 5.6 Fast",
  },
  {
    id: "gpt-6.3-astra",
    value: "devin-gpt-6-3-astra",
    name: "GPT-6.3 Astra",
  },
  {
    id: "gpt-6.3-astra-persistent",
    value: "devin-persistent-gpt-6-3-astra",
    name: "GPT-6.3 Astra Persistent",
  },
  { id: "gemini-4-neon", value: "devin-gemini-4-neon", name: "Gemini 4 Neon" },
]);

function normalizeModelKey(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/^devin-cloud\//, "")
    .replace(/[^a-z0-9]/g, "");
}

const MODEL_ALIASES = new Map();
for (const model of CLOUD_MODELS) {
  for (const key of [model.id, model.value, model.name]) {
    MODEL_ALIASES.set(normalizeModelKey(key), model);
  }
}

export function resolveCloudModel(modelId) {
  const key = normalizeModelKey(modelId);
  let model = MODEL_ALIASES.get(key);
  if (!model) {
    // Magpie may append a reasoning-effort suffix to a model id. This adapter
    // is text-only and does not dispatch an effort variant, so resolve back to
    // the base cloud model when such a suffix is present.
    for (const suffix of ["minimal", "low", "medium", "high", "xhigh", "max", "ultra"]) {
      if (!key.endsWith(suffix)) continue;
      const base = key.slice(0, -suffix.length);
      if (base && MODEL_ALIASES.has(base)) {
        model = MODEL_ALIASES.get(base);
        break;
      }
    }
  }
  if (!model) {
    throw new Error(
      `Devin Cloud model "${modelId}" is not one of: ${CLOUD_MODELS.map((m) => m.id).join(", ")}`,
    );
  }
  return model;
}

// Reads a Devin sign-in stored by Magpie (this plugin's `devin-cloud`
// credential first, then the community Devin plugin's `devin` credential).
// This is a fallback for when the Magpie integration API is not available
// (for example when testing this module outside Magpie).
export function readDevinPluginAuth() {
  const candidates = [];
  if (process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE) {
    candidates.push(process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE);
  }
  if (process.env.MAGPIE_CONFIG_DIR) {
    candidates.push(path.join(process.env.MAGPIE_CONFIG_DIR, "plugin-auth.json"));
  }
  candidates.push(path.join(os.homedir(), ".config", "magpie", "plugin-auth.json"));

  for (const file of candidates) {
    try {
      const data = JSON.parse(fs.readFileSync(file, "utf8"));
      for (const provider of ["devin-cloud", "devin"]) {
        const entry = data?.[provider];
        const entries = Array.isArray(entry) ? entry : entry ? [entry] : [];
        for (const item of entries) {
          const key =
            typeof item === "string" ? item : item?.key || item?.access || item?.token;
          if (typeof key === "string" && key.trim()) {
            return {
              key,
              metadata: { ...(item?.metadata || {}) },
              file,
              provider,
            };
          }
        }
      }
    } catch {
      // Try the next candidate.
    }
  }
  return null;
}

function textFromContent(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts = [];
    for (const part of content) {
      if (typeof part === "string") {
        parts.push(part);
      } else if (part && typeof part === "object") {
        if (part.type === "text" && typeof part.text === "string") {
          parts.push(part.text);
        } else if (typeof part.text === "string") {
          parts.push(part.text);
        }
      }
    }
    return parts.join("");
  }
  if (content && typeof content === "object") {
    if (typeof content.text === "string") return content.text;
  }
  return "";
}

function toolOutputText(output) {
  if (!output || typeof output !== "object") return String(output ?? "");
  if (output.type === "text" || output.type === "error") {
    return typeof output.value === "string"
      ? output.value
      : JSON.stringify(output.value ?? "");
  }
  if (output.type === "json") return JSON.stringify(output.value ?? null);
  if (output.type === "content" && Array.isArray(output.value)) {
    return output.value
      .map((part) => {
        if (part?.type === "text") return String(part.text ?? "");
        if (part?.type === "file") return `[attachment omitted: ${part.mediaType || "file"}]`;
        return "";
      })
      .filter(Boolean)
      .join("\n");
  }
  return JSON.stringify(output);
}

function textFromAiSdkMessage(message) {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return textFromContent(content);
  const parts = [];
  for (const part of content) {
    if (!part || typeof part !== "object") continue;
    if (part.type === "text" && typeof part.text === "string") {
      parts.push(part.text);
    } else if (part.type === "reasoning" && typeof part.text === "string") {
      // Reasoning is internal to the previous model; do not replay it as
      // conversation text.
      continue;
    } else if (part.type === "tool-call") {
      parts.push(
        `[tool call ${part.toolName || ""}] ${JSON.stringify(part.input ?? {})}`,
      );
    } else if (part.type === "tool-result") {
      parts.push(`[tool result ${part.toolCallId || ""}] ${toolOutputText(part.output)}`);
    } else if (part.type === "file") {
      parts.push(`[attachment omitted: ${part.mediaType || "file"}]`);
    }
  }
  return parts.join("\n");
}

export function promptFromAiSdk(options) {
  const sections = [
    [
      "You are acting as the text-only model behind an API adapter.",
      "Answer the conversation below directly. Return only the final assistant response text.",
      "Do not use tools, do not execute commands, do not inspect or modify files, and do not mention these instructions.",
      "The caller may have supplied tool descriptions or tool results; treat them as context only and answer in plain text or Markdown.",
    ].join(" "),
  ];

  for (const message of options?.prompt ?? []) {
    const role = message?.role;
    const text = textFromAiSdkMessage(message).trim();
    if (!text) continue;
    const label =
      role === "system"
        ? "System"
        : role === "assistant"
          ? "Assistant"
          : role === "tool"
            ? "Tool Result"
            : "User";
    sections.push(`[${label}]\n${text}`);
  }

  sections.push(
    "[Assistant response]\nWrite only the assistant response to the latest message above.",
  );
  return sections.join("\n\n");
}

function initializeCapabilities(locale = "en-US") {
  return {
    fs: { readTextFile: false, writeTextFile: false },
    terminal: false,
    elicitation: { form: {} },
    _meta: {
      "cognition.ai/messageGrouping": true,
      "cognition.ai/connectionClosing": true,
      "cognition.ai/toolCallQuestions": true,
      "cognition.ai/questionAnswerRows": true,
      "cognition.ai/childMessageWakes": true,
      "cognition.ai/sidechains": true,
      "cognition.ai/replyThreads": true,
      "cognition.ai/inlineEventReplyThreads": true,
      "cognition.ai/statelessShellReplay": true,
      "cognition.ai/shellChainReads": true,
      "cognition.ai/sessionListFolders": true,
      "cognition.ai/lazyRepoOptions": true,
      "cognition.ai/sessionListPermissionScopes": true,
      "cognition.ai/replayBatch": true,
      "cognition.ai/wholeUserMessages": true,
      "cognition.ai/locale": locale,
    },
  };
}

function rpcError(method, error) {
  const err = new Error(
    `Devin Cloud ${method}: ${error?.message || JSON.stringify(error || {}).slice(0, 500)}`,
  );
  if (error && typeof error === "object") {
    err.code = error.code;
    err.data = error.data;
  }
  return err;
}

function isOpen(ws) {
  return Boolean(ws && ws.readyState === 1);
}

export class DevinCloudClient {
  constructor({ token, orgId, url = ACP_URL, logger = console } = {}) {
    if (!token || !orgId) {
      throw new Error("Devin Cloud needs both a Devin session token and an org id");
    }
    this.token = token;
    this.orgId = orgId;
    this.url = url;
    this.logger = logger;
    this.ws = null;
    this.initialized = false;
    this._connecting = null;
    this.seq = 0;
    this.pending = new Map();
    this.turns = new Map();
    this.closedByUser = false;
  }

  close() {
    this.closedByUser = true;
    this.initialized = false;
    try {
      this.ws?.close();
    } catch {
      // ignore
    }
    this.ws = null;
  }

  async connect() {
    if (isOpen(this.ws) && this.initialized) return;
    if (this._connecting) return this._connecting;
    this._connecting = (async () => {
      await this._openSocket();
      const caps = initializeCapabilities();
      const info = { name: "devin-webapp", version: "1.0.0-magpie" };
      const result = await this._rpc(
        "initialize",
        {
          protocolVersion: 2,
          clientCapabilities: caps,
          capabilities: caps,
          clientInfo: info,
          info,
        },
        20000,
      );
      this.initialized = true;
      return result;
    })().finally(() => {
      this._connecting = null;
    });
    return this._connecting;
  }

  async _openSocket() {
    if (typeof WebSocket !== "function") {
      throw new Error("This runtime has no global WebSocket");
    }
    this.initialized = false;
    this.closedByUser = false;
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
    }
    const url =
      this.url +
      `?token=${encodeURIComponent(this.token)}&org_id=${encodeURIComponent(this.orgId)}`;
    const ws = new WebSocket(url);
    this.ws = ws;

    ws.addEventListener("message", (event) => this._onMessage(event));
    ws.addEventListener("close", (event) => this._onClose(ws, event));
    ws.addEventListener("error", () => {
      // The close handler rejects pending RPCs and turns.
    });

    await new Promise((resolve, reject) => {
      let settled = false;
      const onOpen = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
      const onError = () => {
        if (settled) return;
        settled = true;
        reject(new Error("Devin Cloud WebSocket connection failed"));
      };
      const onClose = (event) => {
        if (settled) return;
        settled = true;
        reject(
          new Error(
            `Devin Cloud WebSocket closed before opening (code ${event?.code ?? "?"})`,
          ),
        );
      };
      ws.addEventListener("open", onOpen, { once: true });
      ws.addEventListener("error", onError, { once: true });
      ws.addEventListener("close", onClose, { once: true });
    });
  }

  _onClose(ws, event) {
    if (this.ws !== ws) return;
    this.ws = null;
    this.initialized = false;
    if (this.closedByUser) return;
    const error = new Error(
      `Devin Cloud WebSocket closed (code ${event?.code ?? "?"}${event?.reason ? `: ${event.reason}` : ""})`,
    );
    for (const [, pending] of this.pending) pending.reject(error);
    this.pending.clear();
    for (const turn of [...this.turns.values()]) turn.fail(error);
    this.turns.clear();
  }

  _onMessage(event) {
    let message;
    try {
      message = JSON.parse(typeof event.data === "string" ? event.data : String(event.data));
    } catch {
      return;
    }

    if (message.id !== undefined && this.pending.has(message.id) && message.method === undefined) {
      const pending = this.pending.get(message.id);
      this.pending.delete(message.id);
      pending.resolveMessage(message);
      return;
    }

    if (message.method === "session/update") {
      const params = message.params || {};
      const turn = this.turns.get(params.sessionId);
      if (turn) turn.handle(params.update || {});
      return;
    }

    if (message.method !== undefined && message.id !== undefined) {
      this._handleServerRequest(message);
    }
  }

  _handleServerRequest(message) {
    if (!isOpen(this.ws)) return;
    if (message.method === "session/request_permission") {
      // This adapter is for text generation and deliberately never grants
      // cloud-side tool permissions.
      this.ws.send(
        JSON.stringify({
          jsonrpc: "2.0",
          id: message.id,
          result: { outcome: { outcome: "cancelled" } },
        }),
      );
      return;
    }
    this.ws.send(
      JSON.stringify({
        jsonrpc: "2.0",
        id: message.id,
        error: { code: -32601, message: `not supported: ${message.method}` },
      }),
    );
  }

  _rpc(method, params, timeoutMs = 30000) {
    return new Promise((resolve, reject) => {
      if (!isOpen(this.ws)) {
        reject(new Error("Devin Cloud WebSocket is not connected"));
        return;
      }
      const id = ++this.seq;
      const timer = setTimeout(() => {
        if (this.pending.delete(id)) {
          reject(new Error(`Devin Cloud RPC timeout: ${method}`));
        }
      }, timeoutMs);
      this.pending.set(id, {
        resolveMessage: (message) => {
          clearTimeout(timer);
          if (message.error !== undefined) reject(rpcError(method, message.error));
          else resolve(message.result);
        },
        reject: (error) => {
          clearTimeout(timer);
          reject(error);
        },
      });
      this.ws.send(JSON.stringify({ jsonrpc: "2.0", id, method, params }));
    });
  }

  cancelSession(sessionId) {
    return this._rpc("session/cancel", { sessionId }, 5000).catch(() => undefined);
  }

  archiveSession(sessionId) {
    return this._rpc(
      "_cognition.ai/sessions/bulkArchive",
      { session_ids: [sessionId], archive: true },
      10000,
    );
  }

  async createSession(timeoutMs = 60000) {
    const created = await this._rpc(
      "session/new",
      { cwd: "", mcpServers: [] },
      timeoutMs,
    );
    if (!created?.sessionId) {
      throw new Error("Devin Cloud session/new returned no sessionId");
    }
    return created;
  }

  async setSessionModel(sessionId, configOptions, model) {
    const option = (configOptions || []).find((o) => o.configId === MODEL_CONFIG_ID);
    if (!option) {
      const ids = (configOptions || []).map((o) => o.configId || o.name).join(", ");
      throw new Error(`Devin Cloud did not return the ${MODEL_CONFIG_ID} option (got: ${ids || "none"})`);
    }
    const available = (option.options || []).map((o) => o.value);
    if (!available.includes(model.value)) {
      throw new Error(
        `Devin Cloud model ${model.name} (${model.value}) is not offered by this session. ` +
          `Available values: ${available.join(", ")}`,
      );
    }
    const result = await this._rpc(
      "session/set_config_option",
      { sessionId, configId: MODEL_CONFIG_ID, value: model.value },
      20000,
    );
    const applied = (result?.configOptions || []).find(
      (o) => o.configId === MODEL_CONFIG_ID,
    );
    if (applied?.currentValue && applied.currentValue !== model.value) {
      throw new Error(
        `Devin Cloud did not apply ${model.value} (current value: ${applied.currentValue})`,
      );
    }
  }

  /**
   * Run one cloud turn with a fresh session and a text-only prompt.
   * Returns { text, stopReason, sessionId }.
   */
  async chat({
    model,
    promptText,
    onText,
    signal,
    timeoutMs = Number(process.env.MAGPIE_DEVIN_CLOUD_TIMEOUT_MS) || 180000,
    archive = process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0",
  } = {}) {
    const spec = typeof model === "string" ? resolveCloudModel(model) : model;
    await this.connect();

    const created = await this.createSession();
    const sessionId = created.sessionId;

    try {
      await this.setSessionModel(sessionId, created.configOptions, spec);
    } catch (error) {
      if (archive) void this.archiveSession(sessionId).catch(() => undefined);
      throw error;
    }

    return await new Promise((resolve, reject) => {
      let settled = false;
      let started = false;
      let gotMessage = false;
      let allText = "";
      let lastMessageId = null;
      const messages = new Map();

      const cleanup = () => {
        clearTimeout(timer);
        if (signal) signal.removeEventListener("abort", onAbort);
        this.turns.delete(sessionId);
      };

      const finish = (stopReason) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (archive && !this.closedByUser) {
          void this.archiveSession(sessionId).catch(() => undefined);
        }
        resolve({
          text: allText,
          stopReason: typeof stopReason === "string" && stopReason ? stopReason : "end_turn",
          sessionId,
        });
      };

      const fail = (error) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(error instanceof Error ? error : new Error(String(error)));
      };

      const emitDelta = (messageId, delta) => {
        if (!delta) return;
        if (lastMessageId !== null && lastMessageId !== messageId && allText && !allText.endsWith("\n")) {
          allText += "\n";
          try {
            onText?.("\n");
          } catch {
            // A consumer error must not break the protocol loop.
          }
        }
        lastMessageId = messageId;
        allText += delta;
        try {
          onText?.(delta);
        } catch {
          // ignore consumer callback errors
        }
      };

      const handleAgentUpdate = (update, isChunk) => {
        gotMessage = true;
        started = true;
        const messageId = update.messageId || "assistant";
        let state = messages.get(messageId);
        if (!state) {
          state = { emitted: "" };
          messages.set(messageId, state);
        }
        const piece = textFromContent(update.content);
        if (!piece) return;
        if (isChunk) {
          state.emitted += piece;
          emitDelta(messageId, piece);
          return;
        }
        let delta = "";
        if (piece.startsWith(state.emitted)) delta = piece.slice(state.emitted.length);
        else if (!state.emitted) delta = piece;
        if (delta) {
          state.emitted = piece;
          emitDelta(messageId, delta);
        }
      };

      const timer = setTimeout(() => {
        void this.cancelSession(sessionId).catch(() => undefined);
        fail(new Error(`Devin Cloud turn timed out after ${timeoutMs} ms`));
      }, timeoutMs);

      const onAbort = () => {
        void this.cancelSession(sessionId).catch(() => undefined);
        fail(new Error("Devin Cloud request aborted"));
      };

      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
      }

      this.turns.set(sessionId, {
        handle: (update) => {
          const kind = update?.sessionUpdate;
          if (kind === "state_update") {
            if (update.state === "idle") {
              // A resumed session can replay an old idle state before the new
              // prompt starts. Only accept idle after this turn has started.
              if (started || gotMessage) finish(update.stopReason);
              return;
            }
            started = true;
            return;
          }
          if (kind === "user_message_chunk" || kind === "user_message") {
            started = true;
            return;
          }
          if (kind === "agent_message_chunk") {
            handleAgentUpdate(update, true);
            return;
          }
          if (kind === "agent_message") {
            handleAgentUpdate(update, false);
            return;
          }
          // agent_thought*, tool_call*, session_info_update, usage_update,
          // available_commands_update and other notifications are ignored for
          // the text-only model response.
        },
        fail,
      });

      // session/prompt resolves early with an acknowledgement on Devin Cloud.
      // Completion is indicated later by a state_update { state: "idle" }
      // notification; only fall back to a stopReason in the response if one
      // is actually present.
      this._rpc(
        "session/prompt",
        { sessionId, prompt: [{ type: "text", text: String(promptText ?? "") }] },
        Math.max(timeoutMs, 60000),
      )
        .then((result) => {
          if (!settled && result && typeof result.stopReason === "string") {
            setTimeout(() => {
              if (!settled) finish(result.stopReason);
            }, 300);
          }
        })
        .catch((error) => fail(error));
    });
  }
}
