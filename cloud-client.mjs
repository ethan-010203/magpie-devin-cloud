// Devin Cloud ACP WebSocket client.
//
// The Devin desktop/web app talks to Devin Cloud through an Agent Client
// Protocol (ACP) WebSocket at wss://app.devin.ai/api/acp/live. This module
// turns cloud session turns into OpenAI/Anthropic/AI-SDK-compatible model
// responses, with:
//   - per-conversation cloud session reuse, disk-backed persistence across
//     restarts/reconnects (opaque IDs + SHA-256 hashes only, zero plaintext),
//     reusable plain-worker session for 0-tool side requests, & incremental
//     tool diffs
//   - zero-truncation multi-chunk delivery respecting both Devin's 60KB
//     single-message truncation wall and 30K-char follow-up cap (-32003)
//   - native ACP image prompt blocks
//   - WebSocket session heartbeat (_cognition.ai/session/heartbeat) + Node
//     ws.ping() & transparent pre-first-byte reconnect
//   - dynamic model catalog discovery from session/new configOptions
//   - per-session randomized tool-call tags & native MCP-over-ACP readiness

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  TOOL_CALL_CLOSE,
  TOOL_CALL_OPEN,
  ToolCallStreamParser,
  buildAcpPromptBlocks,
  buildDeclaredToolsMap,
  buildLastAssistantSummary,
  compileDeltaPrompt,
  compileFullPrompt,
  computeMessageHashes,
  computeSystemPromptHash,
  createToolTagPair,
  diffDeclaredTools,
  findCommonMessagePrefixLength,
  findLastAssistantMatchIndex,
  firstUserMessageHash,
  sha256,
  splitPromptIntoChunks,
  toolsEnabled,
  traceContentEnabled,
} from "./tool-bridge.mjs";
import {
  detectNativeMcpCapabilities,
  isSupportedNativeMcpMode,
  mcpToolResult,
  mcpToolsResult,
  nativeMcpServerId,
  selectNativeMcpMode,
} from "./native-mcp.mjs";

export const ACP_URL =
  process.env.MAGPIE_DEVIN_CLOUD_URL || "wss://app.devin.ai/api/acp/live";
export const MODEL_CONFIG_ID = "devin_version";

const MODEL_CACHE_TTL_MS = 10 * 60 * 1000;
const HEARTBEAT_INTERVAL_MS = 20 * 1000;
const CONNECT_RETRY_DELAYS_MS = [250, 750, 1500];
const DEFAULT_TURN_TIMEOUT_MS = 900_000;
const PLAIN_WORKER_MAX_TURNS = 12;
const PLAIN_WORKER_MAX_BYTES = 12_000;
const DEFAULT_IDLE_SLEEP_MS = 5 * 60 * 1000;
const SLEEP_SETTLE_GUARD_MS = 9_000;
const MAX_RECYCLED_SLOT_AGE_MS = 24 * 60 * 60 * 1000;
const DEFAULT_PROTOCOL_REFRESH_TURNS = 20;
const DEFAULT_MAX_SLOT_TURNS = 100;
const CANCEL_SETTLE_TIMEOUT_MS = 5_000;

// Fallback model catalog with accurate context/output windows and provider info.
// Live `session/new` configOptions dynamically enrich and extend this list.
export const CLOUD_MODELS = Object.freeze([
  // Capability modes
  { id: "fusion", value: "devin-auto", name: "Fusion", provider: "cognition", context: 200_000, output: 65_536, image: true, reasoning: true },
  { id: "ultra", value: "devin-ultra", name: "Ultra", provider: "cognition", context: 200_000, output: 65_536, image: true, reasoning: true },
  { id: "ultra-fast", value: "devin-fast-ultra", name: "Ultra Fast", provider: "cognition", context: 200_000, output: 65_536, image: true, reasoning: true },
  { id: "normal", value: "devin-2-5", name: "Normal", provider: "cognition", context: 200_000, output: 65_536, image: true, reasoning: true },
  { id: "fast", value: "devin-fast-opus", name: "Fast", provider: "cognition", context: 200_000, output: 65_536, image: true, reasoning: true },
  { id: "lite", value: "devin_lite", name: "Lite", provider: "cognition", context: 200_000, output: 65_536, image: true, reasoning: true },

  // SWE-2.1 preview
  { id: "swe-2.1-low", value: "devin-swe21-low", name: "SWE-2.1 Low", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-medium", value: "devin-swe21-medium", name: "SWE-2.1 Medium", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-high", value: "devin-swe21-high", name: "SWE-2.1 High", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-xhigh", value: "devin-swe21-xhigh", name: "SWE-2.1 XHigh", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-max", value: "devin-swe21-max", name: "SWE-2.1 Max", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-lightning-low", value: "devin-swe21-lightning-low", name: "SWE-2.1 Low (Ultrafast)", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-lightning-medium", value: "devin-swe21-lightning-medium", name: "SWE-2.1 Medium (Ultrafast)", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-lightning-high", value: "devin-swe21-lightning-high", name: "SWE-2.1 High (Ultrafast)", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-lightning-xhigh", value: "devin-swe21-lightning-xhigh", name: "SWE-2.1 XHigh (Ultrafast)", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },
  { id: "swe-2.1-lightning-max", value: "devin-swe21-lightning-max", name: "SWE-2.1 Max (Ultrafast)", provider: "cognition", context: 262_144, output: 65_536, image: true, reasoning: true },

  // Preview frontier models
  { id: "claude-opus-5.6", value: "devin-opus-5-6", name: "Claude Opus 5.6", provider: "anthropic", context: 1_000_000, output: 128_000, image: true, reasoning: true },
  { id: "claude-opus-5.6-fast", value: "devin-opus-5-6-fast", name: "Claude Opus 5.6 Fast", provider: "anthropic", context: 1_000_000, output: 128_000, image: true, reasoning: true },
  { id: "gpt-6.3-astra", value: "devin-gpt-6-3-astra", name: "GPT-6.3 Astra", provider: "openai", context: 1_000_000, output: 128_000, image: true, reasoning: true },
  { id: "gpt-6.3-astra-persistent", value: "devin-persistent-gpt-6-3-astra", name: "GPT-6.3 Astra Persistent", provider: "openai", context: 1_000_000, output: 128_000, image: true, reasoning: true },
  { id: "gemini-4-neon", value: "devin-gemini-4-neon", name: "Gemini 4 Neon", provider: "google", context: 1_048_576, output: 65_536, image: true, reasoning: true },
]);

function normalizeModelKey(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/^devin-cloud\//, "")
    .replace(/[^a-z0-9]/g, "");
}

const KNOWN_BY_VALUE = new Map(CLOUD_MODELS.map((m) => [m.value, m]));
const STATIC_MODEL_ALIASES = new Map();
// Dynamic model catalogs discovered from `session/new` configOptions are
// strictly isolated per account+endpoint scopeFingerprint so switching or
// running multiple accounts never cross-contaminates model catalogs.
const SCOPED_DYNAMIC_MODELS = new Map();

function registerAliasesInto(targetMap, model) {
  for (const key of [model.id, model.value, model.name]) {
    if (key) targetMap.set(normalizeModelKey(key), model);
  }
}

for (const model of CLOUD_MODELS) {
  registerAliasesInto(STATIC_MODEL_ALIASES, model);
}

function inferModelMetadata(option) {
  const value = String(option?.value || "").trim();
  const known = KNOWN_BY_VALUE.get(value);
  if (known) return known;

  const meta = option?._meta || {};
  const rawProvider = String(meta["cognition.ai/provider"] || "").toLowerCase();
  const lowerVal = value.toLowerCase();
  const provider =
    rawProvider ||
    (lowerVal.includes("opus") || lowerVal.includes("sonnet") || lowerVal.includes("claude")
      ? "anthropic"
      : lowerVal.includes("gpt") || lowerVal.includes("o3") || lowerVal.includes("o4")
        ? "openai"
        : lowerVal.includes("gemini")
          ? "google"
          : "cognition");

  let context = 200_000;
  let output = 65_536;
  if (provider === "anthropic" || provider === "openai") {
    context = 1_000_000;
    output = 128_000;
  } else if (provider === "google") {
    context = 1_048_576;
    output = 65_536;
  } else if (lowerVal.includes("swe")) {
    context = 262_144;
    output = 65_536;
  }

  const id = value.replace(/^devin[-_]/i, "").replace(/_/g, "-") || value;
  const name = String(option?.name || id).replace(/\s*\(Preview\)\s*$/i, "").trim() || id;
  return {
    id,
    value,
    name,
    provider,
    context,
    output,
    image: true,
    reasoning: true,
  };
}

export function getKnownCloudModels(scopeKey = "") {
  if (scopeKey) {
    const scoped = SCOPED_DYNAMIC_MODELS.get(String(scopeKey));
    if (scoped?.models?.length) return scoped.models;
  }
  return [...CLOUD_MODELS];
}

export function clearScopedModels(scopeKey = "") {
  if (scopeKey) SCOPED_DYNAMIC_MODELS.delete(String(scopeKey));
  else SCOPED_DYNAMIC_MODELS.clear();
}

export function updateModelsFromConfigOptions(configOptions, scopeKey = "") {
  const option = (configOptions || []).find((o) => o.configId === MODEL_CONFIG_ID);
  if (!option || !Array.isArray(option.options) || option.options.length === 0) return null;
  const list = [];
  const aliases = new Map();
  const seen = new Set();
  for (const item of option.options) {
    if (!item?.value) continue;
    const spec = inferModelMetadata(item);
    if (seen.has(spec.id)) continue;
    seen.add(spec.id);
    registerAliasesInto(aliases, spec);
    list.push(spec);
  }
  if (list.length > 0 && scopeKey) {
    SCOPED_DYNAMIC_MODELS.set(String(scopeKey), {
      models: list,
      aliases,
      updatedAt: Date.now(),
    });
  }
  return list;
}

export function resolveCloudModel(modelId, scopeKey = "") {
  const key = normalizeModelKey(modelId);
  const scoped = scopeKey ? SCOPED_DYNAMIC_MODELS.get(String(scopeKey)) : null;
  const lookup = (k) => scoped?.aliases?.get(k) || STATIC_MODEL_ALIASES.get(k);
  let model = lookup(key);
  if (!model) {
    // Magpie may append a reasoning-effort suffix to a model id. Resolve back
    // to the base cloud model when such a suffix is present.
    for (const suffix of ["minimal", "low", "medium", "high", "xhigh", "max", "ultra"]) {
      if (!key.endsWith(suffix)) continue;
      const base = key.slice(0, -suffix.length);
      const matched = base ? lookup(base) : null;
      if (matched) {
        model = matched;
        break;
      }
    }
  }
  if (!model) {
    const raw = String(modelId || "").trim().replace(/^devin-cloud\//i, "");
    // Allow direct raw `devin-*` values even if newly launched by Devin Cloud.
    if (/^devin[-_]/i.test(raw)) {
      model = inferModelMetadata({ value: raw, name: raw });
      if (scoped?.aliases) registerAliasesInto(scoped.aliases, model);
      return model;
    }
    const available = getKnownCloudModels(scopeKey);
    throw new Error(
      `Devin Cloud model "${modelId}" is not one of: ${available.map((m) => m.id).join(", ")}`,
    );
  }
  return model;
}

export function reuseSessionsEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_REUSE_SESSIONS !== "0";
}

export function singleSessionEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_SINGLE_SESSION === "1";
}

export function persistSessionsEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_PERSIST_SESSIONS !== "0";
}

export function reusePlainWorkerEnabled() {
  // Opt-in only: plain-worker reuses a cloud session behind a prompt-level
  // reset, so keep it disabled by default for strict cross-request isolation.
  return process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER === "1";
}

export function recycleSlotsEnabled() {
  // Opt-in only: cross-conversation slot recycling shares a cloud VM history
  // behind a prompt-level reset, so keep it disabled by default to guarantee
  // strict conversation isolation unless the user explicitly sets =1.
  return process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS === "1";
}

export function allowRemoteSleepEnabled() {
  // Never put unknown/external Devin sessions (e.g. user's own Devin web/app
  // sessions) to sleep on -32001 unless explicitly opted in.
  return process.env.MAGPIE_DEVIN_CLOUD_SLEEP_EXTERNAL_SESSIONS === "1";
}

export function idleSleepMs() {
  const v = Number(process.env.MAGPIE_DEVIN_CLOUD_IDLE_SLEEP_MS);
  // Default 5 minutes idle auto-sleep (frees concurrent VM slots while keeping
  // sessions wakeable with full context for the full TTL); 0 disables.
  return Number.isFinite(v) && v >= 0 ? v : DEFAULT_IDLE_SLEEP_MS;
}

export function protocolRefreshInterval() {
  const v = Number(process.env.MAGPIE_DEVIN_CLOUD_PROTOCOL_REFRESH_TURNS);
  // Re-inject a compact active tool reminder every N delta turns (0 disables).
  return Number.isFinite(v) && v >= 0 ? Math.floor(v) : DEFAULT_PROTOCOL_REFRESH_TURNS;
}

export function maxSlotTurns() {
  const v = Number(process.env.MAGPIE_DEVIN_CLOUD_MAX_SLOT_TURNS);
  // Retire and replace a recycled cloud session slot after N total turns so
  // Devin's backend session history never bloats unboundedly.
  return Number.isFinite(v) && v >= 1 ? Math.floor(v) : DEFAULT_MAX_SLOT_TURNS;
}

export function isPlainWorkerCandidate(
  canonical,
  hasTools,
  { reuseSessions = true, singleSession = false } = {},
) {
  if (!reusePlainWorkerEnabled() || !reuseSessions || singleSession || hasTools) return false;
  const msgs = canonical?.messages;
  if (!Array.isArray(msgs) || msgs.length !== 1) return false;
  const only = msgs[0];
  if (!only || only.role !== "user") return false;
  if (Array.isArray(only.images) && only.images.length > 0) return false;
  const totalBytes = Buffer.byteLength(`${canonical?.system || ""}\n${only.text || ""}`, "utf8");
  return totalBytes <= PLAIN_WORKER_MAX_BYTES;
}

export function sessionStoreScopeFingerprint(orgId, token = "", url = ACP_URL, cwd = "/") {
  const tokenHash = sha256(String(token || ""));
  const normalizedCwd = resolveSessionCwd(cwd);
  return sha256(
    `${String(orgId || "default")}\u0000${tokenHash}\u0000${String(url || ACP_URL)}\u0000${normalizedCwd}`,
  ).slice(0, 16);
}

// Scope used up to v0.8.9, before cwd was included; only read to migrate old caches.
function legacySessionStoreScopeFingerprint(orgId, token, url) {
  const tokenHash = sha256(String(token || ""));
  return sha256(
    `${String(orgId || "default")}\u0000${tokenHash}\u0000${String(url || ACP_URL)}`,
  ).slice(0, 16);
}

function defaultSessionStorePath(scopeKey) {
  if (process.env.MAGPIE_DEVIN_CLOUD_SESSION_FILE) {
    return process.env.MAGPIE_DEVIN_CLOUD_SESSION_FILE;
  }
  const cacheRoot =
    process.env.MAGPIE_CACHE_DIR ||
    process.env.XDG_CACHE_HOME ||
    path.join(os.homedir(), ".cache");
  return path.join(cacheRoot, "magpie", `devin-cloud-sessions-${scopeKey}.json`);
}

function sessionTtlMs() {
  const v = Number(process.env.MAGPIE_DEVIN_CLOUD_SESSION_TTL_MS);
  // Default 30 minutes so active coding sessions stay hot without cold-replaying
  // full history after brief reading/thinking pauses.
  return Number.isFinite(v) && v > 0 ? v : 30 * 60 * 1000;
}

function maxPooledSessions() {
  const v = Number(process.env.MAGPIE_DEVIN_CLOUD_MAX_SESSIONS);
  // Default 6 (safely below Devin Free's 10 concurrent running session cap so
  // multiple agents or Devin web sessions never collide with -32001).
  return Number.isFinite(v) && v >= 1 ? Math.floor(v) : 6;
}

// Reads the `devin-cloud` sign-in stored by Magpie.
export function readDevinPluginAuth() {
  const candidates = [];
  if (process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE) {
    candidates.push(process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE);
  } else if (process.env.MAGPIE_CONFIG_DIR) {
    candidates.push(path.join(process.env.MAGPIE_CONFIG_DIR, "plugin-auth.json"));
  } else {
    candidates.push(path.join(os.homedir(), ".config", "magpie", "plugin-auth.json"));
  }

  for (const file of candidates) {
    try {
      const data = JSON.parse(fs.readFileSync(file, "utf8"));
      const provider = "devin-cloud";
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

let cachedSystemLocale = null;

function normalizeLocaleTag(raw) {
  const cleaned = String(raw || "").trim().split(".")[0].split("@")[0].replace(/_/g, "-");
  if (!cleaned || /^(c|posix)$/i.test(cleaned)) return "";
  if (/^zh-hans-cn$/i.test(cleaned)) return "zh-CN";
  if (/^zh-hant-tw$/i.test(cleaned)) return "zh-TW";
  if (/^zh-hant-hk$/i.test(cleaned)) return "zh-HK";
  if (/^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$/.test(cleaned)) return cleaned;
  return "";
}

export function resolveAcpLocale({
  env = process.env,
  platform = process.platform,
  readDarwinLanguages = null,
} = {}) {
  const explicit = normalizeLocaleTag(env?.MAGPIE_DEVIN_CLOUD_LOCALE);
  if (explicit) return explicit;

  for (const key of ["LC_ALL", "LC_MESSAGES", "LANG"]) {
    const tag = normalizeLocaleTag(env?.[key]);
    if (tag) return tag;
  }

  if (platform === "darwin") {
    try {
      const raw = typeof readDarwinLanguages === "function"
        ? readDarwinLanguages()
        : execFileSync("defaults", ["read", "-g", "AppleLanguages"], {
            encoding: "utf8",
            timeout: 1500,
            stdio: ["ignore", "pipe", "ignore"],
          });
      const match = String(raw || "").match(/"([^"]+)"/);
      const tag = normalizeLocaleTag(match?.[1]);
      if (tag) return tag;
    } catch {
      // Fall through to Intl detection.
    }
  }

  try {
    const intlLocale = normalizeLocaleTag(Intl.DateTimeFormat().resolvedOptions().locale);
    if (intlLocale) return intlLocale;
  } catch {
    // Fall through to en-US.
  }

  return "en-US";
}

function defaultAcpLocale() {
  if (process.env.MAGPIE_DEVIN_CLOUD_LOCALE) {
    return resolveAcpLocale();
  }
  if (!cachedSystemLocale) {
    cachedSystemLocale = resolveAcpLocale();
  }
  return cachedSystemLocale;
}

function initializeCapabilities(locale = defaultAcpLocale()) {
  return {
    _meta: {
      "cognition.ai/locale": locale,
    },
  };
}

export function classifyErrorStatus(error) {
  if (Number.isInteger(error?.httpStatus) && error.httpStatus >= 400) {
    return error.httpStatus;
  }
  const code = error?.code;
  const msg = String(error?.message || error || "").toLowerCase();
  if (code === -32003 || /message is too long|context.*too long|input is too long|prompt.*too long/.test(msg)) {
    return 400;
  }
  if (/unauthorized|unauthenticated|sign in|401|invalid token|expired|forbidden|403/.test(msg)) {
    return 401;
  }
  if (
    code === -32001 ||
    /rate limit|too many requests|429|quota|insufficient|credit|balance|limit exceeded|concurrent session limit/.test(msg)
  ) {
    return 429;
  }
  if (/timed out|timeout/.test(msg)) {
    return 504;
  }
  if (/websocket|not connected|connection failed|closed|503|unavailable|capacity/.test(msg)) {
    return 503;
  }
  return 502;
}

function isMessageTooLongError(error) {
  if (error?.code === -32003) return true;
  const msg = String(error?.message || "").toLowerCase();
  return msg.includes("message is too long") || msg.includes("less than 30000 characters");
}

export function isConcurrentSessionLimitError(error) {
  if (error?.code === -32001) return true;
  const msg = String(error?.message || "").toLowerCase();
  return msg.includes("concurrent session limit") || msg.includes("putting some devins to sleep");
}

function looksLikeBridgeRefusal(text, hasTools) {
  if (!hasTools || !text) return false;
  return (
    /\bdevin\s+connect\s+[A-Za-z0-9_-]{8,}\b/i.test(text) ||
    /magpie_tool_call(?:_[0-9a-f]{6})?[\s\S]{0,120}(planted|inject|ignore|not following)/i.test(text) ||
    /(planted|injected)[\s\S]{0,120}magpie_tool_call(?:_[0-9a-f]{6})?/i.test(text)
  );
}

function transportError(message, httpStatus = 503) {
  const err = new Error(message);
  err._transport = true;
  err.httpStatus = httpStatus;
  return err;
}

function isRetryableConnectError(error) {
  if (error?.httpStatus === 401) return false;
  if (error?._transport) return true;
  const msg = String(error?.message || "");
  return /WebSocket (connection failed|closed before opening)/i.test(msg);
}

function defaultTurnTimeoutMs() {
  const v = Number(process.env.MAGPIE_DEVIN_CLOUD_TIMEOUT_MS);
  // 0 explicitly disables inactivity timeout; positive value sets inactivity watchdog ms.
  return Number.isFinite(v) && v >= 0 ? v : DEFAULT_TURN_TIMEOUT_MS;
}

function resolveSessionCwd(value = "") {
  const raw = String(value || process.env.MAGPIE_DEVIN_CLOUD_CWD || "").trim();
  // Default to "/" (valid POSIX absolute path for Devin's cloud Linux sandbox)
  // so local user home directories / process.cwd() are never leaked to Devin
  // Cloud or persisted to disk unless MAGPIE_DEVIN_CLOUD_CWD is explicitly set.
  if (!raw) return "/";
  // ACP runs in Devin's POSIX environment. Preserve POSIX absolute paths when
  // the plugin itself runs on Windows, where path.resolve("/workspace") would
  // otherwise convert them to a local drive path.
  if (raw.startsWith("/")) return path.posix.normalize(raw);
  return path.resolve(raw);
}

function isTransientSocketError(error) {
  if (error?._transport) return true;
  const msg = String(error?.message || "").toLowerCase();
  return (
    msg.includes("websocket closed") ||
    msg.includes("websocket is not connected") ||
    msg.includes("websocket connection failed") ||
    msg.includes("websocket send failed") ||
    msg.includes("keepalive ping timeout") ||
    msg.includes("connection closing")
  );
}

function rpcError(method, error) {
  const err = new Error(
    `Devin Cloud ${method}: ${error?.message || JSON.stringify(error || {}).slice(0, 500)}`,
  );
  if (error && typeof error === "object") {
    err.code = error.code;
    err.data = error.data;
  }
  err.httpStatus = classifyErrorStatus(err);
  return err;
}

function isPermanentArchiveError(error) {
  if (!error) return false;
  const code = Number(error.code);
  const status = Number(error.httpStatus);
  const msg = String(error.message || "");
  return (
    code === -32002 ||
    status === 403 ||
    status === 404 ||
    /\b(access denied|forbidden|not found|does not exist)\b/i.test(msg)
  );
}

function isOpen(ws) {
  return Boolean(ws && ws.readyState === 1);
}

export class DevinCloudClient {
  constructor({
    token,
    orgId,
    url = ACP_URL,
    logger = console,
    sessionStorePath = undefined,
    cwd = undefined,
  } = {}) {
    if (!token || !orgId) {
      throw new Error("Devin Cloud needs both a Devin session token and an org id");
    }
    this.token = token;
    this.orgId = orgId;
    this.url = url;
    this.cwd = resolveSessionCwd(cwd);
    this.logger = logger;
    this.ws = null;
    this.initialized = false;
    this._connecting = null;
    this._closingRequested = false;
    this.lastReceivedAt = 0;
    this.lastSentAt = 0;
    this.seq = 0;
    this.pending = new Map();
    this.turns = new Map();
    this.sessions = new Map();
    this.recycledSlots = [];
    this._creatingSessions = new Map();
    this._staleSessionIdsToArchive = [];
    this._pendingArchiveRetries = new Map();
    this._cancelSettles = new Map();
    this.nativeSessionTools = new Map();
    this.nativeCalls = new Map();
    this.closedByUser = false;
    this._pruneTimer = null;
    this._heartbeatTimer = null;
    this._wsPingTimer = null;
    this._modelsFetchedAt = 0;
    this._listingModels = null;
    this.serverCapabilities = null;
    this.nativeMcpCapabilities = Object.freeze({ acp: false, http: false, stdio: false });
    this.nativeMcpServerId = nativeMcpServerId(orgId);
    this._scopeFingerprint = sessionStoreScopeFingerprint(orgId, token, url, this.cwd);
    this._legacyScopeFingerprint = legacySessionStoreScopeFingerprint(orgId, token, url);
    this.ownedSessionIds = new Set();
    this.sessionStorePath =
      sessionStorePath === null || sessionStorePath === false
        ? null
        : typeof sessionStorePath === "string"
          ? sessionStorePath
          : persistSessionsEnabled()
            ? defaultSessionStorePath(this._scopeFingerprint)
            : null;
    this._legacySessionStorePath =
      this.sessionStorePath && typeof sessionStorePath !== "string"
        ? defaultSessionStorePath(this._legacyScopeFingerprint)
        : null;
    this._loadPersistedSessions();
  }

  _loadPersistedSessions() {
    if (!this.sessionStorePath) return;
    let data;
    try {
      data = JSON.parse(fs.readFileSync(this.sessionStorePath, "utf8"));
    } catch (error) {
      if (error?.code !== "ENOENT" || !this._legacySessionStorePath) return;
      try {
        data = JSON.parse(fs.readFileSync(this._legacySessionStorePath, "utf8"));
      } catch {
        return;
      }
    }
    if (!data || (data.version !== 1 && data.version !== 2) || !Array.isArray(data.sessions)) return;
    // Enforce strict account + endpoint + cwd isolation even when a fixed
    // MAGPIE_DEVIN_CLOUD_SESSION_FILE path is shared.
    const isLegacy = data.scopeFingerprint === this._legacyScopeFingerprint;
    if (!isLegacy && data.scopeFingerprint !== this._scopeFingerprint) return;
    if (isLegacy) {
      // Legacy caches mix workspaces: keep only records known to belong to this cwd.
      const sameCwd = (item) =>
        typeof item?.cwd === "string" && item.cwd !== "" && resolveSessionCwd(item.cwd) === this.cwd;
      data = {
        ...data,
        sessions: data.sessions.filter(sameCwd),
        recycledSlots: Array.isArray(data.recycledSlots) ? data.recycledSlots.filter(sameCwd) : [],
        // Bare IDs carry no cwd, so they may belong to another workspace.
        ownedSessionIds: [],
        pendingArchiveIds: [],
      };
    }
    const now = Date.now();
    const ttl = sessionTtlMs();
    const limit = maxPooledSessions();
    if (Array.isArray(data.ownedSessionIds)) {
      for (const id of data.ownedSessionIds) {
        if (typeof id === "string" && id) this.ownedSessionIds.add(id);
      }
    }
    if (Array.isArray(data.pendingArchiveIds)) {
      for (const id of data.pendingArchiveIds) {
        if (typeof id === "string" && id && !this._staleSessionIdsToArchive.includes(id)) {
          this._staleSessionIdsToArchive.push(id);
        }
      }
    }
    const fresh = [];
    for (const item of data.sessions) {
      if (!item || typeof item !== "object" || !item.poolKey || !item.sessionId) continue;
      this.ownedSessionIds.add(String(item.sessionId));
      const lastUsedAt = Number(item.lastUsedAt) || 0;
      if (now - lastUsedAt > ttl) {
        this._staleSessionIdsToArchive.push(String(item.sessionId));
        continue;
      }
      fresh.push(item);
    }
    fresh.sort((a, b) => (Number(b.lastUsedAt) || 0) - (Number(a.lastUsedAt) || 0));
    for (const item of fresh.slice(0, limit)) {
      const declaredTools = new Map();
      if (Array.isArray(item.declaredTools)) {
        for (const pair of item.declaredTools) {
          if (Array.isArray(pair) && pair.length >= 2) {
            declaredTools.set(String(pair[0]), String(pair[1]));
          }
        }
      }
      const toolTag =
        item.toolTag && typeof item.toolTag.open === "string" && typeof item.toolTag.close === "string"
          ? { open: item.toolTag.open, close: item.toolTag.close }
          : { open: TOOL_CALL_OPEN, close: TOOL_CALL_CLOSE };
      this.sessions.set(String(item.poolKey), {
        sessionId: String(item.sessionId),
        poolKey: String(item.poolKey),
        cwd: resolveSessionCwd(item.cwd || this.cwd),
        modelValue: String(item.modelValue || ""),
        systemBytes: typeof item.systemBytes === "number" ? item.systemBytes : 0,
        systemHash: typeof item.systemHash === "string" ? item.systemHash : "",
        declaredTools,
        sentPrefixHashes: Array.isArray(item.sentPrefixHashes) ? item.sentPrefixHashes.map(String) : [],
        lastAssistant: item.lastAssistant && typeof item.lastAssistant === "object" ? item.lastAssistant : null,
        toolTag,
        isPlainWorker: Boolean(item.isPlainWorker),
        workerTurns: Number(item.workerTurns) || 0,
        slotTurns: Number(item.slotTurns) || 0,
        turnsSinceProtocolRefresh: Number(item.turnsSinceProtocolRefresh) || 0,
        permissionCancelsSinceRefresh: Number(item.permissionCancelsSinceRefresh) || 0,
        slept: Boolean(item.slept),
        sleepingAt: Number(item.sleepingAt) || 0,
        seenMessageIds: new Set(Array.isArray(item.seenMessageIds) ? item.seenMessageIds.map(String) : []),
        busy: false,
        nativeTurn: null,
        idleWaiters: new Set(),
        lastUsedAt: Number(item.lastUsedAt) || now,
      });
    }
    if (Array.isArray(data.recycledSlots) && recycleSlotsEnabled()) {
      const seenActive = new Set([...this.sessions.values()].map((e) => e.sessionId));
      const maxTurns = maxSlotTurns();
      for (const slot of data.recycledSlots) {
        if (!slot || typeof slot !== "object" || !slot.sessionId) continue;
        const sid = String(slot.sessionId);
        this.ownedSessionIds.add(sid);
        if (seenActive.has(sid)) continue;
        const turns = Number(slot.slotTurns) || 0;
        const slotLastUsed = Number(slot.lastUsedAt) || 0;
        if (
          turns >= maxTurns ||
          (slotLastUsed > 0 && now - slotLastUsed > MAX_RECYCLED_SLOT_AGE_MS) ||
          this.sessions.size + this.recycledSlots.length >= limit
        ) {
          this._staleSessionIdsToArchive.push(sid);
          continue;
        }
        seenActive.add(sid);
        this.recycledSlots.push({
          sessionId: sid,
          cwd: resolveSessionCwd(slot.cwd || this.cwd),
          modelValue: String(slot.modelValue || ""),
          slotTurns: turns,
          slept: Boolean(slot.slept),
          sleepingAt: Number(slot.sleepingAt) || 0,
          lastUsedAt: Number(slot.lastUsedAt) || now,
          seenMessageIds: new Set(Array.isArray(slot.seenMessageIds) ? slot.seenMessageIds.map(String) : []),
        });
      }
    }
    if (this.sessions.size > 0 || this.recycledSlots.length > 0) {
      if (isLegacy) this._savePersistedSessions();
      this._ensurePruneTimer();
    }
  }

  _savePersistedSessions() {
    if (!this.sessionStorePath || this._storeSealed) return;
    const records = [];
    for (const [poolKey, entry] of this.sessions.entries()) {
      if (!entry?.sessionId) continue;
      records.push({
        poolKey,
        sessionId: entry.sessionId,
        cwd: resolveSessionCwd(entry.cwd || this.cwd),
        modelValue: entry.modelValue || "",
        systemBytes: typeof entry.systemBytes === "number" ? entry.systemBytes : 0,
        systemHash: typeof entry.systemHash === "string" ? entry.systemHash : "",
        declaredTools: entry.declaredTools instanceof Map ? [...entry.declaredTools.entries()] : [],
        sentPrefixHashes: Array.isArray(entry.sentPrefixHashes) ? entry.sentPrefixHashes.slice(-256) : [],
        lastAssistant: entry.lastAssistant || null,
        toolTag: entry.toolTag || { open: TOOL_CALL_OPEN, close: TOOL_CALL_CLOSE },
        isPlainWorker: Boolean(entry.isPlainWorker),
        workerTurns: Number(entry.workerTurns) || 0,
        slotTurns: Number(entry.slotTurns) || 0,
        turnsSinceProtocolRefresh: Number(entry.turnsSinceProtocolRefresh) || 0,
        permissionCancelsSinceRefresh: Number(entry.permissionCancelsSinceRefresh) || 0,
        slept: Boolean(entry.slept),
        sleepingAt: Number(entry.sleepingAt) || 0,
        seenMessageIds: entry.seenMessageIds instanceof Set ? [...entry.seenMessageIds].slice(-32) : [],
        lastUsedAt: entry.lastUsedAt || Date.now(),
      });
    }
    const standby = this.recycledSlots
      .filter((s) => s?.sessionId)
      .map((s) => ({
        sessionId: s.sessionId,
        cwd: resolveSessionCwd(s.cwd || this.cwd),
        modelValue: s.modelValue || "",
        slotTurns: Number(s.slotTurns) || 0,
        slept: Boolean(s.slept),
        sleepingAt: Number(s.sleepingAt) || 0,
        seenMessageIds: s.seenMessageIds instanceof Set ? [...s.seenMessageIds].slice(-32) : [],
        lastUsedAt: s.lastUsedAt || Date.now(),
      }));
    const payload = JSON.stringify({
      version: 2,
      scopeFingerprint: this._scopeFingerprint,
      savedAt: Date.now(),
      sessions: records,
      recycledSlots: standby,
      ownedSessionIds: [...this.ownedSessionIds].slice(-128),
      pendingArchiveIds: [...new Set(this._staleSessionIdsToArchive)].slice(-128),
    });
    try {
      fs.mkdirSync(path.dirname(this.sessionStorePath), { recursive: true, mode: 0o700 });
      const tmp = `${this.sessionStorePath}.tmp.${process.pid}.${Date.now()}`;
      fs.writeFileSync(tmp, payload, { mode: 0o600 });
      fs.renameSync(tmp, this.sessionStorePath);
    } catch {
      // Persistence is best effort; read-only environments must not fail requests.
    }
  }

  _queueSessionForArchive(sessionId) {
    const sid = String(sessionId || "");
    if (!sid) return;
    if (!this._staleSessionIdsToArchive.includes(sid)) {
      this._staleSessionIdsToArchive.push(sid);
    }
    this._savePersistedSessions();
  }

  _archiveOrQueueSession(sessionId, archive = process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0") {
    const sid = String(sessionId || "");
    if (!sid || !archive) return;
    if (this.closedByUser || !isOpen(this.ws)) {
      this._queueSessionForArchive(sid);
      return;
    }
    void this.archiveSession(sid).catch((error) => {
      if (isPermanentArchiveError(error)) {
        this.ownedSessionIds.delete(sid);
        this._pendingArchiveRetries.delete(sid);
        return;
      }
      this.logger.warn?.(
        `[magpie-devin-cloud] archiveSession(${sid}) failed, queued for retry on reconnect: ${error?.message || error}`,
      );
      this._queueSessionForArchive(sid);
    });
  }

  async _flushStalePersistedSessions() {
    if (this._staleSessionIdsToArchive.length === 0) return;
    if (process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE === "0" || this.closedByUser || !isOpen(this.ws)) return;
    const ids = [...new Set(this._staleSessionIdsToArchive)];
    this._staleSessionIdsToArchive = [];
    // Sleep each orphaned/stale session first to release concurrent VM slots,
    // then bulk-archive them cleanly. Failed batches re-queue up to 3 attempts,
    // while permanently inaccessible/deleted IDs (-32002 / 403 / 404) are
    // isolated and dropped so one dead ID never poisons valid siblings or loops
    // forever across restarts.
    for (const id of ids) {
      await this.sleepSession(id).catch(() => undefined);
    }
    const requeueTransient = (id) => {
      const attempts = (this._pendingArchiveRetries.get(id) || 0) + 1;
      if (attempts < 3) {
        this._pendingArchiveRetries.set(id, attempts);
        if (!this._staleSessionIdsToArchive.includes(id)) {
          this._staleSessionIdsToArchive.push(id);
        }
      } else {
        this._pendingArchiveRetries.delete(id);
      }
    };
    const markArchivedOrDropped = (id) => {
      this.ownedSessionIds.delete(id);
      this._pendingArchiveRetries.delete(id);
    };
    try {
      await this._rpc(
        "_cognition.ai/sessions/bulkArchive",
        { session_ids: ids, archive: true },
        10000,
      );
      for (const id of ids) markArchivedOrDropped(id);
    } catch (error) {
      if (isPermanentArchiveError(error)) {
        if (ids.length === 1) {
          markArchivedOrDropped(ids[0]);
        } else {
          let transientFailed = 0;
          for (const id of ids) {
            if (this.closedByUser || !isOpen(this.ws)) {
              requeueTransient(id);
              transientFailed += 1;
              continue;
            }
            try {
              await this._rpc(
                "_cognition.ai/sessions/bulkArchive",
                { session_ids: [id], archive: true },
                10000,
              );
              markArchivedOrDropped(id);
            } catch (singleErr) {
              if (isPermanentArchiveError(singleErr)) {
                markArchivedOrDropped(id);
              } else {
                requeueTransient(id);
                transientFailed += 1;
              }
            }
          }
          if (transientFailed > 0) {
            this.logger.warn?.(
              `[magpie-devin-cloud] stale session fallback archive had ${transientFailed} transient failure(s)`,
            );
          }
        }
      } else {
        this.logger.warn?.(
          `[magpie-devin-cloud] stale session bulkArchive failed (${ids.length} session(s)): ${error?.message || error}`,
        );
        for (const id of ids) requeueTransient(id);
      }
    }
    this._savePersistedSessions();
  }

  _ensurePruneTimer() {
    if (this._pruneTimer) return;
    this._pruneTimer = setInterval(() => {
      this._pruneSessions(process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0");
      if (this.sessions.size === 0 && this.recycledSlots.length === 0 && this._pruneTimer) {
        clearInterval(this._pruneTimer);
        this._pruneTimer = null;
      }
    }, 30000);
    if (typeof this._pruneTimer.unref === "function") {
      this._pruneTimer.unref();
    }
  }

  _startWsPing(ws) {
    this._stopWsPing();
    // Node `ws` exposes protocol-level ping(); standard Bun/WHATWG WebSocket
    // relies on `_ensureHeartbeatTimer()` sending `_cognition.ai/session/heartbeat`.
    if (typeof ws?.ping !== "function") return;
    this._wsPingTimer = setInterval(() => {
      if (this.ws !== ws || !isOpen(ws)) return;
      try {
        ws.ping();
        this.lastSentAt = Date.now();
      } catch {
        // The close handler will fail in-flight calls and trigger retry.
      }
    }, 30000);
    this._wsPingTimer.unref?.();
  }

  _stopWsPing() {
    if (!this._wsPingTimer) return;
    clearInterval(this._wsPingTimer);
    this._wsPingTimer = null;
  }

  _notifySessionIdle(entry) {
    if (!entry?.idleWaiters || entry.idleWaiters.size === 0) return;
    const waiters = [...entry.idleWaiters];
    entry.idleWaiters.clear();
    for (const wake of waiters) {
      try {
        wake();
      } catch {
        // ignore waiter callback errors
      }
    }
  }

  _waitForSessionIdle(entry, signal, timeoutMs) {
    if (!entry?.busy) return Promise.resolve();
    return new Promise((resolve, reject) => {
      let settled = false;
      const waiters = entry.idleWaiters || (entry.idleWaiters = new Set());
      let timer = null;
      const cleanup = () => {
        if (timer) clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
        waiters.delete(onIdle);
      };
      const finish = (error) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (error) reject(error);
        else resolve();
      };
      const onIdle = () => finish();
      const onAbort = () => finish(new Error("Devin Cloud request aborted while queued"));
      waiters.add(onIdle);
      const waitTimeout = Number(timeoutMs);
      if (Number.isFinite(waitTimeout) && waitTimeout > 0) {
        timer = setTimeout(() => {
          const err = new Error(`Devin Cloud session queue timed out after ${timeoutMs} ms`);
          err.httpStatus = 504;
          finish(err);
        }, waitTimeout);
      }
      if (signal) {
        if (signal.aborted) onAbort();
        else signal.addEventListener("abort", onAbort, { once: true });
      }
      if (!entry.busy) onIdle();
    });
  }

  _ensureHeartbeatTimer() {
    if (this._heartbeatTimer) return;
    this._heartbeatTimer = setInterval(() => {
      if (!isOpen(this.ws) || !this.initialized) {
        clearInterval(this._heartbeatTimer);
        this._heartbeatTimer = null;
        return;
      }
      // Heartbeat active turns first, else the newest AWAKE pooled session to
      // keep the WebSocket alive without disturbing sleeping sessions.
      const sessionIds = new Set();
      for (const sid of this.turns.keys()) sessionIds.add(sid);
      if (sessionIds.size === 0) {
        let newest = null;
        for (const entry of this.sessions.values()) {
          if (entry.slept) continue;
          if (!newest || entry.lastUsedAt > newest.lastUsedAt) newest = entry;
        }
        if (newest) sessionIds.add(newest.sessionId);
      }
      if (sessionIds.size === 0) {
        clearInterval(this._heartbeatTimer);
        this._heartbeatTimer = null;
        return;
      }
      for (const sessionId of sessionIds) {
        void this._rpc("_cognition.ai/session/heartbeat", { sessionId }, 8000).catch(() => undefined);
      }
    }, HEARTBEAT_INTERVAL_MS);
    if (typeof this._heartbeatTimer.unref === "function") {
      this._heartbeatTimer.unref();
    }
  }

  close({ archive = undefined } = {}) {
    this.closedByUser = true;
    this.initialized = false;
    this._closingRequested = false;
    const closeError = transportError("Devin Cloud client was closed");
    for (const [, pending] of this.pending) pending.reject(closeError);
    this.pending.clear();
    for (const turn of [...this.turns.values()]) turn.fail(closeError);
    this.turns.clear();
    for (const call of this.nativeCalls.values()) call.reject?.(closeError);
    this.nativeCalls.clear();
    this._stopWsPing();
    if (this._pruneTimer) {
      clearInterval(this._pruneTimer);
      this._pruneTimer = null;
    }
    if (this._heartbeatTimer) {
      clearInterval(this._heartbeatTimer);
      this._heartbeatTimer = null;
    }
    // When disk persistence is enabled, save active session descriptors without
    // archiving them so the next process startup resumes directly via session/prompt.
    const shouldPersist = Boolean(this.sessionStorePath) && archive !== true;
    if (shouldPersist) {
      this._savePersistedSessions();
    } else if (
      isOpen(this.ws) &&
      (this.sessions.size > 0 || this.recycledSlots.length > 0) &&
      (archive === true || process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0")
    ) {
      const ids = [
        ...[...this.sessions.values()].map((e) => e.sessionId),
        ...this.recycledSlots.map((s) => s.sessionId),
      ].filter(Boolean);
      try {
        this.ws.send(
          JSON.stringify({
            jsonrpc: "2.0",
            id: ++this.seq,
            method: "_cognition.ai/sessions/bulkArchive",
            params: { session_ids: ids, archive: true },
          }),
        );
      } catch {
        // ignore best-effort archive on close
      }
    }
    // Requests that unwind after this point must not overwrite the saved pool.
    this._storeSealed = true;
    for (const entry of this.sessions.values()) {
      entry.busy = false;
      this._notifySessionIdle(entry);
    }
    this.sessions.clear();
    this.recycledSlots = [];
    this._creatingSessions.clear();
    this.nativeSessionTools.clear();
    try {
      this.ws?.close();
    } catch {
      // ignore
    }
    this.ws = null;
  }

  async connect() {
    if (this.closedByUser) throw transportError("Devin Cloud client was closed");
    // If the server asked to close/handover and nothing is in flight, reconnect cleanly.
    if (this._closingRequested && this.turns.size === 0 && isOpen(this.ws)) {
      this._closingRequested = false;
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
      this.initialized = false;
    }
    if (isOpen(this.ws) && this.initialized) return;
    if (this._connecting) return this._connecting;
    this._connecting = (async () => {
      let lastError;
      for (let attempt = 0; attempt <= CONNECT_RETRY_DELAYS_MS.length; attempt += 1) {
        try {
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
          this.serverCapabilities = result?.capabilities || result?.agentCapabilities || null;
          this.nativeMcpCapabilities = detectNativeMcpCapabilities(result);
          this._closingRequested = false;
          const detectedMode = selectNativeMcpMode(this.nativeMcpCapabilities);
          this.logger.info?.(
            this.nativeMcpSupported()
              ? `[magpie-devin-cloud] Devin MCP transport: ${detectedMode} (native MCP enabled)`
              : detectedMode === "none"
                ? "[magpie-devin-cloud] Devin MCP transport: none (using compatibility tool bridge)"
                : `[magpie-devin-cloud] Devin MCP transport: ${detectedMode} (unsupported or not enabled; using compatibility tool bridge)`,
          );
          this.initialized = true;
          // Re-register local native MCP tools for any pooled sessions after reconnect.
          for (const entry of this.sessions.values()) {
            if (entry?.sessionId && Array.isArray(entry.nativeTools) && entry.nativeTools.length > 0) {
              this.nativeSessionTools.set(entry.sessionId, entry.nativeTools);
            }
          }
          await this._flushStalePersistedSessions().catch(() => undefined);
          return result;
        } catch (error) {
          lastError = error;
          if (
            attempt >= CONNECT_RETRY_DELAYS_MS.length ||
            this.closedByUser ||
            !isRetryableConnectError(error)
          ) {
            throw error;
          }
          const delay = CONNECT_RETRY_DELAYS_MS[attempt];
          this.logger.warn?.(
            `[magpie-devin-cloud] WebSocket connect attempt ${attempt + 1} failed, retrying in ${delay} ms`,
          );
          await new Promise((resolve) => setTimeout(resolve, delay));
          if (this.closedByUser) throw transportError("Devin Cloud client was closed");
        }
      }
      throw lastError || transportError("Devin Cloud connection failed");
    })().finally(() => {
      this._connecting = null;
    });
    return this._connecting;
  }

  nativeMcpMode() {
    return selectNativeMcpMode(this.nativeMcpCapabilities);
  }

  nativeMcpSupported() {
    // Opt-in: sequential native tool calls within one turn are not supported yet.
    return (
      process.env.MAGPIE_DEVIN_CLOUD_NATIVE_MCP === "1" &&
      isSupportedNativeMcpMode(this.nativeMcpMode())
    );
  }

  async _openSocket() {
    if (typeof WebSocket !== "function") {
      throw new Error("This runtime has no global WebSocket");
    }
    this.initialized = false;
    this._stopWsPing();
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
    this.lastReceivedAt = Date.now();
    this.lastSentAt = this.lastReceivedAt;

    ws.addEventListener("message", (event) => this._onMessage(ws, event));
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
        reject(transportError("Devin Cloud WebSocket connection failed", 503));
      };
      const onClose = (event) => {
        if (settled) return;
        settled = true;
        const status = event?.code === 1008 || event?.code === 4001 || event?.code === 4401 ? 401 : 503;
        reject(
          transportError(
            `Devin Cloud WebSocket closed before opening (code ${event?.code ?? "?"})`,
            status,
          ),
        );
      };
      ws.addEventListener("open", onOpen, { once: true });
      ws.addEventListener("error", onError, { once: true });
      ws.addEventListener("close", onClose, { once: true });
    });
    this._startWsPing(ws);
  }

  _onClose(ws, event) {
    if (this.ws !== ws) return;
    this.ws = null;
    this.initialized = false;
    this._stopWsPing();
    if (this._heartbeatTimer) {
      clearInterval(this._heartbeatTimer);
      this._heartbeatTimer = null;
    }
    const error = transportError(
      `Devin Cloud WebSocket closed (code ${event?.code ?? "?"}${event?.reason ? `: ${event.reason}` : ""})`,
      503,
    );
    // Give active mid-stream turns a chance to re-attach via `session/resume`
    // on a fresh WebSocket before failing them. Turns that are not eligible
    // (or native MCP turns) fail immediately as before.
    const recoveringSessionIds = new Set();
    if (!this.closedByUser) {
      this.logger.warn?.(`[magpie-devin-cloud] ${error.message}`);
      for (const [sid, turn] of [...this.turns.entries()]) {
        if (typeof turn.onDisconnect === "function" && turn.onDisconnect(error)) {
          recoveringSessionIds.add(sid);
        } else {
          this.turns.delete(sid);
          turn.fail(error);
        }
      }
      for (const [, pending] of this.pending) pending.reject(error);
      this.pending.clear();
    }

    // Cloud sessions live on Devin's servers and remain directly resumable on
    // a fresh WebSocket via `session/prompt({ sessionId })`. Keep pooled entries
    // across unexpected drops/handovers while releasing busy locks (except for
    // sessions actively executing mid-stream `session/resume` recovery).
    for (const entry of this.sessions.values()) {
      if (recoveringSessionIds.has(entry.sessionId)) continue;
      entry.busy = false;
      entry.nativeTurn = null;
      this._notifySessionIdle(entry);
    }
    this.nativeSessionTools.clear();
    for (const call of this.nativeCalls.values()) {
      call.reject?.(error);
    }
    this.nativeCalls.clear();
  }

  _onMessage(source, event) {
    if (source !== this.ws) return;
    this.lastReceivedAt = Date.now();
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

    if (
      message.method === "_cognition.ai/connectionClosing" ||
      message.method === "_cognition.ai/connectionHandover"
    ) {
      this._closingRequested = true;
      return;
    }

    if (message.method !== undefined && message.id !== undefined) {
      void this._handleServerRequest(message);
    }
  }

  _sendRpcResponse(id, result, error) {
    if (!isOpen(this.ws)) return;
    const response = { jsonrpc: "2.0", id };
    if (error) response.error = error;
    else response.result = result;
    try {
      this.ws.send(JSON.stringify(response));
    } catch {
      // The close handler will reject any pending native calls.
    }
  }

  async _handleMcpMessage(message) {
    const params = message.params && typeof message.params === "object" ? message.params : {};
    const method = String(params.method || "");
    const sessionId = params.sessionId ? String(params.sessionId) : "";
    const tools = this.nativeSessionTools.get(sessionId) || this.nativeSessionTools.get("*") || [];

    if (method === "tools/list") {
      this._sendRpcResponse(message.id, mcpToolsResult(tools.map((tool) => ({
        name: tool.name,
        description: tool.description || "",
        inputSchema: tool.parameters || { type: "object", properties: {} },
      }))));
      return;
    }

    if (method === "tools/call") {
      const name = String(params.params?.name || "");
      const registered = tools.find((tool) => tool.name === name);
      if (!registered) {
        this._sendRpcResponse(message.id, undefined, {
          code: -32602,
          message: `Unknown local tool: ${name || "(empty)"}`,
        });
        return;
      }
      const turn = (sessionId && this.turns.get(sessionId)) || null;
      if (!turn?.nativeCall) {
        this._sendRpcResponse(message.id, undefined, {
          code: -32603,
          message: "No active local-tool bridge for this MCP request",
        });
        return;
      }
      try {
        const result = await turn.nativeCall({
          requestId: String(params.requestId || message.id),
          toolCallId: params.toolCallId ? String(params.toolCallId) : "",
          name,
          argumentsObj: params.params?.arguments && typeof params.params.arguments === "object"
            ? params.params.arguments
            : {},
        });
        this._sendRpcResponse(message.id, result);
      } catch (error) {
        this._sendRpcResponse(message.id, undefined, {
          code: -32603,
          message: error instanceof Error ? error.message : String(error),
        });
      }
      return;
    }

    this._sendRpcResponse(message.id, undefined, {
      code: -32601,
      message: `MCP method not supported: ${method || "(empty)"}`,
    });
  }

  async _handleServerRequest(message) {
    if (!isOpen(this.ws)) return;
    if (message.method === "mcp/message") {
      await this._handleMcpMessage(message);
      return;
    }
    if (message.method === "session/request_permission") {
      // Never grant cloud-side VM tool permissions; external local tools run
      // on the caller's machine via the tool-call bridge.
      const sid = message.params?.sessionId ? String(message.params.sessionId) : "";
      const activeTurn = sid ? this.turns.get(sid) : null;
      const toolLabel =
        message.params?.toolCall?.title ||
        message.params?.toolCall?.kind ||
        message.params?.tool?.name ||
        message.params?.kind ||
        "unknown";
      activeTurn?.onPermissionCancelled?.(String(toolLabel));
      this._sendRpcResponse(message.id, { outcome: { outcome: "cancelled" } });
      return;
    }
    this._sendRpcResponse(message.id, undefined, {
      code: -32601,
      message: `not supported: ${message.method}`,
    });
  }

  // `onResult` runs synchronously, before any later frame is handled.
  _rpcWithHandle(method, params, timeoutMs = 30000, onResult = null) {
    let rpcId = null;
    const promise = new Promise((resolve, reject) => {
      if (!isOpen(this.ws)) {
        reject(transportError("Devin Cloud WebSocket is not connected", 503));
        return;
      }
      const id = ++this.seq;
      rpcId = id;
      const rawTimeout = Number(timeoutMs);
      const timer = Number.isFinite(rawTimeout) && rawTimeout > 0
        ? setTimeout(() => {
            if (this.pending.delete(id)) {
              const err = new Error(`Devin Cloud RPC timeout: ${method}`);
              err.httpStatus = 504;
              reject(err);
            }
          }, rawTimeout)
        : null;
      this.pending.set(id, {
        resolveMessage: (message) => {
          if (timer) clearTimeout(timer);
          if (message.error !== undefined) reject(rpcError(method, message.error));
          else {
            onResult?.(message.result);
            resolve(message.result);
          }
        },
        reject: (error) => {
          if (timer) clearTimeout(timer);
          reject(error);
        },
        cancel: (reason) => {
          if (timer) clearTimeout(timer);
          if (this.pending.delete(id)) {
            const err =
              reason instanceof Error
                ? reason
                : Object.assign(new Error(`Devin Cloud RPC cancelled: ${method}`), {
                    name: "AbortError",
                    code: "ABORT_ERR",
                  });
            reject(err);
          }
        },
      });
      try {
        this.lastSentAt = Date.now();
        this.ws.send(JSON.stringify({ jsonrpc: "2.0", id, method, params }));
      } catch (error) {
        this.pending.delete(id);
        if (timer) clearTimeout(timer);
        reject(
          transportError(
            `Devin Cloud WebSocket send failed for ${method}: ${error?.message || error}`,
            503,
          ),
        );
      }
    });
    return {
      id: rpcId,
      promise,
      cancel: (reason) => {
        if (rpcId !== null) {
          this.pending.get(rpcId)?.cancel?.(reason);
        }
      },
    };
  }

  _rpc(method, params, timeoutMs = 30000) {
    return this._rpcWithHandle(method, params, timeoutMs).promise;
  }

  cancelSession(sessionId) {
    const sid = String(sessionId || "");
    if (!sid) return Promise.resolve(undefined);
    const pending = this._rpc("session/cancel", { sessionId: sid }, 5000).catch(() => undefined);
    this._cancelSettles.set(sid, pending);
    void pending.finally(() => {
      if (this._cancelSettles.get(sid) === pending) this._cancelSettles.delete(sid);
    });
    return pending;
  }

  async _waitForCancelSettle(sessionId, signal, timeoutMs = CANCEL_SETTLE_TIMEOUT_MS) {
    const pending = this._cancelSettles.get(String(sessionId || ""));
    if (!pending) return;
    let timer = null;
    let onAbort = null;
    try {
      await Promise.race([
        pending,
        new Promise((resolve) => {
          timer = setTimeout(resolve, timeoutMs);
        }),
        ...(signal
          ? [
              new Promise((_, reject) => {
                onAbort = () => {
                  const error = new Error("Devin Cloud request aborted while waiting for cancellation");
                  error._aborted = true;
                  reject(error);
                };
                if (signal.aborted) onAbort();
                else signal.addEventListener("abort", onAbort, { once: true });
              }),
            ]
          : []),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
      if (signal && onAbort) signal.removeEventListener("abort", onAbort);
    }
  }

  sleepSession(sessionId) {
    return this._rpc("_cognition.ai/session/sleep", { sessionId }, 10000);
  }

  async archiveSession(sessionId) {
    // Sleep first so Devin Cloud immediately releases the concurrent VM slot,
    // then archive so temporary API sessions do not clutter the Devin sidebar.
    await this.sleepSession(sessionId).catch(() => undefined);
    const res = await this._rpc(
      "_cognition.ai/sessions/bulkArchive",
      { session_ids: [sessionId], archive: true },
      10000,
    );
    this.ownedSessionIds.delete(String(sessionId));
    return res;
  }

  async _freeConcurrentSessions(excludeSessionId = "", targetCount = 2) {
    const freed = [];
    const excluded = new Set([excludeSessionId, ...this.turns.keys()].filter(Boolean));

    // 1) Sleep the oldest awake idle sessions/standby slots locally first.
    const awakeStandby = this.recycledSlots.filter((s) => s?.sessionId && !s.slept && !excluded.has(s.sessionId));
    for (const slot of awakeStandby) {
      if (freed.length >= targetCount) break;
      slot.slept = true;
      slot.sleepingAt = Date.now();
      excluded.add(slot.sessionId);
      await this.sleepSession(slot.sessionId).catch(() => undefined);
      freed.push(slot.sessionId);
    }

    const idleLocal = [...this.sessions.entries()]
      .filter(([, entry]) => !entry.busy && !entry.nativeTurn && !entry.slept && entry.sessionId && !excluded.has(entry.sessionId))
      .sort((a, b) => (a[1].lastUsedAt || 0) - (b[1].lastUsedAt || 0));

    for (const [, entry] of idleLocal) {
      if (freed.length >= targetCount) break;
      entry.slept = true;
      entry.sleepingAt = Date.now();
      excluded.add(entry.sessionId);
      await this.sleepSession(entry.sessionId).catch(() => undefined);
      freed.push(entry.sessionId);
    }
    if (freed.length > 0) this._savePersistedSessions();
    if (freed.length >= targetCount) return freed;

    // 2) If slots are still needed, check `session/list` ONLY for plugin-owned
    //    sessions (e.g. from an earlier run) — never touch user-created Devin
    //    web/desktop sessions unless MAGPIE_DEVIN_CLOUD_SLEEP_EXTERNAL_SESSIONS=1.
    const allowExternal = allowRemoteSleepEnabled();
    if (!allowExternal && this.ownedSessionIds.size === 0) return freed;

    try {
      const listed = await this._rpc("session/list", {}, 10000);
      const remoteRunning = (listed?.sessions || [])
        .filter((s) => {
          const sid = String(s?.sessionId || "");
          if (!sid || excluded.has(sid)) return false;
          if (!allowExternal && !this.ownedSessionIds.has(sid)) return false;
          const status = String(s?._meta?.["cognition.ai/sessionStatus"] || "").toLowerCase();
          return status === "running";
        })
        .sort((a, b) => {
          const ta = Date.parse(a?._meta?.["cognition.ai/sortUpdatedAt"] || a?.updatedAt || 0) || 0;
          const tb = Date.parse(b?._meta?.["cognition.ai/sortUpdatedAt"] || b?.updatedAt || 0) || 0;
          return ta - tb;
        });

      for (const s of remoteRunning) {
        if (freed.length >= targetCount) break;
        const sid = String(s.sessionId);
        await this.sleepSession(sid).catch(() => undefined);
        freed.push(sid);
      }
    } catch {
      // Best-effort remote cleanup; if it fails the original error will surface.
    }
    return freed;
  }

  async createSession(timeoutMs = 60000, { mcpServers = [], cwd = this.cwd } = {}) {
    const created = await this._rpc(
      "session/new",
      {
        cwd: resolveSessionCwd(cwd),
        mcpServers: Array.isArray(mcpServers) ? mcpServers : [],
        _meta: { "cognition.ai/orgId": this.orgId },
      },
      timeoutMs,
    );
    if (!created?.sessionId) {
      throw new Error("Devin Cloud session/new returned no sessionId");
    }
    this.ownedSessionIds.add(String(created.sessionId));
    if (Array.isArray(created.configOptions)) {
      updateModelsFromConfigOptions(created.configOptions, this._scopeFingerprint);
      this._modelsFetchedAt = Date.now();
    }
    return created;
  }

  async listModels({ force = false } = {}) {
    if (!force && this._modelsFetchedAt && Date.now() - this._modelsFetchedAt < MODEL_CACHE_TTL_MS) {
      return getKnownCloudModels(this._scopeFingerprint);
    }
    if (this._listingModels) return this._listingModels;
    this._listingModels = (async () => {
      try {
        await this.connect();
        const created = await this.createSession(15000);
        if (created?.sessionId) {
          this._archiveOrQueueSession(created.sessionId, true);
        }
      } catch {
        // Keep this scope's latest known/static fallback list on transient failure.
      }
      return getKnownCloudModels(this._scopeFingerprint);
    })().finally(() => {
      this._listingModels = null;
    });
    return this._listingModels;
  }

  async setSessionModel(sessionId, configOptions, model) {
    const option = (configOptions || []).find((o) => o.configId === MODEL_CONFIG_ID);
    if (!option) {
      const ids = (configOptions || []).map((o) => o.configId || o.name).join(", ");
      throw new Error(`Devin Cloud did not return the ${MODEL_CONFIG_ID} option (got: ${ids || "none"})`);
    }
    const available = (option.options || []).map((o) => o.value);
    if (!available.includes(model.value)) {
      const err = new Error(
        `Devin Cloud model ${model.name} (${model.value}) is not offered by this session. ` +
          `Available values: ${available.join(", ")}`,
      );
      err.httpStatus = 400;
      throw err;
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

  async switchSessionModel(sessionId, model) {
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
        `Devin Cloud did not switch model to ${model.value} (current value: ${applied.currentValue})`,
      );
    }
  }

  _parkSlotForRecycle(entry, archive, { forceSleep = false } = {}) {
    if (!entry?.sessionId) return false;
    const limit = maxPooledSessions();
    const maxTurns = maxSlotTurns();
    const canKeep =
      recycleSlotsEnabled() &&
      (entry.slotTurns || 0) < maxTurns &&
      this.sessions.size + this.recycledSlots.length < limit &&
      !this.recycledSlots.some((s) => s.sessionId === entry.sessionId);

    if (canKeep) {
      const slot = {
        sessionId: entry.sessionId,
        cwd: resolveSessionCwd(entry.cwd || this.cwd),
        modelValue: entry.modelValue || "",
        slotTurns: Number(entry.slotTurns) || 0,
        slept: Boolean(entry.slept),
        sleepingAt: Number(entry.sleepingAt) || 0,
        seenMessageIds: entry.seenMessageIds instanceof Set ? entry.seenMessageIds : new Set(),
        lastUsedAt: entry.lastUsedAt || Date.now(),
      };
      if (forceSleep && !slot.slept && !this.closedByUser) {
        slot.slept = true;
        slot.sleepingAt = Date.now();
        void this.sleepSession(slot.sessionId).catch(() => undefined);
      }
      this.recycledSlots.push(slot);
      this._ensurePruneTimer();
      return true;
    }

    this._archiveOrQueueSession(entry.sessionId, archive);
    return false;
  }

  _takeRecycledSlot(preferredModelValue) {
    if (!recycleSlotsEnabled()) return null;
    const maxTurns = maxSlotTurns();
    // 1) Prefer an idle standby slot already using the same model, else any standby slot.
    if (this.recycledSlots.length > 0) {
      let idx = this.recycledSlots.findIndex(
        (s) => s.modelValue === preferredModelValue && (s.slotTurns || 0) < maxTurns,
      );
      if (idx === -1) {
        idx = this.recycledSlots.findIndex((s) => (s.slotTurns || 0) < maxTurns);
      }
      if (idx !== -1) {
        const [slot] = this.recycledSlots.splice(idx, 1);
        return slot;
      }
    }
    // 2) If our total active sessions have reached the fixed slot cap, reclaim
    //    the oldest idle non-busy session instead of creating a brand-new VM!
    const limit = maxPooledSessions();
    if (this.sessions.size >= limit) {
      let oldestKey = null;
      let oldestEntry = null;
      for (const [key, entry] of this.sessions.entries()) {
        if (entry.busy || entry.nativeTurn || (entry.slotTurns || 0) >= maxTurns) continue;
        if (!oldestEntry || entry.lastUsedAt < oldestEntry.lastUsedAt) {
          oldestKey = key;
          oldestEntry = entry;
        }
      }
      if (oldestKey && oldestEntry) {
        this.sessions.delete(oldestKey);
        return {
          sessionId: oldestEntry.sessionId,
          cwd: resolveSessionCwd(oldestEntry.cwd || this.cwd),
          modelValue: oldestEntry.modelValue || "",
          slotTurns: Number(oldestEntry.slotTurns) || 0,
          slept: Boolean(oldestEntry.slept),
          sleepingAt: Number(oldestEntry.sleepingAt) || 0,
          seenMessageIds: oldestEntry.seenMessageIds instanceof Set ? oldestEntry.seenMessageIds : new Set(),
          lastUsedAt: oldestEntry.lastUsedAt || Date.now(),
        };
      }
    }
    return null;
  }

  async _waitIfSuspending(entry, signal) {
    if (!entry?.slept || !entry.sleepingAt) return;
    const elapsed = Date.now() - entry.sleepingAt;
    const remaining = SLEEP_SETTLE_GUARD_MS - elapsed;
    if (remaining <= 0) return;
    await new Promise((resolve, reject) => {
      let timer = null;
      const onAbort = () => {
        if (timer) clearTimeout(timer);
        reject(new Error("Devin Cloud request aborted while waiting for session wake"));
      };
      if (signal?.aborted) {
        onAbort();
        return;
      }
      signal?.addEventListener("abort", onAbort, { once: true });
      timer = setTimeout(() => {
        signal?.removeEventListener("abort", onAbort);
        resolve();
      }, remaining);
    });
  }

  _pruneSessions(archive) {
    const now = Date.now();
    const ttl = sessionTtlMs();
    const sleepAfter = idleSleepMs();
    let changed = false;

    for (const [key, entry] of this.sessions.entries()) {
      if (entry.busy || entry.nativeTurn) continue;
      const idleFor = now - entry.lastUsedAt;
      if (idleFor > ttl) {
        this.sessions.delete(key);
        this._parkSlotForRecycle(entry, archive, { forceSleep: true });
        changed = true;
        continue;
      }
      // Put idle sessions to sleep after `idleSleepMs` (default 5 min) so they
      // release Devin's 10-concurrent-session cap while staying wakeable in ~3s!
      if (sleepAfter > 0 && !entry.slept && idleFor > sleepAfter && !this.closedByUser) {
        entry.slept = true;
        entry.sleepingAt = now;
        changed = true;
        void this.sleepSession(entry.sessionId).catch(() => undefined);
      }
    }

    // Put awake standby slots to sleep once idle past idleSleepMs, and retire
    // any standby slots exceeding maxSlotTurns or fixed pool cap.
    const limit = maxPooledSessions();
    const maxTurns = maxSlotTurns();
    const keptStandby = [];
    for (const slot of this.recycledSlots) {
      if ((slot.slotTurns || 0) >= maxTurns) {
        changed = true;
        this._archiveOrQueueSession(slot.sessionId, archive);
        continue;
      }
      if (sleepAfter > 0 && !slot.slept && now - slot.lastUsedAt > sleepAfter && !this.closedByUser) {
        slot.slept = true;
        slot.sleepingAt = now;
        changed = true;
        void this.sleepSession(slot.sessionId).catch(() => undefined);
      }
      keptStandby.push(slot);
    }
    this.recycledSlots = keptStandby;

    // Enforce hard total slot cap (active sessions + standby recycled slots <= limit)
    while (this.sessions.size + this.recycledSlots.length > limit) {
      if (this.recycledSlots.length > 0) {
        const dropped = this.recycledSlots.shift();
        changed = true;
        if (dropped?.sessionId) {
          this._archiveOrQueueSession(dropped.sessionId, archive);
        }
        continue;
      }
      let oldestKey = null;
      let oldestTime = Infinity;
      for (const [key, entry] of this.sessions.entries()) {
        if (!entry.busy && !entry.nativeTurn && entry.lastUsedAt < oldestTime) {
          oldestTime = entry.lastUsedAt;
          oldestKey = key;
        }
      }
      if (!oldestKey) break;
      const evicted = this.sessions.get(oldestKey);
      this.sessions.delete(oldestKey);
      changed = true;
      if (evicted) {
        this._archiveOrQueueSession(evicted.sessionId, archive);
      }
    }
    if (changed) this._savePersistedSessions();
  }

  _evictSession(poolKey, archive, { recycle = true } = {}) {
    const existing = this.sessions.get(poolKey);
    if (!existing || existing.busy || existing.nativeTurn) return;
    this.sessions.delete(poolKey);
    if (recycle) {
      this._parkSlotForRecycle(existing, archive);
    } else {
      this._archiveOrQueueSession(existing.sessionId, archive);
    }
    this._savePersistedSessions();
  }

  resolveNativeToolResult(toolCallId, text, isError = false) {
    const wanted = String(toolCallId || "");
    for (const [key, call] of this.nativeCalls) {
      if (call.id !== wanted && call.toolCallId !== wanted && call.requestId !== wanted) continue;
      this.nativeCalls.delete(key);
      call.resolve(mcpToolResult(text, isError));
      return true;
    }
    return false;
  }

  _promptOnSession({
    sessionId,
    promptText,
    promptBlocks = null,
    onText,
    onThought = null,
    onNativeToolCall = null,
    onPermissionCancelled = null,
    nativeMcp = false,
    cwd = this.cwd,
    signal,
    timeoutMs,
    priorMessageIds = null,
  }) {
    let continuationResolve;
    let continuationReject;
    const continuation = new Promise((resolve, reject) => {
      continuationResolve = resolve;
      continuationReject = reject;
    });
    // The caller may not be awaiting this yet when the socket drops.
    continuation.catch(() => undefined);

    const initial = new Promise((resolve, reject) => {
      let settled = false;
      let initialResolved = false;
      let nativePaused = false;
      let promptAccepted = false;
      let promptAcked = false;
      const earlyOutput = [];
      let pendingIdleStopReason = null;
      let started = false;
      let sawWorking = false;
      let gotMessage = false;
      let allText = "";
      let allThought = "";
      let lastMessageId = null;
      let currentOnText = onText;
      let currentOnThought = onThought;
      let currentOnNativeToolCall = onNativeToolCall;
      const turnToken = Symbol("devin-cloud-turn");
      const turnTimeout = Number(timeoutMs);
      let activityTimer = null;
      let postResumeSettleTimer = null;
      let promptRpcHandle = null;
      let resumeAttempts = 0;
      let resuming = false;
      let reconnecting = false;
      let resumeInterruptedBy = null;
      let sawPostResumeActivity = false;
      let replaying = false;
      let replayPending = false;
      let turnUserMessageId = "";
      let sawCurrentTurnBoundaryInReplay = false;
      const MAX_MIDSTREAM_RESUME_ATTEMPTS = 2;
      const messages = new Map();
      const thoughts = new Map();
      const replayMessages = new Map();
      const replayThoughts = new Map();
      const turnMessageIds = new Set();
      const nativeCalls = [];

      const clearPostResumeSettleTimer = () => {
        if (postResumeSettleTimer) {
          clearTimeout(postResumeSettleTimer);
          postResumeSettleTimer = null;
        }
      };

      const cleanup = () => {
        if (activityTimer) {
          clearTimeout(activityTimer);
          activityTimer = null;
        }
        clearPostResumeSettleTimer();
        if (promptRpcHandle) {
          promptRpcHandle.cancel();
          promptRpcHandle = null;
        }
        if (signal) signal.removeEventListener("abort", onAbort);
        if (this.turns.get(sessionId)?.token === turnToken) {
          this.turns.delete(sessionId);
        }
      };

      const armActivityTimer = () => {
        if (settled) return;
        if (activityTimer) {
          clearTimeout(activityTimer);
          activityTimer = null;
        }
        if (!Number.isFinite(turnTimeout) || turnTimeout <= 0) return;
        activityTimer = setTimeout(() => {
          void this.cancelSession(sessionId).catch(() => undefined);
          const err = new Error(`Devin Cloud turn had no activity for ${timeoutMs} ms`);
          err.httpStatus = 504;
          fail(err);
        }, turnTimeout);
      };

      const resultFor = (stopReason) => ({
        text: allText,
        thought: allThought,
        stopReason: typeof stopReason === "string" && stopReason ? stopReason : "end_turn",
        sessionId,
        messageIds: turnMessageIds,
      });

      const finish = (stopReason) => {
        if (settled) return;
        settled = true;
        cleanup();
        const result = resultFor(stopReason);
        if (initialResolved) continuationResolve(result);
        else {
          initialResolved = true;
          resolve(result);
        }
      };

      const fail = (error) => {
        if (settled) return;
        settled = true;
        cleanup();
        const err = error instanceof Error ? error : new Error(String(error));
        if (turnMessageIds.size > 0) err._messageIds = [...turnMessageIds];
        if (!err.httpStatus) err.httpStatus = classifyErrorStatus(err);
        if (initialResolved) continuationReject(err);
        else {
          initialResolved = true;
          reject(err);
        }
      };

      const emitDelta = (messageId, delta) => {
        if (!delta) return;
        if (
          lastMessageId !== null &&
          lastMessageId !== messageId &&
          allText &&
          !allText.endsWith("\n")
        ) {
          allText += "\n";
          try {
            currentOnText?.("\n");
          } catch {
            // A consumer error must not break the protocol loop.
          }
        }
        lastMessageId = messageId;
        allText += delta;
        try {
          currentOnText?.(delta);
        } catch {
          // ignore consumer callback errors
        }
      };

      const emitThoughtDelta = (delta) => {
        if (!delta) return;
        allThought += delta;
        try {
          currentOnThought?.(delta);
        } catch {
          // ignore consumer callback errors
        }
      };

      const collectReplayUpdate = (store, update, isChunk, piece, hasContent) => {
        const rawId = update.messageId || update._meta?.["cognition.ai/eventId"] || "";
        const key = rawId || (store === replayMessages ? "assistant" : "thought");
        let state = store.get(key);
        if (!state) {
          state = { text: "" };
          store.set(key, state);
        }
        // ACP replay sends a whole-message reset before replayed chunks. A
        // non-chunk update replaces the content, while chunks append to it.
        if (isChunk) state.text += piece;
        else if (hasContent) state.text = piece;
        state.rawId = rawId;
      };

      const flushReplay = () => {
        let matched = false;
        let sawActiveTurn = sawCurrentTurnBoundaryInReplay;
        // When our prompt ID is known but missing from the replay, only message
        // IDs can identify this turn: an older answer may share the same prefix.
        const requireIdMatch = Boolean(turnUserMessageId) && !sawCurrentTurnBoundaryInReplay;

        // Process replayed thoughts first so a turn that disconnected after
        // emitting thoughts (before any visible text) establishes the active
        // turn boundary and does NOT drop the newly completed answer text!
        for (const [thoughtId, replay] of replayThoughts) {
          const piece = replay.text;
          if (!piece) continue;
          const state = thoughts.get(thoughtId);
          let delta = "";
          if (state?.emitted && piece.startsWith(state.emitted) && (replay.rawId || !requireIdMatch)) {
            delta = piece.slice(state.emitted.length);
            sawActiveTurn = true;
          } else if (!requireIdMatch && !state?.emitted && allThought && piece.startsWith(allThought)) {
            delta = piece.slice(allThought.length);
            sawActiveTurn = true;
          } else if (sawActiveTurn && !state?.emitted) {
            delta = piece;
          } else {
            continue;
          }
          const nextState = state || { emitted: "" };
          nextState.emitted = piece;
          thoughts.set(thoughtId, nextState);
          if (replay.rawId) turnMessageIds.add(replay.rawId);
          started = true;
          matched = true;
          if (delta) emitThoughtDelta(delta);
        }

        // Process replayed assistant messages in chronological order: once the
        // active turn boundary is matched (by user message ID, prior thought,
        // or prefix match), any subsequent brand-new message in the same turn
        // is also emitted cleanly instead of being dropped.
        for (const [messageId, replay] of replayMessages) {
          const piece = replay.text;
          if (!piece) continue;
          const state = messages.get(messageId);
          let delta = "";
          if (state?.emitted && piece.startsWith(state.emitted) && (replay.rawId || !requireIdMatch)) {
            delta = piece.slice(state.emitted.length);
            sawActiveTurn = true;
          } else if (!requireIdMatch && !state?.emitted && allText && piece.startsWith(allText)) {
            delta = piece.slice(allText.length);
            sawActiveTurn = true;
          } else if (sawActiveTurn && !state?.emitted) {
            delta = piece;
          } else {
            continue;
          }
          const nextState = state || { emitted: "" };
          nextState.emitted = piece;
          messages.set(messageId, nextState);
          if (replay.rawId) turnMessageIds.add(replay.rawId);
          gotMessage = true;
          started = true;
          matched = true;
          if (delta) emitDelta(messageId, delta);
        }

        replayMessages.clear();
        replayThoughts.clear();
        if (matched) {
          sawPostResumeActivity = true;
          clearPostResumeSettleTimer();
        }
        return matched;
      };

      const handleAgentUpdate = (update, isChunk) => {
        const rawId = update.messageId || update._meta?.["cognition.ai/eventId"] || "";
        if (rawId && priorMessageIds && priorMessageIds.has(rawId)) return;
        const hasContent = Object.hasOwn(update, "content");
        const piece = textFromContent(update.content);
        if (replaying) {
          collectReplayUpdate(replayMessages, update, isChunk, piece, hasContent);
          return;
        }
        gotMessage = true;
        started = true;
        const messageId = rawId || "assistant";
        if (rawId) turnMessageIds.add(rawId);
        let state = messages.get(messageId);
        if (!state) {
          state = { emitted: "" };
          messages.set(messageId, state);
        }
        if (!piece) return;
        if (isChunk) {
          state.emitted += piece;
          emitDelta(messageId, piece);
          return;
        }
        let delta = "";
        if (piece.startsWith(state.emitted)) delta = piece.slice(state.emitted.length);
        else if (!state.emitted && allText && piece.startsWith(allText)) delta = piece.slice(allText.length);
        else if (!state.emitted) delta = piece;
        if (delta) {
          state.emitted = piece;
          emitDelta(messageId, delta);
        } else if (!state.emitted && piece) {
          state.emitted = piece;
        }
      };

      const handleThoughtUpdate = (update, isChunk) => {
        const rawId = update.messageId || update._meta?.["cognition.ai/eventId"] || "";
        if (rawId && priorMessageIds && priorMessageIds.has(rawId)) return;
        const hasContent = Object.hasOwn(update, "content") || Object.hasOwn(update, "thought");
        const piece = textFromContent(update.content ?? update.thought);
        if (replaying) {
          collectReplayUpdate(replayThoughts, update, isChunk, piece, hasContent);
          return;
        }
        started = true;
        const thoughtId = rawId || "thought";
        if (rawId) turnMessageIds.add(rawId);
        let state = thoughts.get(thoughtId);
        if (!state) {
          state = { emitted: "" };
          thoughts.set(thoughtId, state);
        }
        if (!piece) return;
        if (isChunk) {
          state.emitted += piece;
          emitThoughtDelta(piece);
          return;
        }
        let delta = "";
        if (piece.startsWith(state.emitted)) delta = piece.slice(state.emitted.length);
        else if (!state.emitted && allThought && piece.startsWith(allThought)) delta = piece.slice(allThought.length);
        else if (!state.emitted) delta = piece;
        if (delta) {
          state.emitted = piece;
          emitThoughtDelta(delta);
        } else if (!state.emitted && piece) {
          state.emitted = piece;
        }
      };

      const applyOutput = (update) => {
        const kind = update.sessionUpdate;
        if (kind === "agent_message_chunk") handleAgentUpdate(update, true);
        else if (kind === "agent_message") handleAgentUpdate(update, false);
        else if (kind === "agent_thought_chunk") handleThoughtUpdate(update, true);
        else if (kind === "agent_thought") handleThoughtUpdate(update, false);
      };

      const flushEarlyOutput = () => {
        for (const update of earlyOutput.splice(0)) applyOutput(update);
      };

      const pauseForNativeCall = () => {
        if (nativePaused || initialResolved || settled) return;
        nativePaused = true;
        if (signal) signal.removeEventListener("abort", onAbort);
        setTimeout(() => {
          if (initialResolved || settled) return;
          initialResolved = true;
          resolve({
            ...resultFor("tool-calls"),
            stopReason: "tool-calls",
            nativeToolCalls: nativeCalls.slice(),
            continuation,
          });
        }, 0);
      };

      const nativeCall = (info) => {
        if (!nativeMcp) {
          return Promise.reject(new Error("Native MCP is not enabled for this session"));
        }
        const requestId = String(info.requestId || `mcp-${Date.now()}-${Math.random()}`);
        const id = String(info.toolCallId || `call_dc_${requestId.replace(/[^a-zA-Z0-9_-]/g, "_")}`);
        const call = {
          // OpenAI's streaming tool-call protocol uses a per-turn zero-based
          // index so clients can merge argument deltas from parallel calls.
          index: nativeCalls.length,
          id,
          toolCallId: String(info.toolCallId || ""),
          requestId,
          name: String(info.name || ""),
          argumentsObj: info.argumentsObj && typeof info.argumentsObj === "object" ? info.argumentsObj : {},
          argumentsJson: JSON.stringify(info.argumentsObj && typeof info.argumentsObj === "object" ? info.argumentsObj : {}),
        };
        nativeCalls.push(call);
        const key = `${sessionId}:${requestId}`;
        const resultPromise = new Promise((resolveCall, rejectCall) => {
          this.nativeCalls.set(key, { ...call, resolve: resolveCall, reject: rejectCall });
        });
        try {
          currentOnNativeToolCall?.(call);
        } catch {
          // Consumer callbacks must not break the ACP request.
        }
        pauseForNativeCall();
        return resultPromise;
      };

      const onAbort = () => {
        void this.cancelSession(sessionId).catch(() => undefined);
        const err = new Error("Devin Cloud request aborted");
        err._aborted = true;
        // A missing socket is tolerated here because the caller may be using
        // a transport adapter that does not expose readyState. A known closed
        // socket must still follow the normal orphan-session cleanup path.
        if (this.ws && !isOpen(this.ws)) err._transport = true;
        fail(err);
      };

      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
      }
      armActivityTimer();

      const onDisconnect = (disconnectError) => {
        // Only attempt mid-stream `session/resume` recovery once the prompt has
        // already been accepted/started AND some content was already emitted
        // (pre-first-byte drops are handled cleanly by outer full-turn retry).
        const hasEmittedContent = Boolean(gotMessage || allText || allThought);
        if (
          settled ||
          (nativeMcp && nativeCalls.length > 0) ||
          !hasEmittedContent ||
          signal?.aborted ||
          this.closedByUser
        ) {
          return false;
        }
        // connect() retries dropped sockets itself, so they cost no resume attempt.
        if (reconnecting) return true;
        if (resumeAttempts >= MAX_MIDSTREAM_RESUME_ATTEMPTS) return false;
        if (resuming) {
          // The running recovery starts the next attempt when it unwinds.
          resumeInterruptedBy = disconnectError;
          return true;
        }
        resumeAttempts += 1;
        resuming = true;
        sawPostResumeActivity = false;
        replaying = false;
        sawCurrentTurnBoundaryInReplay = false;
        replayMessages.clear();
        replayThoughts.clear();
        promptRpcHandle = null;
        clearPostResumeSettleTimer();
        armActivityTimer();

        void (async () => {
          try {
            reconnecting = true;
            try {
              await this.connect();
            } finally {
              reconnecting = false;
            }
            if (settled || signal?.aborted || this.closedByUser) return;
            if (!isOpen(this.ws)) {
              resumeInterruptedBy = disconnectError;
              return;
            }
            const resumeSession = (replayFrom = null) => this._rpc(
              "session/resume",
              {
                sessionId,
                cwd: resolveSessionCwd(cwd),
                mcpServers: nativeMcp
                  ? [{ type: "acp", name: "magpie-local-tools", serverId: this.nativeMcpServerId }]
                  : [],
                ...(replayFrom ? { replayFrom } : {}),
              },
              15000,
            );
            const resumeRes = await resumeSession();
            if (settled || signal?.aborted || this.closedByUser || resumeInterruptedBy) return;
            promptAccepted = true;
            armActivityTimer();
            const statusEnum = String(resumeRes?._meta?.["cognition.ai/statusEnum"] || "").toLowerCase();
            const stillWorking = statusEnum === "working" || statusEnum === "running";
            if (!stillWorking && !sawPostResumeActivity) {
              // A resume without replay only synchronizes current state. If
              // Devin completed the turn while the socket was down, request a
              // full replay and extract only the active response. Historical
              // messages are buffered so they never duplicate streamed text.
              replaying = true;
              replayPending = true;
              sawCurrentTurnBoundaryInReplay = false;
              replayMessages.clear();
              replayThoughts.clear();
              const replayRes = await resumeSession({ type: "start" });
              const replayMatched = replaying ? flushReplay() : sawPostResumeActivity;
              replaying = false;
              if (settled || signal?.aborted || this.closedByUser) return;
              const replayStatus = String(replayRes?._meta?.["cognition.ai/statusEnum"] || "").toLowerCase();
              const replayStillWorking = replayStatus === "working" || replayStatus === "running";
              if (replayMatched && !replayStillWorking && (gotMessage || allText || allThought)) {
                finish(replayRes?.stopReason || "end_turn");
                return;
              }
              if (resumeInterruptedBy) return;
              if (!replayMatched && !replayStillWorking) {
                fail(disconnectError);
              }
            }
          } catch (reconnectErr) {
            replayMessages.clear();
            replayThoughts.clear();
            if (!resumeInterruptedBy) fail(reconnectErr || disconnectError);
          } finally {
            replaying = false;
            replayPending = false;
            resuming = false;
            const interruptedBy = resumeInterruptedBy;
            resumeInterruptedBy = null;
            if (interruptedBy && !settled && !onDisconnect(interruptedBy)) fail(interruptedBy);
          }
        })();
        return true;
      };

      this.turns.set(sessionId, {
        token: turnToken,
        onDisconnect,
        handle: (update) => {
          armActivityTimer();
          const kind = update?.sessionUpdate;
          const eventType = update?._meta?.["cognition.ai/eventType"];
          const statusEnum = update?._meta?.["cognition.ai/statusEnum"];
          if (eventType === "devin_suspended") {
            // Asynchronous suspension from a prior sleepSession() call must
            // never prematurely terminate the new turn.
            return;
          }
          if (eventType === "status_update" && statusEnum === "working") {
            flushEarlyOutput();
            started = true;
            sawWorking = true;
            if (resumeAttempts > 0 && !replaying) {
              sawPostResumeActivity = true;
              clearPostResumeSettleTimer();
            }
            return;
          }
          if (kind === "user_message_chunk" || kind === "user_message") {
            const rawUserId = update.messageId || update._meta?.["cognition.ai/eventId"] || "";
            if (replaying) {
              if (turnUserMessageId && rawUserId === turnUserMessageId) {
                // Discard all earlier turns' replayed messages before our prompt.
                replayMessages.clear();
                replayThoughts.clear();
                sawCurrentTurnBoundaryInReplay = true;
              }
              return;
            }
            if (rawUserId && !turnUserMessageId) turnUserMessageId = rawUserId;
            // Anything buffered before our own prompt belongs to an earlier turn.
            earlyOutput.length = 0;
            started = true;
            return;
          }
          if (kind === "replay_complete") {
            if (replaying) {
              flushReplay();
              replaying = false;
            }
            return;
          }
          if (replaying && kind === "state_update") return;
          // ACP permits output before the `session/prompt` response, but output
          // here may also trail from the previous turn. Buffer it until this
          // turn is confirmed; an idle first means it was the previous turn's.
          if (!started && !promptAccepted && !promptAcked) {
            if (
              kind === "agent_message_chunk" ||
              kind === "agent_message" ||
              kind === "agent_thought_chunk" ||
              kind === "agent_thought"
            ) {
              earlyOutput.push(update);
            } else if (kind === "state_update" && update.state === "idle") {
              earlyOutput.length = 0;
            } else if (kind === "state_update" && update.state) {
              flushEarlyOutput();
              started = true;
            }
            return;
          }
          if (kind === "state_update") {
            if (update.state === "idle") {
              // During mid-stream `session/resume`, Devin emits an initial
              // `state_update: idle` (without stopReason) when a turn finished
              // offline — do not falsely treat that as a complete response.
              // Until the replay matches this turn, even a stopReason must not
              // complete it: the text streamed so far may be truncated.
              if (resumeAttempts > 0 && !sawPostResumeActivity && (replayPending || !update.stopReason)) {
                return;
              }
              if ((gotMessage || allText || allThought) && (resumeAttempts === 0 || sawPostResumeActivity || Boolean(update.stopReason))) {
                finish(update.stopReason);
              } else if (started && Boolean(update.stopReason)) {
                // When Devin rejects `session/prompt` (e.g. -32001 concurrent
                // session limit) or finishes an async prior suspension, it can
                // emit `state_update: idle` with 0 output before our prompt
                // actually runs or errors. Only accept an empty idle once the
                // RPC has accepted AND either refusal occurred or agent worked.
                if (promptAccepted && (sawWorking || update.stopReason === "refusal")) {
                  finish(update.stopReason);
                } else if (!promptAccepted) {
                  pendingIdleStopReason = update.stopReason;
                }
              }
              return;
            }
            started = true;
            if (resumeAttempts > 0) {
              sawPostResumeActivity = true;
              clearPostResumeSettleTimer();
            }
            return;
          }
          if (kind === "agent_message_chunk" || kind === "agent_message" || kind === "agent_thought_chunk" || kind === "agent_thought") {
            if (resumeAttempts > 0 && !replaying) {
              sawPostResumeActivity = true;
              clearPostResumeSettleTimer();
            }
          }
          applyOutput(update);
        },
        nativeCall,
        setOnText: (callback) => {
          currentOnText = callback;
        },
        setOnThought: (callback) => {
          currentOnThought = callback;
        },
        setOnNativeToolCall: (callback) => {
          currentOnNativeToolCall = callback;
        },
        onPermissionCancelled: (toolLabel) => {
          try {
            onPermissionCancelled?.(toolLabel);
          } catch {
            // ignore trace hook errors
          }
        },
        fail,
      });

      this._ensureHeartbeatTimer();

      const prompt = Array.isArray(promptBlocks) && promptBlocks.length > 0
        ? promptBlocks
        : buildAcpPromptBlocks(promptText);

      // Turn liveness is governed solely by `activityTimer` (reset on every
      // `session/update` and disabled when `timeoutMs === 0`), avoiding any
      // conflict with a fixed non-resettable RPC timeout on long goals.
      const handle = this._rpcWithHandle("session/prompt", { sessionId, prompt }, 0, () => {
        promptAcked = true;
        if (!settled) flushEarlyOutput();
      });
      promptRpcHandle = handle;
      handle.promise
        .then((result) => {
          // Save the ID even if the socket dropped right after this response.
          if (result?.messageId) turnUserMessageId = String(result.messageId);
          if (promptRpcHandle !== handle) return;
          promptRpcHandle = null;
          promptAccepted = true;
          if (!settled) flushEarlyOutput();
          armActivityTimer();
          if (!settled && pendingIdleStopReason !== null) {
            const reason = pendingIdleStopReason;
            pendingIdleStopReason = null;
            setTimeout(() => {
              if (!settled) finish(reason);
            }, 100);
            return;
          }
          if (!settled && result && typeof result.stopReason === "string") {
            setTimeout(() => {
              if (!settled) finish(result.stopReason);
            }, 300);
          }
        })
        .catch((error) => {
          if (promptRpcHandle !== handle) return;
          promptRpcHandle = null;
          if (resuming) return;
          fail(error);
        });
    });
    initial.continuation = continuation;
    return initial;
  }

  async _sendChunkedPrompt({
    sessionId,
    promptText,
    images = [],
    isFreshSession = false,
    onText,
    onThought = null,
    onNativeToolCall = null,
    onPermissionCancelled = null,
    nativeMcp = false,
    cwd = this.cwd,
    signal,
    timeoutMs,
    priorMessageIds = null,
    trace = null,
  }) {
    const chunks = splitPromptIntoChunks(promptText, { isFreshSession });
    const seenIds = priorMessageIds instanceof Set ? priorMessageIds : new Set();

    if (trace) {
      trace.layer2_compiled = {
        ...(trace.layer2_compiled || {}),
        chunkCount: chunks.length,
        chunkSizes: chunks.map((c) => ({
          chars: c.length,
          bytes: Buffer.byteLength(c, "utf8"),
        })),
      };
      trace.layer3_acp.timingsMs.intermediateChunksMs = [];
    }

    // Deliver intermediate chunks (if any) sequentially on the same session so
    // Devin Cloud never middle-truncates (>60KB) or rejects follow-ups (>30K chars).
    // Intermediate ACK replies are swallowed and never emitted to the API caller.
    for (let i = 0; i < chunks.length - 1; i += 1) {
      const tChunk = Date.now();
      const ackRes = await this._promptOnSession({
        sessionId,
        promptText: chunks[i],
        promptBlocks: buildAcpPromptBlocks(chunks[i]),
        onText: null,
        onThought: null,
        onNativeToolCall: null,
        onPermissionCancelled: (label) => {
          trace?.layer3_acp?.permissionRequestsCancelled?.push(`chunk${i + 1}:${label}`);
          onPermissionCancelled?.(label);
        },
        nativeMcp: false,
        cwd,
        signal,
        timeoutMs: timeoutMs > 0 ? Math.min(timeoutMs, 120_000) : 120_000,
        priorMessageIds: seenIds.size > 0 ? seenIds : null,
      });
      if (trace) {
        const chunkMeta = {
          chunk: i + 1,
          ms: Date.now() - tChunk,
          ackChars: String(ackRes?.text || "").length,
        };
        if (traceContentEnabled()) {
          chunkMeta.ackPreview = String(ackRes?.text || "").slice(0, 120);
        }
        trace.layer3_acp.timingsMs.intermediateChunksMs.push(chunkMeta);
      }
      if (ackRes?.messageIds) {
        for (const id of ackRes.messageIds) seenIds.add(id);
      }
    }

    const finalText = chunks[chunks.length - 1];
    const tFinal = Date.now();
    let ttftMs = null;
    const markFirstToken = () => {
      if (ttftMs === null) ttftMs = Date.now() - tFinal;
    };
    const finalRes = await this._promptOnSession({
      sessionId,
      promptText: finalText,
      promptBlocks: buildAcpPromptBlocks(finalText, images),
      onText: onText
        ? (d) => {
            markFirstToken();
            onText(d);
          }
        : null,
      onThought: onThought
        ? (d) => {
            markFirstToken();
            onThought(d);
          }
        : null,
      onNativeToolCall,
      onPermissionCancelled: (label) => {
        trace?.layer3_acp?.permissionRequestsCancelled?.push(`final:${label}`);
        onPermissionCancelled?.(label);
      },
      nativeMcp,
      cwd,
      signal,
      timeoutMs,
      priorMessageIds: seenIds.size > 0 ? seenIds : null,
    });
    if (trace) {
      trace.layer3_acp.timingsMs.finalChunkTtftMs = ttftMs;
      trace.layer3_acp.timingsMs.finalChunkTotalMs = Date.now() - tFinal;
      trace.layer3_acp.rawThoughtChars = (finalRes?.thought || "").length;
      trace.layer3_acp.rawAgentTextChars = (finalRes?.text || "").length;
      if (traceContentEnabled()) {
        const rawTxt = String(finalRes?.text || "");
        trace.layer3_acp.rawAgentPreview =
          rawTxt.length <= 1000
            ? rawTxt
            : `${rawTxt.slice(0, 500)}\n...[${rawTxt.length - 1000} chars omitted]...\n${rawTxt.slice(-500)}`;
      }
      trace.layer3_acp.stopReason = finalRes?.stopReason || "end_turn";
    }
    if (finalRes?.messageIds) {
      for (const id of finalRes.messageIds) seenIds.add(id);
    }
    return finalRes;
  }

  /**
   * Low-level single-turn helper (creates a fresh cloud session).
   */
  async chat({
    model,
    promptText,
    images = [],
    onText,
    onThought,
    signal,
    timeoutMs = defaultTurnTimeoutMs(),
    archive = process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0",
  } = {}) {
    const spec = typeof model === "string" ? resolveCloudModel(model, this._scopeFingerprint) : model;
    await this.connect();

    const created = await this.createSession();
    const sessionId = created.sessionId;
    try {
      await this.setSessionModel(sessionId, created.configOptions, spec);
      const result = await this._sendChunkedPrompt({
        sessionId,
        promptText,
        images,
        isFreshSession: true,
        onText,
        onThought,
        cwd: this.cwd,
        signal,
        timeoutMs,
      });
      this._archiveOrQueueSession(sessionId, archive);
      return result;
    } catch (error) {
      this._archiveOrQueueSession(sessionId, archive);
      throw error;
    }
  }

  /**
   * High-level bridged conversation turn with session reuse, incremental tool
   * diffs, proactive 30K follow-up rollover, multimodal image blocks, and
   * structured local tool-call parsing.
   *
   * Returns { text, thought, toolCalls, stopReason, sessionId, reusedSession }.
   */
  async chatBridged({
    model,
    canonical,
    onText,
    onThought,
    onToolCall,
    signal,
    timeoutMs = defaultTurnTimeoutMs(),
    archive = process.env.MAGPIE_DEVIN_CLOUD_ARCHIVE !== "0",
    allowTools = toolsEnabled(),
    reuseSessions = reuseSessionsEnabled(),
    singleSession = singleSessionEnabled(),
    trace = null,
  } = {}) {
    const spec = typeof model === "string" ? resolveCloudModel(model, this._scopeFingerprint) : model;
    const tConnect = Date.now();
    await this.connect();
    if (trace) trace.layer3_acp.timingsMs.connectMs = Date.now() - tConnect;
    this._pruneSessions(archive);

    const nativeMcp = this.nativeMcpSupported() && allowTools && canonical.tools.length > 0;
    const hasTools = Boolean((nativeMcp || allowTools) && canonical.toolChoice.mode !== "none" && canonical.tools.length > 0);
    const modeTag = hasTools ? "tools" : "plain";
    const messageHashes = computeMessageHashes(canonical.messages);
    const currentSystemBytes = Buffer.byteLength(canonical.system || "", "utf8");
    const currentSystemHash = computeSystemPromptHash(canonical.system || "");

    // Lightweight 0-tool single-turn side requests (titles, classifiers,
    // suggestions) share a dedicated per-model worker session instead of
    // creating & archiving a fresh cloud VM session every time.
    const usePlainWorker = isPlainWorkerCandidate(canonical, hasTools, {
      reuseSessions,
      singleSession,
    });

    // Key by model + conversation identity + tools-vs-plain mode (NOT exact
    // tool list hash). For plain (0-tool) sessions, tag with the full
    // normalized system prompt hash so distinct background callers sharing the
    // same session header (e.g. Claude Desktop auto-mode classifier vs title
    // maker) never evict each other and edits beyond 512 bytes are detected.
    const plainSysTag = hasTools ? "" : `:${currentSystemHash.slice(0, 12)}`;
    const poolKey = singleSession
      ? `${spec.value}\u0000single`
      : usePlainWorker
        ? `${spec.value}\u0000plain-worker\u0000${canonical.sessionHint || "global"}\u0000${currentSystemHash.slice(0, 12)}`
        : canonical.sessionHint
          ? `${spec.value}\u0000hint:${canonical.sessionHint}\u0000${modeTag}${plainSysTag}`
          : `${spec.value}\u0000first:${firstUserMessageHash(canonical.messages)}\u0000${modeTag}${plainSysTag}`;

    const waitForInFlightCreate = async () => {
      while (this._creatingSessions.has(poolKey)) {
        const pendingCreate = this._creatingSessions.get(poolKey);
        if (!signal) {
          await pendingCreate;
        } else {
          if (signal.aborted) throw new Error("Devin Cloud request aborted while queued");
          await new Promise((resolve, reject) => {
            const onAbort = () => reject(new Error("Devin Cloud request aborted while queued"));
            signal.addEventListener("abort", onAbort, { once: true });
            pendingCreate.finally(() => {
              signal.removeEventListener("abort", onAbort);
              resolve();
            });
          });
        }
      }
    };

    const runAttempt = async (allowReuse) => {
      let entry = null;
      let reusedSession = false;
      let recycledSlot = false;
      let wokeFromSleep = false;
      let protocolRefreshed = false;
      let ephemeral = !reuseSessions;
      let compiled;
      let resumeNative = false;
      let nextDeclaredTools = buildDeclaredToolsMap(hasTools ? canonical.tools : []);
      let promptMode = "full";
      let matchStatus = "new";
      let tracedToolDiff = null;
      const tQueue = Date.now();

      if (reuseSessions) {
        // Keep the check-then-lock critical section synchronous (zero awaits
        // when unlocked) so concurrent first-turn requests cannot both miss
        // `_creatingSessions` and race into duplicate `createSession()` calls.
        while (this._creatingSessions.has(poolKey) || this.sessions.get(poolKey)?.busy) {
          if (this._creatingSessions.has(poolKey)) {
            await waitForInFlightCreate();
            continue;
          }
          const busyEntry = this.sessions.get(poolKey);
          if (busyEntry?.busy) {
            await this._waitForSessionIdle(busyEntry, signal, timeoutMs);
          }
        }
        if (!allowReuse && this.sessions.has(poolKey)) {
          // Another request took this key while this one was failing. Retire its
          // idle session, or stay out of the pool if it cannot be retired.
          this._evictSession(poolKey, archive);
          ephemeral = this.sessions.has(poolKey);
        }
        const existing = allowReuse ? this.sessions.get(poolKey) : null;
        if (trace) trace.layer3_acp.timingsMs.queueWaitMs = Date.now() - tQueue;
        if (existing) {
          if (existing && nativeMcp && existing.nativeTurn) {
            const pending = existing.nativeTurn.calls || [];
            const supplied = new Map(
              canonical.messages
                .filter((message) => message?.role === "tool" && message.toolCallId)
                .map((message) => [String(message.toolCallId), message]),
            );
            const matched = pending.filter((call) => supplied.has(String(call.id)));
            if (matched.length === pending.length && matched.length > 0) {
              for (const call of matched) {
                const result = supplied.get(String(call.id));
                this.resolveNativeToolResult(call.id, result.text, result.isError);
              }
              entry = existing;
              reusedSession = true;
              resumeNative = true;
              compiled = compileDeltaPrompt(canonical, [], allowTools, true, null, existing.toolTag);
            } else {
              throw new Error(
                "Devin Cloud is waiting for local tool results on this conversation",
              );
            }
          }

          if (existing && !resumeNative && !existing.busy && !existing.nativeTurn) {
            if (usePlainWorker && existing.isPlainWorker) {
              if ((existing.workerTurns || 0) < PLAIN_WORKER_MAX_TURNS) {
                const full = compileFullPrompt(canonical, false, false, existing.toolTag);
                const resetText =
                  "[NEW INDEPENDENT REQUEST — IGNORE ALL PRIOR MESSAGES IN THIS SESSION]\n\n" +
                  full.promptText;
                entry = existing;
                reusedSession = true;
                promptMode = "plain-worker";
                matchStatus = `plain_worker_turn_${(existing.workerTurns || 0) + 1}`;
                compiled = {
                  ...full,
                  promptText: resetText,
                  promptBlocks: buildAcpPromptBlocks(resetText, full.images),
                };
              } else {
                matchStatus = "worker_turn_limit";
              }
            } else {
              const systemDrifted =
                typeof existing.systemHash === "string" && existing.systemHash
                  ? existing.systemHash !== currentSystemHash
                  : typeof existing.systemBytes === "number" &&
                    Math.abs(currentSystemBytes - existing.systemBytes) > 4096;
              const matchIdx = systemDrifted
                ? -1
                : findLastAssistantMatchIndex(
                    canonical.messages,
                    existing.lastAssistant,
                  );

              if (matchIdx >= 0 && matchIdx < canonical.messages.length - 1) {
                const deltaMessages = canonical.messages.slice(matchIdx + 1);
                if (deltaMessages.length > 0) {
                  const toolDiff = hasTools
                    ? diffDeclaredTools(existing.declaredTools, canonical.tools)
                    : null;
                  tracedToolDiff = toolDiff
                    ? {
                        addedOrUpdated: toolDiff.addedOrUpdated.map((t) => t.name),
                        removed: toolDiff.removed,
                      }
                    : null;
                  const refreshInterval = protocolRefreshInterval();
                  const needsRefresh =
                    hasTools &&
                    !nativeMcp &&
                    ((refreshInterval > 0 && (existing.turnsSinceProtocolRefresh || 0) >= refreshInterval) ||
                      (existing.permissionCancelsSinceRefresh || 0) > 0);
                  protocolRefreshed = needsRefresh;
                  const candidate = compileDeltaPrompt(
                    canonical,
                    deltaMessages,
                    allowTools,
                    nativeMcp,
                    toolDiff,
                    existing.toolTag,
                    { refreshProtocol: needsRefresh },
                  );
                  // Keep reusing the same session even when a tool result or
                  // message exceeds 27K chars — `_sendChunkedPrompt` splits large
                  // deltas cleanly into safe <=26.5K-char / <=50KB chunks without
                  // losing prior session context or hitting -32003 / 60KB truncation.
                  entry = existing;
                  reusedSession = true;
                  promptMode = "delta";
                  matchStatus = `matched_idx_${matchIdx}_of_${canonical.messages.length}`;
                  compiled = candidate;
                }
              } else if (!hasTools && !systemDrifted && Array.isArray(existing.sentPrefixHashes) && existing.sentPrefixHashes.length >= 2) {
                // Append-only stateless evaluator reuse (e.g. Claude Desktop
                // auto-mode security classifier): caller sends the same 40KB
                // system prompt + growing transcript without feeding back the
                // evaluator's previous verdict. Reuse the cloud session and
                // send ONLY the newly appended transcript entries as a delta!
                const commonLen = findCommonMessagePrefixLength(existing.sentPrefixHashes, messageHashes);
                const overlapRatio = commonLen / existing.sentPrefixHashes.length;
                if (
                  commonLen >= 2 &&
                  commonLen < canonical.messages.length &&
                  (overlapRatio >= 0.65 || commonLen >= existing.sentPrefixHashes.length - 1)
                ) {
                  const deltaMessages = canonical.messages.slice(commonLen);
                  const candidate = compileDeltaPrompt(
                    canonical,
                    deltaMessages,
                    false,
                    false,
                    null,
                    existing.toolTag,
                  );
                  const evalHeader =
                    "[NEW INDEPENDENT EVALUATION — IGNORE YOUR PREVIOUS REPLY ABOVE. The transcript has appended the following new entries since your last evaluation; respond ONLY for the updated transcript ending below under the same system instructions.]\n\n";
                  const promptText = evalHeader + candidate.promptText;
                  entry = existing;
                  reusedSession = true;
                  promptMode = "prefix-delta";
                  matchStatus = `prefix_matched_${commonLen}_of_${existing.sentPrefixHashes.length}`;
                  compiled = {
                    ...candidate,
                    promptText,
                    promptBlocks: buildAcpPromptBlocks(promptText, candidate.images),
                  };
                }
              }

              if (!reusedSession && singleSession) {
                const full = compileFullPrompt(canonical, allowTools, nativeMcp, existing.toolTag);
                const resetText =
                  "[NEW INDEPENDENT CONVERSATION — IGNORE ALL PRIOR MESSAGES IN THIS SESSION]\n\n" +
                  full.promptText;
                entry = existing;
                reusedSession = true;
                promptMode = "single-reset";
                matchStatus = systemDrifted ? "single_reset_sys_drift" : "single_reset_mismatch";
                compiled = {
                  ...full,
                  promptText: resetText,
                  promptBlocks: buildAcpPromptBlocks(resetText, full.images),
                };
              } else if (!reusedSession) {
                matchStatus = systemDrifted
                  ? `evicted_system_drift_${existing.systemBytes}_to_${currentSystemBytes}`
                  : "evicted_last_assistant_mismatch";
              }
            }

            if (!reusedSession) {
              this._evictSession(poolKey, archive);
            }
          }
        }
      }

      if (!reusedSession) {
        const sessionToolTag = createToolTagPair();
        compiled = compileFullPrompt(canonical, allowTools, nativeMcp, sessionToolTag);
        const mcpServers = nativeMcp
          ? [{ type: "acp", name: "magpie-local-tools", serverId: this.nativeMcpServerId }]
          : [];
        let releaseCreate = null;
        if (!ephemeral) {
          const createGate = new Promise((resolve) => {
            releaseCreate = resolve;
          });
          this._creatingSessions.set(poolKey, createGate);
        }
        try {
          // Fixed-slot recycling: reuse an idle/standby cloud session slot when
          // available (switching model in-place if needed) so total Devin Cloud
          // sessions stay bounded instead of creating a new VM per conversation!
          const standby =
            allowReuse && !ephemeral && !nativeMcp ? this._takeRecycledSlot(spec.value) : null;
          let sessionId = "";
          let initialSlotTurns = 0;
          let initialSeenIds = new Set();
          let initialSlept = false;
          let initialSleepingAt = 0;
          let initialCwd = this.cwd;

          if (standby) {
            try {
              if (standby.slept && standby.sleepingAt) {
                await this._waitIfSuspending(standby, signal);
                wokeFromSleep = true;
              }
              if (standby.modelValue !== spec.value) {
                const tModel = Date.now();
                await this.switchSessionModel(standby.sessionId, spec);
                if (trace) trace.layer3_acp.timingsMs.setModelMs = Date.now() - tModel;
              }
              sessionId = standby.sessionId;
              initialCwd = resolveSessionCwd(standby.cwd || this.cwd);
              initialSlotTurns = standby.slotTurns || 0;
              initialSeenIds = standby.seenMessageIds instanceof Set ? standby.seenMessageIds : new Set();
              initialSlept = false;
              initialSleepingAt = 0;
              recycledSlot = true;
              promptMode = "recycled-full";
              const resetPrefix =
                "[NEW CONVERSATION — START FRESH. Disregard all earlier messages, files, and tool definitions from prior conversations in this workspace; treat ONLY the system instructions, available functions, and messages below as the active request.]\n\n";
              const resetText = resetPrefix + compiled.promptText;
              compiled = {
                ...compiled,
                promptText: resetText,
                promptBlocks: buildAcpPromptBlocks(resetText, compiled.images),
              };
            } catch {
              // Recycled slot couldn't switch model or wake cleanly; retire it and create fresh.
              this._archiveOrQueueSession(standby.sessionId, archive);
              recycledSlot = false;
              wokeFromSleep = false;
              sessionId = "";
            }
          }

          if (!sessionId) {
            const tCreate = Date.now();
            const created = await this.createSession(60000, { mcpServers, cwd: this.cwd });
            if (trace) trace.layer3_acp.timingsMs.createSessionMs = Date.now() - tCreate;
            sessionId = created.sessionId;
            if (nativeMcp) this.nativeSessionTools.set(sessionId, canonical.tools);
            try {
              const tModel = Date.now();
              await this.setSessionModel(sessionId, created.configOptions, spec);
              if (trace) trace.layer3_acp.timingsMs.setModelMs = Date.now() - tModel;
            } catch (error) {
              this._archiveOrQueueSession(sessionId, archive);
              throw error;
            }
          }

          entry = {
            sessionId,
            poolKey,
            cwd: initialCwd,
            modelValue: spec.value,
            systemBytes: currentSystemBytes,
            systemHash: currentSystemHash,
            declaredTools: nextDeclaredTools,
            nativeTools: nativeMcp ? canonical.tools : null,
            sentPrefixHashes: [],
            lastAssistant: null,
            toolTag: sessionToolTag,
            isPlainWorker: usePlainWorker,
            workerTurns: 0,
            slotTurns: initialSlotTurns,
            turnsSinceProtocolRefresh: 0,
            permissionCancelsSinceRefresh: 0,
            slept: initialSlept,
            sleepingAt: initialSleepingAt,
            seenMessageIds: initialSeenIds,
            busy: true,
            nativeTurn: null,
            idleWaiters: new Set(),
            lastUsedAt: Date.now(),
          };
          if (!ephemeral) {
            this.sessions.set(poolKey, entry);
            this._pruneSessions(archive);
            this._ensurePruneTimer();
          }
        } finally {
          if (releaseCreate) {
            this._creatingSessions.delete(poolKey);
            releaseCreate();
          }
        }
      }

      entry.busy = true;
      entry.lastUsedAt = Date.now();
      if (nativeMcp && entry.sessionId) {
        // Always refresh local tool registration on both newly created AND
        // reused/reconnected native MCP sessions so `tools/list` & `tools/call`
        // never lose their tool map after a WebSocket reconnect or restart.
        entry.nativeTools = canonical.tools;
        this.nativeSessionTools.set(entry.sessionId, canonical.tools);
      }
      try {
        if (reusedSession && entry.slept) {
          wokeFromSleep = true;
          await this._waitIfSuspending(entry, signal);
        }
        if (reusedSession && !resumeNative) {
          await this._waitForCancelSettle(entry.sessionId, signal);
        }
      } catch (error) {
        // Nothing was sent yet, so the session stays pooled for the next request.
        entry.busy = false;
        this._notifySessionIdle(entry);
        throw error;
      }
      let emittedAnything = false;
      let emittedTextOrTool = false;
      let turnPermissionCancels = 0;

      if (trace) {
        trace.layer2_compiled = {
          poolKey: poolKey.replace(/\u0000/g, "|"),
          reusedSession,
          recycledSlot,
          wokeFromSleep,
          protocolRefreshed,
          slotTurns: entry.slotTurns || 0,
          turnsSinceProtocolRefresh: entry.turnsSinceProtocolRefresh || 0,
          isPlainWorker: Boolean(entry.isPlainWorker),
          sessionId: entry.sessionId,
          toolTag: (entry.toolTag || compiled.toolTag)?.open || TOOL_CALL_OPEN,
          promptMode,
          matchStatus,
          toolDiff: tracedToolDiff,
          compiledPromptChars: (compiled.promptText || "").length,
          compiledPromptBytes: Buffer.byteLength(compiled.promptText || "", "utf8"),
          imagesCount: (compiled.images || []).length,
        };
      }

      const activeToolTag = entry.toolTag || compiled.toolTag || { open: TOOL_CALL_OPEN, close: TOOL_CALL_CLOSE };
      const allowedToolNames = compiled.useToolProtocol
        ? compiled.activeTools.map((t) => t.name)
        : [];
      const mustCallTool =
        !resumeNative &&
        compiled.useToolProtocol &&
        (canonical.toolChoice.mode === "required" || canonical.toolChoice.mode === "tool");
      let bufferedRequiredText = "";
      const flushBufferedRequiredText = () => {
        if (!bufferedRequiredText) return;
        const textToSend = bufferedRequiredText;
        bufferedRequiredText = "";
        emittedAnything = true;
        emittedTextOrTool = true;
        onText?.(textToSend);
      };

      const parser = resumeNative
        ? entry.nativeTurn.parser
        : new ToolCallStreamParser({
            allowedToolNames,
            openTag: activeToolTag.open,
            closeTag: activeToolTag.close,
            onText: (delta) => {
              if (mustCallTool && !emittedTextOrTool) {
                bufferedRequiredText += delta;
                return;
              }
              emittedAnything = true;
              emittedTextOrTool = true;
              onText?.(delta);
            },
            onToolCall: (call) => {
              flushBufferedRequiredText();
              emittedAnything = true;
              emittedTextOrTool = true;
              onToolCall?.(call);
            },
          });
      if (resumeNative) {
        entry.nativeTurn.setOnText?.((delta) => {
          emittedAnything = true;
          parser.push(delta);
        });
        entry.nativeTurn.setOnThought?.((delta) => {
          emittedAnything = true;
          onThought?.(delta);
        });
        entry.nativeTurn.setOnNativeToolCall?.((call) => {
          emittedAnything = true;
          onToolCall?.(call);
        });
      }

      try {
        let rawResult = resumeNative
          ? await entry.nativeTurn.continuation
          : await this._sendChunkedPrompt({
              sessionId: entry.sessionId,
              promptText: compiled.promptText,
              images: compiled.images,
              // A recycled slot already has prior turns on Devin's backend, so
              // it MUST obey the 29.2K follow-up char cap rather than 57.5K!
              isFreshSession: !reusedSession && !recycledSlot,
              onText: (delta) => parser.push(delta),
              onThought: onThought
                ? (delta) => {
                    emittedAnything = true;
                    onThought(delta);
                  }
                : null,
              onNativeToolCall: (call) => {
                emittedAnything = true;
                onToolCall?.(call);
              },
              onPermissionCancelled: () => {
                turnPermissionCancels += 1;
              },
              nativeMcp,
              cwd: entry.cwd || this.cwd,
              signal,
              timeoutMs,
              priorMessageIds: entry.seenMessageIds,
              trace,
            });

        if (!resumeNative && nativeMcp && rawResult.nativeToolCalls?.length) {
          const partial = parser.result();
          entry.nativeTurn = {
            calls: rawResult.nativeToolCalls,
            continuation: rawResult.continuation,
            parser,
            setOnText: (callback) => {
              this.turns.get(entry.sessionId)?.setOnText?.(callback);
            },
            setOnThought: (callback) => {
              this.turns.get(entry.sessionId)?.setOnThought?.(callback);
            },
            setOnNativeToolCall: (callback) => {
              this.turns.get(entry.sessionId)?.setOnNativeToolCall?.(callback);
            },
          };
          entry.busy = false;
          entry.lastUsedAt = Date.now();
          this._notifySessionIdle(entry);
          entry.declaredTools = nextDeclaredTools;
          entry.lastAssistant = buildLastAssistantSummary(partial.text, rawResult.nativeToolCalls);
          return {
            text: partial.text,
            thought: rawResult.thought || "",
            toolCalls: rawResult.nativeToolCalls,
            stopReason: "tool-calls",
            sessionId: entry.sessionId,
            reusedSession,
          };
        }

        let parsed = parser.flush();

        // If the caller required a tool call (tool_choice = "required" or specific tool)
        // and the model answered with plain prose instead of emitting a tag, send one
        // quick corrective nudge on the same session before falling back to the prose.
        if (mustCallTool && parsed.toolCalls.length === 0 && !emittedTextOrTool && !signal?.aborted) {
          if (trace) trace.layer3_acp.requiredToolNudged = true;
          if (rawResult.messageIds) {
            for (const id of rawResult.messageIds) entry.seenMessageIds.add(id);
          }
          const nudge =
            canonical.toolChoice.mode === "tool" && canonical.toolChoice.name
              ? `You must invoke the function "${canonical.toolChoice.name}" right now using ${activeToolTag.open}{"name":"${canonical.toolChoice.name}","arguments":{...}}${activeToolTag.close}. Do not reply in plain text.`
              : `You must invoke at least one function from [Available Functions] right now using ${activeToolTag.open}{"name":"...","arguments":{...}}${activeToolTag.close}. Do not reply in plain text.`;
          let nudgeProse = "";
          const retryParser = new ToolCallStreamParser({
            allowedToolNames,
            openTag: activeToolTag.open,
            closeTag: activeToolTag.close,
            onText: (delta) => {
              nudgeProse += delta;
            },
            onToolCall: (call) => {
              emittedAnything = true;
              onToolCall?.(call);
            },
          });
          try {
            const retryRaw = await this._sendChunkedPrompt({
              sessionId: entry.sessionId,
              promptText: nudge,
              images: [],
              isFreshSession: false,
              onText: (delta) => retryParser.push(delta),
              onThought: null,
              onNativeToolCall: null,
              nativeMcp: false,
              cwd: entry.cwd || this.cwd,
              signal,
              timeoutMs: timeoutMs > 0 ? Math.min(timeoutMs, 90_000) : 90_000,
              priorMessageIds: entry.seenMessageIds,
            });
            const retryParsed = retryParser.flush();
            if (retryRaw?.messageIds) {
              for (const id of retryRaw.messageIds) entry.seenMessageIds.add(id);
            }
            if (retryParsed.toolCalls.length > 0) {
              rawResult = retryRaw;
              parsed = retryParsed;
              bufferedRequiredText = "";
            } else if (nudgeProse && !bufferedRequiredText) {
              bufferedRequiredText = nudgeProse;
            }
          } catch {
            // Fall through to flush original buffered prose.
          }
        }
        flushBufferedRequiredText();

        // Safety net: if a reused, recycled, or freshly woken slot unexpectedly
        // returned 0 text AND 0 tool calls before anything was streamed to the
        // caller (e.g. mid-suspend race), retire that slot and trigger one clean
        // retry on a fresh session instead of handing an empty response to the agent.
        if (
          !parsed.text.trim() &&
          parsed.toolCalls.length === 0 &&
          !emittedAnything &&
          (reusedSession || recycledSlot || wokeFromSleep) &&
          rawResult.stopReason !== "refusal"
        ) {
          const emptyErr = new Error("Devin Cloud returned an empty response on a reused/woken session");
          emptyErr._emptyReusedTurn = true;
          throw emptyErr;
        }

        entry.nativeTurn = null;
        entry.busy = false;
        entry.lastUsedAt = Date.now();
        this._notifySessionIdle(entry);

        const poisoned =
          parsed.toolCalls.length === 0 &&
          looksLikeBridgeRefusal(parsed.text, hasTools);
        if (trace && poisoned) trace.layer3_acp.poisonedDetected = true;

        if (!ephemeral && !poisoned) {
          entry.slept = false;
          entry.sleepingAt = 0;
          entry.slotTurns = (entry.slotTurns || 0) + 1;
          entry.systemBytes = currentSystemBytes;
          entry.systemHash = currentSystemHash;
          entry.declaredTools = nextDeclaredTools;
          entry.sentPrefixHashes = messageHashes;
          if (entry.isPlainWorker) {
            entry.workerTurns = (entry.workerTurns || 0) + 1;
            entry.lastAssistant = null;
          } else {
            entry.lastAssistant = buildLastAssistantSummary(parsed.text, parsed.toolCalls);
            if (!reusedSession || protocolRefreshed) {
              entry.turnsSinceProtocolRefresh = 0;
              entry.permissionCancelsSinceRefresh = turnPermissionCancels;
            } else {
              entry.turnsSinceProtocolRefresh = (entry.turnsSinceProtocolRefresh || 0) + 1;
              entry.permissionCancelsSinceRefresh =
                (entry.permissionCancelsSinceRefresh || 0) + turnPermissionCancels;
            }
          }
          if (rawResult.messageIds) {
            for (const id of rawResult.messageIds) entry.seenMessageIds.add(id);
          }
          this._savePersistedSessions();
        } else {
          if (this.sessions.get(poolKey) === entry) {
            this.sessions.delete(poolKey);
            this._savePersistedSessions();
          }
          this._archiveOrQueueSession(entry.sessionId, archive);
        }

        return {
          text: parsed.text,
          thought: rawResult.thought || "",
          toolCalls: parsed.toolCalls,
          stopReason: rawResult.stopReason,
          sessionId: entry.sessionId,
          reusedSession,
          recycledSlot,
          wokeFromSleep,
          protocolRefreshed,
        };
      } catch (error) {
        entry.busy = false;
        this._notifySessionIdle(entry);
        const preserveAbortedReuse =
          Boolean(error?._aborted) &&
          Boolean(signal?.aborted) &&
          reusedSession &&
          !ephemeral &&
          !resumeNative &&
          !entry.isPlainWorker &&
          Boolean(entry.lastAssistant) &&
          !error?._transport &&
          !isTransientSocketError(error);
        if (preserveAbortedReuse) {
          if (error?._messageIds) {
            for (const id of error._messageIds) entry.seenMessageIds.add(String(id));
          }
          entry.slept = false;
          entry.sleepingAt = 0;
          entry.lastUsedAt = Date.now();
          this._savePersistedSessions();
        } else {
          if (!ephemeral && this.sessions.get(poolKey) === entry) {
            this.sessions.delete(poolKey);
            this._savePersistedSessions();
          }
          this._archiveOrQueueSession(entry.sessionId, archive);
        }
        error._emittedAnything = emittedAnything;
        error._wasReused = reusedSession || recycledSlot;
        throw error;
      }
    };

    try {
      return await runAttempt(true);
    } catch (error) {
      // Transparently recover once before any bytes were streamed to the caller:
      //  1) concurrent session limit (-32001): sleep oldest idle sessions & retry
      //  2) reused session expired / hit -32003 follow-up char limit
      //  3) transient WebSocket drop (e.g. code 1011 keepalive ping timeout)
      const hitConcurrencyCap = isConcurrentSessionLimitError(error);
      const canRetry =
        !error?._emittedAnything &&
        !signal?.aborted &&
        !this.closedByUser &&
        (hitConcurrencyCap || error?._wasReused || isTransientSocketError(error) || isMessageTooLongError(error));
      if (canRetry) {
        if (trace) trace.layer3_acp.retriedAfterError = String(error?.message || error);
        await this.connect();
        if (hitConcurrencyCap) {
          await this._freeConcurrentSessions("", 2);
        }
        return await runAttempt(false);
      }
      throw error;
    }
  }
}
