// Tool-call protocol bridge, multimodal image extraction, and conversation
// normalization for magpie-devin-cloud.
//
// Translates OpenAI Chat Completions, Anthropic Messages, and AI SDK v3
// requests (including tool definitions, tool_choice, assistant tool calls,
// tool results, and inline images) into a strict structured protocol for
// Devin Cloud ACP sessions, and parses model output (incrementally in
// streaming mode or in batch) back into native tool_calls / tool_use /
// AI SDK tool-call events.

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  filterLocalToolDefinitions,
  sanitizeSystemPrompt,
} from "./prompt-filter.mjs";

export const TOOL_CALL_OPEN = "<magpie_tool_call>";
export const TOOL_CALL_CLOSE = "</magpie_tool_call>";

export function createToolTagPair() {
  const suffix = crypto.randomBytes(3).toString("hex");
  return {
    open: `<magpie_tool_call_${suffix}>`,
    close: `</magpie_tool_call_${suffix}>`,
  };
}

function normalizeToolTagPair(toolTag) {
  if (toolTag && typeof toolTag.open === "string" && toolTag.open && typeof toolTag.close === "string" && toolTag.close) {
    return { open: toolTag.open, close: toolTag.close };
  }
  return { open: TOOL_CALL_OPEN, close: TOOL_CALL_CLOSE };
}

// Devin Cloud ACP limits (empirically verified):
//  1) Follow-up `session/prompt` calls (Turn 2+) fail with code -32003 at
//     >= 30,000 characters.
//  2) Devin's `devin-rs` harness silently middle-truncates ANY single user
//     message exceeding ~59,824 UTF-8 bytes into a `/home/ubuntu/.devin-files`
//     overflow file that external API callers cannot read.
// Keep tight, empirically-verified safety margins on BOTH UTF-8 bytes and JS
// characters (leaving >2.3KB under the 59,824B truncation wall and 800 chars
// under the 30,000-char -32003 cap) so Turn 1 fits in 1 chunk whenever possible
// and large follow-ups minimize multi-chunk RTTs with zero truncation.
export const INITIAL_SAFE_BYTES = 57_500;
export const INITIAL_SAFE_CHARS = 57_500;
export const FOLLOWUP_SAFE_BYTES = 57_500;
export const FOLLOWUP_SAFE_CHARS = 29_200;
export const FOLLOWUP_SAFE_CHAR_LIMIT = FOLLOWUP_SAFE_CHARS;

const COMPACT_TOOLS_BYTE_THRESHOLD = 16_000;
const CHUNK_WRAPPER_OVERHEAD_BYTES = 240;

const MAX_EMBEDDED_IMAGE_TOTAL_BYTES = 8 * 1024 * 1024; // 8 MiB (server cap ~11 MiB)
const MAX_SINGLE_IMAGE_BYTES = MAX_EMBEDDED_IMAGE_TOTAL_BYTES;
const MAX_EMBEDDED_IMAGES_PER_PROMPT = 8;

const SESSION_HEADERS = [
  "x-magpie-session",
  "x-claude-code-session-id",
  "x-session-id",
  "session-id",
  "session_id",
  "x-opencode-session",
];

const SUBAGENT_HEADERS = [
  "x-claude-code-agent-id",
  "x-magpie-subagent",
  "x-openai-subagent",
];

const SUPPORTED_IMAGE_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/gif",
  "image/webp",
]);

let _traceDirCache = { checkedAt: 0, dir: "" };

export function resolveTraceDir() {
  const envDir = String(process.env.MAGPIE_DEVIN_CLOUD_TRACE_DIR || "").trim();
  if (envDir) return envDir;
  const now = Date.now();
  if (now - _traceDirCache.checkedAt < 2000) return _traceDirCache.dir;
  let dir = "";
  try {
    const cacheRoot =
      process.env.MAGPIE_CACHE_DIR ||
      process.env.XDG_CACHE_HOME ||
      path.join(os.homedir(), ".cache");
    const flagPath = path.join(cacheRoot, "magpie", "devin-cloud-trace.flag");
    if (fs.existsSync(flagPath)) {
      dir = fs.readFileSync(flagPath, "utf8").trim();
    }
  } catch {
    dir = "";
  }
  _traceDirCache = { checkedAt: now, dir };
  return dir;
}

export function traceContentEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_TRACE_CONTENT === "1";
}

export function createTraceContext(requestId) {
  const dir = resolveTraceDir();
  if (!dir) return null;
  return {
    dir,
    requestId: String(requestId || `req_${Date.now()}`),
    startedAt: Date.now(),
    timestamp: new Date().toISOString(),
    layer1_inbound: null,
    layer2_compiled: null,
    layer3_acp: {
      timingsMs: {},
      permissionRequestsCancelled: [],
      requiredToolNudged: false,
      poisonedDetected: false,
      retriedAfterError: null,
    },
    layer4_outbound: null,
  };
}

export function flushTraceContext(trace) {
  if (!trace?.dir) return;
  try {
    fs.mkdirSync(trace.dir, { recursive: true, mode: 0o700 });
    const safeId = trace.requestId.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
    const file = path.join(trace.dir, `${trace.startedAt}-${safeId}.json`);
    const payload = {
      ...trace,
      dir: undefined,
      totalElapsedMs: Date.now() - trace.startedAt,
    };
    fs.writeFileSync(file, JSON.stringify(payload, null, 2), { mode: 0o600 });
  } catch {
    // Tracing is strictly best-effort and must never interfere with requests.
  }
}

export function extractSafeHeaderNames(headersA, headersB) {
  const names = new Set();
  const collect = (h) => {
    if (!h) return;
    if (typeof h.forEach === "function") {
      h.forEach((_, k) => names.add(String(k).toLowerCase()));
    } else if (Array.isArray(h)) {
      for (const entry of h) {
        if (Array.isArray(entry) && entry[0]) names.add(String(entry[0]).toLowerCase());
      }
    } else if (typeof h === "object") {
      for (const k of Object.keys(h)) names.add(String(k).toLowerCase());
    }
  };
  collect(headersA);
  collect(headersB);
  return [...names]
    .filter((k) => !/auth|token|key|cookie|secret/.test(k))
    .sort();
}

export function toolsEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_TOOLS !== "0";
}

export function generateToolCallId() {
  return `call_dc_${crypto.randomBytes(9).toString("hex")}`;
}

export function sha256(text) {
  return crypto.createHash("sha256").update(String(text ?? ""), "utf8").digest("hex");
}

function getHeaderValue(headers, name) {
  if (!headers) return "";
  if (typeof headers.get === "function") {
    return String(headers.get(name) || "").trim();
  }
  const target = name.toLowerCase();
  if (Array.isArray(headers)) {
    for (const entry of headers) {
      if (Array.isArray(entry) && String(entry[0] || "").toLowerCase() === target) {
        return String(entry[1] || "").trim();
      }
    }
    return "";
  }
  if (typeof headers === "object") {
    for (const [k, v] of Object.entries(headers)) {
      if (k.toLowerCase() === target && v != null) {
        return String(Array.isArray(v) ? v[0] : v).trim();
      }
    }
  }
  return "";
}

export function extractSessionHint(headersA, headersB) {
  let sessionId = "";
  for (const name of SESSION_HEADERS) {
    sessionId = getHeaderValue(headersA, name) || getHeaderValue(headersB, name);
    if (sessionId) break;
  }
  let subagentId = "";
  for (const name of SUBAGENT_HEADERS) {
    subagentId = getHeaderValue(headersA, name) || getHeaderValue(headersB, name);
    if (subagentId) break;
  }
  if (!sessionId && !subagentId) return "";
  return subagentId ? `${sessionId}#${subagentId}` : sessionId;
}

function safeJsonStringify(value) {
  try {
    return JSON.stringify(value ?? {});
  } catch {
    return "{}";
  }
}

function sortKeysDeep(value) {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (!value || typeof value !== "object") return value;
  const out = {};
  for (const k of Object.keys(value).sort()) {
    if (value[k] !== undefined) out[k] = sortKeysDeep(value[k]);
  }
  return out;
}

function canonicalJsonStringify(value) {
  return safeJsonStringify(sortKeysDeep(value));
}

function canonicalToolArgsString(tc) {
  if (tc?.argumentsObj && typeof tc.argumentsObj === "object") {
    return canonicalJsonStringify(tc.argumentsObj);
  }
  if (typeof tc?.argumentsJson === "string" && tc.argumentsJson.trim()) {
    try {
      return canonicalJsonStringify(JSON.parse(tc.argumentsJson));
    } catch {
      return tc.argumentsJson;
    }
  }
  return "{}";
}

// Rough but realistic token estimator (handles ASCII and CJK reasonably well).
export function estimateTokens(text) {
  const s = String(text || "");
  if (!s) return 0;
  let cjk = 0;
  for (let i = 0; i < s.length; i += 1) {
    const code = s.charCodeAt(i);
    if (
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0x3400 && code <= 0x4dbf) ||
      (code >= 0x3000 && code <= 0x30ff) ||
      (code >= 0xac00 && code <= 0xd7af)
    ) {
      cjk += 1;
    }
  }
  const nonCjk = s.length - cjk;
  return Math.max(1, Math.ceil(nonCjk / 4 + cjk / 1.5));
}

export function estimateCanonicalInputTokens(canonical) {
  let total = estimateTokens(canonical?.system || "");
  for (const msg of canonical?.messages || []) {
    total += estimateTokens(msg.text || "");
    for (const tc of msg.toolCalls || []) {
      total += estimateTokens(tc.name) + estimateTokens(tc.argumentsJson);
    }
    if (Array.isArray(msg.images) && msg.images.length > 0) {
      total += msg.images.length * 1000;
    }
  }
  for (const tool of canonical?.tools || []) {
    total +=
      estimateTokens(tool.name) +
      estimateTokens(tool.description) +
      estimateTokens(safeJsonStringify(tool.parameters));
  }
  return total;
}

export function estimateOutputTokens(result) {
  let total = estimateTokens(result?.text || "");
  if (result?.thought) total += estimateTokens(result.thought);
  for (const tc of result?.toolCalls || []) {
    total += estimateTokens(tc.name) + estimateTokens(tc.argumentsJson);
  }
  return total;
}

function detectImageMimeFromBytes(buf, fallbackMime = "") {
  if (buf && buf.length >= 12) {
    if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
      return "image/png";
    }
    if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
      return "image/jpeg";
    }
    if (buf[0] === 0x47 && buf[1] === 0x49 && buf[2] === 0x46 && buf[3] === 0x38) {
      return "image/gif";
    }
    if (
      buf[0] === 0x52 && buf[1] === 0x49 && buf[2] === 0x46 && buf[3] === 0x46 &&
      buf[8] === 0x57 && buf[9] === 0x45 && buf[10] === 0x42 && buf[11] === 0x50
    ) {
      return "image/webp";
    }
  }
  const normalized = String(fallbackMime || "").toLowerCase().split(";")[0].trim();
  if (normalized === "image/jpg") return "image/jpeg";
  return SUPPORTED_IMAGE_MIME_TYPES.has(normalized) ? normalized : "";
}

function inspectBase64Size(raw, maxBytes) {
  if (typeof raw !== "string" || !raw) return null;
  const maxEncodedChars = Math.ceil((maxBytes * 4) / 3) + 4;
  let nonWs = 0;
  let last1 = 0;
  let last2 = 0;
  for (let i = 0; i < raw.length; i += 1) {
    const c = raw.charCodeAt(i);
    if (c === 32 || c === 10 || c === 13 || c === 9 || c === 12 || c === 11) {
      if (i - nonWs > maxEncodedChars) return null;
      continue;
    }
    nonWs += 1;
    if (nonWs > maxEncodedChars) return null;
    last2 = last1;
    last1 = c;
  }
  if (nonWs === 0) return null;
  let padding = 0;
  if (last1 === 61) padding += 1;
  if (last2 === 61) padding += 1;
  const estimatedBytes = Math.max(0, Math.floor((nonWs * 3) / 4) - padding);
  if (estimatedBytes <= 0 || estimatedBytes > maxBytes) return null;
  return { nonWsLen: nonWs, estimatedBytes };
}

function parseBase64ImagePayload(rawPayload, fallbackMime) {
  const stats = inspectBase64Size(rawPayload, MAX_SINGLE_IMAGE_BYTES);
  if (!stats) return null;
  const base64 = /\s/.test(rawPayload) ? rawPayload.replace(/\s+/g, "") : rawPayload;
  if (!base64) return null;
  // Decode ONLY the first 16 base64 chars (12 bytes) for magic-byte MIME sniffing
  // instead of decoding multi-megabyte image payloads into memory.
  let headBuf;
  try {
    headBuf = Buffer.from(base64.slice(0, 16), "base64");
  } catch {
    return null;
  }
  if (!headBuf.length) return null;
  const mimeType = detectImageMimeFromBytes(headBuf, fallbackMime);
  if (!mimeType) return null;
  return { mimeType, data: base64, bytes: stats.estimatedBytes };
}

function parseDataUrlImage(url) {
  if (typeof url !== "string" || !url.startsWith("data:")) return null;
  const comma = url.indexOf(",");
  if (comma <= 5) return null;
  const header = url.slice(5, comma);
  const match = header.match(/^([^;,\s]+);base64$/i);
  if (!match) return null;
  const declared = match[1].toLowerCase();
  const payload = url.slice(comma + 1);
  return parseBase64ImagePayload(payload, declared);
}

function parseBase64Image(rawData, fallbackMime) {
  if (!rawData) return null;
  if (typeof rawData === "string") {
    if (rawData.startsWith("data:")) return parseDataUrlImage(rawData);
    return parseBase64ImagePayload(rawData, fallbackMime);
  }
  if (rawData instanceof Uint8Array || Buffer.isBuffer(rawData)) {
    if (!rawData.byteLength || rawData.byteLength > MAX_SINGLE_IMAGE_BYTES) return null;
    const head = rawData.subarray(0, 12);
    const mimeType = detectImageMimeFromBytes(head, fallbackMime);
    if (!mimeType) return null;
    const buf = Buffer.isBuffer(rawData) ? rawData : Buffer.from(rawData.buffer, rawData.byteOffset, rawData.byteLength);
    return { mimeType, data: buf.toString("base64"), bytes: buf.length };
  }
  return null;
}

function normalizeArguments(raw) {
  if (raw == null) return { obj: {}, json: "{}" };
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (!trimmed) return { obj: {}, json: "{}" };
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return { obj: parsed, json: JSON.stringify(parsed) };
      }
      return { obj: { value: parsed }, json: JSON.stringify({ value: parsed }) };
    } catch {
      return { obj: { raw: trimmed }, json: JSON.stringify({ raw: trimmed }) };
    }
  }
  if (typeof raw === "object" && !Array.isArray(raw)) {
    return { obj: raw, json: safeJsonStringify(raw) };
  }
  return { obj: { value: raw }, json: safeJsonStringify({ value: raw }) };
}

function extractOpenAIContentAndImages(content) {
  const images = [];
  if (typeof content === "string") return { text: content, images };
  if (Array.isArray(content)) {
    const parts = [];
    for (const part of content) {
      if (typeof part === "string") {
        parts.push(part);
      } else if (part && typeof part === "object") {
        if (part.type === "text" && typeof part.text === "string") {
          parts.push(part.text);
        } else if (part.type === "image_url") {
          const url = typeof part.image_url === "string" ? part.image_url : part.image_url?.url;
          const img = parseDataUrlImage(url);
          if (img) {
            images.push(img);
            parts.push(`[attached image #${images.length}: ${img.mimeType}]`);
          } else {
            parts.push("[image omitted]");
          }
        } else if (part.type === "image" && part.source?.type === "base64") {
          const img = parseBase64Image(part.source.data, part.source.media_type);
          if (img) {
            images.push(img);
            parts.push(`[attached image #${images.length}: ${img.mimeType}]`);
          } else {
            parts.push("[image omitted]");
          }
        } else if (typeof part.text === "string") {
          parts.push(part.text);
        }
      }
    }
    return { text: parts.join("\n"), images };
  }
  if (content && typeof content === "object") {
    if (typeof content.text === "string") return { text: content.text, images };
    if (typeof content.content === "string") return { text: content.content, images };
  }
  return { text: "", images };
}

function flattenGenericContent(content) {
  return extractOpenAIContentAndImages(content).text;
}

function normalizeToolChoice(choice) {
  if (!choice) return { mode: "auto", name: null };
  if (typeof choice === "string") {
    if (choice === "none") return { mode: "none", name: null };
    if (choice === "required" || choice === "any") return { mode: "required", name: null };
    return { mode: "auto", name: null };
  }
  if (typeof choice === "object") {
    const t = choice.type;
    if (t === "none") return { mode: "none", name: null };
    if (t === "required" || t === "any") return { mode: "required", name: null };
    if (t === "function" && choice.function?.name) {
      return { mode: "tool", name: String(choice.function.name) };
    }
    if (t === "tool" && (choice.name || choice.toolName)) {
      return { mode: "tool", name: String(choice.name || choice.toolName) };
    }
  }
  return { mode: "auto", name: null };
}

// ---- Request normalizers ---------------------------------------------------

export function normalizeOpenAIRequest(chat, sessionHint = "") {
  const systemParts = [];
  const messages = [];

  for (const msg of chat?.messages ?? []) {
    if (!msg || typeof msg !== "object") continue;
    const role = msg.role;
    if (role === "system" || role === "developer") {
      const text = sanitizeSystemPrompt(flattenGenericContent(msg.content)).trim();
      if (text) systemParts.push(text);
      continue;
    }
    if (role === "assistant") {
      const text = flattenGenericContent(msg.content);
      const toolCalls = [];
      if (Array.isArray(msg.tool_calls)) {
        for (const tc of msg.tool_calls) {
          const name = tc?.function?.name || tc?.name;
          if (!name) continue;
          const { obj, json } = normalizeArguments(tc?.function?.arguments ?? tc?.arguments);
          toolCalls.push({
            id: String(tc.id || ""),
            name: String(name),
            argumentsObj: obj,
            argumentsJson: json,
          });
        }
      } else if (msg.function_call?.name) {
        const { obj, json } = normalizeArguments(msg.function_call.arguments);
        toolCalls.push({
          id: "",
          name: String(msg.function_call.name),
          argumentsObj: obj,
          argumentsJson: json,
        });
      }
      if (!text.trim() && toolCalls.length === 0) continue;
      messages.push({ role: "assistant", text, toolCalls });
      continue;
    }
    if (role === "tool" || role === "function") {
      const { text, images } = extractOpenAIContentAndImages(msg.content);
      messages.push({
        role: "tool",
        toolCallId: String(msg.tool_call_id || ""),
        toolName: String(msg.name || ""),
        text,
        images,
        isError: Boolean(msg.is_error || msg.isError || msg.error),
      });
      continue;
    }
    // user or unknown
    const { text, images } = extractOpenAIContentAndImages(msg.content);
    if (!text.trim() && images.length === 0) continue;
    messages.push({ role: "user", text, images });
  }

  const tools = [];
  if (Array.isArray(chat?.tools)) {
    for (const t of filterLocalToolDefinitions(chat.tools)) {
      if (!t || typeof t !== "object") continue;
      if (t.type === "function" && t.function?.name) {
        tools.push({
          name: String(t.function.name),
          description: String(t.function.description || ""),
          parameters: t.function.parameters ?? { type: "object", properties: {} },
        });
      } else if (t.name) {
        tools.push({
          name: String(t.name),
          description: String(t.description || ""),
          parameters: t.parameters ?? t.input_schema ?? { type: "object", properties: {} },
        });
      }
    }
  } else if (Array.isArray(chat?.functions)) {
    for (const fn of filterLocalToolDefinitions(chat.functions)) {
      if (!fn?.name) continue;
      tools.push({
        name: String(fn.name),
        description: String(fn.description || ""),
        parameters: fn.parameters ?? { type: "object", properties: {} },
      });
    }
  }

  return {
    system: systemParts.join("\n\n"),
    messages,
    tools,
    toolChoice: normalizeToolChoice(chat?.tool_choice),
    sessionHint,
  };
}

const MAX_INLINE_DOCUMENT_BYTES = 256 * 1024;

function extractAnthropicDocumentText(block) {
  const title = String(block?.title || block?.name || "").trim();
  const source = block?.source;
  if (!source || typeof source !== "object") {
    return `[attached document omitted${title ? `: ${title}` : ""}]`;
  }
  const mediaType = String(source.media_type || source.mediaType || "").toLowerCase().split(";")[0].trim();
  const label = title || mediaType || "document";
  if (source.type === "text" && typeof source.data === "string") {
    const text = source.data.slice(0, MAX_INLINE_DOCUMENT_BYTES);
    return `[attached document: ${label}]\n${text}\n[/attached document]`;
  }
  if (
    source.type === "base64" &&
    typeof source.data === "string" &&
    (mediaType.startsWith("text/") || mediaType === "application/json" || mediaType === "application/xml")
  ) {
    const stats = inspectBase64Size(source.data, MAX_INLINE_DOCUMENT_BYTES);
    if (stats) {
      try {
        const cleaned = /\s/.test(source.data) ? source.data.replace(/\s+/g, "") : source.data;
        const buf = Buffer.from(cleaned, "base64");
        if (buf.length > 0 && buf.length <= MAX_INLINE_DOCUMENT_BYTES) {
          return `[attached document: ${label}]\n${buf.toString("utf8")}\n[/attached document]`;
        }
      } catch {
        // Fall through to omitted placeholder.
      }
    }
  }
  return `[attached document omitted: ${label}]`;
}

function extractAnthropicToolResult(content) {
  const images = [];
  if (typeof content === "string") return { text: content, images };
  if (!Array.isArray(content)) return extractOpenAIContentAndImages(content);
  const parts = [];
  for (const b of content) {
    if (!b || typeof b !== "object") continue;
    if (b.type === "text" && typeof b.text === "string") {
      parts.push(b.text);
    } else if (b.type === "image" && b.source?.type === "base64") {
      const img = parseBase64Image(b.source.data, b.source.media_type);
      if (img) {
        images.push(img);
        parts.push(`[attached image #${images.length}: ${img.mimeType}]`);
      } else {
        parts.push("[image omitted]");
      }
    } else if (b.type === "image") {
      parts.push("[image omitted]");
    } else if (b.type === "document") {
      parts.push(extractAnthropicDocumentText(b));
    } else if (typeof b.text === "string") {
      parts.push(b.text);
    } else {
      parts.push(safeJsonStringify(b));
    }
  }
  return { text: parts.join("\n"), images };
}

export function normalizeAnthropicRequest(chat, sessionHint = "") {
  const system = sanitizeSystemPrompt(flattenGenericContent(chat?.system)).trim();
  const messages = [];
  const toolNameById = new Map();

  for (const msg of chat?.messages ?? []) {
    if (!msg || typeof msg !== "object") continue;
    if (msg.role === "assistant") {
      const textParts = [];
      const toolCalls = [];
      if (typeof msg.content === "string") {
        textParts.push(msg.content);
      } else if (Array.isArray(msg.content)) {
        for (const block of msg.content) {
          if (!block || typeof block !== "object") continue;
          if (block.type === "text" && typeof block.text === "string") {
            textParts.push(block.text);
          } else if (block.type === "tool_use" && block.name) {
            const { obj, json } = normalizeArguments(block.input);
            const id = String(block.id || "");
            const name = String(block.name);
            if (id) toolNameById.set(id, name);
            toolCalls.push({ id, name, argumentsObj: obj, argumentsJson: json });
          }
          // thinking / redacted_thinking omitted
        }
      }
      const text = textParts.join("\n");
      if (!text.trim() && toolCalls.length === 0) continue;
      messages.push({ role: "assistant", text, toolCalls });
      continue;
    }

    // User message in Anthropic may contain tool_result, text, and image blocks.
    if (typeof msg.content === "string") {
      if (msg.content.trim()) messages.push({ role: "user", text: msg.content, images: [] });
      continue;
    }
    if (Array.isArray(msg.content)) {
      const userTexts = [];
      const userImages = [];
      for (const block of msg.content) {
        if (!block || typeof block !== "object") continue;
        if (block.type === "tool_result") {
          const id = String(block.tool_use_id || "");
          const extracted = extractAnthropicToolResult(block.content);
          messages.push({
            role: "tool",
            toolCallId: id,
            toolName: toolNameById.get(id) || "",
            text: extracted.text,
            images: extracted.images,
            isError: Boolean(block.is_error),
          });
        } else if (block.type === "text" && typeof block.text === "string") {
          if (block.text.trim()) userTexts.push(block.text);
        } else if (block.type === "image" && block.source?.type === "base64") {
          const img = parseBase64Image(block.source.data, block.source.media_type);
          if (img) {
            userImages.push(img);
            userTexts.push(`[attached image #${userImages.length}: ${img.mimeType}]`);
          } else {
            userTexts.push("[image omitted]");
          }
        } else if (block.type === "image") {
          userTexts.push("[image omitted]");
        } else if (block.type === "document") {
          userTexts.push(extractAnthropicDocumentText(block));
        }
      }
      if (userTexts.length > 0 || userImages.length > 0) {
        messages.push({ role: "user", text: userTexts.join("\n"), images: userImages });
      }
    }
  }

  const tools = [];
  if (Array.isArray(chat?.tools)) {
    for (const t of filterLocalToolDefinitions(chat.tools)) {
      if (!t || typeof t !== "object" || !t.name) continue;
      tools.push({
        name: String(t.name),
        description: String(t.description || ""),
        parameters: t.input_schema ?? t.parameters ?? { type: "object", properties: {} },
      });
    }
  }

  return {
    system,
    messages,
    tools,
    toolChoice: normalizeToolChoice(chat?.tool_choice),
    sessionHint,
  };
}

function aiSdkToolOutput(output) {
  const images = [];
  if (!output || typeof output !== "object") return { text: String(output ?? ""), images };
  if (output.type === "text" || output.type === "error" || output.type === "error-text") {
    return {
      text: typeof output.value === "string" ? output.value : safeJsonStringify(output.value),
      images,
    };
  }
  if (output.type === "json" || output.type === "error-json") {
    return { text: safeJsonStringify(output.value), images };
  }
  if (output.type === "content" && Array.isArray(output.value)) {
    const parts = [];
    for (const part of output.value) {
      if (part?.type === "text") {
        parts.push(String(part.text ?? ""));
      } else if (part?.type === "media" || part?.type === "file") {
        const mediaType = part.mediaType || "";
        const img = mediaType.startsWith("image/")
          ? parseBase64Image(part.data, mediaType)
          : null;
        if (img) {
          images.push(img);
          parts.push(`[attached image #${images.length}: ${img.mimeType}]`);
        } else {
          parts.push(`[attachment omitted: ${mediaType || "file"}]`);
        }
      }
    }
    return { text: parts.filter(Boolean).join("\n"), images };
  }
  return { text: safeJsonStringify(output), images };
}

export function normalizeAiSdkRequest(options, sessionHint = "") {
  const systemParts = [];
  const messages = [];

  for (const msg of options?.prompt ?? []) {
    if (!msg || typeof msg !== "object") continue;
    if (msg.role === "system") {
      const text = typeof msg.content === "string" ? msg.content : flattenGenericContent(msg.content);
      const filtered = sanitizeSystemPrompt(text);
      if (filtered.trim()) systemParts.push(filtered.trim());
      continue;
    }
    if (msg.role === "assistant") {
      const textParts = [];
      const toolCalls = [];
      if (typeof msg.content === "string") {
        textParts.push(msg.content);
      } else if (Array.isArray(msg.content)) {
        for (const p of msg.content) {
          if (!p || typeof p !== "object") continue;
          if (p.type === "text" && typeof p.text === "string") {
            textParts.push(p.text);
          } else if (p.type === "tool-call" && p.toolName) {
            const { obj, json } = normalizeArguments(p.input ?? p.args);
            toolCalls.push({
              id: String(p.toolCallId || ""),
              name: String(p.toolName),
              argumentsObj: obj,
              argumentsJson: json,
            });
          }
        }
      }
      const text = textParts.join("\n");
      if (!text.trim() && toolCalls.length === 0) continue;
      messages.push({ role: "assistant", text, toolCalls });
      continue;
    }
    if (msg.role === "tool") {
      for (const p of Array.isArray(msg.content) ? msg.content : []) {
        if (!p || p.type !== "tool-result") continue;
        const isErr =
          Boolean(p.isError) ||
          p.output?.type === "error" ||
          p.output?.type === "error-text" ||
          p.output?.type === "error-json";
        const extracted = aiSdkToolOutput(p.output);
        messages.push({
          role: "tool",
          toolCallId: String(p.toolCallId || ""),
          toolName: String(p.toolName || ""),
          text: extracted.text,
          images: extracted.images,
          isError: isErr,
        });
      }
      continue;
    }
    if (msg.role === "user") {
      const textParts = [];
      const userImages = [];
      if (typeof msg.content === "string") {
        textParts.push(msg.content);
      } else if (Array.isArray(msg.content)) {
        for (const p of msg.content) {
          if (!p || typeof p !== "object") continue;
          if (p.type === "text" && typeof p.text === "string") {
            textParts.push(p.text);
          } else if (p.type === "file") {
            const mediaType = p.mediaType || "";
            const img = mediaType.startsWith("image/")
              ? parseBase64Image(p.data, mediaType)
              : null;
            if (img) {
              userImages.push(img);
              textParts.push(`[attached image #${userImages.length}: ${img.mimeType}]`);
            } else {
              textParts.push(`[attachment omitted: ${mediaType || "file"}]`);
            }
          }
        }
      }
      const text = textParts.join("\n");
      if (text.trim() || userImages.length > 0) {
        messages.push({ role: "user", text, images: userImages });
      }
    }
  }

  const tools = [];
  for (const t of filterLocalToolDefinitions(options?.tools ?? [])) {
    if (!t || typeof t !== "object") continue;
    if (t.type === "function" && t.name) {
      tools.push({
        name: String(t.name),
        description: String(t.description || ""),
        parameters: t.inputSchema ?? t.parameters ?? { type: "object", properties: {} },
      });
    }
  }

  return {
    system: systemParts.join("\n\n"),
    messages,
    tools,
    toolChoice: normalizeToolChoice(options?.toolChoice),
    sessionHint: sessionHint || extractSessionHint(options?.headers),
  };
}

// ---- Fingerprinting, tool diffing & prompt formatting ----------------------

export function computeSystemPromptHash(systemText) {
  // Strip volatile <system-reminder>...</system-reminder> blocks that coding
  // agents may refresh turn-to-turn so genuine system-instruction edits
  // (e.g. CLAUDE.md, mode switches, policy changes) are reliably detected via
  // full SHA-256 without false-evicting active sessions.
  const normalized = String(systemText || "")
    .replace(/<system-reminder>[\s\S]*?<\/system-reminder>/gi, "")
    .replace(/\s+/g, " ")
    .trim();
  return sha256(normalized);
}

export function computeMessageHash(msg) {
  if (msg.role === "assistant") {
    const calls = (msg.toolCalls || []).map((c) => `${c.id}|${c.name}|${canonicalToolArgsString(c)}`);
    return sha256(`A|${(msg.text || "").trim()}|${calls.join(";")}`);
  }
  if (msg.role === "tool") {
    return sha256(`T|${msg.toolCallId || ""}|${msg.toolName || ""}|${msg.isError ? 1 : 0}|${msg.text || ""}`);
  }
  return sha256(`U|${(msg.text || "").trim()}`);
}

export function computeMessageHashes(messages) {
  return (messages || []).map(computeMessageHash);
}

export function findCommonMessagePrefixLength(previousHashes, currentHashes) {
  if (!Array.isArray(previousHashes) || !Array.isArray(currentHashes)) return 0;
  const max = Math.min(previousHashes.length, currentHashes.length);
  let i = 0;
  while (i < max && previousHashes[i] === currentHashes[i]) {
    i += 1;
  }
  return i;
}

export function computeToolsFingerprint(canonical, allowTools) {
  const activeTools = allowTools && canonical.toolChoice.mode !== "none" ? canonical.tools : [];
  const toolNames = activeTools.map((t) => t.name).sort();
  return sha256(
    JSON.stringify({
      allowTools: Boolean(allowTools && toolNames.length > 0),
      toolNames,
    }),
  );
}

function compactToolsEnabled() {
  return process.env.MAGPIE_DEVIN_CLOUD_COMPACT_TOOLS !== "0";
}

function truncateProse(text, maxChars) {
  const cleaned = String(text || "").replace(/\s+/g, " ").trim();
  if (!cleaned || cleaned.length <= maxChars) return cleaned;
  // Prefer ending at a sentence boundary near maxChars when possible.
  const slice = cleaned.slice(0, maxChars);
  const sentenceEnd = Math.max(slice.lastIndexOf(". "), slice.lastIndexOf("。"));
  if (sentenceEnd >= Math.floor(maxChars * 0.55)) {
    return slice.slice(0, sentenceEnd + 1).trim();
  }
  return slice.trimEnd() + "…";
}

// Keys of these objects are caller-defined names, not JSON Schema keywords.
const SCHEMA_NAME_MAPS = new Set([
  "properties",
  "patternProperties",
  "$defs",
  "definitions",
  "dependentSchemas",
]);

function compactSchema(node, maxDescChars = 0, isNameMap = false) {
  if (Array.isArray(node)) return node.map((item) => compactSchema(item, maxDescChars));
  if (!node || typeof node !== "object") return node;
  const out = {};
  // Sort keys canonically so Go gateway JSON re-marshaling (alphabetical map
  // keys) vs JS insertion order never causes false-positive tool diffs!
  for (const k of Object.keys(node).sort()) {
    const v = node[k];
    if (isNameMap) {
      if (v !== undefined) out[k] = compactSchema(v, maxDescChars);
      continue;
    }
    if (
      k === "$schema" ||
      k === "$id" ||
      k === "$comment" ||
      k === "title" ||
      k === "examples"
    ) {
      continue;
    }
    if (k === "description" && typeof v === "string") {
      const cleaned = maxDescChars > 0
        ? truncateProse(v, maxDescChars)
        : v.replace(/\s+/g, " ").trim();
      if (cleaned) out[k] = cleaned;
      continue;
    }
    if (v !== undefined) out[k] = compactSchema(v, maxDescChars, SCHEMA_NAME_MAPS.has(k));
  }
  return out;
}

export function toolSpecHash(tool) {
  return sha256(
    `${tool.name}\u0000${String(tool.description || "").replace(/\s+/g, " ").trim()}\u0000${safeJsonStringify(compactSchema(tool.parameters ?? { type: "object", properties: {} }))}`,
  );
}

export function buildDeclaredToolsMap(tools) {
  const map = new Map();
  for (const t of tools || []) {
    map.set(t.name, toolSpecHash(t));
  }
  return map;
}

export function diffDeclaredTools(previousMap, currentTools) {
  const prev = previousMap instanceof Map ? previousMap : new Map();
  const addedOrUpdated = [];
  const currentNames = new Set();
  for (const tool of currentTools || []) {
    currentNames.add(tool.name);
    const hash = toolSpecHash(tool);
    if (prev.get(tool.name) !== hash) {
      addedOrUpdated.push(tool);
    }
  }
  const removed = [];
  for (const name of prev.keys()) {
    if (!currentNames.has(name)) removed.push(name);
  }
  return { addedOrUpdated, removed };
}

export function firstUserMessageHash(messages) {
  for (const msg of messages || []) {
    if (msg.role === "user") {
      // Strip dynamic <system-reminder>...</system-reminder> blocks before hashing
      // so agents that update reminders on Turn 2+ still hit the same pool key.
      const cleaned = String(msg.text || "")
        .replace(/<system-reminder>[\s\S]*?<\/system-reminder>/gi, "")
        .replace(/\s+/g, " ")
        .trim();
      if (cleaned) return sha256(`U0|${cleaned.slice(0, 1000)}`);
    }
  }
  return "empty";
}

export function findLastAssistantMatchIndex(messages, lastAssistant) {
  if (!Array.isArray(messages) || !lastAssistant) return -1;
  for (let i = messages.length - 2; i >= 0; i--) {
    if (matchesLastAssistant(messages[i], lastAssistant)) {
      return i;
    }
  }
  return -1;
}

function normalizeAssistantTextForHash(value) {
  return String(value || "").replace(/\s+/g, " ").trim();
}

export function buildLastAssistantSummary(text, toolCalls = []) {
  const calls = Array.isArray(toolCalls) ? toolCalls : [];
  return {
    hasToolCalls: calls.length > 0,
    toolCallIds: calls.map((c) => String(c.id || "")).filter(Boolean),
    toolCallSigHashes: calls.map((c) => sha256(`${c.name}|${canonicalToolArgsString(c)}`)),
    textHash: sha256(normalizeAssistantTextForHash(text)),
  };
}

export function matchesLastAssistant(msg, lastAssistant) {
  if (!msg || msg.role !== "assistant" || !lastAssistant) return false;
  const expectedIds = lastAssistant.toolCallIds || [];
  const expectedSigs = lastAssistant.toolCallSigs || [];
  const expectedSigHashes = lastAssistant.toolCallSigHashes || [];
  const actualCalls = msg.toolCalls || [];
  const actualIds = actualCalls.map((c) => c.id).filter(Boolean);
  const expectsTools =
    Boolean(lastAssistant.hasToolCalls) ||
    expectedIds.length > 0 ||
    expectedSigs.length > 0 ||
    expectedSigHashes.length > 0;

  if (expectsTools) {
    // Primary match: exact tool call IDs
    if (expectedIds.length > 0 && actualIds.length === expectedIds.length) {
      let idMatch = true;
      for (let i = 0; i < expectedIds.length; i++) {
        if (actualIds[i] !== expectedIds[i]) {
          idMatch = false;
          break;
        }
      }
      if (idMatch) return true;
    }
    // Fallback match (hash-based, privacy-safe & key-order invariant for persisted sessions)
    if (expectedSigHashes.length > 0 && actualCalls.length === expectedSigHashes.length) {
      let sigHashMatch = true;
      for (let i = 0; i < expectedSigHashes.length; i++) {
        const sigHash = sha256(`${actualCalls[i].name}|${canonicalToolArgsString(actualCalls[i])}`);
        if (sigHash !== expectedSigHashes[i]) {
          sigHashMatch = false;
          break;
        }
      }
      if (sigHashMatch) return true;
    }
    // Legacy fallback match: raw tool name + arguments sequence
    if (expectedSigs.length > 0 && actualCalls.length === expectedSigs.length) {
      let sigMatch = true;
      for (let i = 0; i < expectedSigs.length; i++) {
        const sig = `${actualCalls[i].name}|${actualCalls[i].argumentsJson}`;
        if (sig !== expectedSigs[i]) {
          sigMatch = false;
          break;
        }
      }
      if (sigMatch) return true;
    }
    return false;
  }

  // Text-only assistant turn: compare normalized whitespace (hash-first for persisted entries).
  const actualNorm = normalizeAssistantTextForHash(msg.text);
  if (lastAssistant.textHash) {
    return sha256(actualNorm) === lastAssistant.textHash;
  }
  return actualNorm === normalizeAssistantTextForHash(lastAssistant.text);
}

function formatToolsCatalog(tools) {
  const render = (toolDescMax, paramDescMax) => {
    const lines = [];
    for (const tool of tools) {
      const desc = toolDescMax > 0
        ? truncateProse(tool.description, toolDescMax)
        : String(tool.description || "").replace(/\s+/g, " ").trim();
      const schema = safeJsonStringify(
        compactSchema(tool.parameters ?? { type: "object", properties: {} }, paramDescMax),
      );
      lines.push(`- name: ${tool.name}`);
      if (desc) lines.push(`  description: ${desc}`);
      lines.push(`  parameters: ${schema}`);
    }
    return lines.join("\n");
  };

  const full = render(0, 0);
  if (!compactToolsEnabled() || Buffer.byteLength(full, "utf8") <= COMPACT_TOOLS_BYTE_THRESHOLD) {
    return full;
  }
  // Keep 100% of tool names, parameter names, types, enums, and required keys,
  // while trimming verbose multi-paragraph prose descriptions so Turn 1 stays
  // compact and avoids Devin Cloud's 60KB single-message truncation wall.
  const medium = render(240, 110);
  if (Buffer.byteLength(medium, "utf8") <= COMPACT_TOOLS_BYTE_THRESHOLD * 1.35) {
    return medium;
  }
  return render(120, 64);
}

function takeSafePrefix(text, startIdx, maxChars, maxBytes) {
  const remaining = text.length - startIdx;
  if (remaining <= 0) return startIdx;
  let end = Math.min(text.length, startIdx + maxChars);

  // Shrink end until UTF-8 byte length fits within maxBytes.
  while (end > startIdx && Buffer.byteLength(text.slice(startIdx, end), "utf8") > maxBytes) {
    const curBytes = Buffer.byteLength(text.slice(startIdx, end), "utf8");
    const ratio = maxBytes / curBytes;
    const nextEnd = startIdx + Math.max(1, Math.floor((end - startIdx) * ratio * 0.96));
    end = nextEnd < end ? nextEnd : end - 1;
  }

  // Never split a UTF-16 surrogate pair in half.
  if (end > startIdx && end < text.length) {
    const prevCode = text.charCodeAt(end - 1);
    if (prevCode >= 0xd800 && prevCode <= 0xdbff) {
      end -= 1;
    }
  }

  // If we are not at the end of the string, prefer structural section markers,
  // then paragraph breaks, then line breaks so the latest [User] prompt stays
  // cleanly aligned inside the final chunk whenever possible.
  if (end < text.length) {
    const minSectionBreak = startIdx + Math.floor((end - startIdx) * 0.45);
    let bestSectionBreak = -1;
    for (const marker of [
      "\n\n[User]\n",
      "\n\n[Assistant]\n",
      "\n\n<magpie_tool_result",
      "\n\n[Available Functions]\n",
      "\n\n[Assistant Turn]\n",
    ]) {
      const idx = text.lastIndexOf(marker, end);
      if (idx >= minSectionBreak && idx + 2 > bestSectionBreak) {
        bestSectionBreak = idx + 2;
      }
    }
    if (bestSectionBreak > startIdx) return bestSectionBreak;

    const minBreak = startIdx + Math.floor((end - startIdx) * 0.65);
    const paraBreak = text.lastIndexOf("\n\n", end);
    if (paraBreak >= minBreak) return paraBreak + 2;
    const lineBreak = text.lastIndexOf("\n", end);
    if (lineBreak >= minBreak) return lineBreak + 1;
  }

  return Math.max(end, startIdx + 1);
}

/**
 * Splits a prompt text into Devin-Cloud-safe chunks so NO single user message
 * ever exceeds Devin's 60KB middle-truncation cap or 30K-char follow-up cap.
 *
 * Returns an array of strings. Length === 1 means the prompt fits in one turn.
 */
export function splitPromptIntoChunks(
  promptText,
  {
    isFreshSession = false,
    firstMaxChars = INITIAL_SAFE_CHARS,
    firstMaxBytes = INITIAL_SAFE_BYTES,
    followupMaxChars = FOLLOWUP_SAFE_CHARS,
    followupMaxBytes = FOLLOWUP_SAFE_BYTES,
  } = {},
) {
  const text = String(promptText ?? "");
  const singleMaxChars = isFreshSession ? firstMaxChars : followupMaxChars;
  const singleMaxBytes = isFreshSession ? firstMaxBytes : followupMaxBytes;

  if (
    text.length <= singleMaxChars &&
    Buffer.byteLength(text, "utf8") <= singleMaxBytes
  ) {
    return [text];
  }

  const rawChunks = [];
  let cursor = 0;
  let chunkIndex = 0;
  while (cursor < text.length) {
    const useFirstLimits = isFreshSession && chunkIndex === 0;
    const maxChars = Math.max(1000, (useFirstLimits ? firstMaxChars : followupMaxChars) - CHUNK_WRAPPER_OVERHEAD_BYTES);
    const maxBytes = Math.max(2000, (useFirstLimits ? firstMaxBytes : followupMaxBytes) - CHUNK_WRAPPER_OVERHEAD_BYTES);
    const nextCursor = takeSafePrefix(text, cursor, maxChars, maxBytes);
    rawChunks.push(text.slice(cursor, nextCursor));
    cursor = nextCursor;
    chunkIndex += 1;
  }

  const total = rawChunks.length;
  return rawChunks.map((part, idx) => {
    const num = idx + 1;
    if (num < total) {
      return (
        `(Continued input, segment ${num} of ${total} — store silently and reply ONLY "ok"; do not answer or call tools until segment ${total} of ${total} arrives.)\n\n` +
        `${part}`
      );
    }
    return (
      `(Final segment ${num} of ${total} — all ${total} segments are now complete.)\n\n` +
      `${part}`
    );
  });
}

function formatMessageForPrompt(msg, useToolProtocol, toolTag = null) {
  const tags = normalizeToolTagPair(toolTag);
  if (msg.role === "assistant") {
    const parts = [];
    if (msg.text && msg.text.trim()) parts.push(msg.text.trim());
    for (const tc of msg.toolCalls || []) {
      if (useToolProtocol) {
        parts.push(
          `${tags.open}\n${JSON.stringify({ name: tc.name, arguments: tc.argumentsObj ?? {} })}\n${tags.close}`,
        );
      } else {
        parts.push(`[tool call ${tc.name}] ${tc.argumentsJson || "{}"}`);
      }
    }
    return `[Assistant]\n${parts.join("\n")}`;
  }
  if (msg.role === "tool") {
    const attrs = [];
    if (msg.toolCallId) attrs.push(`call_id="${msg.toolCallId}"`);
    if (msg.toolName) attrs.push(`name="${msg.toolName}"`);
    if (msg.isError) attrs.push(`is_error="true"`);
    const header = `<magpie_tool_result${attrs.length ? " " + attrs.join(" ") : ""}>`;
    return `${header}\n${msg.text ?? ""}\n</magpie_tool_result>`;
  }
  return `[User]\n${msg.text ?? ""}`;
}

export function collectPromptImages(messages, {
  maxImages = MAX_EMBEDDED_IMAGES_PER_PROMPT,
  maxTotalBytes = MAX_EMBEDDED_IMAGE_TOTAL_BYTES,
} = {}) {
  const collected = [];
  let usedBytes = 0;
  // Walk newest -> oldest so recent screenshots/tool images always take priority.
  for (let i = (messages?.length || 0) - 1; i >= 0; i -= 1) {
    const imgs = messages[i]?.images;
    if (!Array.isArray(imgs) || imgs.length === 0) continue;
    for (let j = imgs.length - 1; j >= 0; j -= 1) {
      const img = imgs[j];
      if (!img?.data || !img?.mimeType) continue;
      const bytes = img.bytes || Math.ceil((img.data.length * 3) / 4);
      if (collected.length >= maxImages) break;
      if (usedBytes + bytes > maxTotalBytes) continue;
      usedBytes += bytes;
      collected.push({ mimeType: img.mimeType, data: img.data, bytes });
    }
    if (collected.length >= maxImages) break;
  }
  collected.reverse();
  return collected;
}

export function buildAcpPromptBlocks(promptText, images = []) {
  const blocks = [{ type: "text", text: String(promptText ?? "") }];
  for (const img of images || []) {
    if (!img?.data || !img?.mimeType) continue;
    blocks.push({
      type: "image",
      data: img.data,
      mimeType: img.mimeType,
    });
  }
  return blocks;
}

function buildProtocolHeader(canonical, useToolProtocol, nativeMcp = false, toolTag = null) {
  const tags = normalizeToolTagPair(toolTag);
  if (nativeMcp) {
    return [
      "You are answering a structured function-calling API request.",
      "The caller has exposed its local tools through the MCP server declared on this ACP session.",
      "Use the declared MCP tools directly when a tool is needed. Do not emit custom XML tool-call markers.",
      "After a tool result is returned, continue the same task and answer the user directly.",
    ].join(" ");
  }
  if (!useToolProtocol) {
    return [
      "You are answering a text-only chat API request. The caller has NO access to your cloud workspace or files.",
      "Do NOT create, edit, or save files on disk, and do NOT run shell or editor tools.",
      "Always include all generated code, SVG, HTML, or artifacts directly inline in your Markdown response, and do not mention this instruction.",
    ].join(" ");
  }

  const choiceRule =
    canonical.toolChoice.mode === "tool" && canonical.toolChoice.name
      ? `For this turn, you must invoke the function "${canonical.toolChoice.name}" using ${tags.open}...${tags.close}.`
      : canonical.toolChoice.mode === "required"
        ? `For this turn, you must invoke at least one function from [Available Functions] using ${tags.open}...${tags.close}.`
        : `When a function from [Available Functions] is needed to inspect, edit, or execute something, emit ${tags.open}...${tags.close} instead of answering without data; otherwise reply directly in plain text or Markdown.`;

  const exampleName = canonical.tools[0]?.name || "tool_name";

  return [
    "You are answering a structured function-calling API request.",
    "Do not run any built-in shell, editor, or workspace tools yourself; all function executions are performed by the API caller.",
    `To call a function from [Available Functions], emit a strictly valid JSON object inside ${tags.open}...${tags.close} tags:`,
    `${tags.open}{"name":"${exampleName}","arguments":{...}}${tags.close}`,
    "Rules:",
    "- Use exact function names and valid JSON matching each function's parameters schema.",
    "- Emit multiple tag blocks if you need parallel function calls.",
    "- Stop immediately after emitting function call block(s); the caller will execute them and return <magpie_tool_result> blocks in the next message.",
    "- Never invent function results.",
    `- ${choiceRule}`,
  ].join("\n");
}

export function compileFullPrompt(canonical, allowTools = toolsEnabled(), nativeMcp = false, toolTag = null) {
  const tags = normalizeToolTagPair(toolTag);
  const activeTools =
    nativeMcp || (allowTools && canonical.toolChoice.mode !== "none") ? canonical.tools : [];
  const useToolProtocol = !nativeMcp && activeTools.length > 0;
  const sections = [buildProtocolHeader(canonical, useToolProtocol, nativeMcp, tags)];

  if (canonical.system) {
    sections.push(`[System Instructions]\n${canonical.system}`);
  }
  if (nativeMcp) {
    sections.push(
      "[Assistant Turn]\nUse the declared MCP tools directly when needed, then answer directly after the tool result.",
    );
  } else if (useToolProtocol) {
    sections.push(`[Available Functions]\n${formatToolsCatalog(activeTools)}`);
  }

  for (const msg of canonical.messages) {
    sections.push(formatMessageForPrompt(msg, useToolProtocol, tags));
  }

  if (nativeMcp) {
    // The native MCP turn hint was already appended above.
  } else if (useToolProtocol) {
    sections.push(
      `[Assistant Turn]\nEmit ${tags.open}{"name":"...","arguments":{...}}${tags.close} to call function(s) (then stop immediately), or answer directly if ready.`,
    );
  } else {
    sections.push(
      "[Assistant response]\nWrite only the assistant response to the latest message above.",
    );
  }

  const promptText = sections.join("\n\n");
  const images = collectPromptImages(canonical.messages);
  return {
    promptText,
    images,
    promptBlocks: buildAcpPromptBlocks(promptText, images),
    activeTools,
    useToolProtocol,
    toolTag: tags,
  };
}

function formatToolsCatalogCompactRefresh(tools) {
  const lines = [];
  for (const tool of tools || []) {
    const desc = truncateProse(tool.description, 80);
    const schema = safeJsonStringify(
      compactSchema(tool.parameters ?? { type: "object", properties: {} }, 40),
    );
    lines.push(`- ${tool.name}${desc ? `: ${desc}` : ""} | params=${schema}`);
  }
  return lines.join("\n");
}

export function compileDeltaPrompt(
  canonical,
  deltaMessages,
  allowTools = toolsEnabled(),
  nativeMcp = false,
  toolDiff = null,
  toolTag = null,
  { refreshProtocol = false } = {},
) {
  const tags = normalizeToolTagPair(toolTag);
  const activeTools =
    nativeMcp || (allowTools && canonical.toolChoice.mode !== "none") ? canonical.tools : [];
  const useToolProtocol = !nativeMcp && activeTools.length > 0;
  const sections = [];

  if (useToolProtocol && refreshProtocol) {
    sections.push(
      [
        "[Protocol Reminder — Active Local Functions]",
        "Remember: do NOT run cloud shell, editor, or workspace tools yourself; all function executions are performed by the API caller.",
        `To call a function below, emit valid JSON inside ${tags.open}{"name":"...","arguments":{...}}${tags.close} and stop immediately.`,
        formatToolsCatalogCompactRefresh(activeTools),
      ].join("\n"),
    );
  } else if (useToolProtocol && toolDiff) {
    if (Array.isArray(toolDiff.addedOrUpdated) && toolDiff.addedOrUpdated.length > 0) {
      sections.push(
        `[Added or Updated Functions]\n${formatToolsCatalog(toolDiff.addedOrUpdated)}`,
      );
    }
    if (Array.isArray(toolDiff.removed) && toolDiff.removed.length > 0) {
      sections.push(
        `[Removed Functions — no longer available]\n${toolDiff.removed.join(", ")}`,
      );
    }
  }

  for (const msg of deltaMessages) {
    sections.push(formatMessageForPrompt(msg, useToolProtocol, tags));
  }

  if (nativeMcp) {
    sections.push(
      "[Assistant Turn]\nUse the declared MCP tools directly when needed, then answer directly after the tool result.",
    );
  } else if (useToolProtocol) {
    let hint = `Continue as the Assistant. Emit ${tags.open}{"name":"...","arguments":{...}}${tags.close} if another function call is needed (then stop immediately), or reply directly if done. Do not run workspace tools yourself.`;
    if (canonical.toolChoice.mode === "tool" && canonical.toolChoice.name) {
      hint = `Invoke function "${canonical.toolChoice.name}" now using ${tags.open}...${tags.close}.`;
    } else if (canonical.toolChoice.mode === "required") {
      hint = `Invoke at least one function from [Available Functions] now using ${tags.open}...${tags.close}.`;
    }
    sections.push(`[Assistant Turn]\n${hint}`);
  } else {
    sections.push(
      "[Assistant response]\nRespond directly in plain text/Markdown. Do NOT save files or run workspace tools (the caller cannot see your workspace); output all code, SVG, or HTML inline.",
    );
  }

  const promptText = sections.join("\n\n");
  const images = collectPromptImages(deltaMessages);
  return {
    promptText,
    images,
    promptBlocks: buildAcpPromptBlocks(promptText, images),
    activeTools,
    useToolProtocol,
    toolTag: tags,
  };
}

// ---- Streaming tool-call parser --------------------------------------------

function stripCodeFence(text) {
  const trimmed = text.trim();
  const match = trimmed.match(/^```(?:json|JSON)?\s*\n?([\s\S]*?)\n?```$/);
  return match ? match[1].trim() : trimmed;
}

function resolveAllowedToolName(rawName, allowedNames) {
  if (!rawName || typeof rawName !== "string") return null;
  const name = rawName.trim();
  if (!allowedNames || allowedNames.size === 0) return null;
  if (allowedNames.has(name)) return name;
  // Unique case-insensitive fallback
  const lower = name.toLowerCase();
  let matched = null;
  for (const candidate of allowedNames) {
    if (candidate.toLowerCase() === lower) {
      if (matched !== null) return null;
      matched = candidate;
    }
  }
  return matched;
}

// Safely repairs two common LLM JSON glitches without altering valid JSON:
//  1) unescaped literal control chars (\n, \r, \t) inside string literals
//  2) trailing commas immediately before `}` or `]` outside string literals
function repairLenientJson(input) {
  let out = "";
  let inString = false;
  let escaped = false;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];
    if (inString) {
      if (escaped) {
        out += ch;
        escaped = false;
        continue;
      }
      if (ch === "\\") {
        out += ch;
        escaped = true;
        continue;
      }
      if (ch === '"') {
        out += ch;
        inString = false;
        continue;
      }
      if (ch === "\n") {
        out += "\\n";
        continue;
      }
      if (ch === "\r") {
        out += "\\r";
        continue;
      }
      if (ch === "\t") {
        out += "\\t";
        continue;
      }
      out += ch;
      continue;
    }
    if (ch === '"') {
      inString = true;
      out += ch;
      continue;
    }
    if (ch === ",") {
      let j = i + 1;
      while (j < input.length && /\s/.test(input[j])) j += 1;
      if (input[j] === "}" || input[j] === "]") {
        continue;
      }
    }
    out += ch;
  }
  return out;
}

function tryParseToolPayload(rawInner, allowedNames) {
  const cleaned = stripCodeFence(rawInner);
  if (!cleaned) return null;
  let parsed;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    try {
      parsed = JSON.parse(repairLenientJson(cleaned));
    } catch {
      return null;
    }
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
  const resolvedName = resolveAllowedToolName(parsed.name || parsed.tool, allowedNames);
  if (!resolvedName) return null;
  const rawArgs =
    parsed.arguments !== undefined
      ? parsed.arguments
      : parsed.input !== undefined
        ? parsed.input
        : parsed.parameters !== undefined
          ? parsed.parameters
          : {};
  const { obj, json } = normalizeArguments(rawArgs);
  return {
    name: resolvedName,
    argumentsObj: obj,
    argumentsJson: json,
  };
}

/**
 * Incremental parser that separates normal assistant text from
 * `<magpie_tool_call...>{...}</magpie_tool_call...>` blocks during streaming.
 */
export class ToolCallStreamParser {
  constructor({
    allowedToolNames = [],
    openTag = TOOL_CALL_OPEN,
    closeTag = TOOL_CALL_CLOSE,
    onText,
    onToolCall,
  } = {}) {
    this.allowedNames = new Set(allowedToolNames);
    this.openTag = openTag || TOOL_CALL_OPEN;
    this.closeTag = closeTag || TOOL_CALL_CLOSE;
    this.enabled = this.allowedNames.size > 0;
    this.onText = onText || (() => {});
    this.onToolCall = onToolCall || (() => {});
    this.inTag = false;
    this.swallowLeadingNewline = false;
    this.buffer = "";
    this.emittedText = "";
    this.toolCalls = [];
  }

  _emitText(chunk) {
    if (!chunk) return;
    if (this.swallowLeadingNewline) {
      if (chunk === "\r") return; // wait for possible \n
      if (chunk.startsWith("\r\n")) chunk = chunk.slice(2);
      else if (chunk.startsWith("\n")) chunk = chunk.slice(1);
      this.swallowLeadingNewline = false;
      if (!chunk) return;
    }
    this.emittedText += chunk;
    this.onText(chunk);
  }

  _emitTool(parsed) {
    const call = {
      index: this.toolCalls.length,
      id: generateToolCallId(),
      name: parsed.name,
      argumentsObj: parsed.argumentsObj,
      argumentsJson: parsed.argumentsJson,
    };
    this.toolCalls.push(call);
    this.onToolCall(call);
  }

  push(delta) {
    if (!delta) return;
    if (!this.enabled) {
      this._emitText(delta);
      return;
    }
    this.buffer += delta;

    while (this.buffer.length > 0) {
      if (!this.inTag) {
        const openIdx = this.buffer.indexOf(this.openTag);
        if (openIdx !== -1) {
          const before = this.buffer.slice(0, openIdx);
          if (before) this._emitText(before);
          this.buffer = this.buffer.slice(openIdx + this.openTag.length);
          this.inTag = true;
          continue;
        }
        // Keep a trailing suffix that could still match the start of this.openTag.
        let hold = 0;
        const maxHold = Math.min(this.buffer.length, this.openTag.length - 1);
        for (let len = maxHold; len >= 1; len--) {
          if (this.openTag.startsWith(this.buffer.slice(-len))) {
            hold = len;
            break;
          }
        }
        const safe = this.buffer.slice(0, this.buffer.length - hold);
        if (safe) this._emitText(safe);
        this.buffer = hold > 0 ? this.buffer.slice(-hold) : "";
        break;
      } else {
        const closeIdx = this.buffer.indexOf(this.closeTag);
        if (closeIdx === -1) {
          break;
        }
        const inner = this.buffer.slice(0, closeIdx);
        this.buffer = this.buffer.slice(closeIdx + this.closeTag.length);
        this.inTag = false;

        const parsed = tryParseToolPayload(inner, this.allowedNames);
        if (parsed) {
          this._emitTool(parsed);
          this.swallowLeadingNewline = true;
        } else {
          // Not a valid declared tool call — emit original text untouched.
          this._emitText(`${this.openTag}${inner}${this.closeTag}`);
        }
      }
    }
  }

  flush() {
    if (!this.enabled) return this.result();
    if (this.inTag) {
      // Recover if the model emitted valid JSON inside an unclosed tag right at EOF.
      const parsed = tryParseToolPayload(this.buffer, this.allowedNames);
      if (parsed) {
        this._emitTool(parsed);
      } else {
        this._emitText(`${this.openTag}${this.buffer}`);
      }
      this.buffer = "";
      this.inTag = false;
    } else if (this.buffer) {
      this._emitText(this.buffer);
      this.buffer = "";
    }
    return this.result();
  }

  result() {
    return {
      text: this.emittedText,
      toolCalls: this.toolCalls,
    };
  }
}

export function parseToolCallsFromText(text, allowedToolNames = [], toolTag = null) {
  const tags = normalizeToolTagPair(toolTag);
  const parser = new ToolCallStreamParser({
    allowedToolNames,
    openTag: tags.open,
    closeTag: tags.close,
  });
  parser.push(String(text || ""));
  return parser.flush();
}
