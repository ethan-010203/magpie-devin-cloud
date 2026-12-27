import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  DevinCloudClient,
  classifyErrorStatus,
  clearScopedModels,
  getKnownCloudModels,
  isPlainWorkerCandidate,
  readDevinPluginAuth,
  recycleSlotsEnabled,
  resolveAcpLocale,
  resolveCloudModel,
  reusePlainWorkerEnabled,
  updateModelsFromConfigOptions,
} from "../cloud-client.mjs";
import { fetchDevinUsage } from "../devin-oauth.mjs";
import pluginDefault, {
  classicFetch,
  invalidateClient,
  resolveCredential,
  shouldExposeThinking,
} from "../index.mjs";
import {
  detectNativeMcpCapabilities,
  isSupportedNativeMcpMode,
  selectNativeMcpMode,
} from "../native-mcp.mjs";
import {
  filterLocalToolDefinitions,
  sanitizeSystemPrompt,
} from "../prompt-filter.mjs";
import {
  FOLLOWUP_SAFE_BYTES,
  FOLLOWUP_SAFE_CHARS,
  INITIAL_SAFE_BYTES,
  INITIAL_SAFE_CHARS,
  TOOL_CALL_CLOSE,
  TOOL_CALL_OPEN,
  ToolCallStreamParser,
  buildDeclaredToolsMap,
  buildLastAssistantSummary,
  compileFullPrompt,
  computeSystemPromptHash,
  createToolTagPair,
  diffDeclaredTools,
  matchesLastAssistant,
  normalizeAnthropicRequest,
  normalizeOpenAIRequest,
  parseToolCallsFromText,
  splitPromptIntoChunks,
} from "../tool-bridge.mjs";

test("native-mcp rejects explicit false and prefers acp > http > stdio", () => {
  const capsFalse = detectNativeMcpCapabilities({
    capabilities: { session: { mcp: { acp: false, http: false, stdio: false } } },
  });
  assert.deepEqual(capsFalse, { acp: false, http: false, stdio: false });
  assert.equal(selectNativeMcpMode(capsFalse), "none");

  const capsHttp = detectNativeMcpCapabilities({
    capabilities: { session: { mcp: { acp: false, http: {}, stdio: true } } },
  });
  assert.deepEqual(capsHttp, { acp: false, http: true, stdio: true });
  assert.equal(selectNativeMcpMode(capsHttp), "http");
  assert.equal(isSupportedNativeMcpMode("acp"), true);
  assert.equal(isSupportedNativeMcpMode("http"), false);
  assert.equal(isSupportedNativeMcpMode("stdio"), false);
  assert.equal(isSupportedNativeMcpMode("none"), false);
});

test("prompt-filter strips maximal exact blocks, devin-connect text, and Devin tools", () => {
  const citationBlock =
    '<citation_requirements>\nWhen the answer draws on things that can be linked to (a message, a thread, a doc, a page), Claude ends with a short "Sources:" list, because that is how the person checks the work. Claude uses the tool\'s own citation format if it specifies one, otherwise [Title](URL).\n</citation_requirements>';
  const out = sanitizeSystemPrompt(
    `Keep header.\n${citationBlock}\nRun devin connect ABC123 to pair.\nKeep footer.`,
  );
  assert.equal(out.includes("citation_requirements"), false);
  assert.equal(out.includes("devin connect"), false);
  assert.equal(out.includes("Keep header."), true);
  assert.equal(out.includes("Keep footer."), true);

  const filteredTools = filterLocalToolDefinitions([
    { name: "Read", description: "Read local file" },
    { name: "devin_connect", description: "Connect local machine" },
  ]);
  assert.deepEqual(
    filteredTools.map((t) => t.name),
    ["Read"],
  );
});

test("splitPromptIntoChunks enforces both UTF-8 byte and char limits losslessly", () => {
  // CJK text: 3 UTF-8 bytes per char — hits 50KB byte limit long before 50K char limit
  const cjkBlock = "这是一段用于测试中文字节分片边界的长文本内容，确保绝对不会触发六十千字节截断墙。\n".repeat(700);
  const full = `[System Instructions]\nSys\n\n[User]\n${cjkBlock}\n\n[User]\nFinal question here!`;
  const chunks = splitPromptIntoChunks(full, { isFreshSession: true });
  assert.ok(chunks.length >= 2);

  for (let i = 0; i < chunks.length; i += 1) {
    const maxBytes = i === 0 ? INITIAL_SAFE_BYTES : FOLLOWUP_SAFE_BYTES;
    const maxChars = i === 0 ? INITIAL_SAFE_CHARS : FOLLOWUP_SAFE_CHARS;
    assert.ok(
      Buffer.byteLength(chunks[i], "utf8") <= maxBytes,
      `chunk ${i} exceeded byte limit`,
    );
    assert.ok(chunks[i].length <= maxChars, `chunk ${i} exceeded char limit`);
  }

  // Latest user prompt must land cleanly in the final chunk
  assert.equal(chunks[chunks.length - 1].includes("Final question here!"), true);

  // Follow-up mode enforces <= 26.5K chars even for pure ASCII
  const asciiFollowup = "a".repeat(60_000);
  const fChunks = splitPromptIntoChunks(asciiFollowup, { isFreshSession: false });
  assert.ok(fChunks.length >= 3);
  for (const c of fChunks) {
    assert.ok(c.length <= FOLLOWUP_SAFE_CHARS);
    assert.ok(Buffer.byteLength(c, "utf8") <= FOLLOWUP_SAFE_BYTES);
  }
});

test("randomized tool tags prevent self-reference false positives and repair lenient JSON", () => {
  const tag = createToolTagPair();
  assert.match(tag.open, /^<magpie_tool_call_[0-9a-f]{6}>$/);
  assert.match(tag.close, /^<\/magpie_tool_call_[0-9a-f]{6}>$/);

  const allowed = ["Read", "Write"];
  // Static tag inside code documentation must stay untouched as plain text
  const selfRefText = `Example:\n\`\`\`xml\n${TOOL_CALL_OPEN}{"name":"Read","arguments":{"path":"a.txt"}}${TOOL_CALL_CLOSE}\n\`\`\`\nNow calling:\n${tag.open}{\n  "name": "Write",\n  "arguments": {\n    "path": "out.txt",\n    "content": "line1\nline2",\n  },\n}${tag.close}`;

  const streamedText = [];
  const streamedCalls = [];
  const parser = new ToolCallStreamParser({
    allowedToolNames: allowed,
    openTag: tag.open,
    closeTag: tag.close,
    onText: (d) => streamedText.push(d),
    onToolCall: (c) => streamedCalls.push(c),
  });
  // Push in tiny 3-char chunks to stress streaming tag boundaries
  for (let i = 0; i < selfRefText.length; i += 3) {
    parser.push(selfRefText.slice(i, i + 3));
  }
  const parsed = parser.flush();

  assert.equal(parsed.toolCalls.length, 1);
  assert.equal(streamedCalls.length, 1);
  assert.equal(parsed.toolCalls[0].name, "Write");
  assert.deepEqual(parsed.toolCalls[0].argumentsObj, {
    path: "out.txt",
    content: "line1\nline2",
  });
  assert.equal(parsed.text.includes(TOOL_CALL_OPEN), true);
  assert.equal(streamedText.join(""), parsed.text);

  // Batch helper also accepts custom toolTag
  const batch = parseToolCallsFromText(
    `${tag.open}{"name":"Read","arguments":{"path":"x.js",}}${tag.close}`,
    allowed,
    tag,
  );
  assert.equal(batch.toolCalls.length, 1);
  assert.equal(batch.toolCalls[0].argumentsObj.path, "x.js");
});

test("normalizers propagate OpenAI tool is_error and extract Anthropic document blocks", () => {
  const oa = normalizeOpenAIRequest({
    model: "claude-opus-5.6-fast",
    messages: [
      { role: "user", content: "run it" },
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "tc_1", type: "function", function: { name: "Bash", arguments: "{}" } }],
      },
      { role: "tool", tool_call_id: "tc_1", content: "exit 1", is_error: true },
    ],
  });
  assert.equal(oa.messages.find((m) => m.role === "tool")?.isError, true);

  const anth = normalizeAnthropicRequest({
    model: "claude-opus-5.6-fast",
    messages: [
      {
        role: "user",
        content: [
          { type: "text", text: "Summarize these" },
          {
            type: "document",
            title: "notes.txt",
            source: { type: "text", media_type: "text/plain", data: "Hello plain doc" },
          },
          {
            type: "document",
            title: "data.json",
            source: {
              type: "base64",
              media_type: "application/json",
              data: Buffer.from('{"ok":true}').toString("base64"),
            },
          },
          {
            type: "document",
            title: "scan.pdf",
            source: { type: "base64", media_type: "application/pdf", data: "JVBERi0xLjQ=" },
          },
        ],
      },
    ],
  });
  const userText = anth.messages[0].text;
  assert.equal(userText.includes("Hello plain doc"), true);
  assert.equal(userText.includes('{"ok":true}'), true);
  assert.equal(userText.includes("[attached document omitted: scan.pdf]"), true);
});

test("hash-based lastAssistant summary matches without storing plaintext", () => {
  const secretText = "Confidential reply text 12345";
  const textSummary = buildLastAssistantSummary(secretText, []);
  assert.equal(JSON.stringify(textSummary).includes("Confidential"), false);
  assert.equal(
    matchesLastAssistant({ role: "assistant", text: "Confidential   reply\ntext 12345", toolCalls: [] }, textSummary),
    true,
  );
  assert.equal(
    matchesLastAssistant({ role: "assistant", text: "Different reply", toolCalls: [] }, textSummary),
    false,
  );

  const toolSummary = buildLastAssistantSummary("", [
    { id: "call_dc_1", name: "Read", argumentsJson: '{"path":"a.txt"}' },
  ]);
  assert.equal(JSON.stringify(toolSummary).includes("a.txt"), false);
  // Matches even if gateway remapped tool call ID
  assert.equal(
    matchesLastAssistant(
      {
        role: "assistant",
        text: "",
        toolCalls: [{ id: "toolu_remapped", name: "Read", argumentsJson: '{"path":"a.txt"}' }],
      },
      toolSummary,
    ),
    true,
  );
});

test("isPlainWorkerCandidate is opt-in by default and routes only short 0-tool single-turn text prompts when enabled", () => {
  const prev = process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER;
  try {
    delete process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER;
    assert.equal(reusePlainWorkerEnabled(), false);
    assert.equal(
      isPlainWorkerCandidate(
        { system: "Generate a short title.", messages: [{ role: "user", text: "Hello", images: [] }] },
        false,
      ),
      false,
    );

    process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER = "1";
    assert.equal(reusePlainWorkerEnabled(), true);
    assert.equal(
      isPlainWorkerCandidate(
        { system: "Generate a short title.", messages: [{ role: "user", text: "Hello", images: [] }] },
        false,
      ),
      true,
    );
    // Has tools -> false
    assert.equal(
      isPlainWorkerCandidate(
        { system: "", messages: [{ role: "user", text: "Hello", images: [] }] },
        true,
      ),
      false,
    );
    // Multi-turn -> false
    assert.equal(
      isPlainWorkerCandidate(
        {
          system: "",
          messages: [
            { role: "user", text: "Hi", images: [] },
            { role: "assistant", text: "Hey", toolCalls: [] },
            { role: "user", text: "Follow-up", images: [] },
          ],
        },
        false,
      ),
      false,
    );
    // Has image -> false
    assert.equal(
      isPlainWorkerCandidate(
        { system: "", messages: [{ role: "user", text: "Look", images: [{ mimeType: "image/png", data: "AA==" }] }] },
        false,
      ),
      false,
    );
  } finally {
    if (prev === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER;
    else process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER = prev;
  }
});

test("DevinCloudClient persists sessions cleanly without secrets/plaintext and survives _onClose", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-test-"));
  const storePath = path.join(tmpDir, "sessions.json");
  try {
    const c1 = new DevinCloudClient({
      token: "devin-session-token$SUPER_SECRET_TOKEN",
      orgId: "org-test-123",
      sessionStorePath: storePath,
    });
    const tag = createToolTagPair();
    const now = Date.now();
    c1.sessions.set("devin-opus-5-6-fast\u0000hint:s1\u0000tools", {
      sessionId: "devin-live-1",
      poolKey: "devin-opus-5-6-fast\u0000hint:s1\u0000tools",
      modelValue: "devin-opus-5-6-fast",
      systemBytes: 512,
      declaredTools: new Map([["Read", "hash_read"]]),
      lastAssistant: buildLastAssistantSummary("Secret assistant message", []),
      toolTag: tag,
      isPlainWorker: false,
      workerTurns: 0,
      seenMessageIds: new Set(["evt_1"]),
      busy: true,
      nativeTurn: null,
      idleWaiters: new Set(),
      lastUsedAt: now,
    });
    c1.sessions.set("devin-opus-5-6-fast\u0000hint:expired\u0000tools", {
      sessionId: "devin-expired-1",
      poolKey: "devin-opus-5-6-fast\u0000hint:expired\u0000tools",
      modelValue: "devin-opus-5-6-fast",
      systemBytes: 100,
      declaredTools: new Map(),
      lastAssistant: null,
      toolTag: tag,
      isPlainWorker: false,
      workerTurns: 0,
      seenMessageIds: new Set(),
      busy: false,
      nativeTurn: null,
      idleWaiters: new Set(),
      lastUsedAt: now - 2 * 60 * 60 * 1000, // expired 2h ago
    });

    // Simulate unexpected WS drop: pooled sessions must survive and busy must unlock
    const fakeWs = { readyState: 1, close() {} };
    c1.ws = fakeWs;
    let woke = false;
    c1.sessions.get("devin-opus-5-6-fast\u0000hint:s1\u0000tools").idleWaiters.add(() => {
      woke = true;
    });
    c1._onClose(fakeWs, { code: 1011, reason: "keepalive timeout" });
    assert.equal(woke, true);
    assert.equal(c1.sessions.size, 2);
    assert.equal(c1.sessions.get("devin-opus-5-6-fast\u0000hint:s1\u0000tools").busy, false);

    // Close persists to disk
    c1.close();
    const rawDisk = fs.readFileSync(storePath, "utf8");
    assert.equal(rawDisk.includes("SUPER_SECRET_TOKEN"), false);
    assert.equal(rawDisk.includes("Secret assistant message"), false);
    assert.equal(rawDisk.includes("devin-live-1"), true);

    // Second client loads fresh session and queues expired one for archive
    const c2 = new DevinCloudClient({
      token: "devin-session-token$SUPER_SECRET_TOKEN",
      orgId: "org-test-123",
      sessionStorePath: storePath,
    });
    assert.equal(c2.sessions.size, 1);
    const restored = c2.sessions.get("devin-opus-5-6-fast\u0000hint:s1\u0000tools");
    assert.equal(restored.sessionId, "devin-live-1");
    assert.deepEqual(restored.toolTag, tag);
    assert.equal(restored.declaredTools.get("Read"), "hash_read");
    assert.deepEqual(c2._staleSessionIdsToArchive, ["devin-expired-1"]);
    c2.close({ archive: true });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("DevinCloudClient deduplicates concurrent first-turn createSession and nudges missed required tool", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-dummy",
    sessionStorePath: null,
  });

  let createCalls = 0;
  let promptCalls = 0;
  client.connect = async () => {};
  client.createSession = async () => {
    createCalls += 1;
    await new Promise((r) => setTimeout(r, 25));
    return {
      sessionId: `sess_${createCalls}`,
      configOptions: [
        { configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] },
      ],
    };
  };
  client.setSessionModel = async () => {};
  client.archiveSession = async () => {};
  client._sendChunkedPrompt = async ({ promptText, onText }) => {
    promptCalls += 1;
    // Extract the session's randomized tag from the prompt
    const m = promptText.match(/<(magpie_tool_call_[0-9a-f]{6})>/);
    const tagName = m ? m[1] : "magpie_tool_call";
    if (promptCalls === 1) {
      // First call simulates model ignoring tool_choice="required"
      onText?.("Let me explain first without calling a tool.");
      return { text: "Let me explain first without calling a tool.", thought: "", stopReason: "end_turn", messageIds: new Set(["m1"]) };
    }
    if (promptCalls === 2) {
      // Corrective nudge succeeds with tool call
      const callStr = `<${tagName}>{"name":"Read","arguments":{"path":"pkg.json"}}</${tagName}>`;
      onText?.(callStr);
      return { text: callStr, thought: "", stopReason: "end_turn", messageIds: new Set(["m2"]) };
    }
    onText?.("Second queued turn response");
    return { text: "Second queued turn response", thought: "", stopReason: "end_turn", messageIds: new Set(["m3"]) };
  };

  const spec = resolveCloudModel("claude-opus-5.6-fast");
  const canonical1 = {
    system: "Be helpful",
    messages: [{ role: "user", text: "Read pkg.json", images: [] }],
    tools: [{ name: "Read", description: "Read file", parameters: { type: "object", properties: { path: { type: "string" } } } }],
    toolChoice: { mode: "required", name: null },
    sessionHint: "conv-concurrent",
  };
  const canonical2 = {
    system: "Be helpful",
    messages: [{ role: "user", text: "Read pkg.json", images: [] }],
    tools: [{ name: "Read", description: "Read file", parameters: { type: "object", properties: { path: { type: "string" } } } }],
    toolChoice: { mode: "auto", name: null },
    sessionHint: "conv-concurrent",
  };

  const streamedText1 = [];
  const [res1, res2] = await Promise.all([
    client.chatBridged({
      model: spec,
      canonical: canonical1,
      onText: (d) => streamedText1.push(d),
    }),
    client.chatBridged({
      model: spec,
      canonical: canonical2,
    }),
  ]);

  // First turn recovered required tool call via nudge without leaking discarded prose
  assert.equal(res1.toolCalls.length, 1);
  assert.equal(res1.toolCalls[0].name, "Read");
  assert.equal(streamedText1.join(""), "");

  // Concurrent second request waited on createGate + busy lock; with default
  // strict isolation (recycleSlots off), the mismatched second request gets a
  // fresh isolated session rather than sharing sess_1's cloud history.
  assert.equal(createCalls, 2);
  assert.equal(res2.recycledSlot, false);
  assert.equal(res2.sessionId, "sess_2");
  assert.equal(res2.text, "Second queued turn response");
  client.close();
});

test("DevinCloudClient rejects pending RPCs/turns on close and guards stale ws", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-dummy",
    sessionStorePath: null,
  });

  const staleWs = { readyState: 1 };
  const liveWs = { readyState: 1 };
  client.ws = liveWs;
  client.lastReceivedAt = 0;
  client._onMessage(staleWs, { data: "{}" });
  assert.equal(client.lastReceivedAt, 0);
  client._onMessage(liveWs, { data: "{}" });
  assert.ok(client.lastReceivedAt > 0);

  client.ws = {
    readyState: 1,
    send() {
      throw new Error("socket broken");
    },
  };
  await assert.rejects(() => client._rpc("ping", {}), /socket broken/);
  assert.equal(client.pending.size, 0);

  let rpcRejected = false;
  let turnFailed = false;
  client.pending.set(1, { resolveMessage() {}, reject() { rpcRejected = true; } });
  client.turns.set("s1", { fail() { turnFailed = true; } });
  client.ws = { readyState: 1, close() {} };
  client.close();
  assert.equal(rpcRejected, true);
  assert.equal(turnFailed, true);
  assert.equal(client.pending.size, 0);
  assert.equal(client.turns.size, 0);

  assert.equal(classifyErrorStatus({ code: -32003, message: "Message is too long" }), 400);
  assert.equal(classifyErrorStatus(new Error("429 rate limit exceeded")), 429);
});

test("classicFetch handles /v1/messages/count_tokens locally and rejects unknown routes", async () => {
  const res = await classicFetch("https://app.devin.ai/api/v1/messages/count_tokens", {
    method: "POST",
    body: JSON.stringify({
      model: "claude-opus-5.6-fast",
      system: "You are a coding assistant.",
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "你好，请帮我分析这段代码。" },
            {
              type: "document",
              title: "app.js",
              source: { type: "text", media_type: "text/plain", data: "console.log('hello world');".repeat(40) },
            },
          ],
        },
      ],
      tools: [
        {
          name: "Read",
          description: "Read a file from disk",
          input_schema: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
        },
      ],
    }),
  });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(typeof body.input_tokens, "number");
  assert.ok(body.input_tokens > 100);

  const notFound = await classicFetch("https://app.devin.ai/api/v1/unknown", {
    method: "POST",
    body: "{}",
  });
  assert.equal(notFound.status, 404);

  const badJson = await classicFetch("https://app.devin.ai/api/v1/messages/count_tokens", {
    method: "POST",
    body: "{not-json",
  });
  assert.equal(badJson.status, 400);
});

test("DevinCloudClient reuses plain-worker session (opt-in) scoped by sessionHint and systemHash", async () => {
  const prev = process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER;
  process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER = "1";
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-dummy",
    sessionStorePath: null,
  });
  try {
    let createCalls = 0;
    client.connect = async () => {};
    client.createSession = async () => {
      createCalls += 1;
      await new Promise((r) => setTimeout(r, 15));
      return {
        sessionId: `pw_${createCalls}`,
        configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
      };
    };
    client.setSessionModel = async () => {};
    client.archiveSession = async () => {};
    let callNum = 0;
    client._sendChunkedPrompt = async ({ promptText, onText }) => {
      callNum += 1;
      const reply = callNum === 1 ? "Title One" : `Title Two (${promptText.includes("NEW INDEPENDENT REQUEST") ? "isolated" : "raw"})`;
      onText?.(reply);
      return { text: reply, thought: "", stopReason: "end_turn", messageIds: new Set([`pw_m${callNum}`]) };
    };

    const spec = resolveCloudModel("claude-opus-5.6-fast");
    const reqA = { system: "Make a title", messages: [{ role: "user", text: "Hello A", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "same-conv" };
    const reqB = { system: "Make a title", messages: [{ role: "user", text: "Hello B", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "same-conv" };
    const reqOtherConv = { system: "Make a title", messages: [{ role: "user", text: "Hello C", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "other-conv" };

    const [r1, r2] = await Promise.all([
      client.chatBridged({ model: spec, canonical: reqA }),
      client.chatBridged({ model: spec, canonical: reqB }),
    ]);
    const r3 = await client.chatBridged({ model: spec, canonical: reqOtherConv });

    assert.equal(createCalls, 2);
    assert.equal(r1.sessionId, "pw_1");
    assert.equal(r2.sessionId, "pw_1");
    assert.equal(r1.reusedSession, false);
    assert.equal(r2.reusedSession, true);
    assert.equal(r2.text, "Title Two (isolated)");
    // Different sessionHint gets its own isolated session even with opt-in plain-worker!
    assert.equal(r3.sessionId, "pw_2");
    assert.equal(r3.reusedSession, false);
  } finally {
    client.close();
    if (prev === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER;
    else process.env.MAGPIE_DEVIN_CLOUD_REUSE_PLAIN_WORKER = prev;
  }
});

test("DevinCloudClient reuses plain 0-tool sessions by append-only prefix hash (stateless classifier)", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-dummy",
    sessionStorePath: null,
  });
  let createCalls = 0;
  const sentPrompts = [];
  client.connect = async () => {};
  client.createSession = async () => {
    createCalls += 1;
    return {
      sessionId: `cls_${createCalls}`,
      configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
    };
  };
  client.setSessionModel = async () => {};
  client.archiveSession = async () => {};
  client._sendChunkedPrompt = async ({ promptText, onText }) => {
    sentPrompts.push(promptText);
    const reply = "<severity>10</severity>";
    onText?.(reply);
    return { text: reply, thought: "", stopReason: "end_turn", messageIds: new Set([`m_${sentPrompts.length}`]) };
  };

  const spec = resolveCloudModel("claude-opus-5.6-fast");
  const bigClassifierSystem = "You are a security monitor.\n" + "Rule line.\n".repeat(400);
  const baseTranscript = [
    { role: "user", text: "Fix bug", images: [] },
    { role: "assistant", text: "Checking file", toolCalls: [] },
    { role: "user", text: "Action 1: Read app.js", images: [] },
  ];

  // Call 1: full transcript + big system prompt
  const r1 = await client.chatBridged({
    model: spec,
    canonical: {
      system: bigClassifierSystem,
      messages: baseTranscript,
      tools: [],
      toolChoice: { mode: "auto", name: null },
      sessionHint: "sess-desktop-1",
    },
  });
  assert.equal(createCalls, 1);
  assert.equal(r1.reusedSession, false);

  // Call 2: appends 1 new action WITHOUT feeding back Call 1's "<severity>10</severity>" reply
  const r2 = await client.chatBridged({
    model: spec,
    canonical: {
      system: bigClassifierSystem,
      messages: [
        ...baseTranscript,
        { role: "user", text: "Action 2: Bash npm test", images: [] },
      ],
      tools: [],
      toolChoice: { mode: "auto", name: null },
      sessionHint: "sess-desktop-1",
    },
  });
  assert.equal(createCalls, 1);
  assert.equal(r2.reusedSession, true);
  assert.equal(r2.sessionId, "cls_1");
  // Call 2 must send ONLY the small newly appended delta, NOT re-send the 4KB+ system prompt
  assert.ok(sentPrompts[1].length < sentPrompts[0].length / 4);
  assert.equal(sentPrompts[1].includes("Action 2: Bash npm test"), true);
  assert.equal(sentPrompts[1].includes("NEW INDEPENDENT EVALUATION"), true);
  client.close();
});

test("DevinCloudClient keeps a completed reuse session alive across Abort and passes cancelled IDs forward", async () => {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-abort-reuse", sessionStorePath: null });
  const controller = new AbortController();
  const sent = [];
  const cancelled = [];
  const archived = [];
  let releaseCancel;
  const cancelPending = new Promise((resolve) => {
    releaseCancel = resolve;
  });
  let createCalls = 0;
  let sendCalls = 0;
  client.ws = { readyState: 1 };
  client.connect = async () => {};
  client.createSession = async () => ({
    sessionId: `abort_${++createCalls}`,
    configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
  });
  client.setSessionModel = async () => {};
  client._rpc = async (method, params) => {
    if (method === "session/cancel") {
      cancelled.push(params.sessionId);
      await cancelPending;
    }
    return {};
  };
  client.archiveSession = async (sid) => {
    archived.push(sid);
  };
  client._sendChunkedPrompt = async ({ promptText, onText, signal, priorMessageIds }) => {
    sendCalls += 1;
    sent.push({ promptText, priorMessageIds: new Set(priorMessageIds || []) });
    if (sendCalls === 2) {
      return new Promise((_, reject) => {
        signal.addEventListener("abort", () => {
          void client.cancelSession("abort_1");
          const error = new Error("Devin Cloud request aborted");
          error._aborted = true;
          error._messageIds = ["cancelled-turn-fragment"];
          reject(error);
        }, { once: true });
      });
    }
    onText?.(sendCalls === 1 ? "A1" : "A3");
    return {
      text: sendCalls === 1 ? "A1" : "A3",
      thought: "",
      stopReason: "end_turn",
      messageIds: new Set([`m${sendCalls}`]),
    };
  };

  const spec = resolveCloudModel("claude-opus-5.6-fast");
  const base = {
    system: "Coding",
    tools: [],
    toolChoice: { mode: "auto", name: null },
    sessionHint: "abort-reuse",
  };
  await client.chatBridged({
    model: spec,
    canonical: { ...base, messages: [{ role: "user", text: "U1", images: [] }] },
  });

  const abortedTurn = client.chatBridged({
    model: spec,
    signal: controller.signal,
    canonical: {
      ...base,
      messages: [
        { role: "user", text: "U1", images: [] },
        { role: "assistant", text: "A1", toolCalls: [] },
        { role: "user", text: "U2", images: [] },
      ],
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  controller.abort();
  await assert.rejects(abortedTurn, /aborted/);

  const entry = [...client.sessions.values()].find((item) => item.sessionId === "abort_1");
  assert.equal(createCalls, 1);
  assert.deepEqual(cancelled, ["abort_1"]);
  assert.deepEqual(archived, []);
  assert.ok(entry);
  assert.equal(entry.sessionId, "abort_1");
  assert.equal(entry.seenMessageIds.has("cancelled-turn-fragment"), true);

  const thirdPending = client.chatBridged({
    model: spec,
    canonical: {
      ...base,
      messages: [
        { role: "user", text: "U1", images: [] },
        { role: "assistant", text: "A1", toolCalls: [] },
        { role: "user", text: "U2", images: [] },
        { role: "user", text: "U3", images: [] },
      ],
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(sendCalls, 2);
  releaseCancel();
  const third = await thirdPending;
  assert.equal(third.sessionId, "abort_1");
  assert.equal(createCalls, 1);
  assert.equal(sent[2].priorMessageIds.has("cancelled-turn-fragment"), true);
  assert.equal(sent[2].promptText.includes("U3"), true);
  client.close();
});

test("DevinCloudClient still archives a first-turn Abort and non-Abort reuse errors", async () => {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-abort-cleanup", sessionStorePath: null });
  const archived = [];
  let createCalls = 0;
  let sendCalls = 0;
  client.ws = { readyState: 1 };
  client.connect = async () => {};
  client.createSession = async () => ({
    sessionId: `cleanup_${++createCalls}`,
    configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
  });
  client.setSessionModel = async () => {};
  client.archiveSession = async (sid) => archived.push(sid);
  client._sendChunkedPrompt = async ({ signal }) => {
    sendCalls += 1;
    if (sendCalls === 1) {
      const error = new Error("Devin Cloud request aborted");
      error._aborted = true;
      throw error;
    }
    throw new Error("non-abort turn failure");
  };
  const spec = resolveCloudModel("claude-opus-5.6-fast");
  await assert.rejects(
    client.chatBridged({
      model: spec,
      signal: AbortSignal.abort(),
      canonical: { system: "", messages: [{ role: "user", text: "first", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "first-abort" },
    }),
  );
  await assert.rejects(
    client.chatBridged({
      model: spec,
      canonical: { system: "", messages: [{ role: "user", text: "second", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "non-abort" },
    }),
  );
  assert.deepEqual(archived, ["cleanup_1", "cleanup_2"]);
  assert.equal(client.sessions.size, 0);
  client.close();
});

test("resolveAcpLocale respects explicit env, LANG, and macOS AppleLanguages", () => {
  assert.equal(
    resolveAcpLocale({ env: { MAGPIE_DEVIN_CLOUD_LOCALE: "zh-CN", LANG: "en_US.UTF-8" }, platform: "linux" }),
    "zh-CN",
  );
  assert.equal(
    resolveAcpLocale({ env: { LANG: "zh_CN.UTF-8" }, platform: "linux" }),
    "zh-CN",
  );
  assert.equal(
    resolveAcpLocale({
      env: { LANG: "C.UTF-8" },
      platform: "darwin",
      readDarwinLanguages: () => '(\n    "zh-Hans-CN",\n    "en-US"\n)\n',
    }),
    "zh-CN",
  );
});

test("DevinCloudClient does not swallow -32001 RPC error behind early idle/refusal and auto-heals via sleep", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-dummy",
    sessionStorePath: null,
  });

  // 1) Verify _promptOnSession rejects with the real -32001 RPC error even if
  //    state_update: idle (refusal) arrives BEFORE the JSON-RPC error frame!
  let sentRpcId = 0;
  client.ws = {
    readyState: 1,
    send(raw) {
      const msg = JSON.parse(raw);
      if (msg.method === "session/prompt") {
        sentRpcId = msg.id;
        // Simulate exact Devin Cloud ordering: running -> idle(refusal) -> RPC error -32001
        queueMicrotask(() => {
          client._onMessage(client.ws, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: { sessionId: "sess_cap", update: { sessionUpdate: "state_update", state: "running" } },
            }),
          });
          client._onMessage(client.ws, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: { sessionId: "sess_cap", update: { sessionUpdate: "state_update", state: "idle", stopReason: "refusal" } },
            }),
          });
          setTimeout(() => {
            client._onMessage(client.ws, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                id: sentRpcId,
                error: { code: -32001, message: "You exceeded your concurrent session limit of 10" },
              }),
            });
          }, 10);
        });
      }
    },
  };
  await assert.rejects(
    () => client._promptOnSession({ sessionId: "sess_cap", promptText: "hi", timeoutMs: 5000 }),
    (err) => err.code === -32001 && err.httpStatus === 429,
  );

  // 2) Verify chatBridged auto-frees concurrent sessions on -32001 and succeeds on retry
  let attempt = 0;
  let freedCalled = 0;
  client.connect = async () => {};
  client.createSession = async () => ({
    sessionId: `heal_${attempt + 1}`,
    configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
  });
  client.setSessionModel = async () => {};
  client.archiveSession = async () => {};
  client._freeConcurrentSessions = async () => {
    freedCalled += 1;
    return ["old_1", "old_2"];
  };
  client._sendChunkedPrompt = async ({ onText }) => {
    attempt += 1;
    if (attempt === 1) {
      const err = new Error("Devin Cloud session/prompt: You exceeded your concurrent session limit of 10");
      err.code = -32001;
      err.httpStatus = 429;
      throw err;
    }
    onText?.("HEALED_OK");
    return { text: "HEALED_OK", thought: "", stopReason: "end_turn", messageIds: new Set(["m1"]) };
  };

  const res = await client.chatBridged({
    model: resolveCloudModel("claude-opus-5.6-fast"),
    canonical: { system: "", messages: [{ role: "user", text: "hi", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "" },
  });
  assert.equal(freedCalled, 1);
  assert.equal(attempt, 2);
  assert.equal(res.text, "HEALED_OK");
  client.close();
});

test("v0.7.0 fixed-slot recycling (opt-in) reuses evicted slots across models and persists standby slots", async () => {
  const prevRecycle = process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS;
  assert.equal(recycleSlotsEnabled(), false); // disabled by default in v0.8.0
  process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS = "1";
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-recycle-"));
  const storePath = path.join(tmpDir, "sessions.json");
  try {
    const client = new DevinCloudClient({
      token: "dummy",
      orgId: "org-recycle",
      sessionStorePath: storePath,
      cwd: "/workspace/recycle-one",
    });
    let createCalls = 0;
    const switched = [];
    const freshFlags = [];
    client.connect = async () => {};
    client.createSession = async () => {
      createCalls += 1;
      return {
        sessionId: `slot_${createCalls}`,
        configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }, { value: "devin-gpt-6-3-astra" }] }],
      };
    };
    client.setSessionModel = async () => {};
    client.switchSessionModel = async (sid, model) => {
      switched.push({ sid, value: model.value });
    };
    client.archiveSession = async () => {};
    client.sleepSession = async () => {};
    client._sendChunkedPrompt = async ({ isFreshSession, onText }) => {
      freshFlags.push(isFreshSession);
      onText?.("OK_SLOT");
      return { text: "OK_SLOT", thought: "", stopReason: "end_turn", messageIds: new Set() };
    };

    // Conversation 1 creates slot_1 on Opus 5.6 Fast
    const r1 = await client.chatBridged({
      model: resolveCloudModel("claude-opus-5.6-fast"),
      canonical: {
        system: "Sys",
        messages: [{ role: "user", text: "Conv 1", images: [] }],
        tools: [{ name: "Read", description: "Read file", parameters: { type: "object", properties: {} } }],
        toolChoice: { mode: "auto", name: null },
        sessionHint: "conv-1",
      },
    });
    assert.equal(createCalls, 1);
    assert.equal(r1.sessionId, "slot_1");
    assert.equal(freshFlags[0], true);

    // Expire Conv 1 past TTL -> moves slot_1 into recycledSlots standby pool (slept)
    const entry1 = [...client.sessions.values()][0];
    entry1.lastUsedAt = Date.now() - 40 * 60 * 1000;
    client._pruneSessions(true);
    assert.equal(client.sessions.size, 0);
    assert.equal(client.recycledSlots.length, 1);
    assert.equal(client.recycledSlots[0].sessionId, "slot_1");
    assert.equal(client.recycledSlots[0].cwd, "/workspace/recycle-one");
    assert.equal(client.recycledSlots[0].slept, true);

    // Persist across restart & verify standby slot is restored on new client!
    client.recycledSlots[0].sleepingAt = Date.now() - 10_000; // already settled
    client.close();

    const client2 = new DevinCloudClient({
      token: "dummy",
      orgId: "org-recycle",
      cwd: "/workspace/recycle-one",
      sessionStorePath: storePath,
    });
    assert.equal(client2.recycledSlots.length, 1);
    assert.equal(client2.recycledSlots[0].sessionId, "slot_1");
    assert.equal(client2.recycledSlots[0].cwd, "/workspace/recycle-one");

    client2.connect = async () => {};
    client2.createSession = async () => {
      createCalls += 1;
      return { sessionId: `slot_${createCalls}`, configOptions: [] };
    };
    client2.switchSessionModel = async (sid, model) => {
      switched.push({ sid, value: model.value });
    };
    client2._sendChunkedPrompt = async ({ isFreshSession, promptText, onText }) => {
      freshFlags.push(isFreshSession);
      assert.equal(promptText.includes("NEW CONVERSATION — START FRESH"), true);
      onText?.("OK_RECYCLED");
      return { text: "OK_RECYCLED", thought: "", stopReason: "end_turn", messageIds: new Set() };
    };

    // New conversation on a DIFFERENT model (gpt-6.3-astra) recycles slot_1 in-place!
    const r2 = await client2.chatBridged({
      model: resolveCloudModel("gpt-6.3-astra"),
      canonical: {
        system: "Sys 2",
        messages: [{ role: "user", text: "Conv 2", images: [] }],
        tools: [{ name: "Read", description: "Read file", parameters: { type: "object", properties: {} } }],
        toolChoice: { mode: "auto", name: null },
        sessionHint: "conv-2",
      },
    });
    assert.equal(createCalls, 1); // ZERO new Devin sessions created!
    assert.equal(r2.sessionId, "slot_1");
    assert.equal(r2.recycledSlot, true);
    assert.equal(r2.wokeFromSleep, true);
    assert.equal([...client2.sessions.values()].find((entry) => entry.sessionId === "slot_1").cwd, "/workspace/recycle-one");
    assert.equal(freshFlags[1], false); // Recycled slot uses 29.2K follow-up cap!
    assert.deepEqual(switched, [{ sid: "slot_1", value: "devin-gpt-6-3-astra" }]);
    client2.close({ archive: true });
  } finally {
    if (prevRecycle === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS;
    else process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS = prevRecycle;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("v0.7.0 idle auto-sleep frees slots while preserving wakeable delta session & refreshes tool protocol", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-sleep-refresh",
    sessionStorePath: null,
  });
  const sleptIds = [];
  const sentPrompts = [];
  client.connect = async () => {};
  client.createSession = async () => ({
    sessionId: "sess_long_1",
    configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
  });
  client.setSessionModel = async () => {};
  client.sleepSession = async (sid) => {
    sleptIds.push(sid);
    return {};
  };
  client.archiveSession = async () => {};
  client._sendChunkedPrompt = async ({ promptText, onText, onPermissionCancelled }) => {
    sentPrompts.push(promptText);
    if (sentPrompts.length === 1) {
      // Simulate cloud model accidentally trying to run a Devin VM tool on Turn 1
      onPermissionCancelled?.("shell");
    }
    const reply = `Reply #${sentPrompts.length}`;
    onText?.(reply);
    return { text: reply, thought: "", stopReason: "end_turn", messageIds: new Set([`m${sentPrompts.length}`]) };
  };

  const tools = [{ name: "Read", description: "Read local file", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } }];
  const spec = resolveCloudModel("claude-opus-5.6-fast");

  // Turn 1 (triggers a permission cancel)
  const r1 = await client.chatBridged({
    model: spec,
    canonical: { system: "Coding", messages: [{ role: "user", text: "Step 1", images: [] }], tools, toolChoice: { mode: "auto", name: null }, sessionHint: "long-1" },
  });
  assert.equal(r1.sessionId, "sess_long_1");

  // Simulate 6 minutes idle (> default 5 min idleSleepMs, < 30 min TTL)
  const entry = [...client.sessions.values()][0];
  entry.lastUsedAt = Date.now() - 6 * 60 * 1000;
  client._pruneSessions(true);
  assert.deepEqual(sleptIds, ["sess_long_1"]);
  assert.equal(client.sessions.size, 1); // Still mapped for wakeable delta!
  assert.equal(entry.slept, true);
  entry.sleepingAt = Date.now() - 10_000; // suspend already settled

  // Turn 2: wakes from sleep AND refreshes tool protocol because Turn 1 had a permission cancel!
  const r2 = await client.chatBridged({
    model: spec,
    canonical: {
      system: "Coding",
      messages: [
        { role: "user", text: "Step 1", images: [] },
        { role: "assistant", text: "Reply #1", toolCalls: [] },
        { role: "user", text: "Step 2", images: [] },
      ],
      tools,
      toolChoice: { mode: "auto", name: null },
      sessionHint: "long-1",
    },
  });
  assert.equal(r2.reusedSession, true);
  assert.equal(r2.wokeFromSleep, true);
  assert.equal(r2.protocolRefreshed, true);
  assert.equal(entry.slept, false);
  assert.equal(entry.turnsSinceProtocolRefresh, 0);
  assert.equal(sentPrompts[1].includes("[Protocol Reminder — Active Local Functions]"), true);
  assert.equal(sentPrompts[1].includes("- Read:"), true);

  // Turn 3 (after simulating 20 delta turns): triggers periodic refresh too!
  entry.turnsSinceProtocolRefresh = 20;
  const r3 = await client.chatBridged({
    model: spec,
    canonical: {
      system: "Coding",
      messages: [
        { role: "user", text: "Step 1", images: [] },
        { role: "assistant", text: "Reply #1", toolCalls: [] },
        { role: "user", text: "Step 2", images: [] },
        { role: "assistant", text: "Reply #2", toolCalls: [] },
        { role: "user", text: "Step 22", images: [] },
      ],
      tools,
      toolChoice: { mode: "auto", name: null },
      sessionHint: "long-1",
    },
  });
  assert.equal(r3.protocolRefreshed, true);
  assert.equal(sentPrompts[2].includes("[Protocol Reminder — Active Local Functions]"), true);
  client.close();
});

test("v0.7.1 recovers cleanly when a woken/recycled slot returns an empty turn before first byte", async () => {
  const prevRecycle = process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS;
  process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS = "1";
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-empty-recover",
    sessionStorePath: null,
  });
  try {
    let createCalls = 0;
    let sendCalls = 0;
    client.connect = async () => {};
    client.createSession = async () => {
      createCalls += 1;
      return {
        sessionId: `fresh_${createCalls}`,
        configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
      };
    };
    client.setSessionModel = async () => {};
    client.switchSessionModel = async () => {};
    client.archiveSession = async () => {};
    client.sleepSession = async () => {};

    // Pre-seed a standby sleeping recycled slot that misbehaves with an empty response
    client.recycledSlots.push({
      sessionId: "slot_stale_empty",
      modelValue: "devin-opus-5-6-fast",
      slotTurns: 5,
      slept: true,
      sleepingAt: Date.now() - 20_000,
      seenMessageIds: new Set(),
      lastUsedAt: Date.now() - 60_000,
    });

    client._sendChunkedPrompt = async ({ sessionId, onText }) => {
      sendCalls += 1;
      if (sessionId === "slot_stale_empty") {
        // Simulate empty mid-suspend race turn
        return { text: "", thought: "", stopReason: "end_turn", messageIds: new Set() };
      }
      onText?.("RECOVERED_CLEANLY");
      return { text: "RECOVERED_CLEANLY", thought: "", stopReason: "end_turn", messageIds: new Set(["m2"]) };
    };

    const res = await client.chatBridged({
      model: resolveCloudModel("claude-opus-5.6-fast"),
      canonical: {
        system: "Sys",
        messages: [{ role: "user", text: "Hello", images: [] }],
        tools: [],
        toolChoice: { mode: "auto", name: null },
        sessionHint: "recover-empty",
      },
    });
    assert.equal(sendCalls, 2);
    assert.equal(createCalls, 1);
    assert.equal(res.sessionId, "fresh_1");
    assert.equal(res.text, "RECOVERED_CLEANLY");
  } finally {
    client.close();
    if (prevRecycle === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS;
    else process.env.MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS = prevRecycle;
  }
});

test("v0.7.2 canonical sorted-key hashing makes tool diffs and lastAssistant immune to Go/JS JSON key reordering", () => {
  const jsOrderTools = [
    {
      name: "Read",
      description: "Read a file",
      parameters: {
        type: "object",
        properties: { file_path: { type: "string", description: "Path" }, offset: { type: "number" } },
        required: ["file_path"],
      },
    },
  ];
  const goOrderTools = [
    {
      name: "Read",
      description: "Read a file",
      parameters: {
        properties: { offset: { type: "number" }, file_path: { description: "Path", type: "string" } },
        required: ["file_path"],
        type: "object",
      },
    },
  ];
  const prevMap = buildDeclaredToolsMap(jsOrderTools);
  const diff = diffDeclaredTools(prevMap, goOrderTools);
  assert.deepEqual(diff.addedOrUpdated, []);
  assert.deepEqual(diff.removed, []);

  // Also verify matchesLastAssistant survives BOTH ID remapping AND argument key reordering
  const summary = buildLastAssistantSummary("", [
    { id: "call_dc_1", name: "Read", argumentsObj: { file_path: "a.txt", offset: 10 }, argumentsJson: '{"file_path":"a.txt","offset":10}' },
  ]);
  assert.equal(
    matchesLastAssistant(
      {
        role: "assistant",
        text: "",
        toolCalls: [{ id: "toolu_remapped", name: "Read", argumentsObj: { offset: 10, file_path: "a.txt" }, argumentsJson: '{"offset":10,"file_path":"a.txt"}' }],
      },
      summary,
    ),
    true,
  );
});

test("compileFullPrompt includes custom randomized tool tags consistently", () => {
  const tag = createToolTagPair();
  const compiled = compileFullPrompt(
    {
      system: "Sys",
      messages: [{ role: "user", text: "Hi", images: [] }],
      tools: [{ name: "Read", description: "Read file", parameters: { type: "object", properties: {} } }],
      toolChoice: { mode: "auto", name: null },
    },
    true,
    false,
    tag,
  );
  assert.equal(compiled.promptText.includes(tag.open), true);
  assert.equal(compiled.promptText.includes(tag.close), true);
  assert.equal(compiled.promptText.includes(TOOL_CALL_OPEN), false);
});

test("v0.8.0: session/prompt relies on resettable activity watchdog with no conflicting RPC timer", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-timeout",
    sessionStorePath: null,
  });
  try {
    let promptRpcId = 0;
    client.ws = {
      readyState: 1,
      send(raw) {
        const msg = JSON.parse(raw);
        if (msg.method === "session/prompt") {
          promptRpcId = msg.id;
          // Turn starts immediately, then streams 3 chunks spaced 45ms apart
          // (> total 80ms timeoutMs) BEFORE session/prompt RPC resolves.
          setTimeout(() => {
            client._onMessage(client.ws, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: { sessionId: "s_long", update: { sessionUpdate: "state_update", state: "running" } },
              }),
            });
            client._onMessage(client.ws, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: { sessionId: "s_long", update: { sessionUpdate: "agent_message_chunk", messageId: "m1", content: { type: "text", text: "A" } } },
              }),
            });
          }, 35);
          setTimeout(() => {
            client._onMessage(client.ws, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: { sessionId: "s_long", update: { sessionUpdate: "agent_message_chunk", messageId: "m1", content: { type: "text", text: "B" } } },
              }),
            });
          }, 80);
          setTimeout(() => {
            client._onMessage(client.ws, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: { sessionId: "s_long", update: { sessionUpdate: "agent_message_chunk", messageId: "m1", content: { type: "text", text: "C" } } },
              }),
            });
            client._onMessage(client.ws, {
              data: JSON.stringify({ jsonrpc: "2.0", id: promptRpcId, result: {} }),
            });
            client._onMessage(client.ws, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: { sessionId: "s_long", update: { sessionUpdate: "state_update", state: "idle", stopReason: "end_turn" } },
              }),
            });
          }, 125);
        }
      },
    };

    // Total duration (~130ms) exceeds inactivity timeout (80ms), yet succeeds
    // because every chunk resets the activity timer and RPC has no static timer!
    const res = await client._promptOnSession({
      sessionId: "s_long",
      promptText: "work",
      timeoutMs: 80,
    });
    assert.equal(res.text, "ABC");
    assert.equal(client.pending.size, 0);

    // Verify timeoutMs === 0 disables watchdog & RPC timeout cleanly
    const resNoTimeout = await client._promptOnSession({
      sessionId: "s_long",
      promptText: "work-infinite",
      timeoutMs: 0,
    });
    assert.equal(resNoTimeout.text, "ABC");
    assert.equal(client.pending.size, 0);

    // Verify inactivity timeout still cancels orphaned pending RPC cleanly
    client.cancelSession = async () => {};
    client.ws = { readyState: 1, send() {} };
    await assert.rejects(
      () => client._promptOnSession({ sessionId: "s_hang", promptText: "hang", timeoutMs: 40 }),
      /no activity/,
    );
    assert.equal(client.pending.size, 0);
  } finally {
    client.close();
  }
});

test("v0.8.0: _freeConcurrentSessions never sleeps user-owned external Devin sessions by default", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-safe-sleep",
    sessionStorePath: null,
  });
  const slept = [];
  client.ownedSessionIds.add("plugin_orphan_1");
  client.sleepSession = async (sid) => {
    slept.push(sid);
    return {};
  };
  client._rpc = async (method) => {
    if (method === "session/list") {
      return {
        sessions: [
          { sessionId: "user_web_session", _meta: { "cognition.ai/sessionStatus": "running", "cognition.ai/sortUpdatedAt": "2026-01-01T00:00:00Z" } },
          { sessionId: "plugin_orphan_1", _meta: { "cognition.ai/sessionStatus": "running", "cognition.ai/sortUpdatedAt": "2026-01-02T00:00:00Z" } },
        ],
      };
    }
    return {};
  };

  const freed = await client._freeConcurrentSessions("", 2);
  assert.deepEqual(freed, ["plugin_orphan_1"]);
  assert.deepEqual(slept, ["plugin_orphan_1"]);
  assert.equal(slept.includes("user_web_session"), false);
  client.close();
});

test("v0.8.0: persisted session cache isolates accounts by token and endpoint", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-iso-"));
  const sharedPath = path.join(tmpDir, "shared-sessions.json");
  const prevCacheDir = process.env.MAGPIE_CACHE_DIR;
  process.env.MAGPIE_CACHE_DIR = tmpDir;
  try {
    // 1) Default store paths differ for different tokens or URLs on the SAME orgId
    const a = new DevinCloudClient({ token: "tok_A", orgId: "same_org", url: "wss://app.devin.ai/api/acp/live" });
    const b = new DevinCloudClient({ token: "tok_B", orgId: "same_org", url: "wss://app.devin.ai/api/acp/live" });
    const c = new DevinCloudClient({ token: "tok_A", orgId: "same_org", url: "wss://staging.devin.ai/api/acp/live" });
    assert.notEqual(a.sessionStorePath, b.sessionStorePath);
    assert.notEqual(a.sessionStorePath, c.sessionStorePath);
    a.close();
    b.close();
    c.close();

    // 2) Even when sharing an explicit MAGPIE_DEVIN_CLOUD_SESSION_FILE path,
    //    scopeFingerprint prevents token B from loading token A's sessions!
    const acctA = new DevinCloudClient({ token: "tok_A", orgId: "same_org", sessionStorePath: sharedPath });
    acctA.sessions.set("devin-opus-5-6-fast\u0000hint:s1\u0000tools", {
      sessionId: "acctA_sess_1",
      poolKey: "devin-opus-5-6-fast\u0000hint:s1\u0000tools",
      modelValue: "devin-opus-5-6-fast",
      systemBytes: 10,
      systemHash: computeSystemPromptHash("Sys"),
      declaredTools: new Map(),
      lastAssistant: null,
      toolTag: createToolTagPair(),
      isPlainWorker: false,
      workerTurns: 0,
      seenMessageIds: new Set(),
      busy: false,
      nativeTurn: null,
      idleWaiters: new Set(),
      lastUsedAt: Date.now(),
    });
    acctA.close();

    const acctB = new DevinCloudClient({ token: "tok_B", orgId: "same_org", sessionStorePath: sharedPath });
    assert.equal(acctB.sessions.size, 0);
    acctB.close();
  } finally {
    if (prevCacheDir === undefined) delete process.env.MAGPIE_CACHE_DIR;
    else process.env.MAGPIE_CACHE_DIR = prevCacheDir;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("v0.8.0: persisted session cache isolates workspaces by cwd", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-cwd-iso-"));
  const sharedPath = path.join(tmpDir, "shared-sessions.json");
  const first = new DevinCloudClient({
    token: "tok_same",
    orgId: "org_same",
    cwd: "/workspace/first",
    sessionStorePath: sharedPath,
  });
  first.sessions.set("pool:first", {
    sessionId: "first_session",
    poolKey: "pool:first",
    cwd: "/workspace/first",
    modelValue: "devin-auto",
    declaredTools: new Map(),
    seenMessageIds: new Set(),
    lastUsedAt: Date.now(),
  });
  first.close();

  const second = new DevinCloudClient({
    token: "tok_same",
    orgId: "org_same",
    cwd: "/workspace/second",
    sessionStorePath: sharedPath,
  });
  assert.equal(second.sessions.size, 0);
  second.close();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test("v0.8.0: readDevinPluginAuth ignores legacy 'devin' provider and reads only 'devin-cloud'", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-auth-"));
  const authFile = path.join(tmpDir, "plugin-auth.json");
  const prevAuth = process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
  process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = authFile;
  try {
    fs.writeFileSync(authFile, JSON.stringify({
      devin: { key: "legacy_token", metadata: { orgId: "legacy_org" } },
    }));
    assert.equal(readDevinPluginAuth(), null);

    fs.writeFileSync(authFile, JSON.stringify({
      devin: { key: "legacy_token", metadata: { orgId: "legacy_org" } },
      "devin-cloud": { key: "cloud_token", metadata: { orgId: "cloud_org" } },
    }));
    const found = readDevinPluginAuth();
    assert.equal(found?.provider, "devin-cloud");
    assert.equal(found?.key, "cloud_token");
  } finally {
    if (prevAuth === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
    else process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = prevAuth;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("v0.8.0: full system prompt hash detects same-length/small edits while ignoring volatile <system-reminder>", async () => {
  assert.equal(
    computeSystemPromptHash("Rule A\n<system-reminder>time=1</system-reminder>"),
    computeSystemPromptHash("Rule A\n<system-reminder>time=2</system-reminder>"),
  );
  assert.notEqual(
    computeSystemPromptHash("Rule A"),
    computeSystemPromptHash("Rule B"),
  );

  const client = new DevinCloudClient({ token: "dummy", orgId: "org-sys", sessionStorePath: null });
  let createCalls = 0;
  client.connect = async () => {};
  client.createSession = async () => {
    createCalls += 1;
    return {
      sessionId: `sys_${createCalls}`,
      configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
    };
  };
  client.setSessionModel = async () => {};
  client.archiveSession = async () => {};
  client._sendChunkedPrompt = async ({ onText }) => {
    onText?.("Reply 1");
    return { text: "Reply 1", thought: "", stopReason: "end_turn", messageIds: new Set() };
  };

  const tools = [{ name: "Read", description: "Read", parameters: { type: "object", properties: {} } }];
  const spec = resolveCloudModel("claude-opus-5.6-fast");
  const basePrefix = "P".repeat(700);

  // Turn 1
  const r1 = await client.chatBridged({
    model: spec,
    canonical: {
      system: `${basePrefix} mode=READONLY`,
      messages: [{ role: "user", text: "Hi", images: [] }],
      tools,
      toolChoice: { mode: "auto", name: null },
      sessionHint: "sys-drift",
    },
  });
  assert.equal(r1.sessionId, "sys_1");

  // Turn 2: only volatile <system-reminder> changed -> MUST still reuse sys_1
  const r2 = await client.chatBridged({
    model: spec,
    canonical: {
      system: `${basePrefix} mode=READONLY\n<system-reminder>clock=12:01</system-reminder>`,
      messages: [
        { role: "user", text: "Hi", images: [] },
        { role: "assistant", text: "Reply 1", toolCalls: [] },
        { role: "user", text: "Next", images: [] },
      ],
      tools,
      toolChoice: { mode: "auto", name: null },
      sessionHint: "sys-drift",
    },
  });
  assert.equal(r2.reusedSession, true);
  assert.equal(r2.sessionId, "sys_1");

  // Turn 3: same byte length edit past byte 512 ("READONLY" -> "FULLACES") -> MUST rebuild session!
  const r3 = await client.chatBridged({
    model: spec,
    canonical: {
      system: `${basePrefix} mode=FULLACES`,
      messages: [
        { role: "user", text: "Hi", images: [] },
        { role: "assistant", text: "Reply 1", toolCalls: [] },
        { role: "user", text: "Next", images: [] },
        { role: "assistant", text: "Reply 1", toolCalls: [] },
        { role: "user", text: "Now edit", images: [] },
      ],
      tools,
      toolChoice: { mode: "auto", name: null },
      sessionHint: "sys-drift",
    },
  });
  assert.equal(r3.reusedSession, false);
  assert.equal(r3.sessionId, "sys_2");
  assert.equal(createCalls, 2);
  client.close();
});

test("v0.8.0: compactSchema & toolSpecHash preserve additionalProperties", () => {
  const strictTool = {
    name: "Patch",
    description: "Patch object",
    parameters: {
      type: "object",
      properties: { env: { type: "object", additionalProperties: { type: "string" } } },
      additionalProperties: false,
    },
  };
  const looseTool = {
    ...strictTool,
    parameters: {
      type: "object",
      properties: { env: { type: "object", additionalProperties: { type: "number" } } },
      additionalProperties: true,
    },
  };
  const compiled = compileFullPrompt({
    system: "",
    messages: [{ role: "user", text: "Hi", images: [] }],
    tools: [strictTool],
    toolChoice: { mode: "auto", name: null },
  });
  assert.equal(compiled.promptText.includes('"additionalProperties":false'), true);
  assert.equal(compiled.promptText.includes('"additionalProperties":{"type":"string"}'), true);

  const prev = buildDeclaredToolsMap([strictTool]);
  const diff = diffDeclaredTools(prev, [looseTool]);
  assert.equal(diff.addedOrUpdated.length, 1);
  assert.equal(diff.addedOrUpdated[0].name, "Patch");
});

test("v0.8.0: Base64 images and documents reject oversized payloads before full decode and still sniff valid PNGs", () => {
  // Valid 1x1 PNG header + body
  const pngBytes = Buffer.from([
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
  ]);
  const validAnth = normalizeAnthropicRequest({
    model: "claude-opus-5.6-fast",
    messages: [
      {
        role: "user",
        content: [
          { type: "image", source: { type: "base64", media_type: "image/jpeg", data: pngBytes.toString("base64") } },
        ],
      },
    ],
  });
  assert.equal(validAnth.messages[0].images.length, 1);
  assert.equal(validAnth.messages[0].images[0].mimeType, "image/png");
  assert.equal(validAnth.messages[0].images[0].bytes, pngBytes.length);

  // Oversized base64 document (> 256KB decoded) is rejected pre-decode cleanly
  const hugeDocB64 = "A".repeat(400_000);
  const bigDocAnth = normalizeAnthropicRequest({
    model: "claude-opus-5.6-fast",
    messages: [
      {
        role: "user",
        content: [
          { type: "document", title: "huge.txt", source: { type: "base64", media_type: "text/plain", data: hugeDocB64 } },
        ],
      },
    ],
  });
  assert.equal(bigDocAnth.messages[0].text.includes("[attached document omitted: huge.txt]"), true);

  // Oversized base64 image (> 8 MiB decoded) is rejected pre-decode cleanly
  const hugeImgB64 = pngBytes.toString("base64") + "A".repeat(12_000_000);
  const bigImgOa = normalizeOpenAIRequest({
    model: "claude-opus-5.6-fast",
    messages: [
      {
        role: "user",
        content: [{ type: "image_url", image_url: { url: `data:image/png;base64,${hugeImgB64}` } }],
      },
    ],
  });
  assert.equal(bigImgOa.messages[0].images.length, 0);
  assert.equal(bigImgOa.messages[0].text.includes("[image omitted]"), true);
});

test("v0.8.0: thinking exposure respects auto/always/off, trace omits previews by default, and SSE cancel never throws", async () => {
  const prevThinking = process.env.MAGPIE_DEVIN_CLOUD_THINKING;
  const prevToken = process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
  const prevOrg = process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
  const prevTraceDir = process.env.MAGPIE_DEVIN_CLOUD_TRACE_DIR;
  const prevTraceContent = process.env.MAGPIE_DEVIN_CLOUD_TRACE_CONTENT;
  const origChatBridged = DevinCloudClient.prototype.chatBridged;
  const tmpTraceDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-trace-"));
  try {
    // 1) Pure policy checks
    delete process.env.MAGPIE_DEVIN_CLOUD_THINKING;
    assert.equal(shouldExposeThinking({ api: "anthropic", request: {} }), false);
    assert.equal(shouldExposeThinking({ api: "anthropic", request: { thinking: { type: "enabled", budget_tokens: 1024 } } }), true);
    assert.equal(shouldExposeThinking({ api: "anthropic", request: { thinking: { type: "disabled" } } }), false);
    assert.equal(shouldExposeThinking({ api: "openai", request: {} }), false);
    assert.equal(shouldExposeThinking({ api: "openai", request: { reasoning_effort: "high" } }), true);
    assert.equal(shouldExposeThinking({ api: "openai", request: { reasoning_effort: "none" } }), false);

    process.env.MAGPIE_DEVIN_CLOUD_THINKING = "off";
    assert.equal(shouldExposeThinking({ api: "anthropic", request: { thinking: { type: "enabled" } } }), false);
    process.env.MAGPIE_DEVIN_CLOUD_THINKING = "always";
    assert.equal(shouldExposeThinking({ api: "anthropic", request: {} }), true);

    // 2) End-to-end classicFetch: auto mode suppresses thinking unless requested,
    //    and trace JSON omits plaintext previews unless MAGPIE_DEVIN_CLOUD_TRACE_CONTENT=1
    delete process.env.MAGPIE_DEVIN_CLOUD_THINKING;
    delete process.env.MAGPIE_DEVIN_CLOUD_TRACE_CONTENT;
    process.env.MAGPIE_DEVIN_CLOUD_TOKEN = "test-tok-v080";
    process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = "test-org-v080";
    process.env.MAGPIE_DEVIN_CLOUD_TRACE_DIR = tmpTraceDir;

    DevinCloudClient.prototype.chatBridged = async function ({ onText, onThought, signal }) {
      if (signal) {
        return await new Promise((resolve, reject) => {
          onThought?.("secret thought");
          onText?.("partial");
          const onAbort = () => reject(new Error("aborted"));
          if (signal.aborted) return onAbort();
          signal.addEventListener("abort", onAbort, { once: true });
        });
      }
      return {
        text: "Visible answer",
        thought: "Internal chain of thought",
        toolCalls: [{ id: "tc_1", name: "Read", argumentsObj: { secret: "API_KEY_123" }, argumentsJson: '{"secret":"API_KEY_123"}' }],
        stopReason: "end_turn",
        sessionId: "s_mock",
        reusedSession: false,
      };
    };

    // Without `thinking` in request -> no thinking block returned & trace has no plaintext
    const rNoThink = await classicFetch("https://app.devin.ai/api/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        model: "claude-opus-5.6-fast",
        messages: [{ role: "user", content: "SUPER_SENSITIVE_USER_PROMPT" }],
      }),
    });
    assert.equal(rNoThink.status, 200);
    const bodyNoThink = await rNoThink.json();
    assert.equal(bodyNoThink.content.some((b) => b.type === "thinking"), false);

    const traceFiles = fs.readdirSync(tmpTraceDir);
    assert.equal(traceFiles.length, 1);
    const traceRaw = fs.readFileSync(path.join(tmpTraceDir, traceFiles[0]), "utf8");
    assert.equal(traceRaw.includes("SUPER_SENSITIVE_USER_PROMPT"), false);
    assert.equal(traceRaw.includes("API_KEY_123"), false);

    // With `thinking: { type: "enabled" }` -> thinking block IS returned
    const rWithThink = await classicFetch("https://app.devin.ai/api/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        model: "claude-opus-5.6-fast",
        thinking: { type: "enabled", budget_tokens: 2048 },
        messages: [{ role: "user", content: "Explain" }],
      }),
    });
    const bodyWithThink = await rWithThink.json();
    assert.equal(bodyWithThink.content.some((b) => b.type === "thinking"), true);

    // 3) Cancelling SSE stream mid-flight must NOT throw ERR_INVALID_STATE
    const sseRes = await classicFetch("https://app.devin.ai/api/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        model: "claude-opus-5.6-fast",
        stream: true,
        thinking: { type: "enabled", budget_tokens: 2048 },
        messages: [{ role: "user", content: "Stream and cancel" }],
      }),
    });
    const reader = sseRes.body.getReader();
    const firstChunk = await reader.read();
    assert.equal(firstChunk.done, false);
    await reader.cancel();
    // Wait a tick for catch/finally inside ReadableStream start() to settle cleanly
    await new Promise((r) => setTimeout(r, 30));
  } finally {
    DevinCloudClient.prototype.chatBridged = origChatBridged;
    if (prevThinking === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_THINKING;
    else process.env.MAGPIE_DEVIN_CLOUD_THINKING = prevThinking;
    if (prevToken === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
    else process.env.MAGPIE_DEVIN_CLOUD_TOKEN = prevToken;
    if (prevOrg === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
    else process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = prevOrg;
    if (prevTraceDir === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_TRACE_DIR;
    else process.env.MAGPIE_DEVIN_CLOUD_TRACE_DIR = prevTraceDir;
    if (prevTraceContent === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_TRACE_CONTENT;
    else process.env.MAGPIE_DEVIN_CLOUD_TRACE_CONTENT = prevTraceContent;
    fs.rmSync(tmpTraceDir, { recursive: true, force: true });
  }
});

test("native MCP OpenAI SSE preserves parallel tool-call indexes", async () => {
  const original = DevinCloudClient.prototype.chatBridged;
  const previousToken = process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
  const previousOrg = process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
  process.env.MAGPIE_DEVIN_CLOUD_TOKEN = "test-native-index-token";
  process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = "test-native-index-org";
  DevinCloudClient.prototype.chatBridged = async function ({ onToolCall }) {
    onToolCall?.({ index: 0, id: "call_0", name: "Read", argumentsJson: '{"path":"a"}' });
    onToolCall?.({ index: 1, id: "call_1", name: "Write", argumentsJson: '{"path":"b"}' });
    return {
      text: "",
      thought: "",
      toolCalls: [
        { index: 0, id: "call_0", name: "Read", argumentsJson: '{"path":"a"}' },
        { index: 1, id: "call_1", name: "Write", argumentsJson: '{"path":"b"}' },
      ],
      stopReason: "tool-calls",
      sessionId: "native-index-session",
      reusedSession: false,
    };
  };
  try {
    const response = await classicFetch("https://app.devin.ai/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "claude-opus-5.6-fast", stream: true, messages: [{ role: "user", content: "use tools" }] }),
    });
    const payload = await response.text();
    const chunks = [...payload.matchAll(/data: (\{.*?\})\n\n/g)].map((m) => JSON.parse(m[1]));
    const indexes = chunks.flatMap((chunk) => chunk.choices?.[0]?.delta?.tool_calls || []).map((call) => call.index);
    assert.deepEqual(indexes, [0, 1]);
  } finally {
    DevinCloudClient.prototype.chatBridged = original;
    if (previousToken === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
    else process.env.MAGPIE_DEVIN_CLOUD_TOKEN = previousToken;
    if (previousOrg === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
    else process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = previousOrg;
  }
});

test("v0.8.1 (#3): cancelling _rpcWithHandle settles its promise with AbortError instead of hanging", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-cancel-rpc",
    sessionStorePath: null,
  });
  try {
    client.ws = { readyState: 1, send() {} };
    const handle = client._rpcWithHandle("session/prompt", { sessionId: "s1" }, 0);
    assert.equal(client.pending.size, 1);
    handle.cancel();
    assert.equal(client.pending.size, 0);

    const outcome = await Promise.race([
      handle.promise.then(
        () => "resolved",
        (err) => `rejected:${err.name}`,
      ),
      new Promise((resolve) => setTimeout(() => resolve("still-pending"), 50)),
    ]);
    assert.equal(outcome, "rejected:AbortError");
  } finally {
    client.close();
  }
});

test("v0.8.1 (#6): MAGPIE_DEVIN_CLOUD_TOKEN without MAGPIE_DEVIN_CLOUD_ORG_ID never mixes with stored plugin-auth orgId", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-envpair-"));
  const authFile = path.join(tmpDir, "plugin-auth.json");
  const prevAuth = process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
  const prevToken = process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
  const prevOrg = process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
  try {
    fs.writeFileSync(
      authFile,
      JSON.stringify({
        "devin-cloud": { key: "stored_tok", metadata: { orgId: "stored_org_B" } },
      }),
    );
    process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = authFile;
    process.env.MAGPIE_DEVIN_CLOUD_TOKEN = "env_tok_A";
    delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;

    await assert.rejects(
      () => resolveCredential(null),
      (err) => err.httpStatus === 401 && /MAGPIE_DEVIN_CLOUD_TOKEN is set without MAGPIE_DEVIN_CLOUD_ORG_ID/.test(err.message),
    );

    process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = "env_org_A";
    const paired = await resolveCredential(null);
    assert.equal(paired.key, "env_tok_A");
    assert.equal(paired.orgId, "env_org_A");
  } finally {
    if (prevAuth === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
    else process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = prevAuth;
    if (prevToken === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
    else process.env.MAGPIE_DEVIN_CLOUD_TOKEN = prevToken;
    if (prevOrg === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
    else process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = prevOrg;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("v0.8.1 (#8): dynamic model catalogs are strictly isolated per account+endpoint scope", () => {
  clearScopedModels();
  const cA = new DevinCloudClient({ token: "tok_A", orgId: "org_A", sessionStorePath: null });
  const cB = new DevinCloudClient({ token: "tok_B", orgId: "org_B", sessionStorePath: null });
  try {
    updateModelsFromConfigOptions(
      [
        {
          configId: "devin_version",
          options: [{ value: "devin-enterprise-secret-x", name: "Enterprise Secret X" }],
        },
      ],
      cA._scopeFingerprint,
    );

    const modelsA = getKnownCloudModels(cA._scopeFingerprint);
    const modelsB = getKnownCloudModels(cB._scopeFingerprint);
    assert.equal(modelsA.some((m) => m.id === "enterprise-secret-x"), true);
    assert.equal(modelsB.some((m) => m.id === "enterprise-secret-x"), false);

    // Scope A resolves its custom model; Scope B must NOT resolve Scope A's model
    assert.equal(resolveCloudModel("enterprise-secret-x", cA._scopeFingerprint).value, "devin-enterprise-secret-x");
    assert.throws(() => resolveCloudModel("enterprise-secret-x", cB._scopeFingerprint));

    // Clearing Scope A drops it cleanly
    clearScopedModels(cA._scopeFingerprint);
    assert.equal(getKnownCloudModels(cA._scopeFingerprint).some((m) => m.id === "enterprise-secret-x"), false);
  } finally {
    cA.close();
    cB.close();
    clearScopedModels();
  }
});

test("v0.8.1 (#2): native MCP sessions re-register local tools after WebSocket reconnect and reuse", async (t) => {
  process.env.MAGPIE_DEVIN_CLOUD_NATIVE_MCP = "1";
  t.after(() => delete process.env.MAGPIE_DEVIN_CLOUD_NATIVE_MCP);
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-mcp-reconn",
    sessionStorePath: null,
  });
  try {
    client.nativeMcpCapabilities = Object.freeze({ acp: true, http: false, stdio: false });
    client.connect = async () => {};
    client.createSession = async () => ({
      sessionId: "mcp_sess_1",
      configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
    });
    client.setSessionModel = async () => {};
    client.archiveSession = async () => {};

    let turnNum = 0;
    client._sendChunkedPrompt = async ({ onText }) => {
      turnNum += 1;
      const reply = `Reply ${turnNum}`;
      onText?.(reply);
      return { text: reply, thought: "", stopReason: "end_turn", messageIds: new Set([`m${turnNum}`]) };
    };

    const tools = [{ name: "ReadLocal", description: "Read local file", parameters: { type: "object", properties: {} } }];
    const spec = resolveCloudModel("claude-opus-5.6-fast");

    // Turn 1 registers tools
    await client.chatBridged({
      model: spec,
      canonical: {
        system: "Sys",
        messages: [{ role: "user", text: "Turn 1", images: [] }],
        tools,
        toolChoice: { mode: "auto", name: null },
        sessionHint: "mcp-conv-1",
      },
    });
    assert.equal(client.nativeSessionTools.get("mcp_sess_1")?.[0]?.name, "ReadLocal");

    // Simulate WebSocket drop which clears nativeSessionTools
    const fakeWs = { readyState: 1, close() {} };
    client.ws = fakeWs;
    client._onClose(fakeWs, { code: 1011, reason: "drop" });
    assert.equal(client.nativeSessionTools.size, 0);

    // Turn 2 reuses mcp_sess_1 and MUST re-register tools for tools/list & tools/call!
    const r2 = await client.chatBridged({
      model: spec,
      canonical: {
        system: "Sys",
        messages: [
          { role: "user", text: "Turn 1", images: [] },
          { role: "assistant", text: "Reply 1", toolCalls: [] },
          { role: "user", text: "Turn 2", images: [] },
        ],
        tools,
        toolChoice: { mode: "auto", name: null },
        sessionHint: "mcp-conv-1",
      },
    });
    assert.equal(r2.reusedSession, true);
    assert.equal(client.nativeSessionTools.get("mcp_sess_1")?.[0]?.name, "ReadLocal");

    // Verify mcp/message tools/list actually returns the re-registered tool!
    const sentResponses = [];
    client.ws = { readyState: 1, send(raw) { sentResponses.push(JSON.parse(raw)); } };
    await client._handleMcpMessage({
      id: 42,
      method: "mcp/message",
      params: { method: "tools/list", sessionId: "mcp_sess_1" },
    });
    assert.equal(sentResponses[0]?.result?.result?.tools?.[0]?.name, "ReadLocal");
  } finally {
    client.close();
  }
});

test("v0.8.1 (#4): disconnect-retry queues orphaned session and flushes sleep+archive after reconnect", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-orphan-queue",
    sessionStorePath: null,
  });
  try {
    let createCalls = 0;
    let sendCalls = 0;
    const sleptIds = [];
    const archivedBatches = [];

    client.ws = { readyState: 1, close() {} };
    client.connect = async () => {
      client.ws = { readyState: 1, close() {} };
      await client._flushStalePersistedSessions();
    };
    client.createSession = async () => {
      createCalls += 1;
      const sid = `sess_orphan_${createCalls}`;
      client.ownedSessionIds.add(sid);
      return {
        sessionId: sid,
        configOptions: [{ configId: "devin_version", options: [{ value: "devin-opus-5-6-fast" }] }],
      };
    };
    client.setSessionModel = async () => {};
    client.sleepSession = async (sid) => {
      sleptIds.push(sid);
      return {};
    };
    client._rpc = async (method, params) => {
      if (method === "_cognition.ai/sessions/bulkArchive") {
        archivedBatches.push(params.session_ids);
        return {};
      }
      return {};
    };
    client._sendChunkedPrompt = async ({ onText }) => {
      sendCalls += 1;
      if (sendCalls === 1) {
        // Simulate WebSocket already closed when attempt 1 fails pre-first-byte
        client.ws = null;
        const err = new Error("Devin Cloud WebSocket closed (code 1011)");
        err._transport = true;
        throw err;
      }
      onText?.("RETRY_OK");
      return { text: "RETRY_OK", thought: "", stopReason: "end_turn", messageIds: new Set(["m2"]) };
    };

    const res = await client.chatBridged({
      model: resolveCloudModel("claude-opus-5.6-fast"),
      canonical: {
        system: "Sys",
        messages: [{ role: "user", text: "Hi", images: [] }],
        tools: [],
        toolChoice: { mode: "auto", name: null },
        sessionHint: "orphan-test",
      },
    });
    assert.equal(res.text, "RETRY_OK");
    assert.equal(createCalls, 2);
    // Attempt 1's orphaned session MUST have been queued while WS was closed and
    // then slept + bulk-archived on reconnect before creating Attempt 2!
    assert.deepEqual(sleptIds, ["sess_orphan_1"]);
    assert.deepEqual(archivedBatches, [["sess_orphan_1"]]);
    assert.equal(client._staleSessionIdsToArchive.length, 0);
  } finally {
    client.close();
  }
});

test("v0.8.1 (#1): mid-stream WebSocket disconnect recovers via session/resume with prefix deduplication", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-midstream",
    sessionStorePath: null,
  });
  try {
    const emittedChunks = [];
    let resumeCalled = 0;
    let resumeParams = null;

    // Socket 1 emits initial chunks then abruptly drops mid-stream
    const ws1 = {
      readyState: 1,
      send(raw) {
        const msg = JSON.parse(raw);
        if (msg.method === "session/prompt") {
          queueMicrotask(() => {
            client._onMessage(ws1, {
              data: JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }),
            });
            client._onMessage(ws1, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "sess_mid_1",
                  update: { sessionUpdate: "state_update", state: "running" },
                },
              }),
            });
            client._onMessage(ws1, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "sess_mid_1",
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    messageId: "ev_1",
                    content: { type: "text", text: "Hello " },
                  },
                },
              }),
            });
            client._onMessage(ws1, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "sess_mid_1",
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    messageId: "ev_1",
                    content: { type: "text", text: "world, " },
                  },
                },
              }),
            });
            // Abruptly disconnect mid-stream!
            client._onClose(ws1, { code: 1011, reason: "keepalive timeout" });
          });
        }
      },
      close() {},
    };

    // Socket 2 accepts session/resume and emits finalized agent_message + idle
    const ws2 = {
      readyState: 1,
      send(raw) {
        const msg = JSON.parse(raw);
        if (msg.method === "session/resume") {
          resumeCalled += 1;
          resumeParams = msg.params;
          queueMicrotask(() => {
            client._onMessage(ws2, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                id: msg.id,
                result: { _meta: { "cognition.ai/statusEnum": "working" } },
              }),
            });
            client._onMessage(ws2, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "sess_mid_1",
                  update: {
                    sessionUpdate: "state_update",
                    state: "running",
                  },
                },
              }),
            });
            client._onMessage(ws2, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "sess_mid_1",
                  update: {
                    sessionUpdate: "agent_message",
                    _meta: { "cognition.ai/eventId": "ev_1" },
                    content: [{ type: "text", text: "Hello world, recovered seamlessly!" }],
                  },
                },
              }),
            });
            client._onMessage(ws2, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "sess_mid_1",
                  update: {
                    sessionUpdate: "state_update",
                    state: "idle",
                    stopReason: "end_turn",
                  },
                },
              }),
            });
          });
        }
      },
      close() {},
    };

    client.ws = ws1;
    client.initialized = true;
    client.connect = async () => {
      client.ws = ws2;
      client.initialized = true;
    };

    const res = await client._promptOnSession({
      sessionId: "sess_mid_1",
      promptText: "Write something long",
      onText: (d) => emittedChunks.push(d),
      nativeMcp: true,
      timeoutMs: 5000,
    });

    assert.equal(resumeCalled, 1);
    assert.equal(resumeParams.cwd, client.cwd);
    assert.deepEqual(resumeParams.mcpServers, [
      { type: "acp", name: "magpie-local-tools", serverId: client.nativeMcpServerId },
    ]);
    assert.equal(res.text, "Hello world, recovered seamlessly!");
    // Streamed deltas MUST have zero duplicated prefix!
    assert.equal(emittedChunks.join(""), "Hello world, recovered seamlessly!");
    assert.deepEqual(emittedChunks, ["Hello ", "world, ", "recovered seamlessly!"]);
  } finally {
    client.close();
  }
});

test("v0.8.2: session/new defaults cwd to '/' (no local path leak) and honors explicit cwd + orgId metadata", async () => {
  const prevCwd = process.env.MAGPIE_DEVIN_CLOUD_CWD;
  delete process.env.MAGPIE_DEVIN_CLOUD_CWD;
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-acp-cwd-"));
  const defaultClient = new DevinCloudClient({
    token: "dummy",
    orgId: "org-default-cwd",
    sessionStorePath: null,
  });
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-cwd",
    cwd,
    sessionStorePath: null,
  });
  try {
    assert.equal(defaultClient.cwd, "/");
    const calls = [];
    client._rpc = async (method, params) => {
      calls.push({ method, params });
      return { sessionId: "sess-cwd", configOptions: [] };
    };
    await client.createSession();
    assert.equal(calls.length, 1);
    assert.equal(calls[0].method, "session/new");
    assert.equal(calls[0].params.cwd, cwd);
    assert.equal(path.isAbsolute(calls[0].params.cwd), true);
    assert.equal(calls[0].params._meta["cognition.ai/orgId"], "org-cwd");
  } finally {
    defaultClient.close({ archive: true });
    client.close({ archive: true });
    if (prevCwd !== undefined) process.env.MAGPIE_DEVIN_CLOUD_CWD = prevCwd;
    fs.rmSync(cwd, { recursive: true, force: true });
  }
});

test("session/new sends POSIX cwd unchanged when the plugin runs on Windows", async (t) => {
  const { default: path } = await import("node:path");
  t.mock.method(path, "resolve", path.win32.resolve);
  const savedCwd = process.env.MAGPIE_DEVIN_CLOUD_CWD;
  t.after(() => {
    if (savedCwd === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_CWD;
    else process.env.MAGPIE_DEVIN_CLOUD_CWD = savedCwd;
  });

  for (const [configured, expected] of [
    [undefined, "/"],
    ["/workspace", "/workspace"],
    ["/workspace/../repo", "/repo"],
    ["C:\\project", "C:\\project"],
  ]) {
    if (configured === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_CWD;
    else process.env.MAGPIE_DEVIN_CLOUD_CWD = configured;
    const client = new DevinCloudClient({ token: "dummy", orgId: "org-test", sessionStorePath: null });
    const sent = [];
    client._rpc = async (method, params) => {
      if (method === "session/new") sent.push(params.cwd);
      return { sessionId: "sess-test", configOptions: [] };
    };
    await client.createSession();
    assert.deepEqual(sent, [expected]);
  }
});

test("v0.8.2: mid-stream resume replays a completed offline turn without duplicating the prefix", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-replay",
    sessionStorePath: null,
  });
  try {
    const emittedChunks = [];
    const resumeParams = [];

    const ws1 = {
      readyState: 1,
      send(raw) {
        const msg = JSON.parse(raw);
        if (msg.method !== "session/prompt") return;
        queueMicrotask(() => {
          client._onMessage(ws1, {
            data: JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }),
          });
          client._onMessage(ws1, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_1",
                update: { sessionUpdate: "state_update", state: "running" },
              },
            }),
          });
          client._onMessage(ws1, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_1",
                update: {
                  sessionUpdate: "agent_message_chunk",
                  messageId: "msg_replay_1",
                  content: { type: "text", text: "Hello " },
                },
              },
            }),
          });
          client._onClose(ws1, { code: 1011, reason: "deployment" });
        });
      },
      close() {},
    };

    const ws2 = {
      readyState: 1,
      send(raw) {
        const msg = JSON.parse(raw);
        if (msg.method !== "session/resume") return;
        resumeParams.push(msg.params);
        queueMicrotask(() => {
          if (resumeParams.length === 1) {
            client._onMessage(ws2, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                id: msg.id,
                result: { _meta: { "cognition.ai/statusEnum": "idle" } },
              }),
            });
            return;
          }
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_1",
                update: {
                  sessionUpdate: "agent_message",
                  messageId: "msg_replay_1",
                  content: [{ type: "text", text: "Hello world, recovered from replay!" }],
                },
              },
            }),
          });
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_1",
                update: { sessionUpdate: "replay_complete" },
              },
            }),
          });
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_1",
                update: { sessionUpdate: "state_update", state: "idle", stopReason: "end_turn" },
              },
            }),
          });
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              id: msg.id,
              result: { _meta: { "cognition.ai/statusEnum": "idle" } },
            }),
          });
        });
      },
      close() {},
    };

    client.ws = ws1;
    client.initialized = true;
    client.connect = async () => {
      client.ws = ws2;
      client.initialized = true;
    };

    const result = await client._promptOnSession({
      sessionId: "sess_replay_1",
      promptText: "Recover this turn",
      onText: (delta) => emittedChunks.push(delta),
      timeoutMs: 5000,
    });

    assert.equal(resumeParams.length, 2);
    assert.equal(resumeParams[0].replayFrom, undefined);
    assert.deepEqual(resumeParams[1].replayFrom, { type: "start" });
    assert.equal(result.text, "Hello world, recovered from replay!");
    assert.deepEqual(emittedChunks, ["Hello ", "world, recovered from replay!"]);
  } finally {
    client.close();
  }
});

async function promptThroughReplay(replayUpdates) {
  const sessionId = "sess_replay_boundary";
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-test", sessionStorePath: null });
  const emitted = [];
  let resumeCount = 0;
  const deliver = (ws, message) => client._onMessage(ws, { data: JSON.stringify({ jsonrpc: "2.0", ...message }) });
  const update = (ws, value) => deliver(ws, { method: "session/update", params: { sessionId, update: value } });

  const ws1 = {
    readyState: 1,
    send(raw) {
      const msg = JSON.parse(raw);
      if (msg.method !== "session/prompt") return;
      queueMicrotask(() => {
        deliver(ws1, { id: msg.id, result: { messageId: "user_current" } });
        update(ws1, { sessionUpdate: "state_update", state: "running" });
        update(ws1, { sessionUpdate: "agent_message_chunk", messageId: "msg_current", content: { type: "text", text: "Hello " } });
        client._onClose(ws1, { code: 1011, reason: "blip" });
      });
    },
    close() {},
  };
  const ws2 = {
    readyState: 1,
    send(raw) {
      const msg = JSON.parse(raw);
      if (msg.method !== "session/resume") return;
      resumeCount += 1;
      const isReplay = resumeCount > 1;
      queueMicrotask(() => {
        if (isReplay) {
          for (const value of replayUpdates) update(ws2, value);
          update(ws2, { sessionUpdate: "replay_complete" });
          update(ws2, { sessionUpdate: "state_update", state: "idle", stopReason: "end_turn" });
        }
        deliver(ws2, { id: msg.id, result: { _meta: { "cognition.ai/statusEnum": "idle" } } });
      });
    },
    close() {},
  };
  client.ws = ws1;
  client.initialized = true;
  client.connect = async () => {
    client.ws = ws2;
    client.initialized = true;
  };
  try {
    const result = await client._promptOnSession({
      sessionId,
      promptText: "Current question",
      onText: (delta) => emitted.push(delta),
      timeoutMs: 5000,
    });
    return { text: result.text, emitted: emitted.join("") };
  } catch (error) {
    return { error, emitted: emitted.join("") };
  } finally {
    client.close();
  }
}

const replayedUser = (messageId) => ({
  sessionUpdate: "user_message",
  messageId,
  content: [{ type: "text", text: "Question" }],
});
const replayedAnswer = (messageId, text) => ({
  sessionUpdate: "agent_message",
  messageId,
  content: [{ type: "text", text }],
});

test("replay keeps assistant content when a metadata update omits content", async () => {
  const result = await promptThroughReplay([
    replayedUser("user_current"),
    replayedAnswer("msg_current", "Hello world"),
    { sessionUpdate: "agent_message", messageId: "msg_current", metadata: { status: "done" } },
  ]);
  assert.equal(result.error, undefined);
  assert.equal(result.text, "Hello world");
});

test("replay uses the prompt messageId to skip an older answer with the same prefix", async () => {
  const result = await promptThroughReplay([
    replayedUser("user_old"),
    replayedAnswer("msg_old", "Hello from the old turn"),
    replayedUser("user_current"),
    replayedAnswer("msg_current", "Hello world"),
  ]);
  assert.equal(result.error, undefined);
  assert.equal(result.text, "Hello world");
  assert.equal(result.emitted, "Hello world");
});

test("replay without user messages only accepts answers matched by message ID", async () => {
  const result = await promptThroughReplay([
    replayedAnswer("msg_old", "Hello from the old turn"),
    replayedAnswer("msg_current", "Hello world"),
  ]);
  assert.equal(result.error, undefined);
  assert.equal(result.text, "Hello world");
  assert.equal(result.emitted, "Hello world");
});

test("replay without the current turn fails instead of returning old or truncated text", async () => {
  const result = await promptThroughReplay([
    replayedUser("user_old"),
    replayedAnswer("msg_old", "Hello from the old turn"),
  ]);
  assert.ok(result.error instanceof Error);
  assert.equal(result.emitted, "Hello ");
});

test("v0.8.2: offline replay recovers brand-new text after thought-only disconnect and multi-message turns without leaking prior turns", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-replay-thought-multi",
    sessionStorePath: null,
  });
  try {
    const emittedText = [];
    const emittedThought = [];
    const resumeParams = [];

    const ws1 = {
      readyState: 1,
      send(raw) {
        const msg = JSON.parse(raw);
        if (msg.method !== "session/prompt") return;
        queueMicrotask(() => {
          client._onMessage(ws1, {
            data: JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }),
          });
          client._onMessage(ws1, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_2",
                update: { sessionUpdate: "user_message_chunk", messageId: "user_turn2", content: { type: "text", text: "Question 2" } },
              },
            }),
          });
          // Only thought streamed before WS died — zero text emitted yet!
          client._onMessage(ws1, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_2",
                update: { sessionUpdate: "agent_thought_chunk", messageId: "th_turn2", content: { type: "text", text: "Thinking..." } },
              },
            }),
          });
          client._onClose(ws1, { code: 1011, reason: "blip" });
        });
      },
      close() {},
    };

    const ws2 = {
      readyState: 1,
      send(raw) {
        const msg = JSON.parse(raw);
        if (msg.method !== "session/resume") return;
        resumeParams.push(msg.params);
        queueMicrotask(() => {
          if (resumeParams.length === 1) {
            client._onMessage(ws2, {
              data: JSON.stringify({
                jsonrpc: "2.0",
                id: msg.id,
                result: { _meta: { "cognition.ai/statusEnum": "blocked" } },
              }),
            });
            return;
          }
          // Full replay starts with an OLD Turn 1 message that MUST be ignored!
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_2",
                update: { sessionUpdate: "agent_message", messageId: "old_turn1_msg", content: [{ type: "text", text: "STALE_TURN_1_DO_NOT_EMIT" }] },
              },
            }),
          });
          // Active Turn 2 prompt boundary
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_2",
                update: { sessionUpdate: "user_message_chunk", messageId: "user_turn2", content: { type: "text", text: "Question 2" } },
              },
            }),
          });
          // Completed thought + TWO new assistant messages in Turn 2
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_2",
                update: { sessionUpdate: "agent_thought", messageId: "th_turn2", content: { type: "text", text: "Thinking... done." } },
              },
            }),
          });
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_2",
                update: { sessionUpdate: "agent_message", messageId: "msg_turn2_a", content: [{ type: "text", text: "Part A." }] },
              },
            }),
          });
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "sess_replay_2",
                update: { sessionUpdate: "agent_message", messageId: "msg_turn2_b", content: [{ type: "text", text: "Part B." }] },
              },
            }),
          });
          client._onMessage(ws2, {
            data: JSON.stringify({
              jsonrpc: "2.0",
              id: msg.id,
              result: { _meta: { "cognition.ai/statusEnum": "blocked" } },
            }),
          });
        });
      },
      close() {},
    };

    client.ws = ws1;
    client.initialized = true;
    client.connect = async () => {
      client.ws = ws2;
      client.initialized = true;
    };

    const result = await client._promptOnSession({
      sessionId: "sess_replay_2",
      promptText: "Question 2",
      onText: (d) => emittedText.push(d),
      onThought: (d) => emittedThought.push(d),
      timeoutMs: 5000,
    });

    assert.equal(result.thought, "Thinking... done.");
    assert.deepEqual(emittedThought, ["Thinking...", " done."]);
    assert.equal(result.text.includes("STALE_TURN_1"), false);
    assert.equal(result.text, "Part A.\nPart B.");
    assert.equal(emittedText.join(""), "Part A.\nPart B.");
  } finally {
    client.close();
  }
});

test("prompt updates received before the prompt response are preserved", async () => {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-test", sessionStorePath: null });
  const sessionId = "sess_pre_ack";
  const emitted = [];
  let ws;
  const deliver = (message) => client._onMessage(ws, { data: JSON.stringify({ jsonrpc: "2.0", ...message }) });
  ws = {
    readyState: 1,
    send(raw) {
      const request = JSON.parse(raw);
      if (request.method !== "session/prompt") return;
      queueMicrotask(() => {
        deliver({ method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", messageId: "m1", content: { type: "text", text: "first " } } } });
        deliver({ method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_thought_chunk", messageId: "t1", content: { type: "text", text: "thinking" } } } });
        deliver({ id: request.id, result: { messageId: "u1" } });
        deliver({ method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", messageId: "m1", content: { type: "text", text: "second" } } } });
        deliver({ method: "session/update", params: { sessionId, update: { sessionUpdate: "state_update", state: "idle", stopReason: "end_turn" } } });
      });
    },
    close() {},
  };
  client.ws = ws;
  client.initialized = true;
  try {
    const result = await client._promptOnSession({ sessionId, promptText: "hi", onText: (chunk) => emitted.push(chunk), timeoutMs: 5000 });
    assert.equal(result.text, "first second");
    assert.equal(emitted.join(""), "first second");
    assert.equal(result.thought, "thinking");
  } finally {
    client.close();
  }
});

async function promptWithFrames(frames, options = {}) {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-test", sessionStorePath: null });
  const sessionId = "sess_early_output";
  const emitted = [];
  let ws;
  const deliver = (message) => client._onMessage(ws, { data: JSON.stringify({ jsonrpc: "2.0", ...message }) });
  ws = {
    readyState: 1,
    send(raw) {
      const request = JSON.parse(raw);
      if (request.method !== "session/prompt") return;
      queueMicrotask(() => {
        for (const frame of frames) {
          if (frame.sessionUpdate) deliver({ method: "session/update", params: { sessionId, update: frame } });
          else deliver({ id: request.id, ...frame });
        }
      });
    },
    close() {},
  };
  client.ws = ws;
  client.initialized = true;
  try {
    const outcome = await client
      ._promptOnSession({ sessionId, promptText: "hi", onText: (chunk) => emitted.push(chunk), timeoutMs: 2000, ...options })
      .then((result) => ({ result }), (error) => ({ error }));
    return { ...outcome, emitted: emitted.join("") };
  } finally {
    client.close();
  }
}

const textFrame = (sessionUpdate, messageId, text) => ({ sessionUpdate, messageId, content: { type: "text", text } });
const idleFrame = { sessionUpdate: "state_update", state: "idle", stopReason: "end_turn" };
const promptAck = { result: { messageId: "u1" } };

test("late output and idle from the previous turn do not leak into or finish the next turn", async () => {
  const { result, emitted } = await promptWithFrames([
    textFrame("agent_message", "old", "old answer"),
    textFrame("agent_thought", "old-thought", "old thought"),
    idleFrame,
    promptAck,
    textFrame("agent_message_chunk", "new", "new answer"),
    idleFrame,
  ]);
  assert.equal(result?.text, "new answer");
  assert.equal(result?.thought, "");
  assert.equal(emitted, "new answer");
});

test("output that precedes the current user message is not part of the turn", async () => {
  const { result, emitted } = await promptWithFrames([
    textFrame("agent_message", "old", "old answer"),
    { sessionUpdate: "user_message", messageId: "u1" },
    promptAck,
    textFrame("agent_message_chunk", "new", "new answer"),
    idleFrame,
  ]);
  assert.equal(result?.text, "new answer");
  assert.equal(emitted, "new answer");
});

test("early output with an already seen message ID is skipped", async () => {
  const { result, emitted } = await promptWithFrames(
    [textFrame("agent_message", "old", "old answer"), promptAck, textFrame("agent_message_chunk", "new", "new answer"), idleFrame],
    { priorMessageIds: new Set(["old"]) },
  );
  assert.equal(result?.text, "new answer");
  assert.equal(emitted, "new answer");
});

test("early output is kept in order when the agent starts working before the prompt response", async () => {
  const { result, emitted } = await promptWithFrames([
    textFrame("agent_message_chunk", "m1", "one "),
    { sessionUpdate: "state_update", state: "running" },
    textFrame("agent_message_chunk", "m1", "two "),
    promptAck,
    textFrame("agent_message_chunk", "m1", "three"),
    idleFrame,
  ]);
  assert.equal(result?.text, "one two three");
  assert.equal(emitted, "one two three");
});

test("early output is not emitted when the prompt is rejected", async () => {
  const { error, emitted } = await promptWithFrames([
    textFrame("agent_message_chunk", "old", "old answer"),
    { error: { code: -32001, message: "concurrent session limit" } },
  ]);
  assert.ok(error);
  assert.equal(emitted, "");
});

async function promptThroughDrops(resumeSteps, { dropWhileConnecting = 0 } = {}) {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-test", sessionStorePath: null, logger: {} });
  const sessionId = "sess_double_drop";
  const emitted = [];
  let resumes = 0;
  let connects = 0;
  const openSocket = (onRequest) => {
    const ws = {
      readyState: 1,
      send(raw) {
        const request = JSON.parse(raw);
        const deliver = (message) => client._onMessage(ws, { data: JSON.stringify({ jsonrpc: "2.0", ...message }) });
        const io = {
          request,
          reply: (result) => deliver({ id: request.id, result }),
          update: (update) => deliver({ method: "session/update", params: { sessionId, update } }),
          drop: () => client._onClose(ws, { code: 1006 }),
        };
        queueMicrotask(() => onRequest(io));
      },
      close() {},
    };
    client.ws = ws;
    client.initialized = true;
    return ws;
  };
  client.connect = async () => {
    connects += 1;
    if (connects === dropWhileConnecting) client._onClose(openSocket(() => {}), { code: 1006 });
    openSocket((io) => {
      if (io.request.method === "session/resume") resumeSteps[resumes++]?.(io);
    });
  };
  openSocket((io) => {
    if (io.request.method !== "session/prompt") return;
    io.reply({ messageId: "u1" });
    io.update({ sessionUpdate: "state_update", state: "running" });
    io.update(textFrame("agent_message_chunk", "m1", "Hello "));
    io.drop();
  });
  try {
    const outcome = await client
      ._promptOnSession({ sessionId, promptText: "hi", onText: (chunk) => emitted.push(chunk), timeoutMs: 1000 })
      .then((result) => ({ result }), (error) => ({ error }));
    return { ...outcome, emitted: emitted.join(""), resumes, connects };
  } finally {
    client.close();
  }
}

const stillWorking = { _meta: { "cognition.ai/statusEnum": "working" } };
const finishTurn = (io) => {
  io.reply(stillWorking);
  io.update(textFrame("agent_message_chunk", "m1", "world"));
  io.update(idleFrame);
};

test("a drop while session/resume is pending starts the next resume attempt", async () => {
  const { result, emitted, resumes } = await promptThroughDrops([(io) => io.drop(), finishTurn]);
  assert.equal(result?.text, "Hello world");
  assert.equal(emitted, "Hello world");
  assert.equal(resumes, 2);
});

test("a drop right after session/resume succeeds starts the next resume attempt", async () => {
  const { result, emitted, resumes } = await promptThroughDrops([
    (io) => {
      io.reply(stillWorking);
      io.drop();
    },
    finishTurn,
  ]);
  assert.equal(result?.text, "Hello world");
  assert.equal(emitted, "Hello world");
  assert.equal(resumes, 2);
});

test("repeated drops during recovery stop at the resume attempt limit", async () => {
  const { error, resumes } = await promptThroughDrops([(io) => io.drop(), (io) => io.drop(), finishTurn]);
  assert.equal(error?.httpStatus, 503);
  assert.equal(resumes, 2);
});

test("a drop that connect() recovers from does not use up a resume attempt", async () => {
  const { result, resumes } = await promptThroughDrops([(io) => io.drop(), finishTurn], { dropWhileConnecting: 2 });
  assert.equal(result?.text, "Hello world");
  assert.equal(resumes, 2);
});

test("a drop right after a complete replay still returns the full answer", async () => {
  const { result, emitted, connects } = await promptThroughDrops([
    (io) => io.reply({}),
    (io) => {
      io.update({ sessionUpdate: "user_message", messageId: "u1" });
      io.update(textFrame("agent_message", "m1", "Hello world"));
      io.reply({});
      io.drop();
    },
  ]);
  assert.equal(result?.text, "Hello world");
  assert.equal(emitted, "Hello world");
  assert.equal(connects, 1);
});

async function withLegacySessionCache(run) {
  const { createHash } = await import("node:crypto");
  const { ACP_URL } = await import("../cloud-client.mjs");
  const sha = (value) => createHash("sha256").update(value).digest("hex");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-legacy-"));
  const env = {
    MAGPIE_CACHE_DIR: dir,
    MAGPIE_DEVIN_CLOUD_SESSION_FILE: undefined,
    MAGPIE_DEVIN_CLOUD_PERSIST_SESSIONS: undefined,
    MAGPIE_DEVIN_CLOUD_RECYCLE_SLOTS: "1",
  };
  const previous = Object.fromEntries(Object.keys(env).map((key) => [key, process.env[key]]));
  const apply = (values) => {
    for (const [key, value] of Object.entries(values)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  };
  const url = ACP_URL || "wss://legacy.example.test/acp";
  const fingerprint = sha(["org-legacy", sha("tok-legacy"), url].join(String.fromCharCode(0))).slice(0, 16);
  const now = Date.now();
  const session = (name, cwd, lastUsedAt = now) => ({ poolKey: `pool:${name}`, sessionId: name, cwd, lastUsedAt });
  const slot = (sessionId, cwd) => ({ sessionId, cwd, slotTurns: 1, lastUsedAt: now });
  const cache = {
    version: 2,
    scopeFingerprint: fingerprint,
    sessions: [
      session("same", "/workspace/same"),
      session("other", "/workspace/other"),
      session("unknown", undefined),
      session("expired_same", "/workspace/same", 1),
      session("expired_other", "/workspace/other", 1),
    ],
    recycledSlots: [slot("slot_same", "/workspace/same"), slot("slot_other", "/workspace/other")],
    ownedSessionIds: ["same", "other", "unknown", "slot_same", "slot_other"],
    pendingArchiveIds: ["retired"],
  };
  const clients = [];
  const open = (cwd, options = {}) => {
    const client = new DevinCloudClient({ token: "tok-legacy", orgId: "org-legacy", url, cwd, logger: {}, ...options });
    clients.push(client);
    return client;
  };
  try {
    apply(env);
    await run({ dir, fingerprint, cache, open });
  } finally {
    for (const client of clients) client.close();
    apply(previous);
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const activeIds = (client) => [...client.sessions.values()].map((entry) => entry.sessionId);
const slotIds = (client) => client.recycledSlots.map((entry) => entry.sessionId);

test("upgrading migrates each workspace's own sessions from the old default cache once", async () => {
  await withLegacySessionCache(({ dir, fingerprint, cache, open }) => {
    const legacyPath = path.join(dir, "magpie", `devin-cloud-sessions-${fingerprint}.json`);
    fs.mkdirSync(path.dirname(legacyPath), { recursive: true });
    fs.writeFileSync(legacyPath, JSON.stringify(cache));

    const same = open("/workspace/same");
    assert.deepEqual(activeIds(same), ["same"]);
    assert.deepEqual(slotIds(same), ["slot_same"]);
    assert.deepEqual([...same.ownedSessionIds].sort(), ["expired_same", "same", "slot_same"]);
    assert.deepEqual(same._staleSessionIdsToArchive, ["expired_same"]);
    assert.notEqual(same.sessionStorePath, legacyPath);
    assert.equal(fs.existsSync(same.sessionStorePath), true);

    const other = open("/workspace/other");
    assert.deepEqual(activeIds(other), ["other"]);
    assert.deepEqual(slotIds(other), ["slot_other"]);
    assert.deepEqual(JSON.parse(fs.readFileSync(legacyPath, "utf8")), JSON.parse(JSON.stringify(cache)));

    same.sessions.clear();
    same.recycledSlots = [];
    same._savePersistedSessions();
    const reopened = open("/workspace/same");
    assert.deepEqual(activeIds(reopened), []);
    assert.deepEqual(slotIds(reopened), []);
  });
});

test("upgrading with an explicit cache file keeps only the current workspace's sessions", async () => {
  await withLegacySessionCache(({ dir, cache, open }) => {
    const sessionStorePath = path.join(dir, "shared.json");
    fs.writeFileSync(sessionStorePath, JSON.stringify(cache));
    assert.deepEqual(activeIds(open("/workspace/same", { sessionStorePath, token: "tok-different" })), []);
    const same = open("/workspace/same", { sessionStorePath });
    assert.deepEqual(activeIds(same), ["same"]);
    assert.deepEqual(slotIds(same), ["slot_same"]);
    assert.deepEqual(same._staleSessionIdsToArchive, ["expired_same"]);
    assert.deepEqual(activeIds(open("/workspace/other", { sessionStorePath })), []);
  });
});

function createPoolClient({ sessionStorePath = null } = {}) {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-pool", sessionStorePath });
  const created = [];
  const archived = [];
  client.connect = async () => {
    await new Promise((resolve) => setTimeout(resolve, 5));
  };
  client.createSession = async () => {
    await new Promise((resolve) => setTimeout(resolve, 20));
    const sessionId = `pool_${created.length + 1}`;
    created.push(sessionId);
    return { sessionId, configOptions: [] };
  };
  client.setSessionModel = async () => {};
  client._archiveOrQueueSession = (sessionId) => archived.push(sessionId);
  client._sendChunkedPrompt = async ({ onText }) => {
    await new Promise((resolve) => setTimeout(resolve, 10));
    onText?.("A1");
    return { text: "A1", thought: "", stopReason: "end_turn", messageIds: new Set() };
  };
  const model = resolveCloudModel("claude-opus-5.6-fast");
  const base = { system: "Coding", tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "pool" };
  const user = (text) => ({ role: "user", text, images: [] });
  const send = (messages, options = {}) =>
    client.chatBridged({ model, canonical: { ...base, messages }, timeoutMs: 1000, ...options });
  return {
    client,
    created,
    archived,
    firstTurn: (options) => send([user("U1")], options),
    nextTurn: (options) => send([user("U1"), { role: "assistant", text: "A1", toolCalls: [] }, user("U2")], options),
  };
}

test("aborting while a session wakes or settles a cancel leaves it idle and reusable", async () => {
  const { client, created, archived, firstTurn, nextTurn } = createPoolClient();
  await firstTurn();
  const entry = [...client.sessions.values()][0];
  const abortSoon = () => {
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 30);
    return controller.signal;
  };

  entry.slept = true;
  entry.sleepingAt = Date.now();
  await assert.rejects(nextTurn({ signal: abortSoon() }), /aborted/);
  assert.equal(entry.busy, false);

  entry.sleepingAt = 0;
  client._cancelSettles?.set(entry.sessionId, new Promise(() => {}));
  await assert.rejects(nextTurn({ signal: abortSoon() }), /aborted/);
  assert.equal(entry.busy, false);
  client._cancelSettles?.clear();

  const result = await nextTurn();
  assert.equal(result.reusedSession, true);
  assert.deepEqual(created, [entry.sessionId]);
  assert.deepEqual(archived, []);
  client.close();
});

test("a retry racing a queued request never leaks a cloud session", async () => {
  const { client, created, archived, firstTurn, nextTurn } = createPoolClient();
  await firstTurn();
  const succeed = client._sendChunkedPrompt;
  let failed = false;
  client._sendChunkedPrompt = async (options) => {
    if (failed) return succeed(options);
    failed = true;
    await new Promise((resolve) => setTimeout(resolve, 20));
    throw new Error("expired session");
  };
  await Promise.all([nextTurn(), nextTurn()]);
  const tracked = new Set([...client.sessions.values()].map((entry) => entry.sessionId).concat(archived));
  assert.deepEqual(created.filter((id) => !tracked.has(id)), []);
  assert.equal(client.sessions.size, 1);
  client.close();
});

test("close() during a request neither reconnects nor wipes the saved session pool", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "devin-cloud-close-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const sessionStorePath = path.join(dir, "sessions.json");
  const { client, firstTurn, nextTurn } = createPoolClient({ sessionStorePath });
  delete client._archiveOrQueueSession;
  delete client.connect;
  client.ws = { readyState: 1, close() {} };
  client.initialized = true;
  let socketsOpened = 0;
  client._openSocket = async () => {
    socketsOpened += 1;
    throw new Error("unexpected reconnect");
  };
  await firstTurn();
  client._sendChunkedPrompt = () => new Promise((resolve, reject) => {
    client.turns.set("pool_1", { fail: reject });
  });
  const pending = assert.rejects(nextTurn(), /client was closed/);
  await new Promise((resolve) => setTimeout(resolve, 20));
  client.close();
  await pending;
  await assert.rejects(client.connect(), /client was closed/);
  assert.equal(socketsOpened, 0);
  const saved = JSON.parse(fs.readFileSync(sessionStorePath, "utf8"));
  assert.deepEqual(saved.sessions.map((record) => record.sessionId), ["pool_1"]);
});

test("schema compaction keeps parameters named like schema keywords", () => {
  const tool = {
    name: "CreateIssue",
    description: "Create an issue",
    parameters: {
      type: "object",
      title: "SchemaTitle",
      properties: {
        title: { type: "string", title: "FieldTitle", description: "Issue title" },
        examples: { type: "array", items: { type: "string" } },
      },
      required: ["title"],
    },
  };
  const { promptText } = compileFullPrompt({
    system: "",
    messages: [{ role: "user", text: "Hi", images: [] }],
    tools: [tool],
    toolChoice: { mode: "auto", name: null },
  });
  assert.equal(promptText.includes('"title":{"description":"Issue title","type":"string"}'), true);
  assert.equal(promptText.includes('"examples":{"items":{"type":"string"},"type":"array"}'), true);
  assert.equal(/SchemaTitle|FieldTitle/.test(promptText), false);
});

test("native MCP stays off unless explicitly enabled", (t) => {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-native", sessionStorePath: null });
  client.nativeMcpCapabilities = Object.freeze({ acp: true, http: false, stdio: false });
  assert.equal(client.nativeMcpSupported(), false);
  process.env.MAGPIE_DEVIN_CLOUD_NATIVE_MCP = "1";
  t.after(() => delete process.env.MAGPIE_DEVIN_CLOUD_NATIVE_MCP);
  assert.equal(client.nativeMcpSupported(), true);
  client.close();
});

test("a socket drop after a native tool call causes no unhandled rejection", async () => {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-native-drop", sessionStorePath: null });
  const ws = { readyState: 1, close() {} };
  client.ws = ws;
  client._rpcWithHandle = () => ({ promise: new Promise(() => {}), cancel() {} });
  const initial = client._promptOnSession({
    sessionId: "native_drop",
    promptText: "Hi",
    nativeMcp: true,
    timeoutMs: 0,
  });
  const call = client.turns.get("native_drop").nativeCall({ requestId: "1", name: "Read", argumentsObj: {} });
  const callRejected = assert.rejects(call, /WebSocket closed/);
  const { continuation } = await initial;
  client._onClose(ws, { code: 1011, reason: "drop" });
  await callRejected;
  // Nobody awaits the continuation yet; an unhandled rejection would fail this test.
  await new Promise((resolve) => setTimeout(resolve, 20));
  await assert.rejects(continuation, /WebSocket closed/);
  client.close();
});

test("stale bulkArchive isolates and drops permanent -32002 Access denied IDs while archiving valid siblings", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-devin-archive-"));
  const storePath = path.join(tmpDir, "sessions.json");
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-archive", sessionStorePath: storePath });
  client.ws = { readyState: 1, close() {} };
  client.initialized = true;
  client.ownedSessionIds.add("sess_dead");
  client.ownedSessionIds.add("sess_valid");
  client.ownedSessionIds.add("sess_transient");
  client._staleSessionIdsToArchive = ["sess_dead", "sess_valid", "sess_transient"];

  const archived = [];
  client.sleepSession = async () => ({});
  client._rpc = async (method, params) => {
    if (method !== "_cognition.ai/sessions/bulkArchive") return {};
    const ids = params.session_ids || [];
    if (ids.includes("sess_dead")) {
      const err = new Error("Devin Cloud _cognition.ai/sessions/bulkArchive: Access denied");
      err.code = -32002;
      throw err;
    }
    if (ids.includes("sess_transient")) {
      const err = new Error("Devin Cloud _cognition.ai/sessions/bulkArchive: temporary 503");
      err.httpStatus = 503;
      throw err;
    }
    archived.push(...ids);
    return {};
  };

  try {
    await client._flushStalePersistedSessions();
    assert.deepEqual(archived, ["sess_valid"]);
    assert.equal(client.ownedSessionIds.has("sess_dead"), false);
    assert.equal(client.ownedSessionIds.has("sess_valid"), false);
    // Transient failure stays queued for retry; dead and valid IDs are cleared from disk!
    assert.deepEqual(client._staleSessionIdsToArchive, ["sess_transient"]);
    const saved = JSON.parse(fs.readFileSync(storePath, "utf8"));
    assert.deepEqual(saved.pendingArchiveIds, ["sess_transient"]);
  } finally {
    client.close({ archive: false });
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("_archiveOrQueueSession drops permanent Access denied errors without re-queuing and keeps transient errors", async () => {
  const client = new DevinCloudClient({ token: "dummy", orgId: "org-archive-single", sessionStorePath: null });
  client.ws = { readyState: 1, close() {} };
  client.initialized = true;
  client.ownedSessionIds.add("sess_perm");
  client.ownedSessionIds.add("sess_temp");

  client.archiveSession = async (sid) => {
    if (sid === "sess_perm") {
      const err = new Error("Devin Cloud _cognition.ai/sessions/bulkArchive: Access denied");
      err.code = -32002;
      throw err;
    }
    const err = new Error("temporary network timeout");
    err.httpStatus = 504;
    throw err;
  };

  try {
    client._archiveOrQueueSession("sess_perm", true);
    client._archiveOrQueueSession("sess_temp", true);
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(client.ownedSessionIds.has("sess_perm"), false);
    assert.deepEqual(client._staleSessionIdsToArchive, ["sess_temp"]);
  } finally {
    client.close({ archive: false });
  }
});

test("multi-account classicPlugin loader/fetch/models isolate per-account getAuth and pool clients without thrashing", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-multi-"));
  const authFile = path.join(tmpDir, "plugin-auth.json");
  const prevAuth = process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
  const prevToken = process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
  const prevOrg = process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
  const origChatBridged = DevinCloudClient.prototype.chatBridged;
  const origListModels = DevinCloudClient.prototype.listModels;
  const origClose = DevinCloudClient.prototype.close;

  const account1 = {
    type: "api",
    key: "tok_account_one",
    metadata: { orgId: "org_account_one", email: "old@example.com · old-org" },
  };
  let account2 = {
    type: "api",
    key: "tok_account_two",
    metadata: { orgId: "org_account_two", email: "new@example.com · new-org" },
  };

  try {
    delete process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
    delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
    fs.writeFileSync(
      authFile,
      JSON.stringify({
        "devin-cloud": account1,
        "devin-cloud#slot2": account2,
      }),
    );
    process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = authFile;
    invalidateClient();

    const seenClients = [];
    const closedOrgs = [];
    DevinCloudClient.prototype.close = function (...args) {
      closedOrgs.push(this.orgId);
      return origClose.apply(this, args);
    };
    DevinCloudClient.prototype.chatBridged = async function () {
      seenClients.push({ token: this.token, orgId: this.orgId, instance: this });
      return {
        text: `reply from ${this.orgId}`,
        thought: "",
        toolCalls: [],
        stopReason: "end_turn",
        sessionId: `sess_${this.orgId}`,
        reusedSession: false,
      };
    };
    const modelListOrgs = [];
    DevinCloudClient.prototype.listModels = async function () {
      modelListOrgs.push({ token: this.token, orgId: this.orgId });
      return [
        { id: "claude-opus-5.6-fast", value: "devin-opus-5-6-fast", name: "Claude Opus 5.6 Fast", provider: "anthropic" },
      ];
    };

    const classic = await pluginDefault.server();
    const loader1 = await classic.auth.loader(async () => account1);
    const loader2 = await classic.auth.loader(async () => account2);
    assert.equal(loader1.apiKey, "tok_account_one");
    assert.equal(loader2.apiKey, "tok_account_two");

    // Account #2 fetch must strictly hit tok_account_two / org_account_two, NEVER account #1!
    const res2 = await loader2.fetch("https://app.devin.ai/api/v1/messages", {
      method: "POST",
      body: JSON.stringify({ model: "claude-opus-5.6-fast", messages: [{ role: "user", content: "hi" }] }),
    });
    assert.equal(res2.status, 200);
    const body2 = await res2.json();
    assert.equal(body2.content[0].text, "reply from org_account_two");

    // Interleave Account #1 then Account #2 again: both clients must be pooled (zero closes, same instance reused).
    const res1 = await loader1.fetch("https://app.devin.ai/api/v1/messages", {
      method: "POST",
      body: JSON.stringify({ model: "claude-opus-5.6-fast", messages: [{ role: "user", content: "hi" }] }),
    });
    assert.equal(res1.status, 200);
    assert.equal((await res1.json()).content[0].text, "reply from org_account_one");

    const res2Again = await loader2.fetch("https://app.devin.ai/api/v1/messages", {
      method: "POST",
      body: JSON.stringify({ model: "claude-opus-5.6-fast", messages: [{ role: "user", content: "hi" }] }),
    });
    assert.equal(res2Again.status, 200);
    assert.equal(seenClients.length, 3);
    assert.equal(seenClients[0].orgId, "org_account_two");
    assert.equal(seenClients[1].orgId, "org_account_one");
    assert.equal(seenClients[2].orgId, "org_account_two");
    assert.equal(seenClients[0].instance, seenClients[2].instance);
    assert.deepEqual(closedOrgs, []);

    // provider.models must honor the scoped opts.auth passed by Magpie's host.
    await classic.provider.models({}, { auth: account2 });
    assert.deepEqual(modelListOrgs, [{ token: "tok_account_two", orgId: "org_account_two" }]);

    // If Account #2 is signed out later, loader2.fetch must return 401 and NEVER fall back to Account #1.
    account2 = null;
    const res2SignedOut = await loader2.fetch("https://app.devin.ai/api/v1/messages", {
      method: "POST",
      body: JSON.stringify({ model: "claude-opus-5.6-fast", messages: [{ role: "user", content: "hi" }] }),
    });
    assert.equal(res2SignedOut.status, 401);
  } finally {
    DevinCloudClient.prototype.chatBridged = origChatBridged;
    DevinCloudClient.prototype.listModels = origListModels;
    DevinCloudClient.prototype.close = origClose;
    invalidateClient();
    if (prevAuth === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
    else process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = prevAuth;
    if (prevToken === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
    else process.env.MAGPIE_DEVIN_CLOUD_TOKEN = prevToken;
    if (prevOrg === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
    else process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = prevOrg;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("resolveCredential looks up orgId for manual session-token sign-in without mixing stored first-account orgId", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-manual-"));
  const authFile = path.join(tmpDir, "plugin-auth.json");
  const prevAuth = process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
  const prevToken = process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
  const prevOrg = process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;

  try {
    delete process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
    delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
    fs.writeFileSync(
      authFile,
      JSON.stringify({
        "devin-cloud": { key: "tok_old", metadata: { orgId: "org_old" } },
      }),
    );
    process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = authFile;
    invalidateClient();

    let lookupCalls = 0;
    const lookupAccount = async (key) => {
      lookupCalls += 1;
      if (key === "tok_manual_good") {
        return { orgId: "org_manual_good", user: "manual@example.com · manual-org", plan: "Devin Free", teamId: "t1" };
      }
      return { orgId: "" };
    };

    const first = await resolveCredential(null, {
      authRecord: { type: "api", key: "tok_manual_good" },
      lookupAccount,
    });
    assert.equal(first.key, "tok_manual_good");
    assert.equal(first.orgId, "org_manual_good");
    assert.equal(lookupCalls, 1);

    // Cached lookup must avoid repeating GetUserStatus for the same token.
    const second = await resolveCredential(null, {
      authRecord: { type: "api", key: "tok_manual_good" },
      lookupAccount,
    });
    assert.equal(second.orgId, "org_manual_good");
    assert.equal(lookupCalls, 1);

    // Failed lookup must throw 401 rather than borrowing org_old from plugin-auth.json.
    await assert.rejects(
      () =>
        resolveCredential(null, {
          authRecord: { type: "api", key: "tok_manual_missing_org" },
          lookupAccount,
        }),
      (err) => err.httpStatus === 401 && /organization id/i.test(err.message),
    );
  } finally {
    invalidateClient();
    if (prevAuth === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE;
    else process.env.MAGPIE_DEVIN_CLOUD_AUTH_FILE = prevAuth;
    if (prevToken === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_TOKEN;
    else process.env.MAGPIE_DEVIN_CLOUD_TOKEN = prevToken;
    if (prevOrg === undefined) delete process.env.MAGPIE_DEVIN_CLOUD_ORG_ID;
    else process.env.MAGPIE_DEVIN_CLOUD_ORG_ID = prevOrg;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("fetchDevinUsage surfaces negative and positive overage balances as well as user label", async () => {
  const origFetch = globalThis.fetch;
  try {
    let mockOverage = "-147550";
    globalThis.fetch = async () =>
      new Response(
        JSON.stringify({
          userStatus: {
            email: "alice@example.com",
            teamsTier: "TEAMS_TIER_DEVIN_FREE",
            planStatus: {
              planInfo: {
                billingStrategy: "BILLING_STRATEGY_QUOTA",
                devinInfo: { accountDisplayName: "acme-ws" },
              },
              dailyQuotaRemainingPercent: 100,
              weeklyQuotaRemainingPercent: 100,
              overageBalanceMicros: mockOverage,
            },
          },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );

    const neg = await fetchDevinUsage("devin-session-token$test");
    assert.equal(neg.user, "alice@example.com · acme-ws");
    assert.equal(neg.plan, "Devin Free");
    assert.deepEqual(
      neg.windows.find((w) => w.name === "Balance"),
      { name: "Balance", display: "-$0.15", aside: true },
    );

    mockOverage = "10000000";
    const pos = await fetchDevinUsage("devin-session-token$test");
    assert.deepEqual(
      pos.windows.find((w) => w.name === "Balance"),
      { name: "Balance", display: "$10.00", aside: true },
    );

    mockOverage = "0";
    const zero = await fetchDevinUsage("devin-session-token$test");
    assert.equal(zero.windows.find((w) => w.name === "Balance"), undefined);
  } finally {
    globalThis.fetch = origFetch;
  }
});
