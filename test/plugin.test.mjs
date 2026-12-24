import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  DevinCloudClient,
  classifyErrorStatus,
  isPlainWorkerCandidate,
  resolveAcpLocale,
  resolveCloudModel,
} from "../cloud-client.mjs";
import { classicFetch } from "../index.mjs";
import {
  detectNativeMcpCapabilities,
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

test("isPlainWorkerCandidate routes only short 0-tool single-turn text prompts", () => {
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

  // Concurrent second request waited on createGate + busy lock and recycled
  // the evicted slot instead of creating a second cloud session!
  assert.equal(createCalls, 1);
  assert.equal(res2.recycledSlot, true);
  assert.equal(res2.sessionId, "sess_1");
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

test("DevinCloudClient reuses plain-worker session across concurrent 0-tool short requests", async () => {
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-dummy",
    sessionStorePath: null,
  });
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
  const reqA = { system: "Make a title", messages: [{ role: "user", text: "Hello A", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "" };
  const reqB = { system: "Make a title", messages: [{ role: "user", text: "Hello B", images: [] }], tools: [], toolChoice: { mode: "auto", name: null }, sessionHint: "" };

  const [r1, r2] = await Promise.all([
    client.chatBridged({ model: spec, canonical: reqA }),
    client.chatBridged({ model: spec, canonical: reqB }),
  ]);

  assert.equal(createCalls, 1);
  assert.equal(r1.sessionId, "pw_1");
  assert.equal(r2.sessionId, "pw_1");
  assert.equal(r1.reusedSession, false);
  assert.equal(r2.reusedSession, true);
  assert.equal(r2.text, "Title Two (isolated)");
  client.close();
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

test("v0.7.0 fixed-slot recycling reuses evicted slots across models and persists standby slots", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "magpie-dc-recycle-"));
  const storePath = path.join(tmpDir, "sessions.json");
  try {
    const client = new DevinCloudClient({
      token: "dummy",
      orgId: "org-recycle",
      sessionStorePath: storePath,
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
    assert.equal(client.recycledSlots[0].slept, true);

    // Persist across restart & verify standby slot is restored on new client!
    client.recycledSlots[0].sleepingAt = Date.now() - 10_000; // already settled
    client.close();

    const client2 = new DevinCloudClient({
      token: "dummy",
      orgId: "org-recycle",
      sessionStorePath: storePath,
    });
    assert.equal(client2.recycledSlots.length, 1);
    assert.equal(client2.recycledSlots[0].sessionId, "slot_1");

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
    assert.equal(freshFlags[1], false); // Recycled slot uses 29.2K follow-up cap!
    assert.deepEqual(switched, [{ sid: "slot_1", value: "devin-gpt-6-3-astra" }]);
    client2.close({ archive: true });
  } finally {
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
  const client = new DevinCloudClient({
    token: "dummy",
    orgId: "org-empty-recover",
    sessionStorePath: null,
  });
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
  client.close();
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
