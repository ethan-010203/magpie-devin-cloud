// Capability detection and small protocol helpers for native MCP transports.
// Devin Cloud currently does not advertise these capabilities, so callers must
// keep the compatibility tool bridge enabled when the result is "none".

export function detectNativeMcpCapabilities(initializeResult) {
  const result = initializeResult && typeof initializeResult === "object"
    ? initializeResult
    : {};
  const v2 = result.capabilities?.session?.mcp;
  const v1 = result.agentCapabilities?.mcpCapabilities || result.capabilities?.mcpCapabilities;
  // Explicit `false` must stay false so `{ acp: false }` never enables native MCP.
  const advertised = (value) => value === true || (value && typeof value === "object");
  const has = (name) => Boolean(
    (v2 && typeof v2 === "object" && advertised(v2[name])) ||
    (v1 && typeof v1 === "object" && advertised(v1[name])),
  );
  return Object.freeze({
    acp: has("acp"),
    http: has("http"),
    stdio: has("stdio"),
  });
}

export function selectNativeMcpMode(capabilities) {
  if (capabilities?.acp) return "acp";
  if (capabilities?.http) return "http";
  if (capabilities?.stdio) return "stdio";
  return "none";
}

// This client currently implements the MCP-over-ACP transport (`mcp/message`)
// only. Server-advertised HTTP or stdio transports fall back to the
// compatibility tool bridge until those transports are implemented.
export function isSupportedNativeMcpMode(mode) {
  return mode === "acp";
}

export function nativeMcpServerId(orgId = "") {
  const suffix = String(orgId || "local").replace(/[^a-zA-Z0-9_.-]/g, "_").slice(0, 48);
  return `magpie-local-tools:${suffix || "local"}`;
}

export function mcpToolsResult(tools) {
  return {
    result: {
      resultType: "complete",
      tools: Array.isArray(tools) ? tools : [],
    },
  };
}

export function mcpToolResult(text, isError = false) {
  return {
    result: {
      resultType: "complete",
      content: [{ type: "text", text: String(text ?? "") }],
      isError: Boolean(isError),
    },
  };
}

