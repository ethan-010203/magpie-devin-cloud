// Devin browser OAuth for the devin-cloud provider.
//
// This follows the same PKCE round that the Devin CLI and Magpie's community
// Devin plugin use: open app.devin.ai/auth/cli/continue, receive the callback
// on a loopback HTTP server, exchange the code for a devin-session-token$…
// credential, then read the account name and org id from GetUserStatus.
// The flow was adapted from @magpie-community/opencode-devin-auth (MIT).

import { createHash, randomBytes } from "node:crypto";
import { createServer } from "node:http";

const SERVER = "https://server.codeium.com";
const AUTHORIZE = "https://app.devin.ai/auth/cli/continue";
const EXCHANGE =
  "/exa.seat_management_pb.SeatManagementService/ExchangeDevinCLIPKCECode";
const USER_STATUS =
  "/exa.seat_management_pb.SeatManagementService/GetUserStatus";
const CLI_VERSION = "3000.11.3";
const SIGN_IN_TIMEOUT = 10 * 60 * 1000;
const PROVIDER = "devin-cloud";

function escapeHtml(value) {
  return String(value).replace(/[&<>"]/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
  })[ch]);
}

function page(ok, title, text) {
  return `<!doctype html><meta charset="utf-8"><title>${escapeHtml(title)}</title>
<style>body{font:15px system-ui,sans-serif;display:grid;place-items:center;min-height:90vh;margin:0;color:#222;background:#fafafa}
@media (prefers-color-scheme:dark){body{color:#eee;background:#161616}}main{text-align:center;max-width:28rem;padding:1rem}
.d{font-size:2rem;color:${ok ? "#2a9d5c" : "#c0392b"}}</style>
<main><div class="d">${ok ? "✓" : "✕"}</div><h1>${escapeHtml(title)}</h1><p>${escapeHtml(text)}</p></main>`;
}

async function exchange(code, verifier, redirect) {
  const res = await fetch(SERVER + EXCHANGE, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({
      code,
      code_verifier: verifier,
      redirect_uri: redirect,
    }),
    signal: AbortSignal.timeout(30_000),
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`Devin token exchange failed: ${res.status} ${text.slice(0, 300)}`);
  }
  let data = {};
  try {
    data = JSON.parse(text);
  } catch {
    // handled below
  }
  const key = data.sessionToken || data.session_token;
  if (!key) throw new Error("Devin token exchange returned no session token");
  return key;
}

function tierName(tier) {
  return String(tier ?? "")
    .replace(/^TEAMS_TIER_/, "")
    .split("_")
    .filter((word) => word && word !== "UNSPECIFIED" && !/^V\d+$/.test(word))
    .map((word) => word[0] + word.slice(1).toLowerCase())
    .join(" ");
}

function userSummaryFromStatus(status) {
  const base = String(status?.email || status?.name || "").trim();
  const info = status?.planStatus?.planInfo ?? {};
  const devin = info.devinInfo ?? {};
  const org = String(devin.accountDisplayName || info.teamName || status?.teamName || "").trim();
  const orgId = String(devin.orgId || status?.teamId || "").trim();
  const teamId = String(status?.teamId || "").trim();
  const named = org && org.toLowerCase() !== base.toLowerCase();
  const user = named ? `${base} · ${org}` : base;
  return {
    user,
    email: base,
    plan: tierName(status?.teamsTier || info.teamsTier) || info.planName || "",
    orgId,
    teamId,
  };
}

export async function accountFromKey(key) {
  const res = await fetch(SERVER + USER_STATUS, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Connect-Protocol-Version": "1",
    },
    body: JSON.stringify({
      metadata: {
        ideName: "devin-cli",
        ideVersion: CLI_VERSION,
        extensionName: "devin-cli",
        extensionVersion: CLI_VERSION,
        apiKey: key,
        locale: "en",
        os: process.platform === "win32" ? "windows" : process.platform,
      },
    }),
    signal: AbortSignal.timeout(15_000),
  });
  const text = await res.text();
  if (res.status === 401) {
    throw new Error("Devin did not accept the sign-in token");
  }
  if (!res.ok) {
    throw new Error(`Devin account lookup failed: ${res.status} ${text.slice(0, 200)}`);
  }
  let status;
  try {
    status = JSON.parse(text || "{}")?.userStatus ?? {};
  } catch {
    throw new Error("Devin account lookup returned invalid JSON");
  }
  return userSummaryFromStatus(status);
}

async function credentialForKey(key) {
  const who = await accountFromKey(key);
  if (!who.orgId) {
    throw new Error(
      "Devin sign-in succeeded, but the account has no Devin Cloud organization id.",
    );
  }
  const metadata = { email: who.user || who.email || "Devin" };
  if (who.plan) metadata.plan = who.plan;
  if (who.orgId) metadata.orgId = who.orgId;
  if (who.teamId) metadata.teamId = who.teamId;
  return { type: "success", provider: PROVIDER, key, metadata };
}

// Classic/OpenCode OAuth authorize hook used by `magpie plugin login`.
export async function browserSignIn() {
  const verifier = randomBytes(48).toString("base64url");
  const state = randomBytes(24).toString("base64url");
  const challenge = createHash("sha256").update(verifier).digest("base64url");
  let over = false;
  let settle;
  const done = new Promise((resolve) => {
    settle = resolve;
  });
  const finish = (result) => {
    if (over) return;
    over = true;
    settle(result);
  };
  let redirect = "";

  const server = createServer(async (req, res) => {
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    const html = (code, body) => {
      res.writeHead(code, {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store, max-age=0",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
      });
      res.end(body);
    };
    if (url.pathname !== "/callback") return res.writeHead(404).end();
    if (req.method !== "GET") {
      return res.writeHead(405, { Allow: "GET" }).end();
    }
    const query = url.searchParams;
    if (over) {
      return html(200, page(false, "This sign-in is over", "Start it again."));
    }
    if (query.get("error")) {
      const message = query.get("error_description") || query.get("error");
      finish({ type: "failed", error: message });
      return html(200, page(false, "Sign-in didn't finish", message));
    }
    if (query.get("state") !== state || !query.get("code")) {
      return html(
        200,
        page(false, "This link isn't from this sign-in", "Start it again."),
      );
    }
    try {
      const key = await exchange(query.get("code"), verifier, redirect);
      const result = await credentialForKey(key);
      finish(result);
      html(
        200,
        page(
          true,
          "You're signed in to Devin Cloud",
          `${result.metadata.email} is signed in. You can close this tab and return to Magpie.`,
        ),
      );
    } catch (error) {
      finish({ type: "failed", error: error?.message || String(error) });
      html(200, page(false, "Sign-in didn't finish", error?.message || String(error)));
    }
  });

  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  redirect = `http://127.0.0.1:${server.address().port}/callback`;
  const timer = setTimeout(
    () => finish({ type: "failed", error: "the sign-in timed out" }),
    SIGN_IN_TIMEOUT,
  );
  timer.unref?.();
  done.then(() => {
    clearTimeout(timer);
    setTimeout(() => server.close(), 5_000).unref?.();
  });

  const query = new URLSearchParams({
    redirect_uri: redirect,
    state,
    prompt: "select_account",
    code_challenge: challenge,
    code_challenge_method: "S256",
    cli_pkce_marker: "1",
  });
  return {
    url: `${AUTHORIZE}?${query}`,
    instructions: "Sign in to Devin in the browser.",
    method: "auto",
    callback: () => done,
  };
}

// Magpie's v2 integration methods expect this credential shape.
export function v2Credential(methodID, result) {
  return {
    type: "oauth",
    methodID,
    refresh: "",
    access: result.key,
    expires: 0,
    metadata: result.metadata,
  };
}

// Reads Devin account plan/quota windows for Magpie's account usage card.
export async function fetchDevinUsage(key) {
  if (!key) return { error: "Devin Cloud isn't signed in", windows: [], signIn: "kept" };
  try {
    const res = await fetch(SERVER + USER_STATUS, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Connect-Protocol-Version": "1",
      },
      body: JSON.stringify({
        metadata: {
          ideName: "devin-cli",
          ideVersion: CLI_VERSION,
          extensionName: "devin-cli",
          extensionVersion: CLI_VERSION,
          apiKey: key,
          locale: "en",
          os: process.platform === "win32" ? "windows" : process.platform,
        },
      }),
      signal: AbortSignal.timeout(15_000),
    });
    const text = await res.text();
    if (res.status === 401) {
      return { error: "Devin Cloud sign-in expired", windows: [], signIn: "expired" };
    }
    if (!res.ok) {
      return {
        error: `Devin status failed: ${res.status} ${text.slice(0, 160)}`,
        windows: [],
        signIn: "kept",
      };
    }
    const status = JSON.parse(text || "{}")?.userStatus ?? {};
    const st = status.planStatus ?? {};
    const info = st.planInfo ?? {};
    const num = (v) =>
      typeof v === "number"
        ? v
        : typeof v === "string" && v.trim() && !Number.isNaN(Number(v))
          ? Number(v)
          : 0;
    const windows = [];
    const quota = info.billingStrategy === "BILLING_STRATEGY_QUOTA";
    for (const [name, span, left, reset, hide] of [
      ["1 day", 24 * 3600, st.dailyQuotaRemainingPercent, st.dailyQuotaResetAtUnix, info.hideDailyQuota],
      ["7 days", 7 * 24 * 3600, st.weeklyQuotaRemainingPercent, st.weeklyQuotaResetAtUnix, info.hideWeeklyQuota],
    ]) {
      const at = num(reset);
      if (hide || ((left === undefined || left === null) && !(quota && at > 0))) continue;
      windows.push({
        name,
        used: Math.min(100, Math.max(0, 100 - num(left))),
        span,
        ...(at > 0 ? { resetsAt: at } : {}),
      });
    }
    const overageRaw = st.overageBalanceMicros;
    const overageMicros = num(overageRaw);
    if (
      overageRaw !== undefined &&
      overageRaw !== null &&
      String(overageRaw).trim() !== "" &&
      overageMicros !== 0
    ) {
      const sign = overageMicros < 0 ? "-" : "";
      const dollars = (Math.abs(overageMicros) / 1e6).toFixed(2);
      windows.push({ name: "Balance", display: `${sign}$${dollars}`, aside: true });
    }
    const summary = userSummaryFromStatus(status);
    const out = { windows, signIn: "renewed" };
    if (st.planEnd) out.until = st.planEnd;
    if (summary.plan) out.plan = summary.plan;
    if (summary.user) out.user = summary.user;
    return out;
  } catch (error) {
    return {
      error: error instanceof Error ? error.message : String(error),
      windows: [],
      signIn: "kept",
    };
  }
}
