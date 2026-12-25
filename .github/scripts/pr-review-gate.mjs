// Orchestrates the two privileged boundary steps around `openai/codex-action`:
//   1) `prepare`: resolves the PR from GitHub API, checks dedup & CI status,
//      runs the deterministic security policy gate, and writes untrusted PR
//      context files for Codex's isolated `:read-only` review job.
//   2) `finalize`: validates Codex's structured JSON output, posts inline PR
//      review comments + Chinese summary report, and atomically auto-merges by
//      exact commit SHA ONLY when CI + Policy Gate + Codex ALL pass.

import fs from "node:fs";
import path from "node:path";
import { evaluatePrPolicy, parseUnifiedDiff } from "./pr-policy-gate.mjs";
import { evaluateReviewQuota } from "./quota.mjs";

export const REVIEW_MARKER_PREFIX = "<!-- magpie-codex-review:sha=";
// Separate marker: a failed review must not stop the same commit from being reviewed again.
const REVIEW_ERROR_MARKER_PREFIX = "<!-- magpie-codex-review-error:sha=";
const MAX_AUTO_REVISIONS = 2;
const CI_MARKER_PREFIX = "<!-- magpie-codex-ci:sha=";
const QUOTA_MARKER = "<!-- magpie-codex-quota -->";
const MAX_DIFF_FOR_CODEX_BYTES = 180_000;

function requiredEnv(name) {
  const value = String(process.env[name] || "").trim();
  if (!value) throw new Error(`Missing required environment variable: ${name}`);
  return value;
}

function writeGithubOutput(key, value) {
  const outputPath = process.env.GITHUB_OUTPUT;
  if (!outputPath) return;
  fs.appendFileSync(outputPath, `${key}=${String(value)}\n`);
}

async function githubApi(pathname, { method = "GET", body = undefined, accept = "application/vnd.github+json", token } = {}) {
  const url = pathname.startsWith("http") ? pathname : `https://api.github.com${pathname}`;
  const res = await fetch(url, {
    method,
    headers: {
      accept,
      authorization: `Bearer ${token}`,
      "user-agent": "magpie-devin-cloud-codex-gate",
      "x-github-api-version": "2022-11-28",
      ...(body !== undefined ? { "content-type": "application/json" } : {}),
    },
    ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
  });
  const text = await res.text();
  if (!res.ok) {
    const err = new Error(`GitHub API ${method} ${pathname} failed (${res.status}): ${text.slice(0, 400)}`);
    err.status = res.status;
    throw err;
  }
  if (accept.includes("diff") || !text.trim()) return text;
  return JSON.parse(text);
}

export function extractJsonObject(rawText) {
  const text = String(rawText || "").trim();
  if (!text) throw new Error("Codex reviewer returned empty output");
  const candidates = [text];
  const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced?.[1]) candidates.unshift(fenced[1].trim());
  const firstBrace = text.indexOf("{");
  const lastBrace = text.lastIndexOf("}");
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    candidates.push(text.slice(firstBrace, lastBrace + 1));
  }
  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed;
    } catch {
      // Try next candidate.
    }
  }
  // This message is posted publicly, so it must not quote the output.
  throw new Error("Codex output was not valid JSON");
}

export function normalizeCodexReview(raw) {
  const decision = String(raw?.decision || "").trim().toLowerCase() === "approve"
    ? "approve"
    : "request_changes";
  const rawRisk = String(raw?.security_risk || "high").trim().toLowerCase();
  const security_risk = ["none", "low", "medium", "high"].includes(rawRisk) ? rawRisk : "high";
  const summary = String(raw?.summary || "未提供审核摘要。").trim();

  const blocking_issues = Array.isArray(raw?.blocking_issues)
    ? raw.blocking_issues
        .filter((item) => item && typeof item === "object")
        .map((item) => ({
          file: String(item.file || "general"),
          line: Number.isInteger(item.line) && item.line > 0 ? item.line : 0,
          severity: String(item.severity || "high").toLowerCase(),
          description: String(item.description || "").trim(),
          suggestion: String(item.suggestion || "").trim(),
        }))
        .filter((item) => item.description)
    : [];

  const inline_comments = Array.isArray(raw?.inline_comments)
    ? raw.inline_comments
        .filter((item) => item && typeof item === "object")
        .map((item) => ({
          path: String(item.path || "").trim(),
          line: Number.isInteger(item.line) ? item.line : Number(item.line) || 0,
          severity: String(item.severity || "low").toLowerCase(),
          body: String(item.body || "").trim(),
        }))
        .filter((item) => item.path && item.line > 0 && item.body)
    : [];

  const non_blocking_notes = Array.isArray(raw?.non_blocking_notes)
    ? raw.non_blocking_notes.map((s) => String(s || "").trim()).filter(Boolean)
    : [];

  return {
    decision: blocking_issues.length > 0 ? "request_changes" : decision,
    security_risk,
    summary,
    blocking_issues,
    inline_comments,
    non_blocking_notes,
  };
}

export function decideAutoMerge({ ciPassed, policy, codexReview, autoMergeEnabled = true }) {
  if (!autoMergeEnabled) return { merge: false, reason: "AUTO_MERGE 已关闭" };
  if (!ciPassed) return { merge: false, reason: "CI 门禁未通过" };
  if (!policy?.passed) return { merge: false, reason: "触发确定性安全红线，需人工复核" };
  if (!codexReview) return { merge: false, reason: "Codex 审核结果不可用" };
  if (codexReview.decision !== "approve") return { merge: false, reason: "Codex 审核要求修改后再合" };
  if (codexReview.security_risk !== "none" && codexReview.security_risk !== "low") {
    return { merge: false, reason: `Codex 评估安全风险为 ${codexReview.security_risk}` };
  }
  if ((codexReview.blocking_issues || []).length > 0) {
    return { merge: false, reason: `Codex 发现 ${codexReview.blocking_issues.length} 个阻塞问题` };
  }
  return { merge: true, reason: "CI、确定性安全红线与 Codex 审核全部通过" };
}

// Decides whether an autofix PR goes back to Codex. reviewCount includes this review.
export function decideRevision({ codexReview, policy, merged, reviewCount }) {
  if (merged || !policy?.passed || policy.stale) return "none";
  if (codexReview?.decision !== "request_changes") return "none";
  return reviewCount <= MAX_AUTO_REVISIONS ? "revise" : "exhausted";
}

export function filterValidInlineComments(inlineComments, diffText) {
  const sections = parseUnifiedDiff(diffText);
  const validLinesByPath = new Map(sections.map((s) => [s.path, s.rightLines]));
  const out = [];
  const seen = new Set();
  for (const c of inlineComments || []) {
    const allowed = validLinesByPath.get(c.path);
    if (!allowed || !allowed.has(c.line)) continue;
    const key = `${c.path}:${c.line}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      path: c.path,
      line: c.line,
      side: "RIGHT",
      body: `**[${c.severity}]** ${c.body}`,
    });
    if (out.length >= 15) break;
  }
  return out;
}

function formatReviewComment({ headSha, marker = `${REVIEW_MARKER_PREFIX}${headSha} -->`, model, ciConclusion, policy, codexReview, codexError, mergeDecision, merged, mergeError }) {
  const lines = [
    marker,
    `## 🤖 Codex 自动 PR 审核报告 (\`${headSha.slice(0, 7)}\`)`,
    "",
    "| 检查项 | 结果 |",
    "| --- | --- |",
    `| CI 门禁（语法 / 单测 / 打包） | ${ciConclusion === "success" ? "✅ 通过" : `❌ ${ciConclusion}`} |`,
    `| 确定性安全红线 | ${policy ? (policy.passed ? "✅ 通过" : `🛑 拦截（${policy.violations.length} 项）`) : "⏭️ 未执行"} |`,
    `| OpenAI Codex (\`${model}\`) | ${codexReview ? (codexReview.decision === "approve" ? `✅ Approve（风险：\`${codexReview.security_risk}\`）` : `⚠️ Request Changes（风险：\`${codexReview.security_risk}\`）`) : codexError ? "❌ 审核执行异常" : "⏭️ 未执行"} |`,
    `| 自动合并 | ${merged ? "✅ 已自动合并（即将触发 semantic-release 自动发版）" : mergeError ? `❌ 合并失败：${mergeError}` : `⏸️ 未合并（${mergeDecision?.reason || "未通过门禁"}）`} |`,
    "",
  ];

  if (policy && !policy.passed) {
    lines.push("### 🛑 触发确定性安全红线（需人工复核）");
    for (const v of policy.violations) lines.push(`- ${v}`);
    lines.push("");
  }

  if (codexError) {
    lines.push("### ❌ Codex 审核异常");
    lines.push(`- \`${codexError}\``);
    lines.push("");
  } else if (codexReview) {
    lines.push("### 📝 审核摘要");
    lines.push(codexReview.summary);
    lines.push("");
    if (codexReview.blocking_issues.length > 0) {
      lines.push("### ❌ 阻塞问题（修复推送后将自动复审）");
      for (const issue of codexReview.blocking_issues) {
        const loc = issue.line > 0 ? `\`${issue.file}:${issue.line}\`` : `\`${issue.file}\``;
        lines.push(`- **[\`${issue.severity}\`] ${loc}**：${issue.description}${issue.suggestion ? ` — *建议：${issue.suggestion}*` : ""}`);
      }
      lines.push("");
    }
    if (codexReview.non_blocking_notes.length > 0) {
      lines.push("### 💡 非阻塞优化建议");
      for (const note of codexReview.non_blocking_notes) lines.push(`- ${note}`);
      lines.push("");
    }
  }

  return lines.join("\n").trim();
}

// Comments are listed oldest first, so a marker can be on any page. Only the
// workflow's own comments count: anyone else could forge a marker to skip a run.
export async function fetchBotCommentBodies(repo, number, token, request = githubApi) {
  const bodies = [];
  for (let page = 1; ; page += 1) {
    const batch = await request(`/repos/${repo}/issues/${number}/comments?per_page=100&page=${page}`, { token });
    if (!Array.isArray(batch)) throw new Error(`Unexpected comments response for #${number}`);
    for (const comment of batch) {
      if (comment?.user?.login === "github-actions[bot]") bodies.push(String(comment.body || ""));
    }
    if (batch.length < 100) return bodies;
  }
}

async function resolveTargetPr(repo, token) {
  const explicitPr = Number(process.env.PR_NUMBER || 0);
  if (explicitPr > 0) {
    return await githubApi(`/repos/${repo}/pulls/${explicitPr}`, { token });
  }
  const headSha = String(process.env.EXPECTED_HEAD_SHA || "").trim();
  if (!headSha) throw new Error("Neither PR_NUMBER nor EXPECTED_HEAD_SHA was provided");
  const openPrs = await githubApi(`/repos/${repo}/pulls?state=open&per_page=30`, { token });
  return (Array.isArray(openPrs) ? openPrs : []).find((pr) => pr?.head?.sha === headSha) || null;
}

// Fail closed: only a completed pull_request CI run for this exact SHA counts.
const CI_EVENTS = new Set(["pull_request", "workflow_dispatch"]);
const CI_WAITABLE = new Set(["missing", "pending", "action_required", "unknown"]);

export function evaluateCiRuns(runs, headSha) {
  const matching = (Array.isArray(runs) ? runs : [])
    .filter((run) => headSha && run?.head_sha === headSha && CI_EVENTS.has(run.event))
    .sort((a, b) => Number(b.id) - Number(a.id));
  if (matching.length === 0) return "missing";
  // Judge the latest run of each event, so one passing run cannot hide another's
  // failure. An action_required run never executed and only counts on its own.
  const latest = [...CI_EVENTS].map((event) => matching.find((run) => run.event === event)).filter(Boolean);
  const executed = latest.filter((run) => run.conclusion !== "action_required");
  if (executed.length === 0) return "action_required";
  const failed = executed.find((run) => run.status === "completed" && run.conclusion !== "success");
  if (failed) return String(failed.conclusion || "unknown");
  return executed.some((run) => run.status !== "completed") ? "pending" : "success";
}

export function linkedIssueNumbers(body) {
  const matches = String(body || "").matchAll(/\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s+#(\d+)\b/gi);
  return [...new Set([...matches].map((match) => Number(match[1])))];
}

// GitHub left linked issues open after merges made with GITHUB_TOKEN.
async function closeLinkedIssues(repo, body, token) {
  for (const number of linkedIssueNumbers(body)) {
    try {
      const issue = await githubApi(`/repos/${repo}/issues/${number}`, { token });
      if (issue.pull_request || issue.state !== "open") continue;
      await githubApi(`/repos/${repo}/issues/${number}`, {
        method: "PATCH",
        body: { state: "closed", state_reason: "completed" },
        token,
      });
    } catch (err) {
      console.warn(`[codex-gate] Closing issue #${number} failed (non-fatal):`, err?.message || err);
    }
  }
}

async function fetchCiConclusion(repo, headSha, token) {
  try {
    const query = `head_sha=${encodeURIComponent(headSha)}&per_page=100`;
    const data = await githubApi(`/repos/${repo}/actions/workflows/ci.yml/runs?${query}`, { token });
    return evaluateCiRuns(data?.workflow_runs, headSha);
  } catch (err) {
    console.warn("[codex-gate] CI lookup failed:", err?.message || err);
    return "unknown";
  }
}

export async function waitForCiConclusion(lookup, { timeoutMs = 0, intervalMs = 10000 } = {}) {
  const deadline = Date.now() + timeoutMs;
  let conclusion = await lookup();
  while (CI_WAITABLE.has(conclusion) && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
    conclusion = await lookup();
  }
  return conclusion;
}

export function evaluateMergeSnapshot({ meta, pr, files, diff }) {
  const policy = evaluatePrPolicy({ pr, files, diff });
  const violations = [...policy.violations];
  const headMoved = !meta?.headSha || pr?.head?.sha !== meta.headSha;
  const baseMoved = !meta?.baseRef || pr?.base?.ref !== meta.baseRef;
  if (headMoved) violations.push("PR head changed after review.");
  if (baseMoved) violations.push("PR base branch changed after review.");
  return {
    ...policy,
    violations,
    passed: policy.passed && violations.length === 0,
    stale: headMoved || baseMoved || pr?.state !== "open",
  };
}

// semantic-release reads this title, so a PR without a conventional title still
// has to produce a releasable commit.
export function buildMergeCommitTitle({ title, number, files }) {
  const cleaned = String(title || "")
    .replace(/\[(?:skip [\w-]+|[\w-]+ skip|no ci)\]/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  const suffix = ` (#${number})`;
  const withSuffix = (text) => `${text.slice(0, 120 - suffix.length).trim()}${suffix}`;
  if (/^(?:fix|feat|docs|refactor|perf|test|build|ci|chore|style|revert)(?:\([^)]+\))?!?: \S/.test(cleaned)) {
    return withSuffix(cleaned);
  }
  const names = (files || []).map((file) => String(file?.filename || ""));
  const all = (re) => names.length > 0 && names.every((name) => re.test(name));
  const type = all(/\.md$/i) ? "docs" : all(/^test\//) ? "test" : "fix";
  return withSuffix(`${type}: ${cleaned || "merge pull request"}`);
}

async function loadMergePolicy(repo, meta, token) {
  try {
    const prPath = `/repos/${repo}/pulls/${meta.number}`;
    const files = await githubApi(`${prPath}/files?per_page=100`, { token });
    const diff = await githubApi(prPath, { accept: "application/vnd.github.v3.diff", token });
    // Read PR metadata last so labels and head SHA are as fresh as possible.
    const pr = await githubApi(prPath, { token });
    return evaluateMergeSnapshot({ meta, pr, files, diff });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { passed: false, stale: true, violations: [`Unable to re-check PR before merge: ${message}`], warnings: [] };
  }
}

// Removes needs-human once nothing else blocks the PR. A label added by a person
// is a deliberate hold, so only the workflow's own label is removed.
export async function clearStaleNeedsHuman({ repo, pr, files, diff, token }, request = githubApi) {
  const isStale = (label) => String(label?.name || "").toLowerCase() === "needs-human";
  const labels = pr.labels || [];
  if (!labels.some(isStale)) return false;
  const remaining = labels.filter((label) => !isStale(label));
  if (!evaluatePrPolicy({ pr: { ...pr, labels: remaining }, files, diff }).passed) return false;
  try {
    let lastLabeled = null;
    for (let page = 1; ; page += 1) {
      const events = await request(`/repos/${repo}/issues/${pr.number}/events?per_page=100&page=${page}`, { token });
      if (!Array.isArray(events)) return false;
      for (const event of events) {
        if (event?.event === "labeled" && isStale(event.label)) lastLabeled = event;
      }
      if (events.length < 100) break;
    }
    if (lastLabeled?.actor?.login !== "github-actions[bot]") return false;
    await request(`/repos/${repo}/issues/${pr.number}/labels/needs-human`, { method: "DELETE", token });
    pr.labels = remaining;
    return true;
  } catch (err) {
    console.warn("[codex-gate] Removing needs-human failed (non-fatal):", err?.message || err);
    return false;
  }
}

async function runPrepare() {
  const token = requiredEnv("GITHUB_TOKEN");
  const repo = requiredEnv("GITHUB_REPOSITORY");
  const model = String(process.env.CODEX_MODEL || "gpt-6.3-astra").trim();
  const outDir = String(process.env.PR_CONTEXT_DIR || "codex-pr-input").trim();

  const pr = await resolveTargetPr(repo, token);
  if (!pr || pr.state !== "open") {
    console.log("No open PR matches this workflow run SHA; skipping.");
    writeGithubOutput("should_review", "false");
    return;
  }

  const headSha = String(pr.head?.sha || "");
  const expectedSha = String(process.env.EXPECTED_HEAD_SHA || headSha).trim();
  if (expectedSha && headSha !== expectedSha) {
    console.log(`PR #${pr.number} moved from ${expectedSha} to ${headSha}; skipping stale run.`);
    writeGithubOutput("should_review", "false");
    return;
  }

  // Deduplicate comments/reviews per commit SHA
  const comments = await fetchBotCommentBodies(repo, pr.number, token);
  const marker = `${REVIEW_MARKER_PREFIX}${headSha} -->`;
  if (comments.some((body) => body.includes(marker))) {
    console.log(`PR #${pr.number} @ ${headSha} already reviewed; skipping.`);
    writeGithubOutput("should_review", "false");
    return;
  }

  const ciConclusion = await fetchCiConclusion(repo, headSha, token);
  if (ciConclusion === "pending") {
    console.log(`CI for PR #${pr.number} @ ${headSha} has not completed; skipping.`);
    writeGithubOutput("should_review", "false");
    return;
  }
  if (ciConclusion !== "success") {
    // Separate marker: a CI failure must not block review once CI later passes.
    const ciMarker = `${CI_MARKER_PREFIX}${headSha}:${ciConclusion} -->`;
    if (comments.some((body) => body.includes(ciMarker))) {
      writeGithubOutput("should_review", "false");
      return;
    }
    const body = formatReviewComment({
      headSha,
      marker: ciMarker,
      model,
      ciConclusion,
      policy: null,
      codexReview: null,
      codexError: null,
      mergeDecision: { merge: false, reason: `CI 门禁未通过（${ciConclusion}）` },
      merged: false,
      mergeError: null,
    });
    await githubApi(`/repos/${repo}/issues/${pr.number}/comments`, {
      method: "POST",
      body: { body },
      token,
    });
    writeGithubOutput("should_review", "false");
    return;
  }

  // A manual run names the PR explicitly and skips the quota.
  if (!Number(process.env.PR_NUMBER || 0)) {
    const reviewCount = comments.filter(
      (body) => body.includes(REVIEW_MARKER_PREFIX) || body.includes(REVIEW_ERROR_MARKER_PREFIX),
    ).length;
    const quota = evaluateReviewQuota(pr, reviewCount);
    if (!quota.allowed) {
      console.log(`PR #${pr.number} skipped: ${quota.reason}.`);
      if (!comments.some((body) => body.includes(QUOTA_MARKER))) {
        await githubApi(`/repos/${repo}/issues/${pr.number}/comments`, {
          method: "POST",
          body: {
            body: [
              QUOTA_MARKER,
              "## 🤖 Codex 自动审查已暂停",
              "",
              `已达到自动审查的次数上限（${quota.reason}）。维护者可以手动运行 “Codex PR Review & Auto-Merge” 工作流来审查这个 PR。`,
            ].join("\n"),
          },
          token,
        });
      }
      writeGithubOutput("should_review", "false");
      return;
    }
  }

  const files = await githubApi(`/repos/${repo}/pulls/${pr.number}/files?per_page=100`, { token });
  const diff = await githubApi(`/repos/${repo}/pulls/${pr.number}`, {
    accept: "application/vnd.github.v3.diff",
    token,
  });

  await clearStaleNeedsHuman({ repo, pr, files, diff, token });
  const policy = evaluatePrPolicy({ pr, files, diff });

  fs.mkdirSync(outDir, { recursive: true });
  const truncatedDiff = Buffer.byteLength(diff, "utf8") > MAX_DIFF_FOR_CODEX_BYTES
    ? `${diff.slice(0, MAX_DIFF_FOR_CODEX_BYTES)}\n... [DIFF TRUNCATED FOR REVIEW]\n`
    : diff;
  fs.writeFileSync(path.join(outDir, "pr.diff"), truncatedDiff, "utf8");
  fs.writeFileSync(
    path.join(outDir, "pr-meta.json"),
    JSON.stringify(
      {
        number: pr.number,
        title: pr.title || "",
        body: (pr.body || "").slice(0, 8000),
        author: pr.user?.login || "",
        baseRef: pr.base?.ref || "main",
        baseSha: pr.base?.sha || "",
        headSha,
        draft: Boolean(pr.draft),
        files: (files || []).map((f) => ({
          filename: f.filename,
          status: f.status,
          additions: f.additions,
          deletions: f.deletions,
        })),
        policy,
      },
      null,
      2,
    ),
    "utf8",
  );

  console.log(`Prepared PR #${pr.number} @ ${headSha.slice(0, 7)} (policy.passed=${policy.passed}, files=${files.length})`);
  writeGithubOutput("should_review", "true");
  writeGithubOutput("pr_number", String(pr.number));
  writeGithubOutput("head_sha", headSha);
  writeGithubOutput("policy_passed", policy.passed ? "true" : "false");
}

async function runFinalize() {
  const token = requiredEnv("GITHUB_TOKEN");
  const repo = requiredEnv("GITHUB_REPOSITORY");
  const model = String(process.env.CODEX_MODEL || "gpt-6.3-astra").trim();
  const autoMergeEnabled = process.env.AUTO_MERGE === "true";
  const contextDir = String(process.env.PR_CONTEXT_DIR || "codex-pr-input").trim();
  const codexOutputPath = String(process.env.CODEX_OUTPUT_PATH || "/tmp/codex-review-result.json").trim();

  const meta = JSON.parse(fs.readFileSync(path.join(contextDir, "pr-meta.json"), "utf8"));
  const diff = fs.readFileSync(path.join(contextDir, "pr.diff"), "utf8");
  const { number: prNumber, headSha } = meta;

  let codexReview = null;
  let codexError = null;
  try {
    if (!fs.existsSync(codexOutputPath)) {
      throw new Error(`Codex output file not found at ${codexOutputPath}`);
    }
    const rawText = fs.readFileSync(codexOutputPath, "utf8");
    codexReview = normalizeCodexReview(extractJsonObject(rawText));
  } catch (err) {
    codexError = err instanceof Error ? err.message : String(err);
  }

  // Post inline line-level comments via PR Review API (best-effort)
  const validInline = codexReview ? filterValidInlineComments(codexReview.inline_comments, diff) : [];
  if (validInline.length > 0) {
    await githubApi(`/repos/${repo}/pulls/${prNumber}/reviews`, {
      method: "POST",
      body: {
        commit_id: headSha,
        event: "COMMENT",
        body: `🤖 Codex (\`${model}\`) 行级审查意见（共 ${validInline.length} 条）：`,
        comments: validInline,
      },
      token,
    }).catch((err) => {
      console.warn("[codex-gate] Inline review post failed (non-fatal):", err?.message || err);
    });
  }

  const ciConclusion = await waitForCiConclusion(() => fetchCiConclusion(repo, headSha, token), {
    timeoutMs: (Number(process.env.CI_WAIT_SECONDS) || 0) * 1000,
  });
  const policy = await loadMergePolicy(repo, meta, token);
  const mergeDecision = decideAutoMerge({
    ciPassed: ciConclusion === "success",
    policy,
    codexReview,
    autoMergeEnabled,
  });

  let merged = false;
  let mergeError = null;
  if (mergeDecision.merge) {
    try {
      // Atomic SHA check enforced server-side by GitHub Merge API
      await githubApi(`/repos/${repo}/pulls/${prNumber}/merge`, {
        method: "PUT",
        body: {
          sha: headSha,
          // One squashed commit keeps contributors' own messages out of the release notes.
          merge_method: "squash",
          commit_title: buildMergeCommitTitle(meta),
          commit_message: "",
        },
        token,
      });
      merged = true;
    } catch (err) {
      mergeError = err instanceof Error ? err.message : String(err);
    }
  }

  if (merged) await closeLinkedIssues(repo, meta.body, token);

  const commentBody = formatReviewComment({
    headSha,
    marker: codexError ? `${REVIEW_ERROR_MARKER_PREFIX}${headSha} -->` : undefined,
    model,
    ciConclusion,
    policy,
    codexReview,
    codexError,
    mergeDecision,
    merged,
    mergeError,
  });

  await githubApi(`/repos/${repo}/issues/${prNumber}/comments`, {
    method: "POST",
    body: { body: commentBody },
    token,
  });

  if (!merged && !policy.passed && !policy.stale) {
    await githubApi(`/repos/${repo}/issues/${prNumber}/labels`, {
      method: "POST",
      body: { labels: ["needs-human"] },
      token,
    }).catch(() => undefined);
  }

  if (process.env.AUTO_REVISE === "true") {
    const bodies = await fetchBotCommentBodies(repo, prNumber, token);
    const earlier = bodies.filter((body) => body.includes(REVIEW_MARKER_PREFIX) && !body.includes(headSha)).length;
    const revision = decideRevision({ codexReview, policy, merged, reviewCount: earlier + 1 });
    if (revision === "exhausted") {
      await githubApi(`/repos/${repo}/issues/${prNumber}/labels`, {
        method: "POST",
        body: { labels: ["needs-human"] },
        token,
      });
      await githubApi(`/repos/${repo}/issues/${prNumber}/comments`, {
        method: "POST",
        body: { body: `## 🤖 自动重改已停止\n\n已自动重改 ${MAX_AUTO_REVISIONS} 次，审查仍未通过，已转交人工处理。` },
        token,
      });
    }
    writeGithubOutput("needs_revision", revision === "revise" ? "true" : "false");
  }

  console.log(JSON.stringify({ prNumber, headSha, policyPassed: policy.passed, codexDecision: codexReview?.decision || null, merged, reason: mergeDecision.reason }));
  writeGithubOutput("merged", merged ? "true" : "false");
  writeGithubOutput("pr_number", String(prNumber));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const mode = process.argv[2];
  const runner = mode === "prepare" ? runPrepare : mode === "finalize" ? runFinalize : null;
  if (!runner) {
    console.error("Usage: node .github/scripts/pr-review-gate.mjs <prepare|finalize>");
    process.exit(1);
  }
  runner().catch((err) => {
    console.error(`[pr-review-gate:${mode}] Fatal error:`, err?.message || err);
    writeGithubOutput("should_review", "false");
    writeGithubOutput("merged", "false");
    process.exit(1);
  });
}
