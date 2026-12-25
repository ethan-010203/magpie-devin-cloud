// Orchestrates automated Issue triage and guarded auto-fix PR creation around
// `openai/codex-action`:
//   1) `prepare`: fetches the issue from GitHub API, checks dedup/bot/label
//      guards, and writes untrusted issue context to `codex-issue-input/`.
//   2) `apply`: validates Codex's triage result. For `fixed_with_pr`, applies
//      the generated patch on branch `codex/issue-<N>`, runs deterministic
//      `evaluatePrPolicy` + syntax checks + `npm test` + `npm pack --dry-run`,
//      pushes the branch & opens a PR (`Closes #<N>`) ready for independent
//      read-only Codex review + auto-merge + semantic-release.

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { evaluatePrPolicy, parseUnifiedDiff } from "./pr-policy-gate.mjs";
import { REVIEW_MARKER_PREFIX, extractJsonObject, fetchBotCommentBodies } from "./pr-review-gate.mjs";
import { QUOTA_PAGE_SIZE, evaluateTriageQuota } from "./quota.mjs";

export { evaluateTriageQuota };

const ISSUE_MARKER_PREFIX = "<!-- magpie-codex-issue:num=";
const SKIP_LABELS = new Set(["needs-human", "wontfix", "no-autofix", "duplicate", "invalid"]);
const QUEUE_LABEL = "codex-queued";
const QUEUE_DELAY_MS = 24 * 60 * 60 * 1000;
const MAX_QUEUED_PER_RUN = 5;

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

function execCmd(cmd, args, opts = {}) {
  return execFileSync(cmd, args, {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    ...opts,
  });
}

async function githubApi(pathname, { method = "GET", body = undefined, accept = "application/vnd.github+json", token } = {}) {
  const url = pathname.startsWith("http") ? pathname : `https://api.github.com${pathname}`;
  const res = await fetch(url, {
    method,
    headers: {
      accept,
      authorization: `Bearer ${token}`,
      "user-agent": "magpie-devin-cloud-issue-gate",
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

export function normalizeIssueTriageResult(raw) {
  const validCategories = new Set(["fixed_with_pr", "already_fixed", "invalid_or_question", "needs_human"]);
  const rawCat = String(raw?.category || "needs_human").trim();
  const category = validCategories.has(rawCat) ? rawCat : "needs_human";
  const reply_markdown = String(raw?.reply_markdown || "已收到 Issue，转交维护者进一步确认。").trim();
  const pr_title = String(raw?.pr_title || "").trim();
  const pr_summary = String(raw?.pr_summary || "").trim();
  const should_close_issue = Boolean(raw?.should_close_issue) && category === "already_fixed";
  return { category, reply_markdown, pr_title, pr_summary, should_close_issue };
}

export function ensureConventionalPrTitle(title, issueNumber) {
  const cleaned = String(title || "").replace(/\r?\n/g, " ").trim();
  if (/^(?:fix|feat|docs|refactor|perf|test)(?:\([^)]+\))?!?: /.test(cleaned)) {
    return cleaned.slice(0, 120);
  }
  const fallback = cleaned || `resolve issue #${issueNumber}`;
  return `fix: ${fallback}`.slice(0, 120);
}

function buildFilesListFromDiff(diffText) {
  const sections = parseUnifiedDiff(diffText);
  return sections.map((s) => ({
    filename: s.path,
    previous_filename: s.oldPath,
    status: "modified",
    additions: s.added.length,
    deletions: s.removed.length,
    changes: s.added.length + s.removed.length,
    patch: `@@ +${s.added.length} -${s.removed.length} @@`,
  }));
}

// Takes the oldest queued issues, one per author, so one person cannot fill the queue run.
export function pickQueuedIssues(issues, now = Date.now()) {
  const authors = new Set();
  const picked = [];
  for (const issue of [...issues].sort((a, b) => a.number - b.number)) {
    if (picked.length >= MAX_QUEUED_PER_RUN) break;
    if (issue.pull_request || Date.parse(issue.created_at) > now - QUEUE_DELAY_MS) continue;
    if ((issue.labels || []).some((l) => SKIP_LABELS.has(String(l?.name || "").toLowerCase()))) continue;
    const login = String(issue.user?.login || "");
    if (authors.has(login)) continue;
    authors.add(login);
    picked.push(issue);
  }
  return picked;
}

async function runDrain() {
  const token = requiredEnv("GITHUB_TOKEN");
  const repo = requiredEnv("GITHUB_REPOSITORY");
  const queued = [];
  for (let page = 1; ; page += 1) {
    const batch = await githubApi(`/repos/${repo}/issues?state=open&labels=${QUEUE_LABEL}&per_page=100&page=${page}`, { token });
    queued.push(...batch);
    if (batch.length < 100) break;
  }
  for (const { number } of pickQueuedIssues(queued)) {
    await githubApi(`/repos/${repo}/actions/workflows/issue-triage-autofix.yml/dispatches`, {
      method: "POST",
      body: { ref: "main", inputs: { issue_number: String(number), auto_merge: "true" } },
      token,
    });
    // If this fails, the next run dispatches again and the triage marker stops the duplicate.
    await githubApi(`/repos/${repo}/issues/${number}/labels/${QUEUE_LABEL}`, { method: "DELETE", token });
    console.log(`Started triage for queued issue #${number}`);
  }
}

// Returns null unless the reviewed commit is still the head of the autofix PR.
export async function loadRevision({ repo, issueNumber, sha, token }, request = githubApi) {
  const head = encodeURIComponent(`${repo.split("/")[0]}:codex/issue-${issueNumber}`);
  const prs = await request(`/repos/${repo}/pulls?state=open&head=${head}`, { token });
  const pr = (Array.isArray(prs) ? prs : []).find((p) => p.head?.sha === sha && p.head?.repo?.full_name === repo);
  if (!pr) return null;
  const comments = await fetchBotCommentBodies(repo, pr.number, token, request);
  const review = comments.find((body) => body.includes(`${REVIEW_MARKER_PREFIX}${sha} -->`));
  if (!review) return null;
  const diff = await request(`/repos/${repo}/pulls/${pr.number}`, { accept: "application/vnd.github.v3.diff", token });
  return { sha, prNumber: pr.number, review: review.slice(0, 12_000), diff };
}

async function runPrepare() {
  const token = requiredEnv("GITHUB_TOKEN");
  const repo = requiredEnv("GITHUB_REPOSITORY");
  const issueNumber = Number(requiredEnv("ISSUE_NUMBER"));
  const outDir = String(process.env.ISSUE_CONTEXT_DIR || "codex-issue-input").trim();

  const issue = await githubApi(`/repos/${repo}/issues/${issueNumber}`, { token });
  if (!issue || issue.state !== "open" || issue.pull_request) {
    console.log(`Issue #${issueNumber} is closed or a PR; skipping.`);
    writeGithubOutput("should_process", "false");
    return;
  }

  const author = String(issue.user?.login || "");
  if (issue.user?.type === "Bot" || author.endsWith("[bot]")) {
    console.log(`Issue #${issueNumber} opened by bot (${author}); skipping.`);
    writeGithubOutput("should_process", "false");
    return;
  }

  const labels = (issue.labels || []).map((l) => String(l?.name || "").toLowerCase());
  if (labels.some((l) => SKIP_LABELS.has(l))) {
    console.log(`Issue #${issueNumber} carries skip label; skipping.`);
    writeGithubOutput("should_process", "false");
    return;
  }

  const revisionSha = String(process.env.REVISION_SHA || "").trim();
  const revision = revisionSha ? await loadRevision({ repo, issueNumber, sha: revisionSha, token }) : null;
  if (revisionSha && !revision) {
    console.log(`Autofix PR for issue #${issueNumber} is no longer at ${revisionSha}; skipping revision.`);
    writeGithubOutput("should_process", "false");
    return;
  }

  const comments = await fetchBotCommentBodies(repo, issueNumber, token);
  const marker = `${ISSUE_MARKER_PREFIX}${issueNumber} -->`;
  if (!revision && comments.some((body) => body.includes(marker))) {
    console.log(`Issue #${issueNumber} already triaged; skipping duplicate run.`);
    writeGithubOutput("should_process", "false");
    return;
  }

  // A maintainer's label or manual run is explicit approval and skips the quota.
  if (process.env.ISSUE_TRIGGER !== "approved") {
    const recent = await githubApi(
      `/repos/${repo}/issues?state=all&sort=created&direction=desc&per_page=${QUOTA_PAGE_SIZE}`,
      { token },
    );
    const quota = evaluateTriageQuota(issue, recent);
    if (!quota.allowed) {
      console.log(`Issue #${issueNumber} queued: ${quota.reason}. Add the codex-autofix label to run it now.`);
      await githubApi(`/repos/${repo}/issues/${issueNumber}/labels`, {
        method: "POST",
        body: { labels: [QUEUE_LABEL] },
        token,
      });
      await githubApi(`/repos/${repo}/issues/${issueNumber}/comments`, {
        method: "POST",
        body: {
          body: "## 🤖 已加入自动分诊队列\n\n今天的自动分诊额度已用完。这个 Issue 已排队，至少 24 小时后按顺序自动处理，无需重复提交。维护者可以添加 `codex-autofix` 标签立即处理。",
        },
        token,
      });
      writeGithubOutput("should_process", "false");
      return;
    }
  }

  fs.mkdirSync(outDir, { recursive: true });
  if (revision) fs.writeFileSync(path.join(outDir, "previous.diff"), revision.diff, "utf8");
  fs.writeFileSync(
    path.join(outDir, "issue.json"),
    JSON.stringify(
      {
        number: issue.number,
        title: issue.title || "",
        body: (issue.body || "").slice(0, 12_000),
        author,
        labels,
        createdAt: issue.created_at || "",
        ...(revision ? { revision: { sha: revision.sha, prNumber: revision.prNumber, review: revision.review } } : {}),
      },
      null,
      2,
    ),
    "utf8",
  );

  console.log(`Prepared Issue #${issue.number} by @${author}`);
  writeGithubOutput("should_process", "true");
  writeGithubOutput("issue_number", String(issue.number));
}

function loadTriageResult(resultPath) {
  const jobResult = String(process.env.CODEX_JOB_RESULT || "success").trim();
  if (jobResult !== "success") throw new Error(`Codex job result: ${jobResult}`);
  if (!fs.existsSync(resultPath)) throw new Error("Codex produced no triage result");
  try {
    return normalizeIssueTriageResult(extractJsonObject(fs.readFileSync(resultPath, "utf8")));
  } catch {
    // Parser errors quote the model output, and this message is posted publicly.
    throw new Error("Codex triage result could not be parsed");
  }
}

// Leaves out the dedup marker so a maintainer can retry; needs-human blocks reruns until then.
async function reportTriageFailure({ repo, issueNumber, model, token, error, revision }) {
  const reason = String(error?.message || error).replace(/[`\r\n]+/g, " ").slice(0, 200);
  const server = process.env.GITHUB_SERVER_URL || "https://github.com";
  const runId = process.env.GITHUB_RUN_ID;
  await githubApi(`/repos/${repo}/issues/${issueNumber}/labels`, {
    method: "POST",
    body: { labels: ["needs-human"] },
    token,
  }).catch((err) => console.warn("[issue-gate] Adding needs-human failed:", err?.message || err));
  await githubApi(`/repos/${repo}/issues/${issueNumber}/comments`, {
    method: "POST",
    body: {
      body: [
        `## 🤖 Codex Issue 自动分诊（\`${model}\`）— ❌ 执行失败`,
        "",
        `自动分析没有完成，已转交人工处理。原因：\`${reason}\``,
        ...(runId ? ["", `[查看运行记录](${server}/${repo}/actions/runs/${runId})`] : []),
        "",
        revision
          ? `这次是按审查意见重改 PR #${revision.prNumber}，原 PR 没有变化，请维护者直接处理该 PR。`
          : "维护者如需重试：先移除 `needs-human` 标签，再重新添加 `codex-autofix` 标签。",
      ].join("\n"),
    },
    token,
  });
}

export async function runApply() {
  const token = requiredEnv("GITHUB_TOKEN");
  const repo = requiredEnv("GITHUB_REPOSITORY");
  const model = String(process.env.CODEX_MODEL || "gpt-6.3-astra").trim();
  const issueContextDir = String(process.env.ISSUE_CONTEXT_DIR || "codex-issue-input").trim();
  const codexOutDir = String(process.env.CODEX_ISSUE_OUT_DIR || "/tmp/codex-issue-out").trim();
  const prContextDir = String(process.env.PR_CONTEXT_DIR || "codex-pr-input").trim();

  const issue = JSON.parse(fs.readFileSync(path.join(issueContextDir, "issue.json"), "utf8"));
  const issueNumber = Number(issue.number);
  const marker = `${ISSUE_MARKER_PREFIX}${issueNumber} -->`;

  const resultPath = path.join(codexOutDir, "result.json");
  const patchPath = path.join(codexOutDir, "fix.patch");

  let triage;
  try {
    triage = loadTriageResult(resultPath);
  } catch (error) {
    writeGithubOutput("created_pr", "false");
    await reportTriageFailure({ repo, issueNumber, model, token, error, revision: issue.revision });
    return;
  }
  // A revision that produces no fix must not close the issue while its PR is open.
  if (issue.revision && triage.category !== "fixed_with_pr") triage.category = "needs_human";
  const patchText = fs.existsSync(patchPath) ? fs.readFileSync(patchPath, "utf8") : "";

  // Case 1: Codex proposed a concrete code/doc fix patch
  if (triage.category === "fixed_with_pr" && patchText.trim()) {
    const filesFromDiff = buildFilesListFromDiff(patchText);
    const policy = evaluatePrPolicy({
      pr: { state: "open", draft: false, labels: [] },
      files: filesFromDiff,
      diff: patchText,
    });

    if (!policy.passed) {
      const blockedBody = [
        marker,
        `## 🤖 Codex Issue 自动分诊（\`${model}\`）`,
        "",
        triage.reply_markdown,
        "",
        "### 🛑 自动修复补丁触发安全红线，已中止自动开 PR（转交人工处理）",
        ...policy.violations.map((v) => `- ${v}`),
      ].join("\n");
      await githubApi(`/repos/${repo}/issues/${issueNumber}/comments`, {
        method: "POST",
        body: { body: blockedBody },
        token,
      });
      await githubApi(`/repos/${repo}/issues/${issueNumber}/labels`, {
        method: "POST",
        body: { labels: ["needs-human"] },
        token,
      }).catch(() => undefined);
      writeGithubOutput("created_pr", "false");
      return;
    }

    const branchName = `codex/issue-${issueNumber}`;
    try {
      // The push below replaces the branch, so stop if anyone pushed after the review.
      if (issue.revision && execCmd("git", ["rev-parse", `origin/${branchName}`]).trim() !== issue.revision.sha) {
        throw new Error("The autofix branch changed after the review");
      }
      execCmd("git", ["checkout", "-B", branchName]);
      execCmd("git", ["apply", "--index", patchPath]);

      // Independent post-apply verification before pushing anything!
      const mjsFiles = fs.readdirSync(".").filter((f) => f.endsWith(".mjs"));
      const testFiles = fs.existsSync("test")
        ? fs.readdirSync("test").filter((f) => f.endsWith(".mjs")).map((f) => path.join("test", f))
        : [];
      for (const f of [...mjsFiles, ...testFiles]) {
        execCmd("node", ["--check", f]);
      }
      execCmd("npm", ["test"]);
      execCmd("npm", ["pack", "--dry-run"]);

      const prTitle = ensureConventionalPrTitle(triage.pr_title || issue.title, issueNumber);
      execCmd("git", ["config", "user.name", "github-actions[bot]"]);
      execCmd("git", ["config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"]);
      execCmd("git", ["commit", "-m", prTitle]);

      const headSha = execCmd("git", ["rev-parse", "HEAD"]).trim();
      const baseSha = execCmd("git", ["rev-parse", "origin/main"]).trim();
      const basicAuth = Buffer.from(`x-access-token:${token}`).toString("base64");
      execCmd("git", [
        "-c",
        `http.https://github.com/.extraheader=AUTHORIZATION: basic ${basicAuth}`,
        "push",
        "--force-with-lease",
        "origin",
        `HEAD:refs/heads/${branchName}`,
      ]);

      // Reuse existing open PR for this branch if any, else create a new PR
      const existingPrs = await githubApi(
        `/repos/${repo}/pulls?state=open&head=${encodeURIComponent(`${repo.split("/")[0]}:${branchName}`)}`,
        { token },
      );
      const prBody = [
        `Closes #${issueNumber}`,
        "",
        "## 自动修复说明",
        triage.pr_summary || triage.reply_markdown,
        "",
        "## 验证",
        "- ✅ 确定性安全红线通过",
        "- ✅ `node --check *.mjs test/*.mjs` 语法检查通过",
        "- ✅ `npm test` 全部通过",
        "- ✅ `npm pack --dry-run` 包体检查通过",
        "",
        `> 由 Codex Issue 自动化流水线（\`${model}\`）生成，即将进入独立只读二次审核；CI 和审核都通过后，按仓库设置自动或人工合并。`,
      ].join("\n");

      let pr;
      if (Array.isArray(existingPrs) && existingPrs.length > 0) {
        pr = existingPrs[0];
        await githubApi(`/repos/${repo}/pulls/${pr.number}`, {
          method: "PATCH",
          body: { title: prTitle, body: prBody },
          token,
        });
      } else {
        pr = await githubApi(`/repos/${repo}/pulls`, {
          method: "POST",
          body: {
            title: prTitle,
            head: branchName,
            base: "main",
            body: prBody,
          },
          token,
        });
      }

      // Prepare PR context artifact for Job 4 (independent read-only Codex review)
      const prFiles = await githubApi(`/repos/${repo}/pulls/${pr.number}/files?per_page=100`, { token });
      const prDiff = await githubApi(`/repos/${repo}/pulls/${pr.number}`, {
        accept: "application/vnd.github.v3.diff",
        token,
      });
      const prPolicy = evaluatePrPolicy({ pr, files: prFiles, diff: prDiff });

      fs.mkdirSync(prContextDir, { recursive: true });
      fs.writeFileSync(path.join(prContextDir, "pr.diff"), prDiff, "utf8");
      fs.writeFileSync(
        path.join(prContextDir, "pr-meta.json"),
        JSON.stringify(
          {
            number: pr.number,
            title: prTitle,
            body: prBody,
            author: "github-actions[bot]",
            baseRef: "main",
            baseSha,
            headSha,
            draft: false,
            files: prFiles.map((f) => ({
              filename: f.filename,
              status: f.status,
              additions: f.additions,
              deletions: f.deletions,
            })),
            policy: prPolicy,
          },
          null,
          2,
        ),
        "utf8",
      );

      await githubApi(`/repos/${repo}/issues/${issueNumber}/comments`, {
        method: "POST",
        body: {
          body: [
            marker,
            `## 🤖 Codex 已${issue.revision ? "按审查意见更新" : "生成"}自动修复 PR #${pr.number} (\`${model}\`)`,
            "",
            triage.reply_markdown,
            "",
            `已自动通过本地语法/单测/安全红线并创建 PR #${pr.number}，正在进入独立只读二次审核；CI 和审核都通过后，按仓库设置自动或人工合并。`,
          ].join("\n"),
        },
        token,
      });

      writeGithubOutput("created_pr", "true");
      writeGithubOutput("pr_number", String(pr.number));
      writeGithubOutput("head_sha", headSha);
      return;
    } catch (err) {
      const basicAuth = Buffer.from(`x-access-token:${token}`).toString("base64");
      const rawErrMsg = err instanceof Error ? err.message : String(err);
      const errMsg = rawErrMsg.replaceAll(token, "***").replaceAll(basicAuth, "***");
      await githubApi(`/repos/${repo}/issues/${issueNumber}/comments`, {
        method: "POST",
        body: {
          body: [
            marker,
            `## 🤖 Codex Issue 自动分诊（\`${model}\`）`,
            "",
            triage.reply_markdown,
            "",
            `⚠️ 自动验证/创建 PR 时遇到异常，已转交人工处理：\`${errMsg.slice(0, 300)}\``,
          ].join("\n"),
        },
        token,
      });
      await githubApi(`/repos/${repo}/issues/${issueNumber}/labels`, {
        method: "POST",
        body: { labels: ["needs-human"] },
        token,
      }).catch(() => undefined);
      writeGithubOutput("created_pr", "false");
      return;
    }
  }

  // Case 2: already_fixed / invalid_or_question / needs_human (reply only)
  const badgeMap = {
    already_fixed: "✅ 已在最新版本修复",
    invalid_or_question: "💬 问题核查与解答",
    needs_human: "👀 需要维护者人工评估",
    fixed_with_pr: "👀 未产生代码变更，转交人工处理",
  };
  const commentBody = [
    marker,
    `## 🤖 Codex Issue 自动分诊（\`${model}\`）— ${badgeMap[triage.category] || triage.category}`,
    "",
    triage.reply_markdown,
  ].join("\n");

  await githubApi(`/repos/${repo}/issues/${issueNumber}/comments`, {
    method: "POST",
    body: { body: commentBody },
    token,
  });

  if (triage.category === "already_fixed" && triage.should_close_issue) {
    await githubApi(`/repos/${repo}/issues/${issueNumber}`, {
      method: "PATCH",
      body: { state: "closed", state_reason: "completed" },
      token,
    }).catch(() => undefined);
  } else if (triage.category === "needs_human" || triage.category === "fixed_with_pr") {
    await githubApi(`/repos/${repo}/issues/${issueNumber}/labels`, {
      method: "POST",
      body: { labels: ["needs-human"] },
      token,
    }).catch(() => undefined);
  }

  writeGithubOutput("created_pr", "false");
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const mode = process.argv[2];
  const runner = { prepare: runPrepare, apply: runApply, drain: runDrain }[mode];
  if (!runner) {
    console.error("Usage: node .github/scripts/issue-gate.mjs <prepare|apply|drain>");
    process.exit(1);
  }
  runner().catch((err) => {
    console.error(`[issue-gate:${mode}] Fatal error:`, err?.message || err);
    writeGithubOutput("should_process", "false");
    writeGithubOutput("created_pr", "false");
    process.exit(1);
  });
}
