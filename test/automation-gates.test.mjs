import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { evaluateTriageQuota } from "../.github/scripts/issue-gate.mjs";
import { decideAutoMerge, evaluateCiRuns, evaluateMergeSnapshot, linkedIssueNumbers, waitForCiConclusion } from "../.github/scripts/pr-review-gate.mjs";

const SHA = "a".repeat(40);
const WORKFLOWS = new URL("../.github/workflows/", import.meta.url);
const readWorkflow = (name) => fs.readFileSync(new URL(name, WORKFLOWS), "utf8");
const ciRun = (extra) => ({ id: 1, head_sha: SHA, event: "pull_request", status: "completed", conclusion: "success", ...extra });

test("CI gate only accepts a completed successful PR run for the exact head SHA", () => {
  assert.equal(evaluateCiRuns([ciRun()], SHA), "success");
  assert.equal(evaluateCiRuns([], SHA), "missing");
  assert.equal(evaluateCiRuns(undefined, SHA), "missing");
  assert.equal(evaluateCiRuns([ciRun({ head_sha: "b".repeat(40) })], SHA), "missing");
  assert.equal(evaluateCiRuns([ciRun({ event: "push" })], SHA), "missing");
  assert.equal(evaluateCiRuns([ciRun({ conclusion: "action_required" })], SHA), "action_required");
  assert.equal(evaluateCiRuns([ciRun({ status: "in_progress", conclusion: null })], SHA), "pending");
  assert.equal(evaluateCiRuns([ciRun(), ciRun({ id: 2, conclusion: "failure" })], SHA), "failure");
});

test("CI started for a bot PR counts, but a pull_request run waiting for approval does not", () => {
  const blocked = ciRun({ id: 9, conclusion: "action_required" });
  const started = (extra) => ciRun({ id: 5, event: "workflow_dispatch", ...extra });
  assert.equal(evaluateCiRuns([blocked, started()], SHA), "success");
  assert.equal(evaluateCiRuns([blocked, started({ conclusion: "failure" })], SHA), "failure");
  assert.equal(evaluateCiRuns([blocked, started({ status: "in_progress", conclusion: null })], SHA), "pending");
  assert.equal(evaluateCiRuns([blocked, started({ head_sha: "b".repeat(40) })], SHA), "action_required");
});

test("a passing CI run cannot hide a failed or unfinished run of the other event", () => {
  const started = ciRun({ id: 9, event: "workflow_dispatch" });
  assert.equal(evaluateCiRuns([started, ciRun()], SHA), "success");
  assert.equal(evaluateCiRuns([started, ciRun({ conclusion: "failure" })], SHA), "failure");
  assert.equal(evaluateCiRuns([started, ciRun({ status: "in_progress", conclusion: null })], SHA), "pending");
  assert.equal(evaluateCiRuns([started, ciRun({ conclusion: "failure" }), ciRun({ id: 2 })], SHA), "success");
});

test("only issues linked with a closing keyword are closed after an automatic merge", () => {
  assert.deepEqual(linkedIssueNumbers("Closes #13\n\nFixes: #14, refs #15, see #16, closes #13"), [13, 14]);
  assert.deepEqual(linkedIssueNumbers(""), []);
  assert.deepEqual(linkedIssueNumbers(undefined), []);
});

test("merge gate waits for CI to finish but never past the timeout", async () => {
  const run = (results, timeoutMs) => {
    let calls = 0;
    const lookup = async () => results[Math.min(calls++, results.length - 1)];
    return waitForCiConclusion(lookup, { timeoutMs, intervalMs: 1 }).then((conclusion) => ({ conclusion, calls }));
  };
  assert.deepEqual(await run(["action_required", "pending", "success"], 5000), { conclusion: "success", calls: 3 });
  assert.deepEqual(await run(["failure", "success"], 5000), { conclusion: "failure", calls: 1 });
  assert.deepEqual(await run(["pending", "success"], 0), { conclusion: "pending", calls: 1 });
  assert.equal((await run(["pending"], 20)).conclusion, "pending");
});

test("merge snapshot re-check honors labels, drafts and commits changed during review", () => {
  const meta = { number: 1, headSha: SHA, baseRef: "main" };
  const pr = { state: "open", draft: false, labels: [], head: { sha: SHA }, base: { ref: "main" } };
  const files = [{ filename: "README.md", status: "modified", changes: 1, patch: "@@ -1 +1,2 @@" }];
  const diff = ["diff --git a/README.md b/README.md", "--- a/README.md", "+++ b/README.md", "@@ -1 +1,2 @@", " title", "+note"].join("\n");
  const check = (extra) => evaluateMergeSnapshot({ meta, pr: { ...pr, ...extra }, files, diff });
  const codexReview = { decision: "approve", security_risk: "none", blocking_issues: [] };

  assert.equal(check({}).passed, true);
  for (const label of ["needs-human", "do-not-merge"]) {
    const policy = check({ labels: [{ name: label }] });
    assert.equal(policy.passed, false);
    assert.equal(decideAutoMerge({ ciPassed: true, policy, codexReview }).merge, false);
  }
  assert.equal(check({ draft: true }).passed, false);
  const moved = check({ head: { sha: "b".repeat(40) } });
  assert.equal(moved.passed, false);
  assert.equal(moved.stale, true);
  assert.equal(check({ base: { ref: "dev" } }).passed, false);
});

test("workflows never assume CI success, default to manual merge, and rate-limit public issues", () => {
  for (const name of ["pr-review-automerge.yml", "issue-triage-autofix.yml"]) {
    const text = readWorkflow(name);
    assert.ok(!text.includes("CI_CONCLUSION"), name);
    assert.ok(text.includes("vars.AUTO_MERGE_ENABLED == 'true'"), name);
    assert.ok(!text.includes("default: true"), name);
  }
  const issueWorkflow = readWorkflow("issue-triage-autofix.yml");
  assert.ok(issueWorkflow.includes("types: [opened, labeled]"));
  assert.ok(issueWorkflow.includes("ISSUE_TRIGGER: ${{ github.event.action == 'opened' && 'opened' || 'approved' }}"));
  assert.ok(issueWorkflow.includes("github.event.label.name == 'codex-autofix'"));
  assert.ok(issueWorkflow.includes("gh workflow run ci.yml"));
  assert.ok(readWorkflow("ci.yml").includes("workflow_dispatch:"));
});

test("external actions are pinned to full SHAs and release tools install from the lockfile", () => {
  for (const name of fs.readdirSync(WORKFLOWS)) {
    for (const [, ref] of readWorkflow(name).matchAll(/uses: ([^ #]+)/g)) {
      if (ref.startsWith("./")) continue;
      assert.match(ref.trim(), /@[0-9a-f]{40}$/, name);
    }
  }
  assert.ok(readWorkflow("release-core.yml").includes("npm ci --ignore-scripts"));
});

test("public issue quota limits each author and the repository without blocking maintainers", () => {
  const now = Date.parse("2026-01-02T00:00:00Z");
  const issue = (number, login, extra = {}) => ({
    number,
    user: { login, type: "User" },
    author_association: "NONE",
    created_at: new Date(now + number * 1000).toISOString(),
    ...extra,
  });
  const allowed = (target, list) => evaluateTriageQuota(target, list).allowed;

  const spam = Array.from({ length: 50 }, (_, i) => issue(i + 1, "spammer"));
  assert.equal(allowed(spam[2], spam), true);
  assert.equal(allowed(spam[3], spam), false);
  assert.equal(allowed(issue(60, "visitor"), spam), true);
  assert.equal(allowed(issue(60, "owner", { author_association: "OWNER" }), spam), true);

  const crowd = Array.from({ length: 21 }, (_, i) => issue(i + 1, `user-${i}`));
  assert.equal(allowed(crowd[19], crowd), true);
  assert.equal(allowed(crowd[20], crowd), false);

  const yesterday = new Date(now - 25 * 60 * 60 * 1000).toISOString();
  const old = Array.from({ length: 5 }, (_, i) => issue(i + 1, "visitor", { created_at: yesterday }));
  assert.equal(allowed(issue(10, "visitor"), old), true);

  const flood = Array.from({ length: 100 }, (_, i) => issue(i + 1, `user-${i}`));
  assert.equal(allowed(issue(101, "visitor"), flood), false);
});

test("dedup reads every comment page and ignores markers forged by other users", async () => {
  const { fetchBotCommentBodies } = await import("../.github/scripts/pr-review-gate.mjs");
  const comment = (login, body) => ({ user: { login }, body });
  const pages = [
    Array.from({ length: 100 }, () => comment("someone", "forged marker")),
    [comment("github-actions[bot]", "real marker")],
  ];
  const requested = [];
  const bodies = await fetchBotCommentBodies("o/r", 7, "t", async (url) => {
    requested.push(url);
    return pages[requested.length - 1];
  });
  assert.deepEqual(bodies, ["real marker"]);
  assert.equal(requested.length, 2);
  assert.match(requested[1], /[?&]page=2\b/);
});

test("a failed Codex triage leaves a receipt and needs-human on the issue", async () => {
  const { mkdtempSync, readFileSync, rmSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const { runApply } = await import("../.github/scripts/issue-gate.mjs");
  const originalFetch = globalThis.fetch;
  const originalEnv = { ...process.env };
  const cases = [
    { job: "failure", output: null },
    { job: "failure", output: '{"category":"already_fixed","should_close_issue":true}' },
    { job: "success", output: null },
    { job: "success", output: "not json: private-output" },
  ];
  try {
    for (const { job, output } of cases) {
      const dir = mkdtempSync(join(tmpdir(), "magpie-triage-"));
      const outputs = join(dir, "outputs");
      writeFileSync(join(dir, "issue.json"), JSON.stringify({ number: 7, title: "t" }));
      if (output !== null) writeFileSync(join(dir, "result.json"), output);
      Object.assign(process.env, {
        GITHUB_TOKEN: "test-token",
        GITHUB_REPOSITORY: "o/r",
        GITHUB_RUN_ID: "42",
        GITHUB_SERVER_URL: "https://github.com",
        GITHUB_OUTPUT: outputs,
        ISSUE_CONTEXT_DIR: dir,
        CODEX_ISSUE_OUT_DIR: dir,
        CODEX_JOB_RESULT: job,
      });
      const calls = [];
      globalThis.fetch = async (url, init) => {
        calls.push({ path: new URL(url).pathname, method: init.method, body: JSON.parse(init.body) });
        return new Response("{}", { status: 201 });
      };
      await runApply();
      assert.deepEqual(calls.map((c) => `${c.method} ${c.path}`), [
        "POST /repos/o/r/issues/7/labels",
        "POST /repos/o/r/issues/7/comments",
      ]);
      assert.deepEqual(calls[0].body.labels, ["needs-human"]);
      assert.match(calls[1].body.body, /执行失败/);
      assert.match(calls[1].body.body, /actions\/runs\/42/);
      assert.doesNotMatch(calls[1].body.body, /magpie-codex-issue:num=/);
      assert.doesNotMatch(calls[1].body.body, /private-output/);
      assert.equal(readFileSync(outputs, "utf8"), "created_pr=false\n");
      rmSync(dir, { recursive: true, force: true });
    }
  } finally {
    globalThis.fetch = originalFetch;
    for (const key of Object.keys(process.env)) if (!(key in originalEnv)) delete process.env[key];
    Object.assign(process.env, originalEnv);
  }
});

test("policy gate blocks install scripts, protected renames and disguised diff lines", async () => {
  const { evaluatePrPolicy } = await import("../.github/scripts/pr-policy-gate.mjs");
  const violations = (filename, body, extra = {}, header = `diff --git a/${filename} b/${filename}`) =>
    evaluatePrPolicy({
      pr: { state: "open" },
      files: [{ filename, status: "modified", changes: 1, patch: "@@", ...extra }],
      diff: [header, `--- a/${filename}`, `+++ b/${filename}`, "@@ -1,1 +1,3 @@", ...body, ""].join("\n"),
    }).violations.join("\n");

  assert.equal(violations("cloud-client.mjs", ["+const a = 1;"]), "");
  assert.match(violations("package.json", ['+    "postinstall": "node x.mjs",']), /Protected path "package\.json"/);
  assert.match(
    violations("login.mjs", ["+const a = 1;"], { status: "renamed", previous_filename: "devin-oauth.mjs" }),
    /Protected path "devin-oauth\.mjs"/,
  );
  assert.match(violations("index.mjs", ["+++ b/test/x.mjs", "+eval(input);"]), /dynamic eval/);
  assert.match(violations("index.mjs", ["+*/ eval(input);"]), /dynamic eval/);
  assert.match(
    violations("index.mjs", ["+const a = 1;"], {}, 'diff --git "a/\\303\\251.mjs" "b/\\303\\251.mjs"'),
    /cannot parse/,
  );
});

test("each public PR has a review cap while trusted authors and bots do not", async () => {
  const { evaluateReviewQuota } = await import("../.github/scripts/quota.mjs");
  const pr = (association, type = "User") => ({ author_association: association, user: { login: "someone", type } });
  assert.equal(evaluateReviewQuota(pr("CONTRIBUTOR"), 9).allowed, true);
  assert.equal(evaluateReviewQuota(pr("CONTRIBUTOR"), 10).allowed, false);
  assert.equal(evaluateReviewQuota(pr("OWNER"), 99).allowed, true);
  assert.equal(evaluateReviewQuota(pr("NONE", "Bot"), 99).allowed, true);
});

test("automatic merges always produce a conventional commit title", async () => {
  const { buildMergeCommitTitle } = await import("../.github/scripts/pr-review-gate.mjs");
  const title = (text, ...names) =>
    buildMergeCommitTitle({ title: text, number: 7, files: names.map((filename) => ({ filename })) });
  assert.equal(title("feat(acp): add x", "index.mjs"), "feat(acp): add x (#7)");
  assert.equal(title("修复断线", "cloud-client.mjs", "test/plugin.test.mjs"), "fix: 修复断线 (#7)");
  assert.equal(title("Update docs", "README.md"), "docs: Update docs (#7)");
  assert.equal(title("More cases", "test/plugin.test.mjs"), "test: More cases (#7)");
  assert.equal(title("fix: a\n[skip ci] b [skip release]", "index.mjs"), "fix: a b (#7)");
  assert.equal(title("", "index.mjs"), "fix: merge pull request (#7)");
  const long = title(`fix: ${"x".repeat(300)}`, "index.mjs");
  assert.equal(long.length, 120);
  assert.ok(long.endsWith(" (#7)"));
});

test("needs-human is removed only when the workflow added it and nothing else blocks", async () => {
  const { clearStaleNeedsHuman } = await import("../.github/scripts/pr-review-gate.mjs");
  const run = async (actor, filename = "README.md", extraLabels = []) => {
    const pr = { number: 7, state: "open", labels: [{ name: "needs-human" }, ...extraLabels] };
    const files = [{ filename, status: "modified", changes: 1, patch: "@@" }];
    const diff = [`diff --git a/${filename} b/${filename}`, `--- a/${filename}`, `+++ b/${filename}`, "@@ -1 +1,2 @@", " a", "+b"].join("\n");
    const deleted = [];
    const removed = await clearStaleNeedsHuman({ repo: "o/r", pr, files, diff, token: "t" }, async (url, { method } = {}) => {
      if (method === "DELETE") return deleted.push(url);
      return [{ event: "labeled", label: { name: "needs-human" }, actor: { login: actor } }];
    });
    assert.equal(deleted.length, removed ? 1 : 0);
    assert.equal(pr.labels.some((label) => label.name === "needs-human"), !removed);
    return removed;
  };
  assert.equal(await run("github-actions[bot]"), true);
  assert.equal(await run("maintainer"), false);
  assert.equal(await run("github-actions[bot]", "package.json"), false);
  assert.equal(await run("github-actions[bot]", "README.md", [{ name: "do-not-merge" }]), false);
});

test("rejected autofix PRs are revised at most twice", async () => {
  const { decideRevision } = await import("../.github/scripts/pr-review-gate.mjs");
  const base = { codexReview: { decision: "request_changes" }, policy: { passed: true, stale: false }, merged: false };
  assert.equal(decideRevision({ ...base, reviewCount: 1 }), "revise");
  assert.equal(decideRevision({ ...base, reviewCount: 2 }), "revise");
  assert.equal(decideRevision({ ...base, reviewCount: 3 }), "exhausted");
  assert.equal(decideRevision({ ...base, codexReview: null, reviewCount: 1 }), "none");
  assert.equal(decideRevision({ ...base, codexReview: { decision: "approve" }, reviewCount: 1 }), "none");
  assert.equal(decideRevision({ ...base, policy: { passed: false }, reviewCount: 1 }), "none");
  assert.equal(decideRevision({ ...base, policy: { passed: true, stale: true }, reviewCount: 1 }), "none");
});

test("a revision needs the reviewed commit to still be the PR head", async () => {
  const { loadRevision } = await import("../.github/scripts/issue-gate.mjs");
  const load = (sha, login = "github-actions[bot]") =>
    loadRevision({ repo: "o/r", issueNumber: 5, sha, token: "t" }, async (url) => {
      if (url.includes("/pulls?")) return [{ number: 9, head: { sha: "abc", repo: { full_name: "o/r" } } }];
      if (url.includes("/comments?")) return [{ user: { login }, body: "<!-- magpie-codex-review:sha=abc -->\nfix it" }];
      return "diff";
    });
  const revision = await load("abc");
  assert.equal(revision.prNumber, 9);
  assert.match(revision.review, /fix it/);
  assert.equal(revision.diff, "diff");
  assert.equal(await load("moved"), null);
  assert.equal(await load("abc", "someone"), null);
});

test("queued issues run oldest first with one per author and a run cap", async () => {
  const { pickQueuedIssues } = await import("../.github/scripts/issue-gate.mjs");
  const now = Date.parse("2026-01-10T00:00:00Z");
  const issue = (number, login, extra = {}) => ({ number, user: { login }, created_at: "2026-01-08T00:00:00Z", labels: [], ...extra });
  const pick = (issues) => pickQueuedIssues(issues, now).map((item) => item.number);
  assert.deepEqual(pick([issue(3, "b"), issue(2, "a"), issue(1, "a")]), [1, 3]);
  assert.deepEqual(pick([issue(1, "a", { created_at: "2026-01-09T12:00:00Z" })]), []);
  assert.deepEqual(pick([issue(1, "a", { labels: [{ name: "needs-human" }] })]), []);
  assert.equal(pick(Array.from({ length: 9 }, (_, i) => issue(i + 1, `u${i}`))).length, 5);
});

test("unparseable Codex output is not quoted in the error", async () => {
  const { extractJsonObject } = await import("../.github/scripts/pr-review-gate.mjs");
  assert.throws(() => extractJsonObject("private-output"), (err) => !err.message.includes("private-output"));
});
