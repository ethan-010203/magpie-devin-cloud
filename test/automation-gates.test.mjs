import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { decideAutoMerge, evaluateCiRuns, evaluateMergeSnapshot } from "../.github/scripts/pr-review-gate.mjs";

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

test("workflows never assume CI success, default to manual merge, and gate Codex behind a label", () => {
  for (const name of ["pr-review-automerge.yml", "issue-triage-autofix.yml"]) {
    const text = readWorkflow(name);
    assert.ok(!text.includes("CI_CONCLUSION"), name);
    assert.ok(text.includes("vars.AUTO_MERGE_ENABLED == 'true'"), name);
    assert.ok(!text.includes("default: true"), name);
  }
  const issueWorkflow = readWorkflow("issue-triage-autofix.yml");
  assert.ok(issueWorkflow.includes("types: [labeled]"));
  assert.ok(issueWorkflow.includes("github.event.label.name == 'codex-autofix'"));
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
