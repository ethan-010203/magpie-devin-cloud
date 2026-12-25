// Deterministic security & integrity policy gate for guarded PR auto-merge.
// Runs ONLY from the trusted `main` branch against PR metadata and unified diff
// fetched from the GitHub API — never executes untrusted PR code.

const PROTECTED_PATH_PATTERNS = [
  { re: /^package\.json$/, reason: "modifies the package manifest (install scripts, dependencies, published files)" },
  { re: /^(\.npmrc|npm-shrinkwrap\.json|binding\.gyp)$/, reason: "changes what npm installs or runs" },
  { re: /^\.github\//, reason: "modifies GitHub Actions workflows, Codex prompts, or repo templates" },
  { re: /^\.releaserc/, reason: "modifies automated release configuration" },
  { re: /^devin-oauth\.mjs$/, reason: "modifies OAuth/credential authentication flow (requires human review)" },
  { re: /^(package-lock\.json|bun\.lockb?|yarn\.lock|pnpm-lock\.yaml)$/, reason: "adds or modifies dependency lockfiles" },
];

const BLOCKED_LABELS = new Set(["do-not-merge", "needs-human", "wip", "security-hold"]);

const ALLOWED_RUNTIME_DOMAINS = new Set([
  "app.devin.ai",
  "api.devin.ai",
  "staging.devin.ai",
  "github.com",
  "claude.com",
  "linux.do",
  "localhost",
  "127.0.0.1",
]);

const MAX_AUTO_MERGE_FILES = 20;
const MAX_AUTO_MERGE_DIFF_BYTES = 120_000;

const SECRET_PATTERNS = [
  { re: /devin-session-token\$eyJ[A-Za-z0-9_.-]{20,}/, label: "hardcoded Devin session token" },
  { re: /\bsk-[A-Za-z0-9_-]{24,}\b/, label: "hardcoded API key (sk-...)" },
  { re: /\bgh[pousr]_[A-Za-z0-9]{20,}\b/, label: "hardcoded GitHub token" },
  { re: /-----BEGIN [A-Z ]*PRIVATE KEY-----/, label: "private key material" },
  { re: /\/Users\/[A-Za-z0-9._-]+\//, label: "local macOS home directory path" },
  { re: /C:\\Users\\[A-Za-z0-9._-]+\\/i, label: "local Windows home directory path" },
];

const DANGEROUS_RUNTIME_PATTERNS = [
  { re: /\beval\s*\(/, label: "dynamic eval()" },
  { re: /\bnew\s+Function\s*\(/, label: "dynamic Function constructor" },
  { re: /\bchild_process\b/, label: "child_process import/usage" },
  { re: /\b(?:exec|execSync|spawn|spawnSync|execFile|execFileSync)\s*\(/, label: "shell/process execution call" },
  { re: /JSON\.stringify\s*\(\s*process\.env\b/, label: "bulk process.env serialization" },
  { re: /(?:\.ssh\/|\.aws\/|\/etc\/passwd|find-generic-password)/i, label: "sensitive host credential path" },
  { re: /(?:^|[^a-zA-Z0-9_.$])(?:globalThis\.)?fetch\s*\(/, label: "new outbound fetch() call in runtime code", skipIf: /\basync\s+fetch\s*\(/ },
  { re: /\b(?:http|https|net|tls|dgram)\.(?:request|get|connect|createConnection)\s*\(/, label: "raw network client call" },
];

const PROTECTED_PACKAGE_JSON_KEYS = [
  "dependencies",
  "devDependencies",
  "optionalDependencies",
  "peerDependencies",
  "scripts",
  "bin",
  "main",
  "exports",
];

/**
 * Splits a unified git diff into per-file sections with added (`+`), removed (`-`),
 * and valid right-side (new file) line numbers inside hunks.
 */
export function parseUnifiedDiff(diffText = "") {
  const sections = [];
  const lines = String(diffText || "").split(/\r?\n/);
  let current = null;
  let rightLine = 0;
  let inHunk = false;

  for (const line of lines) {
    const header = line.match(/^diff --git a\/(.+?) b\/(.+)$/);
    if (header) {
      current = { oldPath: header[1], path: header[2], added: [], removed: [], rightLines: new Set() };
      sections.push(current);
      rightLine = 0;
      inHunk = false;
      continue;
    }
    if (!current) continue;
    // Inside a hunk, "+++ b/x" is an added line, not a file header.
    if (!inHunk && line.startsWith("+++ b/")) {
      current.path = line.slice(6);
      continue;
    }
    if (!inHunk && (line.startsWith("+++ ") || line.startsWith("--- "))) continue;
    const hunk = line.match(/^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/);
    if (hunk) {
      rightLine = Number(hunk[1]);
      inHunk = true;
      continue;
    }
    if (line.startsWith("+")) {
      current.added.push(line.slice(1));
      if (rightLine > 0) {
        current.rightLines.add(rightLine);
        rightLine += 1;
      }
    } else if (line.startsWith("-")) {
      current.removed.push(line.slice(1));
    } else if (rightLine > 0) {
      current.rightLines.add(rightLine);
      rightLine += 1;
    }
  }
  return sections;
}

function extractUrlHosts(line) {
  const hosts = [];
  const matches = String(line || "").matchAll(/\b(?:https?|wss?):\/\/([^/\s"'`<>)}\]]+)/gi);
  for (const m of matches) {
    const rawHost = String(m[1] || "").split("@").pop().split(":")[0].toLowerCase().replace(/[.,;:]+$/, "");
    if (rawHost && !rawHost.includes("${")) hosts.push(rawHost);
  }
  return hosts;
}

function isAllowedHost(host) {
  if (ALLOWED_RUNTIME_DOMAINS.has(host)) return true;
  if (host.endsWith(".devin.ai")) return true;
  return false;
}

/**
 * Evaluates deterministic security and integrity redlines for auto-merge eligibility.
 */
export function evaluatePrPolicy({ pr = {}, files = [], diff = "" } = {}) {
  const violations = [];
  const warnings = [];

  if (pr.state && pr.state !== "open") {
    violations.push(`PR state is "${pr.state}" (must be open).`);
  }
  if (pr.draft) {
    violations.push("PR is marked as Draft.");
  }
  const labels = (pr.labels || []).map((l) => String(typeof l === "string" ? l : l?.name || "").toLowerCase());
  for (const label of labels) {
    if (BLOCKED_LABELS.has(label)) {
      violations.push(`PR carries blocking label "${label}".`);
    }
  }

  const fileList = Array.isArray(files) ? files : [];
  if (fileList.length === 0) {
    violations.push("PR has no changed files.");
  }
  if (fileList.length > MAX_AUTO_MERGE_FILES) {
    violations.push(`PR touches ${fileList.length} files (auto-merge cap is ${MAX_AUTO_MERGE_FILES}).`);
  }
  const diffBytes = Buffer.byteLength(String(diff || ""), "utf8");
  if (diffBytes > MAX_AUTO_MERGE_DIFF_BYTES) {
    violations.push(`PR diff size is ${diffBytes} bytes (auto-merge cap is ${MAX_AUTO_MERGE_DIFF_BYTES} bytes).`);
  }

  for (const file of fileList) {
    const filename = String(file?.filename || "");
    if (!filename) continue;
    for (const name of [filename, String(file.previous_filename || "")]) {
      for (const rule of PROTECTED_PATH_PATTERNS) {
        if (rule.re.test(name)) {
          violations.push(`Protected path "${name}": ${rule.reason}.`);
        }
      }
    }
    if (file.status !== "removed" && (file.changes || 0) > 0 && typeof file.patch !== "string") {
      violations.push(`Binary or uninspectable patch on "${filename}" requires human review.`);
    }
  }

  const sections = parseUnifiedDiff(diff);
  const headerCount = String(diff || "").split(/\r?\n/).filter((line) => line.startsWith("diff --git ")).length;
  if (headerCount !== sections.length) {
    violations.push("PR contains file names the policy gate cannot parse.");
  }
  let addedTests = 0;
  let removedTests = 0;

  for (const section of sections) {
    const file = section.path;
    const isTestFile = file.startsWith("test/");
    const isRuntimeJs = !isTestFile && !file.startsWith(".github/") && /\.(?:m?js|cjs|ts)$/.test(file);

    // 1) Secrets & local path leak check across ALL files
    for (const line of section.added) {
      for (const secretRule of SECRET_PATTERNS) {
        if (secretRule.re.test(line)) {
          violations.push(`Potential secret/privacy leak in "${file}": ${secretRule.label}.`);
        }
      }
    }

    // 2) Protect package.json dependencies, scripts, and entrypoints
    if (file === "package.json") {
      const changedLines = [...section.added, ...section.removed];
      for (const key of PROTECTED_PACKAGE_JSON_KEYS) {
        const keyRe = new RegExp(`"${key}"\\s*:`);
        if (changedLines.some((l) => keyRe.test(l))) {
          violations.push(`"package.json" modifies protected field "${key}" (requires human review).`);
        }
      }
    }

    // 3) Count test additions/deletions to prevent silently deleting unit tests
    if (isTestFile) {
      for (const line of section.added) {
        if (/^\s*test\s*\(/.test(line)) addedTests += 1;
      }
      for (const line of section.removed) {
        if (/^\s*test\s*\(/.test(line)) removedTests += 1;
      }
    }

    // 4) Runtime code security checks (outbound URLs + dangerous execution primitives)
    if (isRuntimeJs) {
      for (const line of section.added) {
        const trimmed = line.trim();
        for (const host of extractUrlHosts(line)) {
          if (!isAllowedHost(host)) {
            violations.push(`Non-allowlisted external host "${host}" added in "${file}".`);
          }
        }
        if (trimmed.startsWith("//") || (trimmed.startsWith("*") && !trimmed.includes("*/"))) continue;
        for (const pat of DANGEROUS_RUNTIME_PATTERNS) {
          if (pat.skipIf && pat.skipIf.test(line)) continue;
          if (pat.re.test(line)) {
            violations.push(`Disallowed runtime primitive in "${file}": ${pat.label}.`);
          }
        }
      }
    }
  }

  if (removedTests > addedTests) {
    violations.push(`PR removes more unit tests than it adds (-${removedTests} / +${addedTests}).`);
  }

  const dedupViolations = [...new Set(violations)];
  return {
    passed: dedupViolations.length === 0,
    violations: dedupViolations,
    warnings,
    stats: {
      filesChanged: fileList.length,
      diffBytes,
      addedTests,
      removedTests,
    },
  };
}
