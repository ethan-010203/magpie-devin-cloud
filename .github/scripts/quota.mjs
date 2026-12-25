const TRUSTED_ASSOCIATIONS = new Set(["OWNER", "MEMBER", "COLLABORATOR"]);
const QUOTA_WINDOW_MS = 24 * 60 * 60 * 1000;
export const QUOTA_PAGE_SIZE = 100;
const MAX_ISSUES_PER_AUTHOR = 3;
const MAX_ISSUES_PER_REPO = 20;
const MAX_REVIEWS_PER_PR = 10;

// Limits paid Codex runs triggered by the public. Ranking by issue number keeps
// the result stable when many issues are opened at the same time.
export function evaluateTriageQuota(issue, recentIssues) {
  if (TRUSTED_ASSOCIATIONS.has(issue.author_association)) return { allowed: true, reason: "trusted author" };
  const list = Array.isArray(recentIssues) ? recentIssues : [];
  const cutoff = Date.parse(issue.created_at) - QUOTA_WINDOW_MS;
  const inWindow = (item) => Date.parse(item.created_at) > cutoff;
  if (list.length >= QUOTA_PAGE_SIZE && list.every(inWindow)) {
    return { allowed: false, reason: "too many recent issues to count" };
  }

  const counts = new Map();
  for (const item of new Map([...list, issue].map((i) => [i.number, i])).values()) {
    if (item.pull_request || item.number > issue.number || !inWindow(item)) continue;
    if (item.user?.type === "Bot" || TRUSTED_ASSOCIATIONS.has(item.author_association)) continue;
    const login = String(item.user?.login || "");
    counts.set(login, (counts.get(login) || 0) + 1);
  }
  if (counts.get(String(issue.user?.login || "")) > MAX_ISSUES_PER_AUTHOR) {
    return { allowed: false, reason: `author exceeded ${MAX_ISSUES_PER_AUTHOR} issues in 24h` };
  }
  // Cap each author's share so one spammer cannot use up the whole repo quota.
  const total = [...counts.values()].reduce((sum, n) => sum + Math.min(n, MAX_ISSUES_PER_AUTHOR), 0);
  if (total > MAX_ISSUES_PER_REPO) {
    return { allowed: false, reason: `repository exceeded ${MAX_ISSUES_PER_REPO} issues in 24h` };
  }
  return { allowed: true, reason: "within quota" };
}

// Every push to a PR triggers a paid review, so public authors get a cap on both.
export function evaluateReviewQuota(pr, recentPrs, reviewCount) {
  if (pr.user?.type === "Bot" || TRUSTED_ASSOCIATIONS.has(pr.author_association)) {
    return { allowed: true, reason: "trusted author" };
  }
  if (reviewCount >= MAX_REVIEWS_PER_PR) {
    return { allowed: false, reason: `PR reached ${MAX_REVIEWS_PER_PR} reviews` };
  }
  return evaluateTriageQuota(pr, recentPrs);
}
