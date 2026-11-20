import assert from "node:assert/strict";
import test from "node:test";
import { readOAuthReturn, rememberPendingRequest } from "../lib/oauth-callback.ts";

function storage() {
  const values = new Map<string, string>();
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { values.set(key, value); },
    removeItem: (key: string) => { values.delete(key); },
  };
}

test("restores a pending request after authorization without claiming a verified grant", () => {
  const session = storage();
  assert.equal(rememberPendingRequest(session, "Check my email"), true);
  const result = readOAuthReturn("?google_authorization=connected", session);
  assert.equal(result?.pending, "Check my email");
  assert.match(result?.notice || "", /check the granted access/);
  assert.equal(readOAuthReturn("?google_authorization=connected", session)?.pending, null);
});

test("displays only fixed safe error messages and preserves the pending request on failure", () => {
  const session = storage();
  assert.equal(rememberPendingRequest(session, "Check my email"), true);
  const expired = readOAuthReturn("?google_authorization=failed&oauth_error=OAUTH_STATE_EXPIRED", session);
  assert.equal(expired?.pending, "Check my email");
  assert.match(expired?.notice || "", /expired/);
  const denied = readOAuthReturn("?google_authorization=denied&oauth_error=GOOGLE_ACCESS_DENIED", session);
  assert.match(denied?.notice || "", /denied/);
  const partial = readOAuthReturn("?google_authorization=partial_consent&oauth_error=OAUTH_SCOPE_INSUFFICIENT", session);
  assert.match(partial?.notice || "", /permissions/);
  const raw = "private-provider-response";
  const unknown = readOAuthReturn(`?google_authorization=failed&oauth_error=${raw}`, session);
  assert.ok(!unknown?.notice.includes(raw));
  assert.equal(readOAuthReturn("?google_authorization=unknown", session), null);
});

test("does not begin an OAuth navigation when session storage cannot preserve the request", () => {
  const blocked = { getItem: () => null, removeItem: () => {}, setItem: () => { throw new Error("blocked"); } };
  assert.equal(rememberPendingRequest(blocked, "Check my email"), false);
  assert.equal(rememberPendingRequest(storage(), "x".repeat(4001)), false);
  const withoutStorage = readOAuthReturn("?google_authorization=failed&oauth_error=OAUTH_SESSION_MISSING", null);
  assert.equal(withoutStorage?.pending, null);
  assert.match(withoutStorage?.notice || "", /session is missing/);
});

test("each supported OAuth failure code maps to a fixed, safe notice", () => {
  for (const code of [
    "GOOGLE_ACCESS_DENIED", "OAUTH_STATE_MISMATCH", "OAUTH_STATE_EXPIRED",
    "OAUTH_REDIRECT_MISMATCH", "OAUTH_INVALID_CLIENT", "OAUTH_INVALID_GRANT",
    "OAUTH_TOKEN_EXCHANGE_FAILED", "OAUTH_SESSION_MISSING", "OAUTH_SCOPE_INSUFFICIENT",
    "OAUTH_CALLBACK_FAILED",
  ]) {
    const result = readOAuthReturn(`?google_authorization=failed&oauth_error=${code}`, storage());
    assert.ok(result?.notice);
    assert.equal(result.notice.includes(code), false);
  }
});
