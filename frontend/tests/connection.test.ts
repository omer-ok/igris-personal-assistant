import assert from "node:assert/strict";
import test from "node:test";

import { healthRetryDelay, isLocalAuthenticationFailure } from "../lib/connection.ts";

test("connection retries back off and remain capped", () => {
  assert.deepEqual([0, 1, 2, 3, 4, 5, 20].map(healthRetryDelay), [1000, 2000, 4000, 8000, 16000, 30000, 30000]);
});

test("only fixed local credential errors are classified as authentication failures", () => {
  assert.equal(isLocalAuthenticationFailure({ code: "LOCAL_TOKEN_MISMATCH" }), true);
  assert.equal(isLocalAuthenticationFailure({ code: "LOCAL_CHAT_UNCONFIGURED" }), true);
  assert.equal(isLocalAuthenticationFailure({ code: "BACKEND_UNAVAILABLE" }), false);
  assert.equal(isLocalAuthenticationFailure(null), false);
});
