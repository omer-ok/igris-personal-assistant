import assert from "node:assert/strict";
import test from "node:test";

import { chatFailureNotice } from "../lib/chat-errors.ts";

test("maps only fixed BFF chat failures to browser notices", () => {
  assert.match(chatFailureNotice({ code: "LOCAL_TOKEN_MISMATCH" }), /different credentials/);
  assert.match(chatFailureNotice({ code: "LOCAL_CHAT_UNCONFIGURED" }), /not configured/);
  assert.match(chatFailureNotice({ code: "BACKEND_UNAVAILABLE" }), /Could not reach/);
  assert.match(chatFailureNotice({ code: "private upstream error" }), /Could not reach/);
  assert.match(chatFailureNotice({ error: "private upstream error" }), /Could not reach/);
});
