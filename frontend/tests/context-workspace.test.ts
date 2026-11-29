import assert from "node:assert/strict";
import test from "node:test";

import { emailListConfirmation } from "../lib/context-workspace.ts";
test("email list confirmation does not include message contents", () => {
  assert.equal(emailListConfirmation(5), "I found 5 emails. Read the available content below.");
  assert.equal(emailListConfirmation(1), "I found 1 email. Read the available content below.");
});
