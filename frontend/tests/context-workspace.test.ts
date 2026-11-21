import assert from "node:assert/strict";
import test from "node:test";

import { emailListConfirmation, workspaceForResponse } from "../lib/context-workspace.ts";
import type { ChatResponse } from "../lib/contracts.ts";
import { map } from "./fixtures/place-map.ts";

const base: ChatResponse = {
  task_id: "task-1", conversation_id: "conversation-1", status: "completed", message: "Verified.",
};

test("email list confirmation does not include message contents", () => {
  assert.equal(emailListConfirmation(5), "I found 5 emails. You can view them in your Email workspace.");
  assert.equal(emailListConfirmation(1), "I found 1 email. You can view it in your Email workspace.");
});

test("opens a contextual workspace only for completed verified result projections", () => {
  assert.equal(workspaceForResponse({ ...base, places: map, place_selection_token: "p".repeat(43) }), "places");
  assert.equal(workspaceForResponse({
    ...base,
    email: { messages: [{
      message_id: "message_1", thread_id: "thread_1", sender: null, subject: null, recipients: null,
      date: null, snippet: null, body_text: null, body_truncated: false, labels: null, attachments: null,
    }], has_more: false },
    email_selection_token: "e".repeat(43),
  }), "email");
  assert.equal(workspaceForResponse({ ...base, places: map }), null);
  assert.equal(workspaceForResponse({ ...base, status: "failed", places: map, place_selection_token: "p".repeat(43) }), null);
  assert.equal(workspaceForResponse({ ...base, status: "needs_approval", places: map, place_selection_token: "p".repeat(43) }), null);
});
