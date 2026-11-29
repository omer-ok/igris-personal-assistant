import assert from "node:assert/strict";
import test from "node:test";
import { emailHasLabels, isEmailWorkspaceResult, visibleEmails, type EmailWorkspaceResult } from "../lib/email.ts";

const message = (index: number) => ({
  message_id: `message_${index}`,
  thread_id: `thread_${index}`,
  sender: `Sender ${index} <sender${index}@example.test>`,
  subject: `Subject ${index}`,
  recipients: null,
  date: null,
  snippet: null,
  body_text: null,
  body_truncated: false,
  labels: null,
  attachments: null,
});

test("accepts five verified message projections without inventing unavailable fields", () => {
  const result = { messages: Array.from({ length: 5 }, (_, index) => message(index)), has_more: false };
  assert.equal(isEmailWorkspaceResult(result), true);
  assert.equal(result.messages.length, 5);
  assert.equal(result.messages[0].body_text, null);
  assert.equal(result.messages[0].date, null);
  assert.equal(emailHasLabels(result), false);
});

test("rejects malformed, duplicate, unbounded and unexpected message data", () => {
  assert.equal(isEmailWorkspaceResult({ messages: [message(1), message(1)], has_more: false }), false);
  assert.equal(isEmailWorkspaceResult({ messages: [{ ...message(1), message_id: "../bad" }], has_more: false }), false);
  assert.equal(isEmailWorkspaceResult({ messages: [{ ...message(1), body_text: "x".repeat(16_385) }], has_more: false }), false);
  assert.equal(isEmailWorkspaceResult({ messages: [{ ...message(1), access_token: "forbidden" }], has_more: false }), false);
  assert.equal(isEmailWorkspaceResult({ messages: Array.from({ length: 51 }, (_, index) => message(index)), has_more: true }), false);
  assert.equal(isEmailWorkspaceResult({ messages: [message(1)], has_more: "yes" }), false);
});

test("distinguishes unavailable, empty and returned email content", () => {
  const result = {
    messages: [{ ...message(1), body_text: "", attachments: [], labels: [], date: "" }], has_more: false,
  };
  assert.equal(isEmailWorkspaceResult(result), true);
  assert.equal(result.messages[0].body_text, "");
  assert.deepEqual(result.messages[0].attachments, []);
  assert.equal(emailHasLabels(result), true);
});

test("filters only returned messages by provided labels and search text", () => {
  const result: EmailWorkspaceResult = { messages: [
    { ...message(1), labels: ["INBOX", "UNREAD"] },
    { ...message(2), labels: ["INBOX", "IMPORTANT"] },
    { ...message(3), labels: ["SENT"] },
  ], has_more: true };
  assert.deepEqual(visibleEmails(result, "unread", "").map((item) => item.message_id), ["message_1"]);
  assert.deepEqual(visibleEmails(result, "inbox", "SUBJECT 2").map((item) => item.message_id), ["message_2"]);
  assert.deepEqual(visibleEmails(result, "sent", "sender3@").map((item) => item.message_id), ["message_3"]);
  assert.deepEqual(visibleEmails(result, "drafts", ""), []);
});

test("validates attachment metadata without accepting provider tokens", () => {
  const result = { messages: [{ ...message(1), attachments: [{ filename: "document.pdf", mime_type: "application/pdf", size_bytes: 42 }] }], has_more: false };
  assert.equal(isEmailWorkspaceResult(result), true);
  assert.equal(isEmailWorkspaceResult({ messages: [{ ...message(1), attachments: [{ filename: "a", mime_type: "text/plain", size_bytes: -1 }] }], has_more: false }), false);
});

test("accepts long Gmail attachment IDs and reports bounded partial retrieval", () => {
  const attachment = { attachment_id: "a".repeat(404), filename: "fixture.pdf", mime_type: "application/pdf", size_bytes: 10 };
  const result = { messages: [{ ...message(1), attachments: [attachment] }], has_more: false,
    failures: [{ message_id: "message_2", code: "GMAIL_MALFORMED_RESPONSE" }] };
  assert.equal(isEmailWorkspaceResult(result), true);
  assert.equal(isEmailWorkspaceResult({ ...result, failures: [{ message_id: "message_2", code: "raw private provider details" }] }), false);
  assert.equal(isEmailWorkspaceResult({ ...result, messages: [{ ...message(1), attachments: [{ ...attachment, attachment_id: "a".repeat(4097) }] }] }), false);
});
