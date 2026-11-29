import assert from "node:assert/strict";
import test from "node:test";
import { clearGmailResume, rememberGmailResume, takeGmailResume } from "../lib/gmail-resume.ts";

function store() {
  const data = new Map<string, string>();
  return { getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => { data.set(key, value); }, removeItem: (key: string) => { data.delete(key); } };
}
test("disconnect clears the pending Gmail resume marker", () => {
  const storage = store();
  rememberGmailResume(storage, "r".repeat(43), "Find emails");
  clearGmailResume(storage);
  assert.equal(takeGmailResume(storage, "?google_authorization=connected"), null);
});
test("OAuth return preserves the sender query and claims the resume marker only once", () => {
  const storage = store();
  const message = "Find the email from Nazi Omer";
  rememberGmailResume(storage, "r".repeat(43), message);
  assert.equal(takeGmailResume(storage, ""), null);
  assert.deepEqual(takeGmailResume(storage, "?google_authorization=connected"), { id: "r".repeat(43), message });
  assert.equal(takeGmailResume(storage, "?google_authorization=connected"), null);
});
test("denied and partial consent never auto-resume", () => {
  for (const status of ["denied", "partial_consent", "failed"]) {
    const storage = store();
    rememberGmailResume(storage, "r".repeat(43), "Fetch my latest five emails");
    assert.equal(takeGmailResume(storage, `?google_authorization=${status}`), null);
    assert.equal(takeGmailResume(storage, "?google_authorization=connected"), null);
  }
});
