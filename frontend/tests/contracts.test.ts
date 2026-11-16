import assert from "node:assert/strict";
import test from "node:test";
import { isChatRequest, isChatResponse, isHealthResponse } from "../lib/contracts.ts";

test("validates the health response rather than accepting arbitrary JSON", () => {
  assert.equal(isHealthResponse({ status: "ok" }), true);
  assert.equal(isHealthResponse({ status: "broken" }), false);
  assert.equal(isHealthResponse(null), false);
});

test("rejects malformed, oversized and empty chat requests", () => {
  assert.equal(isChatRequest({ message: "Hello" }), true);
  assert.equal(isChatRequest({ message: "   " }), false);
  assert.equal(isChatRequest({ message: "x".repeat(4001) }), false);
  assert.equal(isChatRequest({ message: "hello", extra: true }), false);
  assert.equal(isChatRequest({ message: 123 }), false);
});

test("rejects an invalid or misleading chat response", () => {
  assert.equal(isChatResponse({ status: "unavailable", message: "The assistant is not available yet." }), true);
  assert.equal(isChatResponse({ status: "complete", message: "Done" }), false);
  assert.equal(isChatResponse({ status: "unavailable", message: "" }), false);
});
