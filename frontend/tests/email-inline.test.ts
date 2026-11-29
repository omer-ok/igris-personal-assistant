import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { createElement, type ComponentType } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

// Compile the actual component for Node's test runner, which does not parse TSX.
const source = readFileSync(new URL("../components/email-results.tsx", import.meta.url), "utf8");
const compiled = ts.transpileModule(source, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022,
} }).outputText;
const exports: { EmailResults?: ComponentType<Record<string, unknown>> } = {};
new Function("require", "exports", compiled)(createRequire(import.meta.url), exports);

test("email cards render inline with complete returned content and sandboxed HTML", () => {
  const html = renderToStaticMarkup(createElement(exports.EmailResults!, {
    result: { has_more: true, messages: [{
      message_id: "message1", thread_id: "thread1", subject: "Fixture subject", sender: "Fixture sender",
      recipients: "Fixture recipient", date: "2026-11-26", snippet: "Fixture preview",
      body_text: "Full fixture content", body_html: "<p>Full fixture content</p>", body_truncated: false,
      attachments: [{ filename: "example.pdf", mime_type: "application/pdf", size_bytes: 10, attachment_id: "attachment1" }],
    }] }, onSelect() {}, onDownload() {}, onMore() {}, onThread() {},
  }));
  for (const expected of ["Fixture subject", "Fixture sender", "Fixture recipient", "Full fixture content", "example.pdf", 'sandbox=""', "default-src &#x27;none&#x27;", "Show more emails", "Read conversation thread"]) {
    assert.ok(html.includes(expected), expected);
  }
  assert.ok(!html.includes("Email workspace"));
});

test("partial retrieval is visible without rendering internal error codes", () => {
  const html = renderToStaticMarkup(createElement(exports.EmailResults!, {
    result: { messages: [], has_more: false, failures: [{ message_id: "m1", code: "GMAIL_MALFORMED_RESPONSE" }] },
    onSelect() {}, onDownload() {}, onThread() {},
  }));
  assert.ok(html.includes("could not be retrieved"));
  assert.ok(!html.includes("GMAIL_MALFORMED_RESPONSE"));
});
