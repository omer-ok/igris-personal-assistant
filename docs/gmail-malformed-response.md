# Gmail malformed-response investigation — 27 November 2026

## Confirmed cause

The exact request, `igris get and email from nazi omer`, was replayed against the
connected Gmail account using the existing Keychain-restored grant. Its trusted
sender filter returned **one matching message**, with no next page. The selected
message and thread IDs matched the subsequent full response. No identifiers,
headers, subjects, bodies, attachment contents or tokens were printed or saved.

Before the fix, the response failed in:

`GmailApiClient.get_message` → `_parse_message` → `_extract_mime` →
`_required_identifier`, while processing **`payload.parts[].body.attachmentId`**.
The live attachment identifier was **404 characters**, but Igris reused the
256-character message/thread identifier limit for attachments. The API response
was valid; Igris raised `GMAIL_MALFORMED_RESPONSE` locally. OAuth, Keychain and
the Google HTTP request were not the cause.

The Gmail service converts `GmailApiError` into its safe service error. The MCP
server wraps that code in `ToolError`; the MCP client preserves the closed code.
The Personal Agent registry records a failed private receipt. Previously the
batch adapter discarded all successful reads if any message failed, and the
chat projection could show only the generic Personal Agent failure summary.

Google documents attachment IDs as strings; it does not specify the 256-character
limit Igris imposed. The response-format and body handling were checked against
the official [messages resource](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages),
[messages.get](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/get),
and [MessagePartBody](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages.attachments)
contracts. `format=full` uses parsed MIME payloads; text body content may itself
be stored behind an attachment ID.

## Fix and execution path

- Attachment IDs now have a separate, strict URL-safe, **4096-character** bound
  across Gmail schemas, MIME parsing, the backend download route, frontend
  validation, and the attachment BFF. Message/thread ID constraints are unchanged.
  The download still requires the exact observed attachment capability.
- Nested MIME parsing supports plain text, HTML, alternative/mixed containers,
  missing MIME metadata, attachment-only messages, empty body data, charset
  decoding and base64url padding. Empty plain text can fall back to useful HTML.
  HTML remains sanitized and rendered in a sandbox with network access blocked.
- Inline text body parts stored externally are resolved only through IDs observed
  in that exact message. Named attachments and attachment-disposition parts are
  never automatically downloaded. Body resolution is bounded to eight external
  parts per message, with existing HTTP/byte/depth limits. Attachment metadata
  requests do not trigger body downloads.
- Genuine malformed bodies still fail. Parse diagnostics use fixed stage/field
  paths and safe error codes, not raw Pydantic exceptions or provider data.
- Batch retrieval retains successful messages alongside typed failed-message
  references. Auth, transport and rate-limit failures are not silently treated
  as message-specific parse failures. A batch with no successful reads remains
  failed. Thread reads can retain valid members while recording malformed ones.
- Partial failures are projected only through authorized receipt output. The
  chat summary and inline cards identify incomplete retrieval and link unavailable
  message references to Gmail. Failed messages never receive fabricated content
  or successful-message evidence.
- Final chat failures now report the specific safe retrieval failure. SSE HTTP
  200 means the stream opened; its terminal task status remains authoritative.
- OAuth callback/state validation, Keychain storage, pending request TTL/session
  binding, one-time resume, permissions, scope checks and receipts remain intact.

Full path remains OAuth callback → stored verified grant → one-time request
resume → trusted sender query → Gmail search → exact returned message IDs →
`messages.get(full)` → MIME parsing → typed MCP output → private capture →
authorized receipt/digest → chat projection → inline email card.

## Actual verification

| Check | Result |
| --- | --- |
| Original live sender search before fix | Reproduced the exact 404-character attachment-ID rejection |
| Original live sender search after fix | PASS: one message, matching IDs, readable body, one attachment retained |
| Live Gmail through the actual MCP client | PASS: HTTP statuses `[200, 200]`, parsed body available, schema JSON round-trip passed |
| Backend full suite | 442 passed |
| Exact OAuth callback/resume regression | Passed with the original typo-containing prompt and synthetic 404-character attachment ID; duplicate resume rejected |
| Frontend tests | 42 passed |
| Ruff lint/format, dependency checks | Passed |
| Frontend TypeScript, ESLint, production build | Passed |
| Browser chat acceptance after backend restart | Pending user confirmation; see note below |

Resumed verification on 28 November 2026: the full backend suite passed all 442
tests, the focused OAuth/MIME suites passed all 62 tests, and frontend tests
passed all 42 tests. Ruff lint and formatting, dependency consistency, frontend
TypeScript, ESLint, production build and Git whitespace checks passed again.
Backend and frontend health endpoints and the dashboard page returned HTTP 200.
Chrome still rejected JavaScript automation, so browser acceptance remains
pending a post-restart manual result.

Commands executed: `uv run --locked pytest -q`, targeted Gmail regression tests,
`uv run --locked ruff check .`, `uv run --locked ruff format --check .`,
`uv lock --check`, `uv pip check`, frontend `npm test`, `npm run typecheck`,
`npm run lint`, `npm run build`, and `git diff --check`.

Live checks used the existing server-side OAuth service and fixed Gmail API
origin. The direct MCP diagnostic used a private credential-provider harness;
it does not constitute browser session or model-workflow acceptance. No fresh
interactive Google consent was performed during this investigation.

The user's first manual retry still failed while the old backend was running.
Inspection confirmed `dev.py` starts Uvicorn without `--reload`; that process
predated the fix. Its verified launcher was stopped gracefully and both services
were restarted with the updated code. Both health checks passed. The same
browser can reuse the saved Gmail connection. Chrome repeatedly refused Apple
Events JavaScript even after the user reported enabling it, so automated browser
verification was not claimed. The post-restart manual test is tracked separately.

## Hydration warning

Neither `data-new-gr-c-s-check-loaded` nor `data-gr-ext-installed` appears in
application source. Their names are consistent with browser-extension injection
(commonly Grammarly), rather than Gmail parsing. This attribution is an inference;
extension state could not be inspected through the blocked browser automation.
Next.js explicitly lists browser extensions modifying HTML as a possible
[hydration mismatch cause](https://nextjs.org/docs/messages/react-hydration-error).
No global hydration-warning suppression or unrelated UI change was added.

## Limits and changes

Existing message/HTTP size ceilings and output truncation remain. Oversized
external body data is marked incomplete, not invented. Attachment IDs exceeding
4096 characters are rejected by an explicit application bound. OAuth and agent
architecture were not rewritten. No dependency, environment-file, Calendar,
Documents, Places, or Maps changes were made for this task.

Task files:

- `backend/app/integrations/google/gmail/client.py`, `schemas.py`
- `backend/app/personal/gmail.py`, `backend/app/email_workspace.py`
- `backend/app/agent_runtime.py`, `backend/app/main.py`
- `backend/tests/test_gmail_mime_retrieval.py` (new), `test_gmail_auth_gate.py`
- `frontend/lib/email.ts`, `frontend/components/email-results.tsx`
- `frontend/app/api/v1/email/attachment/route.ts`
- `frontend/tests/email.test.ts`, `frontend/tests/email-inline.test.ts`
- `AGENTS.md`, `README.md`, this report.

Existing dirty work was preserved. Branch `main`, existing HEAD `1c91b24`; no
commit or push. The development services were left running for acceptance testing.
