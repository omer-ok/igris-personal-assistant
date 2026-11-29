# Gmail chat remediation — 26 November 2026

Status: Gmail authentication detection and callback-bound resumption implemented and tested locally. Real-account/browser acceptance remains open. The later approved [Keychain persistence change](gmail-keychain.md) supersedes the memory-only storage decision recorded in this historical report.

## Findings

The MCP client creates fresh in-process protocol sessions; the request owns and
closes its Gmail HTTP client. The deterministic consecutive-request regression
does not reproduce a stale MCP client. This is not evidence that the reported
live second-request failure has been conclusively diagnosed.

The OAuth service already requests offline access, stores refresh tokens on the
backend, and serializes automatic refresh. Its store is process memory, so restart
loses authorization. Reauthorization previously created a separate credential
without preserving a missing refresh token. Gmail now preserves the older token
only after bounded `users/me/profile` calls with both access grants verify the
same mailbox and the older grant covers the actual new scopes. A different
account or failed identity check never inherits the old refresh token. The old
record is retained; the new access grant remains usable until expiry.

This local, single-process backend retains its existing memory store, with no
Keychain requirement, disk persistence, dependency additions, or environment
changes. A session cookie is not durable credential storage. Restart requires
reconnection and invalidates pending requests. Durable encrypted storage remains
outside this focused bugfix. Identity verification uses Google's documented
[Gmail profile API](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users/getProfile);
offline refresh behavior follows the [web-server OAuth flow](https://developers.google.com/identity/protocols/oauth2/web-server#offline).

Gmail previously converted transient OAuth errors into reconnect requests. It now
reports timeout/upstream failure without claiming consent was revoked.

## Authentication defect and fix

The runtime's early check treated a browser session cookie as enough to proceed;
it did not check the actual Gmail grant before planning. Later Connect detection
inspected specialist report metadata but could miss an authorization failure
retained only in private execution receipts. This made the response dependent on
which tool/report path the model took. There is no sender-specific authentication
policy: both sender searches and recent-email requests now pass the same trusted
preflight. The exact reported sender prompt is a regression fixture only.

Before Gmail planning, the runtime checks session, actual scopes, token expiry
and refresh through the existing OAuth service. Every Gmail service/MCP operation
also retains its per-operation check against the `me` mailbox. Mid-execution
authorization failures are recognized from private receipts even if the model
produces no usable report. Missing/revoked grants and explicit insufficient-scope
responses produce Connect Gmail; rate limits, timeouts and generic 403 errors do
not. Consequential requests still follow the existing approval boundary.

Connect stores the original Gmail request (including bounded history and selected
email capability) in a bounded backend memory table. The browser holds only an
opaque resumption identifier and the original prompt across navigation. The actual
OAuth state and session must match a successful Gmail grant before claiming the
request. Claiming is atomic and one-time; duplicate tabs, forged callback query
strings and expired entries cannot execute it. The normal chat workflow, budgets,
permissions and selection validation run again, with progress streamed over SSE.
Expired email-selection or pagination state safely requires a new search. Denied
consent preserves the prompt for review, without execution.

Automated tests reproduce missing-credential behavior and the private-receipt
failure mechanism; no live account/log reproduction is claimed.

## Implemented behavior

- Email cards belong to their chat turn. Expanding returned content is local and
  does not call the agent. HTML remains sanitized and isolated in a sandboxed,
  network-blocked iframe. Attachments use the existing authorized download route.
- Email navigation and TODO rendering are removed from the mounted dashboard.
  Existing backend planning and authorization remain intact.
- Gmail MCP operations emit observed start/completion/failure/cancellation events.
  A compact disclosure displays these in chat. Labels are fixed presentation
  strings; no sequence, duration, count, or model reasoning is manufactured.
- Search supports existing sender/recipient/date/unread/attachment filters plus
  subject, label, containing/mentioning phrases, and ISO date ranges.
- “Show more emails” resumes only the latest successful search in the authenticated
  conversation. The cursor remains server-side; a restart/expiry requires a new
  search. Earlier chat cards cannot invoke a newer search's next-page button.
- Thread reads derive thread identifiers from authorized Gmail observations.
  Content stays in the private capture and reaches chat only through checked
  receipt digests. Existing seven MCP tools remain unchanged.

## Configuration and bounds

Typed backend settings use the existing `IGRIS_` prefix:

| Setting | Default | Reason |
| --- | --- | --- |
| `IGRIS_GMAIL_DEFAULT_RESULTS` | 10 | Existing batch size retained |
| `IGRIS_GMAIL_MAX_RESULTS` | 20 | Existing bounded message-fetch contract |
| `IGRIS_GMAIL_PAGINATION_TTL_SECONDS` | 900 | Short-lived cursor, no durable mailbox state |
| `IGRIS_GMAIL_PAGINATION_MAX_ENTRIES` | 256 | Bound process-local session data |

Pagination permits additional pages rather than a five-message total limit.
Existing content, attachment, HTTP timeout/retry, and thread ceilings remain;
their complete centralization is outstanding. Truncated content must not be
described as complete. Chat summaries remain deterministic previews, not a newly
implemented model-generated semantic summarizer.

## Real-account smoke test (requires the user's consent)

1. Start both services with `python3 dev.py` and consistently use localhost.
2. Without Gmail connected, ask `Find the email from Nazi Omer`. Verify inline
   Connect Gmail, complete consent, and verify one automatic sender search with
   streamed progress and inline results. Then request five recent emails in the
   same session; it should not require another consent. Repeat the disconnected
   test with the five-email prompt. Reload after completion and verify no replay.
3. Expand a returned message. Confirm no chat/MCP request is made and compare the
   body, HTML, headers, and attachment metadata with Gmail.
4. Request a thread and compare all returned messages; confirm any truncation is
   visible. Use a broad search and “Show more emails”; verify the query is retained
   and the next page changes.
5. Test subject, quoted phrase, unread, attachments, and ISO date-range searches.
6. Observe operation events, cancel a request, and verify no false completion.
7. Test attachment download and expired selection behavior without logging content.
8. Test token refresh with controlled credentials; revoke consent and verify the
   reconnect action appears. Restart the backend and verify reconnection is
   required; the memory-only store intentionally does not survive restart.
9. Check inline layout at desktop/tablet/mobile widths and verify Calendar,
   Documents, and Places still behave as before.

Do not put real message bodies, account identifiers, or tokens into fixtures,
screenshots for reports, or logs. No real Google or model calls were made for
the automated checks in this change.

## Verification and changed files

The earlier inline-chat change passed 360 backend and 37 frontend tests. The
focused authentication follow-up adds prompt variants, every MCP entry point,
refresh preservation, scope/error classification, callback/session/expiry checks,
and a real local Supervisor → Personal Agent → Gmail MCP workflow after mocked
OAuth, including original sender filtering and duplicate-resume rejection.
Final verification results are recorded below. Browser visual acceptance and
live Gmail calls were not executed.

Final checks: `uv run --locked pytest -q` — 404 passed; `uv run --locked
ruff check .` and `ruff format --check .` — passed (99 files formatted);
`uv lock --check` and `uv pip check` — passed (71 installed packages compatible).
Frontend `npm test` — 39 passed; `npm run typecheck`, `npm run lint`, and
`npm run build` — passed. `git diff --check` passed. No real Google/model calls
were used. This verifies local behavior, not live OAuth consent or account data.

Files changed for this request (separate from the pre-existing dirty worktree):

- Backend: `app/activity.py`, `app/agent_runtime.py`, `app/config.py`,
  `app/gmail_pages.py`, `app/integrations/google/gmail/mcp_client.py`,
  `app/integrations/google/gmail/schemas.py`, `app/integrations/google/gmail/service.py`,
  `app/personal/gmail.py`, `tests/test_gmail_chat_remediation.py`.
- Frontend: `app/globals.css`, `components/activity-timeline.tsx`,
  `components/dashboard.tsx`, `components/email-results.tsx`,
  `lib/activity-stream.ts`, `lib/context-workspace.ts`,
  `tests/context-workspace.test.ts`, `tests/email-inline.test.ts`.
- Documentation: `AGENTS.md`, `README.md`, this report.

No dependency or lockfile changes. No commits. Existing dirty changes to other
integrations were preserved. Legacy Email/TODO component source remains in the
worktree but is not mounted by the dashboard.

Focused authentication follow-up files: `backend/app/agent_runtime.py`,
`backend/app/main.py`, `backend/app/gmail_pending.py`,
`backend/app/integrations/google/auth/oauth.py`,
`backend/app/integrations/google/gmail/client.py`,
`backend/tests/test_gmail_auth_gate.py`,
`backend/tests/test_gmail_refresh_preservation.py`,
`backend/tests/test_agent_runtime.py`, `backend/tests/test_gmail_recent_metadata.py`,
`frontend/components/dashboard.tsx`, `frontend/lib/chat-errors.ts`,
`frontend/lib/gmail-resume.ts`, `frontend/lib/gmail-resume-proxy.ts`,
`frontend/app/api/v1/integrations/google/gmail/{pending,resume}/route.ts`,
`frontend/tests/gmail-resume.test.ts`, `AGENTS.md`, `README.md`, and this report.
Other integrations' existing dirty changes remain untouched by this follow-up.
