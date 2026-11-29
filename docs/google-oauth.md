# Google OAuth, Gmail, Calendar, Documents, Maps, and Places integration (Phases 1.5–1.10)

This document describes the local OAuth foundation and its read-only Gmail,
Calendar, Documents, and Places integrations. Gmail refresh credentials now use
the explicitly approved [macOS Keychain store](gmail-keychain.md), with access
tokens cached in memory. Calendar/Documents credentials and pending OAuth state
remain process-local and require reauthorization after a backend restart.

## Google Cloud setup

1. Create or select the single Google Cloud project for Igris.
2. Configure the Google Auth Platform consent screen. For development, use the
   appropriate testing audience and add the developer account as a test user.
   Before a public production launch, configure production consent details,
   verified domains and privacy/support information as required by Google.
3. Create an OAuth 2.0 **Web application** client. Add each redirect URI
   exactly—no wildcard paths or hosts. Local development uses:

   ```text
   http://localhost:8000/api/v1/integrations/google/callback
   ```

   A deployed instance must use its own exact HTTPS URI, for example
   `https://igris.example.com/api/v1/integrations/google/callback`.
4. Put the client ID and client secret only in the backend process environment:

   ```text
   IGRIS_GOOGLE_OAUTH_CLIENT_ID=
   IGRIS_GOOGLE_OAUTH_CLIENT_SECRET=
   IGRIS_GOOGLE_OAUTH_REDIRECT_URI=http://localhost:8000/api/v1/integrations/google/callback
   ```

   Do not put the secret, access token, or refresh token in `.env.example`, a
   `NEXT_PUBLIC_` variable, Git, browser storage, logs, prompts, or tests.

5. Enable the **Gmail API**, **Google Calendar API**, **Google Docs API**,
   **Maps JavaScript API**, and **Places API (New)** for the read-only Phase
   1.6–1.9 integrations. Do not enable Routes API for Phase 1.9.
Sensitive Gmail and Calendar scopes may require Google verification before a
production public app can use them. Development testing must use configured
test users and should not treat a test consent screen as production approval.

Google's current web-server OAuth and scope guidance are the references for
this implementation:

- [OAuth 2.0 for Web Server Applications](https://developers.google.com/identity/protocols/oauth2/web-server)
- [OAuth 2.0 Scopes for Google APIs](https://developers.google.com/identity/protocols/oauth2/scopes)
- [Google Docs `documents.get`](https://developers.google.com/workspace/docs/api/reference/rest/v1/documents/get)
- [Google Drive `files.list`](https://developers.google.com/workspace/drive/api/reference/rest/v3/files/list)
- [Google Drive `revisions.get`](https://developers.google.com/workspace/drive/api/reference/rest/v3/revisions/get)

## Scope policy

Scope strings are a closed server-side registry. A browser request, user
prompt, or model response cannot supply an arbitrary OAuth scope. A future
trusted integration selects one or more named groups only when it needs them:

| Group | Scopes |
| --- | --- |
| `identity` | `openid`, `userinfo.email`, `userinfo.profile` |
| `gmail` | `gmail.readonly` |
| `calendar_list` | `calendar.calendarlist.readonly` |
| `calendar_events` | `calendar.events.readonly` |
| `calendar_free_busy` | `calendar.freebusy` |
| `documents` | `documents.readonly` |
| `drive_metadata` | `drive.metadata.readonly` |

The `/api/v1/integrations/google/authorize` endpoint requests **identity
only**. Phase 1.6 adds
`/api/v1/integrations/google/gmail/authorize`, which requests the fixed
`gmail` group only. Neither endpoint accepts a caller-controlled scope list.
Phase 1.7 adds `/api/v1/integrations/google/calendar/authorize`, which
requests the three fixed Calendar read groups together. Services still request
their individual group at execution time, so partial consent permits only the
corresponding operation. Phase 1.8 adds
`/api/v1/integrations/google/documents/authorize`, which requests the fixed
Docs-content and Drive-metadata groups together. Documents services still
select and verify their required group at execution time.

The service records the scopes actually returned by the token endpoint; it
does not infer grants from the requested scope list. A partial grant is
retained only with its actual scope coverage. Gmail is refused a credential
unless `gmail.readonly` was actually granted, and Calendar operations each
require their corresponding narrow scope group. Document body reads require
`documents.readonly`; document discovery, metadata, and revision metadata
require `drive.metadata.readonly`.

## Lifecycle and security boundary

1. The backend creates a high-entropy browser session cookie (`HttpOnly`,
   `SameSite=Lax`, `Secure` for HTTPS) and a separate 256-bit OAuth state.
2. It records the state in memory with the initiating session, requested scope
   groups, expiry, PKCE verifier, and current credential generation.
3. It redirects the browser to Google using authorization code flow, PKCE,
   `access_type=offline`, and `include_granted_scopes=true`.
4. The callback verifies the exact configured scheme, host, port, and path;
   consumes the state atomically; then handles denial or exchanges the code.
   A consumed or expired state cannot be replayed.
5. Tokens remain private server-side credential values. Safe callback results
   contain only connection status and named scope groups.
6. Refresh is single-flight per credential. Invalid grants remove the affected
   credential and require authorization again. Disconnect first invalidates all
   local credentials and pending state, then makes best-effort token
   revocation.

The disconnect endpoint also requires the exact configured frontend `Origin`.
The callback remains a direct GET endpoint because it is protected by the
session-bound, one-time OAuth state.

## Gmail read-only boundary

Gmail access is composed only by trusted application code in this sequence:

```text
HttpOnly browser session → GoogleOAuthService → GmailService
→ Gmail MCP server/client → selected Personal Agent registry tools
```

The browser session, OAuth service, access token, refresh token, Gmail HTTP
client, and MCP server are private implementation values. They are not tool
arguments, Pydantic agent contracts, runtime-context fields, reports, receipts
shown to a model, or frontend responses.

The typed tools are limited to:

- `gmail_search_messages`
- `gmail_list_messages`
- `gmail_get_message`
- `gmail_get_message_metadata`
- `gmail_get_thread`
- `gmail_list_labels`
- `gmail_list_attachment_metadata`

Every operation uses the fixed `users/me` Gmail REST origin and a `GET`
request. The Personal Agent is given only the operations selected by trusted
server policy for its approved task. The existing registry verifies the
read-category `gmail.read` application permission, the frozen task scope, and
exact validated arguments before the handler can run; its workflow-level tool
budget and private receipts remain in effect.

The implementation does not expose a generic remote MCP endpoint. It uses the
official MCP Python SDK's local server/client protocol boundary so the
session-bound service and credentials remain local to the backend process.
Introducing a separate transport will require an explicit authenticated
session-binding design rather than forwarding credentials.

Only bounded message text, selected headers, labels, and attachment metadata
are returned. Email-derived fields are marked untrusted. The client rejects
oversized responses, limits pagination and concurrency, retries only bounded
idempotent reads, redacts Gmail query strings from HTTP logs, and never calls
the attachment-download endpoint. Textual MIME attachments are metadata only;
their bytes are not decoded or passed to an agent.

Sending, drafting, deleting, archiving, modifying, marking messages read,
attachment download/processing, and persistent mail storage are not
implemented.

## Calendar read-only boundary

Calendar access follows the same private composition boundary:

```text
HttpOnly browser session → GoogleOAuthService → CalendarService
→ Calendar MCP server/client → selected Personal Agent registry tools
```

The server exposes exactly `list_calendars`, `get_calendar`, `list_events`,
`get_event`, `search_events`, and `get_free_busy`. The first five use fixed
Google Calendar `GET` endpoints. Google defines free/busy only as the
non-mutating fixed `POST /calendar/v3/freeBusy`; it is the sole POST and is
marked read-only at every boundary. No create, update, delete, response,
watch, scheduling, or reminder endpoint exists in the client.

Calendar list/event queries are bounded and use a seven-day default range from
the trusted task runtime snapshot when an agent omits both bounds. Event text,
attendees, locations, and descriptions are untrusted content. All-day values
remain date-only; timed values retain timezone-aware RFC3339 timestamps.
Conference links, access codes, pins, and passwords are never returned. The
client bounds pages and response bytes, redacts Calendar request targets from
HTTP logs, applies limited retries to reads/free-busy, and holds no calendar
content persistently.

## Documents read-only boundary

Google Documents access follows the same private composition boundary:

```text
HttpOnly browser session → GoogleOAuthService → DocumentService
→ Documents MCP server/client → selected Personal Agent registry tools
```

The six typed tools are `search_documents`, `list_documents`, `get_document`,
`get_document_metadata`, `get_document_content`, and `get_document_revision`.
Discovery, metadata, and revision metadata use fixed Drive v3 `GET` endpoints
with `drive.metadata.readonly`; body reads use fixed Docs v1 `GET` endpoints
with `documents.readonly`. `drive.metadata.readonly` cannot download file
content, and this client has no export, download, upload, create, edit,
delete, share, or comment endpoint.

Only Google Docs MIME type `application/vnd.google-apps.document` is accepted.
Document bodies are parsed into bounded paragraphs, list markers, text-style
hints, tables, and explicit unsupported blocks. Every title, metadata value,
and extracted text span is untrusted; content and table truncation are exposed
explicitly rather than silently flattened. The client does not execute links,
scripts, embedded objects, OCR, binary data, or document instructions. It
also bounds response bytes, pages, concurrent calls, retries, and timeouts;
Drive/Docs resource paths and query values are redacted from HTTP logs.

## Memory-only limitation

`InMemoryTokenStore` is intentionally injected behind a narrow interface. It
does not write tokens to disk, a database, browser storage, or a custom
encrypted store. Every backend restart loses access and refresh tokens and
requires the user to authorize again. Persistent encrypted refresh-token
storage, rotation, recovery, and migration are explicitly deferred to
Milestone 4.

## Maps and Places credentials

Maps and Places do not use an OAuth token. They use two separately restricted
Google Cloud API keys described in [the dedicated Maps and Places guide](google-maps-places.md):

- `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY` and `NEXT_PUBLIC_GOOGLE_MAP_ID` are browser
  configuration for Maps JavaScript API and Advanced Markers. The key is public
  by design and must be restricted by approved HTTP referrers and API.
- `GOOGLE_MAPS_SERVER_API_KEY` is a backend-only secret for Places API (New).
  It never enters Next.js public variables, agent contracts, prompts, receipts,
  logs, test output, or frontend JSON.

The current Places implementation is read-only. It has no OAuth grant, Routes,
directions, booking, mutation, persistence, or durable Places cache.

## Local manual test (optional)

Automated tests use fake HTTP responses and do not contact Google. If a
separately controlled manual test is approved, start the backend with the
environment variables above, visit
`http://localhost:8000/api/v1/integrations/google/gmail/authorize` or
`http://localhost:8000/api/v1/integrations/google/calendar/authorize` or
`http://localhost:8000/api/v1/integrations/google/documents/authorize`,
consent with a configured test user, and confirm that the callback returns
only a safe status and named scope groups. Do not paste callback URLs, codes,
or tokens into an issue, log, or chat.

## Phase 1.10 chat workflow authorization

The running chat endpoint uses the Supervisor → Personal Agent → MCP →
authorized-receipt-projection workflow only after a browser session has an
actual matching read-only grant. It does not simulate consent and it never
sends the browser session, OAuth credentials, or tokens to an agent.

For a local manual read-only test:

1. Start FastAPI and Next.js with the same generated `IGRIS_LOCAL_API_TOKEN`
   and open the dashboard as `http://localhost:3000` (not `127.0.0.1`).
2. Request a read-only integration task, then choose the corresponding fixed
   Connect action if the dashboard requests authorization.
3. Complete Google consent as the configured development test user. The
   callback redirects a browser back to the dashboard with a status only;
   API callers receive the typed status and named scope groups.
4. Review the restored request and submit it again. The HttpOnly local session is forwarded only by the Next.js
   server proxy to FastAPI; the UI receives only final safe status, progress,
tool status, and evidence references after deterministic receipt-provenance
checks.

If consent is denied, partial, expired, revoked, or the backend restarts,
authorize again. The pending prompt is retained for review, but earlier
in-memory conversation is not retained across the OAuth navigation. Do not attempt to use a query parameter, prompt, or model
text to select a scope. Send, draft, delete, archive, modify, attachment
download, and calendar writes remain unavailable in this milestone.

The browser session cookie lasts for the browser session; the separate,
one-time OAuth state still expires after its configured short lifetime. The
authorization endpoint rejects a request sent to a different backend origin
than the configured callback because in-memory state cannot cross processes.
Use `localhost:3000` with the backend at `localhost:8000` and start the flow
again after any backend restart. Callback failures use fixed safe error codes;
raw provider responses and credentials are not returned or logged.

An explicit request for the latest five emails selects a bounded read-only
operation: it lists up to five messages, then retrieves only sender and subject
metadata for those returned identifiers. A validated result is displayed only
after the existing authorized receipt-provenance checks. Live account
acceptance must be recorded separately from mocked tests.
