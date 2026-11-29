# Igris Personal Assistant

Igris is a local-first personal assistant in development. This repository provides a FastAPI service, Next.js dashboard, and an authorized Supervisor-to-Personal-Agent workflow. The intended architecture and milestone sequence are in [AGENTS.md](AGENTS.md).

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
- Node.js 22.18 or newer and npm.
- `lsof` for checking local listening ports (the launcher supports macOS and Linux).
- Two available local ports: 8000 for FastAPI and 3000 for Next.js.

Install dependencies from the project root:

```sh
(cd backend && uv sync --locked)
(cd frontend && npm ci)
```

## Run locally

From the project root, run:

```sh
python3 dev.py
```

The launcher checks ports 8000 and 3000 with `lsof`, creates a fresh local token in memory, and passes the same token to both servers. It sets the frontend backend URL to `http://localhost:8000` for this local session. It checks that its own processes hold the ports and that both health endpoints respond before reporting readiness. The backend loads the root `.env`; Next.js reads only the explicit public Maps values from it. The frontend server forwards API requests to the backend with the shared token; the token is not sent to the browser. Development uses Next.js Webpack mode because the prior Turbopack cache produced a reproducible HMR hash-mismatch reload loop in this repository.

Open [http://localhost:3000](http://localhost:3000). Press Ctrl+C in the launcher terminal to stop both services. If either service exits unexpectedly, the launcher stops the other. Gmail refresh credentials now use macOS Keychain and restore for the authorizing browser after restart; connect once after this update. Calendar and Documents credentials still require reconnection after restart. See [Gmail Keychain setup and verification](docs/gmail-keychain.md).

Check the backend health endpoint in another terminal:

```sh
curl --fail http://127.0.0.1:8000/api/v1/health
curl --fail http://localhost:3000/api/v1/health
```

If a port is already in use, the launcher exits without stopping the existing process. Inspect the owner with `lsof -nP -iTCP:8000 -iTCP:3000 -sTCP:LISTEN` and stop it yourself before retrying. The launcher resolves its location dynamically and starts the backend with `uv run --locked python -m uvicorn`; this avoids relying on the Uvicorn executable's absolute shebang after moving the project. If the virtual environment itself is broken after a move, repair it separately using the locked dependencies.

The launcher does not enable Python auto-reload. After backend edits, stop it
with Ctrl+C and start it again before testing. Gmail retrieval now supports
long attachment IDs and reports partial results; see the [malformed-response
investigation](docs/gmail-malformed-response.md) for the confirmed cause and checks.

To run the services separately, give both processes the same independently generated `IGRIS_LOCAL_API_TOKEN` of at least 32 characters. Do not paste secrets into source files or put the token in a `NEXT_PUBLIC_` variable. The backend rejects chat if its token is missing or too short; the token is server-to-server authentication between Next.js and FastAPI, never browser JavaScript.

## Configuration

[.env.example](.env.example) lists the supported variables. FastAPI reads the repository-root `.env` through Pydantic settings without mutating the process environment. Next.js reads only `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY` and `NEXT_PUBLIC_GOOGLE_MAP_ID` from it for the browser bundle; it never receives OAuth, OpenAI, Places-server, or local-proxy credentials. OAuth remains disabled until both server-side Google client variables are supplied. Places remains disabled until its separate server key is supplied; the browser map shows a safe configuration fallback until its public Maps key and Map ID are supplied.

| Variable | Process | Purpose |
| --- | --- | --- |
| `IGRIS_LOCAL_API_TOKEN` | Backend and frontend server | Shared local chat API token, at least 32 characters. |
| `IGRIS_FRONTEND_ORIGIN` | Backend | Exact allowed frontend origin; defaults to `http://localhost:3000`. |
| `IGRIS_LOG_LEVEL` | Backend | Logging level: `DEBUG`, `INFO`, `WARNING`, or `ERROR`; defaults to `INFO`. |
| `IGRIS_BACKEND_URL` | Frontend server | Local backend origin; defaults to `http://localhost:8000` so the OAuth session remains on the same local host as the UI. |
| `IGRIS_GOOGLE_OAUTH_CLIENT_ID` | Backend | Google Web application OAuth client ID; required with the client secret to enable OAuth. |
| `IGRIS_GOOGLE_OAUTH_CLIENT_SECRET` | Backend | Server-only Google Web application OAuth client secret. |
| `IGRIS_GOOGLE_OAUTH_REDIRECT_URI` | Backend | Exact configured callback URI; local default is `http://localhost:8000/api/v1/integrations/google/callback`. |
| `GOOGLE_OAUTH_ENVIRONMENT` | Backend | `development` or `production` configuration marker. |
| `IGRIS_GOOGLE_OAUTH_STATE_TTL_SECONDS` | Backend | One-time state lifetime; defaults to 600 seconds. |
| `IGRIS_GOOGLE_OAUTH_HTTP_TIMEOUT_SECONDS` | Backend | OAuth provider request timeout; defaults to 10 seconds. |
| `APP_TIMEZONE` | Backend | Valid IANA runtime timezone; defaults to `Asia/Karachi`. |
| `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY` | Browser bundle | Restricted Maps JavaScript API browser key; public configuration, not a server secret. |
| `NEXT_PUBLIC_GOOGLE_MAP_ID` | Browser bundle | Configured Google Map ID for the Advanced Marker map. |
| `GOOGLE_MAPS_SERVER_API_KEY` | Backend | A key distinct from the browser key, restricted to Places API (New); the backend disables Places if the two keys match. |
| `IGRIS_MODEL` | Backend | Supervisor model name; requires native structured output and tool calling through OpenAI Responses API. |
| `SPECIALIST_MODEL` | Backend | Personal Agent model name, also using OpenAI Responses API. |
| `OPENAI_API_KEY` | Backend | Server-only key passed directly to LangChain's OpenAI integration. |

The existing `.env` may contain secrets. Keep it private and untracked; Git ignores local environment files. Do not commit real credentials, expose server credentials to the browser, or include them in logs or test reports. The browser Maps key is public by design but must still be separately restricted; the Places server key remains private.

## Google OAuth, Gmail, Calendar, Documents, Maps, and Places read-only boundaries

Phase 1.5 adds an isolated Google OAuth web-server flow. It uses
session-bound one-time state, PKCE, exact callback matching, actual-grant
scope checks, refresh coordination, and best-effort revocation. Tokens are
never sent to browser responses, models, logs, or fixtures.

Phase 1.6 adds the fixed
`/api/v1/integrations/google/gmail/authorize` route, which requests only
`gmail.readonly` through incremental consent. A typed Gmail REST service is
behind a dedicated official-MCP server/client boundary and can be composed
into a Personal Agent registry only with trusted, server-selected operations.
It supports message search/listing, message and thread retrieval, metadata,
labels, attachment metadata, and bounded full-message batches for the Email
workspace. Explicit attachment downloads are limited to an attachment ID from
an accepted result, rechecked through the session/conversation capability and
kept outside model messages and receipts. It does not send, alter, delete,
archive, mark read, draft, automatically download, or process attachments.
Gmail content is bounded and explicitly untrusted; it is not persistent.

Phase 1.7 adds the fixed
`/api/v1/integrations/google/calendar/authorize` route, which requests only
`calendar.calendarlist.readonly`, `calendar.events.readonly`, and
`calendar.freebusy`. A typed Calendar REST service is composed through a
dedicated official-MCP server/client boundary using only selected server-owned
read tools: calendar discovery, event reads/search, and busy intervals. The
Google Calendar API exposes free/busy as a fixed, non-mutating `POST`; every
other Calendar operation uses `GET`. Calendar content is bounded and marked
untrusted, timed values remain timezone-aware, all-day values remain date-only,
and conference credentials are redacted. It creates, updates, deletes, or
responds to no events.

See [Google OAuth, Gmail, Calendar, Documents, Maps, and Places setup/security notes](docs/google-oauth.md)
and the dedicated [Maps and Places setup guide](docs/google-maps-places.md)
before configuring Google Cloud. Only Gmail refresh credentials persist, using
native macOS Keychain; there is no persistent Places storage or custom token
encryption. Chat-driven Google work is read-only, requires
an actual browser OAuth grant, and remains bounded by the server-owned scope
and receipt policies.

Phase 1.8 adds the fixed
`/api/v1/integrations/google/documents/authorize` route, requesting only
`documents.readonly` for document-body reads and `drive.metadata.readonly` for
Google Docs discovery, metadata, and revision metadata. The dedicated Docs
toolset supports title search/listing, metadata, bounded structure/content
extraction, and revision metadata. It accepts only Google Docs MIME types,
uses fixed GET endpoints, and does not download files, read binary content,
create/edit/delete/share documents, or access comments. Extracted paragraphs,
lists, tables, titles, and metadata are untrusted and explicitly bounded with
truncation indicators.

## Verify

From the project root:

```sh
(cd backend && uv run pytest)
(cd backend && uv run ruff check .)
(cd frontend && npm test)
(cd frontend && npm run lint)
(cd frontend && npm run typecheck)
(cd frontend && npm run build)
```

These checks do not require Google credentials or external services. Milestone 0 uses no PostgreSQL, Qdrant, database migrations, RAG, or persistent encrypted token storage.

The Next.js lint configuration currently includes plugins whose declared peer dependencies stop at ESLint 9, which is end-of-life. Upgrade to ESLint 10 when those peer ranges support it. The `minimatch` override in the frontend manifest addresses a development dependency advisory; remove it once a compatible upstream `typescript-estree` release includes the fix.

## Milestone 1 manual browser checks

Start the two local services as above and use `http://localhost:3000` consistently; do not switch the browser between `localhost` and `127.0.0.1` during OAuth. The callback configured in Google Cloud must be exactly `http://localhost:8000/api/v1/integrations/google/callback`.

1. Send `Hello`. Igris should reply naturally without a task plan, TODO list, tool call, or external action.
2. Send a general question. With a configured server-side OpenAI key, it uses the bounded, tool-free conversation path. It must not show a planning-completed placeholder.
3. Send a Gmail, Calendar, or Google Docs read request while disconnected. The chat response should show only the matching **Connect** button. Gmail resumes the original read request automatically once after successful consent, using server-owned state bound to the session and OAuth callback. Calendar and Docs still restore the prompt for explicit Send. The button routes only to that integration's fixed incremental read-scope endpoint. Test both `Find the email from Nazi Omer` and `Fetch my latest five emails`; neither should require a second login within a valid connected session.
4. Send `Find a KFC near me`. If location permission is not granted, use the inline **Share precise location** action to open Chrome's native prompt. If permission is granted, each new nearby request obtains a fresh one-shot reading. Denied/unavailable location offers manual neighbourhood entry. Places results, alternatives and the interactive map appear directly in chat; there is no separate Places tab. Try `Which one is closest?`, `Show me directions`, or the details/hours/photos actions. Related follow-ups reuse a five-minute structured search context. An explicit locality applies only to that search. **Forget current location** clears the associated context. See [inline Places acceptance](docs/places-inline-chat.md) for verified scenarios and limitations.
5. Check the browser console and backend logs for only event names, status codes, operation categories, and timings. They must not contain message text, coordinates, OAuth codes/tokens, API keys, raw Places data, or receipt payloads.
6. Select a returned place and ask `Show opening hours of this place`. Check that the answer is tied to the selected place. Change the selected card or marker and repeat. Selection capabilities expire after five minutes; repeat the search when necessary.

7. After connecting Gmail, try `Check my email`, `Find unread job emails`, `Find emails from <sender>`, and `Find emails sent to <recipient>`. The Email workspace should receive up to 10 full bounded messages by default, selecting a loaded message must be local, and `Summarize this email` should produce a concise chat response without copying the full body. An attachment download must require the current email capability.
8. Try `Find a burger spot near me`. A stale location capability from a backend restart should cause one fresh browser-location reading and one automatic retry; returned restaurants should appear as numbered markers.

These are acceptance checks, not a record that live tests have passed. Live
Gmail and attachment-download verification and photo display through the agent
workflow remain outstanding.

Troubleshooting:

- **Connect button does not retain the session:** confirm both the browser URL and `IGRIS_BACKEND_URL` use `localhost`, then confirm the exact callback URI and test-user/consent configuration in Google Cloud.
- **Places temporarily unavailable:** verify the server key is present only as `GOOGLE_MAPS_SERVER_API_KEY`, differs from the public browser key, and is restricted to Places API (New). A 429 is rate limiting; a 502 indicates a malformed or unexpected provider response; a 503 is configuration, credentials, networking, or upstream availability. The UI intentionally hides raw provider diagnostics.
- **Google Maps reports `BillingNotEnabledMapError`:** enable billing for the Google Cloud project associated with the browser Maps key, and confirm Maps JavaScript API is enabled. A Places HTTP 403 also requires checking the server key's project, Places API (New), billing, and key restrictions; a 403 alone does not identify which setting is responsible.
- **Map does not render but results do:** configure both `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY` and `NEXT_PUBLIC_GOOGLE_MAP_ID`, restrict the browser key to local development referrers and Maps JavaScript API, then restart Next.js so its public build-time variables reload.
- **General chat is unavailable:** check only that the backend has its server-side model configuration. Do not put `OPENAI_API_KEY` in any `NEXT_PUBLIC_` variable or paste it into browser tools.

## Agent contracts and runtime context

The Phase 1.1 contracts in `backend/app/contracts.py` define task, report, evidence, action, and evaluation data. `backend/app/runtime.py` builds an immutable context from an explicitly supplied clock and server-selected access data. Each task needs a fresh context. Optional memory references are identifiers only and have no storage implementation.

Validation does not establish trust: future request handlers must construct access context from server-owned authorization state, and execution boundaries must independently authorize the actual tool and action parameters. A serialized context, specialist report, evidence reference, or proposed permission is a claim, not proof. Specialist-specific result types should use `SpecialistTaskReport[ResultType]` for schema validation and JSON round trips.

## Supervisor and Personal Agent workflow

The Supervisor in `backend/app/supervisor/` plans an actionable request and delegates through the typed `call_personal_agent` tool. The Personal Agent uses only server-selected specialist tools and returns a structured report, execution status, errors, evidence references and private registry receipts. The versioned chat endpoint composes the in-memory workflow in this order:

1. Create and validate a plan against the original request.
2. Obtain trusted server approval for the plan, then freeze the subtask identity, permissions, and allowed tool manifest.
3. Validate each typed tool argument against that frozen scope before the handler runs.
4. Retain private registry receipts and pending proposals.
5. Validate the report and receipt provenance, preserve pending proposals, and return a result or require human approval.

Trusted server callbacks approve the plan and exact tool inputs. OAuth consent, permissions, resource scope and approval remain deterministic boundaries; model output cannot grant access. The evaluator is not an execution gate, and there is no evaluator-driven revision loop. Evidence identifies the tool observation and does not independently prove provider data is correct.

The workflow bounds total duration, concurrent executions, graph steps, specialist tool attempts and model calls across the planner and specialist. Budgets are shared within the workflow. Cancellation is propagated; it cannot reverse an external operation that may already have happened.

Set `IGRIS_MODEL` to the Supervisor model and `SPECIALIST_MODEL` to the Personal Agent model; both must support native structured output and tool calling through the OpenAI Responses API. `IGRIS_MODEL_TIMEOUT_SECONDS` sets the provider timeout (default 30 seconds). Do not expose `OPENAI_API_KEY` in public frontend variables, logs, or test fixtures. The OpenAI model integration explicitly uses the Responses API, disables SDK retries and response storage, and fails rather than silently switching models or API styles. Fine-tuned models must also support the validation keywords in the plan schema.

The optional tool-based structured-output fallback counts its synthetic schema call against the tool-call limit.

### Supervisor planning and TODO progress

Planning and execution are process-local. Multi-step plans have an in-memory
TODO snapshot; a step starts on actual dispatch and completes only after its
authorized receipts are checked. Single-step tasks do not show an empty TODO
list. The chat event stream exposes fixed, non-sensitive events and bounded step
numbers for actual planning, specialist and tool activity; it does not expose
receipts, credentials, tool inputs or model reasoning. The terminal event
reflects the final response, and cancellation cannot undo external effects.

## Personal Agent

The independently testable Personal Agent in `backend/app/personal/` owns its own registry and receives a fresh runtime context for each delegated task. The Supervisor invokes `call_personal_agent`, never the specialist's internal tools. The workflow validates its report and private receipts before projecting observations.

The registry is empty by default and accepts only explicitly registered, async, read-category tools with typed inputs and outputs. Before a handler runs, it checks the exact registered permission, validates a closed input schema, applies the trusted frozen-scope authorizer, and records a private authorization attestation tied to a canonical input hash. The Gmail, Calendar, and Documents toolsets are MCP-backed registry adapters composed only by trusted server code with a private OAuth browser session and explicit operation selection. Calendar's trusted task runtime supplies default bounded date ranges before frozen-scope authorization and receipt capture. Pending proposed actions require approval and never execute writes.

Runtime context, receipt objects, callbacks, and registered handlers must come from trusted server code. Schema validation cannot prove their origin, and Python cannot sandbox malicious code already executing in the trusted process. Model output cannot create the private in-process receipt path. Evidence references and model summaries are claims; receipts provide provenance for actual tool observations.

## Maps and Places read-only boundary

Phase 1.9 adds Google Places API (New) through this fixed path:

```text
Google Places API (New) → async Places client → Places service
→ local typed MCP server/client → selected Personal Agent registry tool
→ authorized Supervisor workflow → dashboard
```

The only Personal Agent tools are `search_places`, `nearby_places`,
`get_place_details`, `get_place_hours`, and `get_place_photos`. They require
the precise read grants `places.search`, `places.details`, `places.hours`, and
`places.photos` respectively. The frozen-plan input authorizer and shared tool
budget run before a handler can make a provider request; private receipts record
the result. The Supervisor receives no raw client or Maps key.

The dashboard renders a lazy-loaded map and synchronized markers and result
cards from an accepted search. Selecting a place permits a subsequent chat
request for its details or opening hours, using a short-lived server-issued
selection capability and the authorized workflow. Search cards automatically load
one 480 px photo as they approach the viewport through the existing authenticated
photo endpoint, with bounded concurrency and visible author/source attribution.
Photo failure leaves the map and results usable. Explicit requests for more photos
use the existing authorized tool with refreshed metadata. Place text
is untrusted data; Igris does not follow instructions found in it.

An explicit nearby request asks the browser for device location using its native
permission prompt and shows acquisition progress when no reusable capability is
available. Granted coordinates are sent only with the authenticated task and
retained in a bounded process-local entry. The browser stores only its opaque,
conversation-bound token in session storage—never coordinates. The entry lasts
until the user refreshes/replaces it, explicitly forgets it, bounded eviction,
or backend restart. Coordinates are not placed in URLs or logs. A distinct
marker identifies the device location, while numbered Advanced Markers identify
results. Generic category searches use a 5 km Nearby restriction; arbitrary
business names use Text Search with a 5 km location bias.
Denied, timed-out or unavailable location can be retried, or the user can enter
a city, neighborhood or address instead. Igris does not silently replace device
location with a default. Selected-place follow-ups use the short-lived server
selection capability; a request to search around that place is a new authorized
task.

## Contextual workspaces

The dashboard keeps a bounded in-browser conversation alongside contextual
workspaces for Email, Calendar, Documents, Places, recent activity, and
settings. A verified Gmail or Places result opens the corresponding workspace
automatically; the conversation and the selected result remain available when
the user returns to chat. On smaller screens a workspace replaces the chat
panel and provides an explicit **Back to conversation** action.

The Email workspace renders only a bounded projection joined to private receipts
checked for authorization and provenance. Search and list requests retrieve 10
full bounded messages by default and at most 20. Bodies remain in a request-local
private capture while model-visible tool output contains resource references and
a digest. Selected-message follow-ups use the same capture boundary, so their
body is not returned to the Personal Agent model. Message body, recipient, date, labels, and attachment metadata are
shown only after the underlying Gmail operation retrieved them; unavailable data
is labelled as unavailable rather than invented. Selecting an already loaded
message is local and does not start another agent run. An explicit chat follow-up
uses a five-minute, memory-only,
browser-session-and-conversation-bound capability for a read-only follow-up.
The browser never sends an arbitrary Gmail message ID as authority.

Formatted email is sanitized to a formatting-only allowlist and displayed in
a sandboxed iframe that blocks network access and scripts. Content is bounded;
the interface marks truncated messages. Chat summaries use bounded message
metadata/snippets instead of copying full bodies. Attachments with an observed
attachment ID expose an explicit safe-download action; bytes are capped, served
as `application/octet-stream` with `nosniff`, and never enter a model or receipt.

The chat endpoint also has a POST event-stream variant used by the dashboard.
It emits fixed, non-sensitive workflow and tool status observations as they
occur, then the authoritative final response. Aborting a request cancels the
stream; it is not automatically replayed. Normal conversation does not receive
an artificial activity timeline.

The Places workspace renders a Google Map, result list, details pane, and
synchronised Advanced Markers from the same accepted projection. A follow-up
around a selected place uses an ephemeral server-issued capability and that
place's observed coordinates. The map shows the selected place as a distinct
anchor marker alongside newly returned nearby results. Free-form named
landmarks use a Places text search without pretending that model-generated
coordinates are trustworthy. Calendar and Documents grants remain memory-only.
Gmail uses the approved Keychain store. Full browser and live-account acceptance remains
outstanding.

The photo display endpoint accepts only current observed photo names and returns
`Cache-Control: no-store`. Its five-minute guard retains digests and attribution
metadata, not reusable photo names or media URLs. Reusable search context excludes
photo names; later explicit photo reads fetch fresh metadata. There is no application
photo cache, Next image optimization, browser storage or durable photo storage.
The map uses 24 custom SVG category pins and a distinct home pin for device search
origin, with a generic fallback for unknown types. See [photos and markers](docs/places-photos-markers.md)
for the asset catalog, field masks, cost bounds and verified acceptance.

## Gmail chat remediation

Gmail results now render inside the conversation, with expandable returned
content, attachment actions, and observed MCP activity. See
[the remediation record](docs/gmail-chat-remediation.md) for configuration,
tests, limitations, and the real-account smoke test. Secure refresh-token
persistence and live acceptance are still outstanding.
