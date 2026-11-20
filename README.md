# Igris Personal Assistant

Igris is a local-first personal assistant in development. This repository provides a FastAPI service, Next.js dashboard, and a Supervisor-to-Personal-Agent workflow with independent evaluation. Phase 1.10 connects the typed chat endpoint to that existing workflow without adding persistence or write tools. The intended architecture and milestone sequence are in [AGENTS.md](AGENTS.md).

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

The launcher checks ports 8000 and 3000 with `lsof`, creates a fresh local token in memory, and passes the same token to both servers. It sets the frontend backend URL to `http://localhost:8000` for this local session. It checks that its own processes hold the ports and that both health endpoints respond before reporting readiness. The backend loads the root `.env`; Next.js reads only the explicit public Maps values from it. The frontend server forwards API requests to the backend with the shared token; the token is not sent to the browser.

Open [http://localhost:3000](http://localhost:3000). Press Ctrl+C in the launcher terminal to stop both services. If either service exits unexpectedly, the launcher stops the other. Google credentials are memory-only, so reconnect Google after a restart.

Check the backend health endpoint in another terminal:

```sh
curl --fail http://127.0.0.1:8000/api/v1/health
curl --fail http://localhost:3000/api/v1/health
```

If a port is already in use, the launcher exits without stopping the existing process. Inspect the owner with `lsof -nP -iTCP:8000 -iTCP:3000 -sTCP:LISTEN` and stop it yourself before retrying. The launcher resolves its location dynamically and starts the backend with `uv run --locked python -m uvicorn`; this avoids relying on the Uvicorn executable's absolute shebang after moving the project. If the virtual environment itself is broken after a move, repair it separately using the locked dependencies.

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

Phase 1.5 adds an isolated, memory-only Google OAuth web-server flow. It uses
session-bound one-time state, PKCE, exact callback matching, actual-grant
scope checks, refresh coordination, and best-effort revocation. Tokens are
never sent to browser responses, models, logs, or fixtures.

Phase 1.6 adds the fixed
`/api/v1/integrations/google/gmail/authorize` route, which requests only
`gmail.readonly` through incremental consent. A typed Gmail REST service is
behind a dedicated official-MCP server/client boundary and can be composed
into a Personal Agent registry only with trusted, server-selected operations.
It supports message search/listing, message and thread retrieval, metadata,
labels, and attachment metadata. It does not send, alter, delete, archive,
mark read, draft, download, or process attachments. Gmail content is bounded
and explicitly untrusted; it is not persistent.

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
before configuring Google Cloud. There is no persistent credential, Places
storage, or token encryption. Chat-driven Google work is read-only, requires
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
3. Send a Gmail, Calendar, or Google Docs read request while disconnected. The chat response should show only the matching **Connect** button. Click it, complete the Google consent screen, return to the dashboard, review the restored request, and press Send. The button routes only to that integration's fixed incremental read-scope endpoint.
4. Send `Find nearby cafes`. The dashboard must ask for a location; it must not access location automatically. Choose **Use my location** in response to the prompt, or enter a city/neighborhood manually. A successful evaluated request renders its map inline in that chat response, with markers and a selected-place panel—not as an unrelated blank map.
5. Check the browser console and backend logs for only event names, status codes, operation categories, and timings. They must not contain message text, coordinates, OAuth codes/tokens, API keys, raw Places data, or receipt payloads.
6. Select a returned place and ask `Show opening hours of this place`. Check that the answer is tied to the selected place. Change the selected card or marker and repeat. Selection capabilities expire after five minutes; repeat the search when necessary.

These are acceptance checks, not a record that live tests have passed. Gmail
list results currently contain identifiers rather than subject/sender metadata,
thread responses provide excerpts, and evaluated photo display is outstanding.

Troubleshooting:

- **Connect button does not retain the session:** confirm both the browser URL and `IGRIS_BACKEND_URL` use `localhost`, then confirm the exact callback URI and test-user/consent configuration in Google Cloud.
- **Places temporarily unavailable:** verify the server key is present only as `GOOGLE_MAPS_SERVER_API_KEY`, differs from the public browser key, and is restricted to Places API (New). A 429 is rate limiting; a 502 indicates a malformed or unexpected provider response; a 503 is configuration, credentials, networking, or upstream availability. The UI intentionally hides raw provider diagnostics.
- **Map does not render but results do:** configure both `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY` and `NEXT_PUBLIC_GOOGLE_MAP_ID`, restrict the browser key to local development referrers and Maps JavaScript API, then restart Next.js so its public build-time variables reload.
- **General chat is unavailable:** check only that the backend has its server-side model configuration. Do not put `OPENAI_API_KEY` in any `NEXT_PUBLIC_` variable or paste it into browser tools.

## Agent contracts and runtime context

The Phase 1.1 contracts in `backend/app/contracts.py` define task, report, evidence, action, and evaluation data. `backend/app/runtime.py` builds an immutable context from an explicitly supplied clock and server-selected access data. Each task needs a fresh context. Optional memory references are identifiers only and have no storage implementation.

Validation does not establish trust: future request handlers must construct access context from server-owned authorization state, and execution boundaries must independently authorize the actual tool and action parameters. A serialized context, specialist report, evidence reference, or proposed permission is a claim, not proof. Specialist-specific result types should use `SpecialistTaskReport[ResultType]` for schema validation and JSON round trips.

## Supervisor and evaluator workflow

The Supervisor in `backend/app/supervisor/` creates a structured plan and runs an opt-in, in-memory evaluated workflow with the Personal Agent. The versioned chat endpoint composes this existing workflow; it has no persistent state. The evaluated path follows this order:

1. Create and validate a plan against the original request.
2. Obtain trusted server approval for the plan, then freeze the subtask identity, permissions, and allowed tool manifest.
3. Validate each typed tool argument against that frozen scope before the handler runs.
4. Retain private registry receipts and pending proposals.
5. Independently verify evidence and completion conditions, then accept, reject, request revision, or require human approval.

The server must supply async plan approval, exact tool-input authorization, evidence verification, completion verification, and receipt-scope verification callbacks. Those callbacks are application policy, not model prompts or user input. A completed workflow means the evaluator accepted independently checked evidence; a planning-only Supervisor completion still means planning only.

The workflow bounds total duration, concurrent workflow executions, graph steps, specialist attempts, revisions, evaluations, specialist tool attempts, and actual model calls across planner, specialist, and optional semantic evaluator graphs. A shared in-memory budget cannot be reset by a revision or structured-output retry. Cancellation is propagated; it cannot reverse an external operation that may already have happened.

Set `IGRIS_MODEL` to the Supervisor model and `SPECIALIST_MODEL` to the Personal Agent model; both must support native structured output and tool calling through the OpenAI Responses API. `IGRIS_MODEL_TIMEOUT_SECONDS` sets the provider timeout (default 30 seconds). Do not expose `OPENAI_API_KEY` in public frontend variables, logs, or test fixtures. The OpenAI model integration explicitly uses the Responses API, disables SDK retries and response storage, and fails rather than silently switching models or API styles. Fine-tuned models must also support the validation keywords in the plan schema.

The optional tool-based structured-output fallback counts its synthetic schema call against the tool-call limit. The optional semantic evaluator is separately injected, receives only a server-built redacted candidate, has no tools, and cannot override deterministic validation or grant permissions. Its rationale is intentionally excluded from serialized workflow results.

### Supervisor planning and TODO progress

The Supervisor now exposes an additional, typed in-memory execution-plan view
for complex multi-step work. A model can propose `track_progress` with plan
steps and dependencies, but this is observability only: a single-step or
otherwise trivial request has no TODO list. The server normalizes a complex
proposal into immutable plan steps and TODO snapshots with stable IDs,
dependency validation, timezone-aware UTC timestamps, specialist task links,
evaluation outcomes, and safe blocker information.

For an evaluated workflow, progress follows the existing trusted sequence:

1. Create a model-proposed plan and emit `plan_created` / `todo_created` events.
2. Submit it to the existing trusted plan-approval callback.
3. Freeze the server-selected permission and tool-manifest snapshot, then emit
   `plan_approved`.
4. Start an eligible dependency-satisfied TODO, dispatch the existing Personal
   Agent, collect private receipts, and run the existing Evaluator.
5. Complete a TODO only when the independent evaluation is accepted and has a
   verified evidence assessment. Failed, cancelled, approval-required, and
   revision-limited work remains blocked or outstanding rather than completed.

Plan revisions are bounded retries of an existing TODO. They retain the same
frozen-scope ID and have no API to add a specialist, permission, tool, or
external action. `TodoListMiddleware` from LangChain 1.5 is intentionally not
used for authority: its mutable three-state todo schema lacks Igris's stable
IDs, dependencies, evidence gate, blocked/cancelled states, and frozen-scope
requirements. Existing `ApprovedScope`, exact input authorization, private
receipt, evaluator, and shared-budget checks remain authoritative.

The progress tracker is process-local and exists only for one workflow run;
there is no database, checkpointer, memory, task service, or persistent task
history. The versioned chat endpoint creates a fresh context, invokes the
existing workflow, and returns only its runtime-checked safe progress
projection after it finishes. The dashboard uses request/response rather than
streaming: it does not present a completed result before evaluation and never
receives receipts, credentials, tool inputs, raw external content, or model
reasoning.

## Personal Agent

The independently testable Personal Agent in `backend/app/personal/` owns its own registry and receives a fresh runtime context for each delegated task. The Supervisor exposes only `call_personal_agent`, never the specialist's internal tools. Specialist completion does not finalize the user's task: the evaluated workflow validates its report and receipts first.

The registry is empty by default and accepts only explicitly registered, async, read-category tools with typed inputs and outputs. Before a handler runs, it checks the exact registered permission, validates a closed input schema, applies the trusted frozen-scope authorizer, and records a private authorization attestation tied to a canonical input hash. The Gmail, Calendar, and Documents toolsets are MCP-backed registry adapters composed only by trusted server code with a private OAuth browser session and explicit operation selection. Calendar's trusted task runtime supplies default bounded date ranges before frozen-scope authorization and receipt capture. A trusted server-supplied, task-specific completion criterion is required to report completed work; otherwise completion remains unverified. Pending proposed actions require approval and never execute writes.

Runtime context, receipt objects, callbacks, and registered handlers must come from trusted server code. Schema validation cannot prove their origin, and Python cannot sandbox malicious code already executing in the trusted process. Model output cannot create the private in-process receipt path. Evidence references and model summaries remain claims until independently verified.

## Maps and Places read-only boundary

Phase 1.9 adds Google Places API (New) through this fixed path:

```text
Google Places API (New) → async Places client → Places service
→ local typed MCP server/client → selected Personal Agent registry tool
→ existing Supervisor and Evaluator gates
```

The only Personal Agent tools are `search_places`, `nearby_places`,
`get_place_details`, `get_place_hours`, and `get_place_photos`. They require
the precise read grants `places.search`, `places.details`, `places.hours`, and
`places.photos` respectively. The existing frozen-plan input authorizer,
shared tool budget, private receipt, and evaluator checks run before a handler
can make a provider request. The Supervisor receives no raw client or Maps key.

The dashboard renders a lazy-loaded map and synchronized markers and result
cards from an accepted search. Selecting a place permits a subsequent chat
request for its details or opening hours, using a short-lived server-issued
selection capability and the evaluated workflow. The component no longer
automatically fetches details or photos through direct Places endpoints.
Photo display through an evaluated workflow is not yet connected. Place text
is untrusted data; Igris does not follow instructions found in it.

Gmail, Calendar and Google Docs output is projected from typed, successful
receipts in accepted workflows. Gmail listing currently returns identifiers;
sender and subject enrichment requires an additional scoped metadata-read
workflow. OAuth grants remain memory-only, and reconnection after a restart
is necessary. Full browser and live account acceptance remains outstanding.

The Places service permits photo requests only with short-lived names returned by a current Places response; the
service keeps an in-memory five-minute freshness guard, not a content cache.
It stores no image bytes, image URLs, place result text, or permanent Maps
data. Details, search results, and photos remain in the current process/UI
session only. See [the Maps guide](docs/google-maps-places.md) for attribution,
billing, and Google policy constraints.
