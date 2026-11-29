# Igris Personal Assistant — AGENTS.md

**Project:** Igris Personal Assistant  
**Architecture:** Multi-agent personal AI assistant  
**Deployment:** Local-first  
**Backend:** Python 3.12+ / FastAPI  
**Frontend:** Next.js App Router / React / TypeScript
**Agent Framework:** LangChain `create_agent` / LangGraph  
**Orchestration:** Supervisor with specialist agents exposed as tools  
**Structured Outputs:** Pydantic v2  
**Integrations:** Model Context Protocol (MCP)  
**Database:** PostgreSQL (Milestone 4 – Deferred)  
**Vector Database:** Qdrant (Milestone 4 – Deferred)  
**Timezone:** Asia/Karachi  
**Model Strategy:** Hybrid cloud/local, currently configured cloud models
**Current Milestone:** Milestone 1 – Supervisor and Personal Agent
**Latest Implemented Phase:** Phase 1.10 – Integration and Acceptance
**Current Status:** Remediation and live acceptance are in progress.

---

## Current architecture override — Phase 1.12 remediation

Places photos and marker update (30 November 2026): Search cards automatically
request one current photo lazily through the existing authenticated photo endpoint.
Keep three UI requests and the existing two provider requests as concurrency bounds.
Do not retain photo names in reusable server context or cache media URIs; the photo
freshness guard stores authorization digests and attribution metadata only. Explicit
later photo tool calls refresh metadata by the authorized selected place ID.
Display author attribution and the individual photo's Google Maps source link.
Use the 24 local SVG assets in `frontend/public/markers/`, resolved primarily from
provider types; preserve generic fallback, Advanced Marker selection and location
consent. See `docs/places-photos-markers.md` for implementation and acceptance.

Places chat update (29 November 2026): Places results, maps, alternatives and
selected-place actions now render inside each chat response. The separate Places
navigation and search form are removed. Reuse the existing Maps loader, Map ID,
Advanced Markers and five read-only MCP tools. New nearby requests check browser
permission, explain precise-location sharing before a native prompt, and obtain
a fresh one-shot reading when granted. Related follow-ups may reuse their bounded
server-owned search context; explicit localities override device bias. Coordinates
remain process-local, never browser storage or model authority. Result capabilities
expire after five minutes; revoking the associated device location clears that
conversation's Places context. Details/hours/photos use authorized receipt
projections; model output cannot choose another selected destination. Closest and
directions are derived from stored observations, with no claimed new tool execution.
Distances are straight-line; directions open an official Google Maps URL. No Routes
API or review-text integration is added. Real Google search/map/photo tests and the
user's real-device location check passed; see `docs/places-inline-chat.md` for the
remaining acceptance details. This remains Milestone 1 remediation.

Gmail retrieval update (27 November 2026): attachment IDs use a dedicated
bounded contract (4096 characters), distinct from message/thread IDs. A real
404-character attachment ID reproduced the previous malformed-response failure.
Only observed inline text-body references may be fetched automatically; named
attachments still require explicit capability-authorized download. Preserve
valid partial retrieval with typed failures, and never mark an all-failed batch
completed. See `docs/gmail-malformed-response.md` for live evidence and acceptance.

Gmail persistence update (27 November 2026): the user explicitly authorized
native macOS Keychain storage for Gmail refresh credentials. This is a narrow
exception to the historical Milestone 4 persistence prohibition below. Use the
injected `GmailCredentialStore` and explicitly verified native Keychain backend;
never fall back to plaintext or claim successful persistence after a storage
failure. Verify mailbox identity, bind the record to its authorizing browser,
serialize refresh/disconnect operations, and commit token rotations before
returning access. Access tokens remain in memory. Preserve the persistent
HttpOnly Gmail owner cookie when other OAuth routes reuse that session.
Calendar/Documents credentials and OAuth request states remain memory-only.
No database, conversation persistence, or Milestone 2 work is authorized.
See `docs/gmail-keychain.md` for native verification and remaining live acceptance.

Gmail chat update (26 November 2026): the latest user request supersedes the
historical separate Email workspace presentation. Returned Gmail messages render
inline in chat; opening already returned content requires no agent invocation.
The dashboard no longer renders the TODO list. Backend planning, permissions,
receipt provenance, and budgets remain enforced. Gmail MCP operation events feed
the compact chat activity display. See `docs/gmail-chat-remediation.md` for the
implemented scope and outstanding secure-storage/live-acceptance requirements.

The current user-approved architecture supersedes any evaluator-gated execution,
evaluation-driven revision, or evaluator-verified-result requirement elsewhere
in this historical blueprint. Actionable requests follow User → Supervisor →
`call_personal_agent` → authorized specialist tools → Personal Agent report →
Supervisor → User. The Personal Agent returns structured status, errors,
evidence references and private tool receipts. An evaluator is not a mandatory
execution gate. Ordinary conversation remains outside the task workflow.

Trusted server policy still validates plans, exact typed tool arguments, OAuth
grants, permissions, resource scope and ownership before handlers run. It keeps
shared resource budgets, private receipts, evidence provenance and approval
boundaries; neither a model nor a provider response may grant permissions.
Receipts describe tool observations, not independent proof that provider data
is factually correct. Cancellation cannot reverse an already executed action.

An explicit nearby request triggers the native browser location permission
flow. Approved coordinates travel in the authenticated request body, not a
URL, and may be retained only in a bounded process-local capability for the
current browser session. The browser stores only the opaque, conversation-bound
capability token; coordinates must not enter browser storage, logs, prompts, or
durable storage. Refreshing location rotates the capability, forgetting it
revokes the server entry, and backend restart clears every entry. A manually
entered city, neighborhood, or address is a one-search override and must not
replace the saved device location. If permission is denied or location unavailable,
offer retry and manual entry without inventing a device location. The map marks
current location separately from businesses. If a backend restart invalidates an
opaque location capability during the same explicit nearby request, the browser
may obtain one fresh location reading and retry exactly once; it must not replay
other requests or loop.
Selected-place follow-ups use a short-lived server-issued capability and a new
authorized task; model-proposed place identifiers or coordinates are not trust
sources. Progress must reflect actual client or server events and exclude private
reasoning. Live browser and integration acceptance must be reported separately
from mocked tests.

The remaining sections preserve the historical blueprint and phase record;
where they conflict with this override, this current architecture takes priority.

---

# 1. Project Vision

Build Igris, an intelligent, autonomous personal AI assistant capable of managing personal, professional, technical and financial activities.

Igris must behave like a personal assistant, not simply a task-execution chatbot.

Users must be able to:

- Have natural, casual conversations.
- Ask general questions.
- Search and read emails.
- Retrieve calendar events.
- Read and analyse documents.
- Search Google Maps and Places.
- Find nearby businesses using their location, with consent.
- Delegate complex tasks to specialist agents.
- Receive progress updates and verified results.
- Review actions requiring approval.

Igris should eventually support:

- Gmail intelligence.
- Google Calendar management.
- Google Maps and Places.
- PDF, DOCX and document intelligence.
- Job discovery and career management.
- CV analysis and updates.
- Software engineering assistance.
- Personal finance.
- Persistent personal memory.
- RAG-based personal knowledge retrieval.
- WhatsApp notifications and approvals.
- Natural speech-to-speech conversations.

## Core behavioural principles

1. Understand user intent before deciding whether execution is necessary.
2. Distinguish ordinary conversation from actionable requests.
3. Plan complex tasks.
4. Delegate tasks to appropriate specialists.
5. Execute tools only with appropriate permissions.
6. Collect verifiable evidence.
7. Validate specialist reports and private receipt provenance.
8. Handle failures and follow-up requests truthfully.
9. Obtain human approval for consequential actions.
10. Present clear, natural and truthful responses.

**Critical:** Casual conversation must never be forced into a task-planning workflow.

---

# 2. Current Implementation Status

Codex must inspect the repository and verify the actual implementation before modifying anything.

The following represents the reported implementation status, not permission to assume every external integration has passed live acceptance.

| Phase | Capability | Status |
|---|---|---|
| 0 | Project foundation | Implemented |
| 1.1–1.4 | Agent contracts, Supervisor, Personal Agent; historical evaluation contracts | Implemented; evaluator runtime retired |
| 1.5 | Google OAuth foundation | Implemented |
| 1.6 | Gmail MCP | Implemented |
| 1.7 | Calendar MCP | Implemented |
| 1.8 | Google Documents integration | Implemented |
| 1.9 | Google Maps and Places | Implemented |
| 1.10 | Chat, dashboard and integration work | Implemented, pending full acceptance |

## Outstanding acceptance items

- Real Google OAuth consent and account authorization.
- Live Gmail, Calendar and Documents retrieval.
- Browser verification of Maps JavaScript and Advanced Markers.
- Verification of Places search and nearby search from the actual UI.
- Verification of location-consent behaviour.
- Verification of the complete conversation lifecycle.
- Local PDF/DOCX extraction and OCR capability, which is not yet implemented.
- Full manual regression testing.

The acceptance audit identified the following gaps; Phase 1.11 remediation is in progress:

- Casual conversation no longer renders workflow panels, and the dashboard has a bounded conversation history.
- Selected places receive short-lived server-issued capabilities for scoped follow-ups; live end-to-end verification remains outstanding.
- Gmail, Calendar and Documents observations can be projected from checked receipts. Gmail search/list requests retrieve up to 10 bounded full messages by default (maximum 20) into a private request-local workspace capture. Selected-message follow-ups use the same private-capture boundary; model-visible tool output and receipts retain only resource references and a digest. Chat receives a concise projection rather than full bodies.
- The Documents authorization detector recognizes the service's missing-grant code; live reconnection remains untested.
- Place markers and cards are synchronized in the UI, and empty results have a message. Live Maps verification remains outstanding.
- The UI no longer automatically fetches details, hours or photos through direct Places endpoints. Follow-up hours and details use the authorized workflow; photo display through that workflow remains outstanding.
- Private receipts identify authorized tool observations; they do not independently corroborate Google data or guarantee semantic correctness.
- Prior conversation is bounded and truncated to the API limit. Gmail OAuth retains the pending prompt, bounded request history and selection capability server-side for one callback-bound resumption; other integrations retain the prompt for explicit retry.

Do not mark Milestone 1 accepted until its actual acceptance criteria pass.

---

# 3. Core Architecture

## 3.1 Supervisor Agent

Use LangChain `create_agent` running on LangGraph.

The Supervisor is responsible for:

- Understanding user intent.
- Identifying whether a request is conversational or actionable.
- Deciding whether planning is necessary.
- Selecting appropriate specialists.
- Creating task plans for complex requests.
- Delegating work.
- Receiving structured specialist reports.
- Validating structured reports and receipt provenance.
- Handling follow-up requests and failures.
- Enforcing approval boundaries.
- Producing the final response.

The Supervisor must expose specialists as callable tools.

The Supervisor must not directly access unrestricted Google credentials or raw external API clients.

Do not introduce another orchestration framework without a demonstrated technical requirement.

## 3.2 Specialist Agents

Each specialist must have:

- Independent system prompt.
- Pydantic input and output schemas.
- Independent MCP tool registry.
- Explicit permissions.
- Error handling.
- Evaluation benchmarks.
- Observable execution metadata.

Initial specialist:

- Personal Agent.

Future specialists:

- Career Agent.
- Coding Agent.
- Finance Agent.
- Research Agent.

Only implement specialists belonging to the authorised milestone.

## 3.3 Structured Communication

All agent-to-agent communication must use validated Pydantic v2 models.

Task statuses:

- pending
- running
- completed
- failed
- needs_approval
- needs_revision

Evaluation outcomes:

- accepted
- rejected
- needs_revision
- needs_human_approval

Never use unstructured prose as the primary orchestration contract.

## 3.4 Reasoning and Observability

Never expose or persist private model Chain-of-Thought.

Use observable execution information:

- Task plans.
- Decision summaries.
- Tool calls.
- Tool results.
- Evidence references.
- Validation results.
- Confidence assessments.
- Failure explanations.
- Execution timelines.

---

# 4. Conversation Behaviour — Mandatory

This section is critical to the user experience.

Igris must support two distinct interaction paths.

## 4.1 Conversational Path

Examples:

- Hi.
- Hi there.
- How are you?
- What can you help me with?
- Explain artificial intelligence.
- What is the difference between RAG and fine-tuning?
- Tell me something interesting.

Requirements:

- Respond naturally and conversationally.
- Do not create a task plan.
- Do not create TODOs.
- Do not invoke the Personal Agent.
- Do not invoke MCP tools.
- Do not invoke Google integrations.
- Do not show artificial execution progress.
- Do not report that planning has completed.

A greeting must receive a greeting.

General knowledge questions must receive direct answers.

The conversational path must be bounded and tool-free.

Model failures must be reported honestly. Never mark a failed model invocation as completed.

## 4.2 Actionable Request Path

Examples:

- Check my email.
- Find unread emails.
- What meetings do I have tomorrow?
- Find a coffee shop near my location.
- Search Italian restaurants in Karachi.
- Read this document.
- Find an available meeting slot.

Requirements:

1. Understand the request.
2. Identify the required integration.
3. Check the necessary permissions.
4. Request OAuth authorization or location consent when necessary.
5. Create an execution plan when appropriate.
6. Invoke the appropriate specialist.
7. Execute approved tools.
8. Validate results.
9. Validate authorized tool observations and receipt provenance.
10. Return a natural response grounded in those observations.

Simple requests should not be unnecessarily over-planned.

## 4.3 Conversation Context

Maintain conversation continuity using the existing conversation identifiers and runtime mechanisms.

The assistant should understand follow-up messages within the available conversation context.

Do not introduce persistent conversation memory or a database during Milestones 1–3.

Do not invent information from earlier conversations when it is unavailable.

## 4.4 OAuth Connection Experience

When a user requests an integration that is not authorized:

- Identify the required integration.
- Return a fixed, trusted Connect action.
- Use the existing incremental OAuth authorization flow.
- Request only the scopes required for the requested capability.
- Never fabricate a successful connection.
- Never expose OAuth tokens to the frontend or LLM.

After authorization:

- Return the browser to the dashboard.
- Preserve the pending user request.
- Automatically resume a read-only Gmail request once after a verified Gmail callback. Bind it to the browser session and OAuth state, expire it, and atomically consume it before execution. Recheck scopes, selection capabilities and normal workflow permissions when resuming.
- Other integrations retain review and explicit retry. Failed or expired Gmail resumptions also offer explicit retry.
- Do not silently execute a consequential action.

Supported integrations:

- Gmail.
- Calendar.
- Documents.

## 4.5 Location Consent

Nearby Places requests require either:

- Explicit browser geolocation consent, or
- A manually supplied locality.

Requirements:

- Never access geolocation without user consent.
- Never infer precise coordinates from an approximate location.
- Resolve coordinates on the trusted server side.
- Freeze the approved location in the execution scope.
- Never allow the model to override trusted coordinates with arbitrary tool arguments.
- Do not expose precise coordinates unnecessarily in logs or responses.

---

# 5. Shared Runtime Context

All agents must receive shared runtime context.

Required information:

- Current UTC timestamp.
- Current local timestamp.
- User timezone.
- Current local date.
- User preferences, when available.
- Task ID.
- Conversation ID.
- Available permissions.
- Approval policies.
- Relevant memory references, when implemented.

Default timezone:

`Asia/Karachi`

Requirements:

- Use timezone-aware datetime objects.
- Never hardcode the current date in prompts.
- Resolve relative dates using runtime time.
- Use UTC for internal timestamps.
- Preserve the appropriate timezone for calendar events.
- Refresh runtime timestamps for new tasks.

Memory remains optional until Milestone 4.

---

# 6. Personal Agent — Milestone 1

Personal Agent is the first specialist exposed to the Supervisor.

Capabilities:

1. Gmail intelligence.
2. Google Calendar.
3. Google Documents.
4. Google Maps and Places.

## 6.1 Google Integration Architecture

Keep Google API communication separate from orchestration.

Architecture:

```text
Google APIs → Google Integration Services → MCP Servers
→ Personal Agent MCP Client → Personal Agent → Supervisor Tool
→ Supervisor → Next.js Interface
```

Google SDK calls must not be embedded directly in agent prompts.

## 6.2 Gmail Integration

Use the official Gmail API.

Target read-only capabilities (some remain outstanding):

- Search emails.
- Retrieve messages.
- Retrieve threads.
- List unread emails.
- Categorise emails.
- Summarise conversations.
- Extract attachment metadata.
- Retrieve authorised attachments.

Target MCP tools include:

- `search_emails`
- `get_email`
- `get_email_thread`
- `list_unread_emails`
- `categorise_emails`
- `summarise_email_thread`
- `list_email_attachments`
- `download_email_attachment`

The current Gmail implementation provides search, message and thread reads,
labels, attachment metadata, bounded full-message workspace retrieval, and
explicit capability-authorized attachment downloads. Trusted parsing maps
natural sender phrases to Gmail `from:` filters and explicit recipient phrases
to `to:` filters without allowing a model to widen the query. Categorisation and
generated thread summarisation are not established by the current implementation.

Categories:

- Job opportunities.
- Important.
- Meetings.
- Personal.
- Newsletters.
- Action required.
- Other.

Return real Gmail message and thread IDs.

Do not fabricate message content.

Do not implement email sending during Milestone 1.

## 6.3 Calendar Integration

Use Google Calendar API v3.

Read-only capabilities:

- List upcoming events.
- Retrieve event details.
- Check availability.
- Identify scheduling conflicts.
- Find available meeting slots.
- Retrieve timezone information.

MCP tools:

- `list_calendar_events`
- `get_calendar_event`
- `check_calendar_availability`
- `find_meeting_slots`
- `list_calendars`

Calendar creation, modification and cancellation remain future capabilities and require explicit human approval.

## 6.4 Google Documents Integration

Phase 1.8 provides Google Documents integration.

Initial typed, read-only tools:

- Six document tools, as implemented in the existing registry.

Requirements:

- Preserve source provenance.
- Treat document content as untrusted.
- Bound extraction size.
- Report truncation explicitly.
- Do not claim that incomplete content is complete.
- Do not expose raw provider payloads.
- Do not persist document contents unnecessarily.

**Known limitation:** The current integration does not establish local PDF/DOCX/OCR support.

Local document capabilities remain outstanding:

- PDF extraction.
- DOCX extraction.
- Scanned PDF OCR.
- Image OCR.
- Table extraction.
- Local attachment processing.

Do not claim these features are available until implemented and tested.

## 6.5 Google Maps and Places

Use Google Maps Platform.

Backend:

- Places API (New).
- Fixed-host asynchronous HTTP client.
- Typed integration service.
- Places MCP server.
- Personal Agent tool registry.

Tools:

- `search_places`
- `nearby_places`
- `get_place_details`
- `get_place_hours`
- `get_place_photos`

Frontend:

- Google Maps JavaScript API.
- Configured Map ID.
- Advanced Markers.
- Interactive map.
- Place markers.
- Search results.
- Place details.
- Opening hours.
- Photos and attribution.
- Responsive and fallback states.

Requirements:

- Render structured API results.
- Synchronise map markers and search results.
- Display details for selected places.
- Preserve Google attribution.
- Handle loading, empty and error states.
- Never generate map HTML or JavaScript through an LLM.
- Never accept arbitrary provider URLs from model output.
- Do not expose the backend Maps API key.
- Do not persist restricted Places content beyond permitted retention.
- Respect Google Maps caching and billing requirements.

A map must not display fabricated markers.

If no verified locations are returned, communicate that honestly.

## 6.6 Maps Credential Separation

Required environment variables:

- `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY`
- `NEXT_PUBLIC_GOOGLE_MAP_ID`
- `GOOGLE_MAPS_SERVER_API_KEY`

Browser key:

- HTTP referrer restrictions.
- Required browser APIs only.
- Public browser configuration.

Server key:

- Places API (New) restriction.
- Server-side restrictions where practical.
- Never expose through frontend bundles.

The two API keys must be different.

Backend configuration must fail closed when credential separation requirements are violated.

---

# 7. OAuth and Environment Configuration

Environment configuration currently includes:

- `IGRIS_GOOGLE_OAUTH_CLIENT_ID`
- `IGRIS_GOOGLE_OAUTH_CLIENT_SECRET`
- `IGRIS_GOOGLE_OAUTH_REDIRECT_URI`
- `IGRIS_MODEL`
- `SPECIALIST_MODEL`
- `GOOGLE_OAUTH_ENVIRONMENT`
- `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY`
- `GOOGLE_MAPS_SERVER_API_KEY`
- `NEXT_PUBLIC_GOOGLE_MAP_ID`
- `OPENAI_API_KEY`
- `APP_TIMEZONE`
- `IGRIS_LOCAL_API_TOKEN` supplied at runtime.

Example model configuration:

- Supervisor: `gpt-6.1-terra`
- Specialist: `gpt-6-luna`

Actual model identifiers must be validated against the configured provider before changing them.

Do not print environment values.

Use incremental OAuth authorisation.

Do not request future write scopes prematurely.

General persistent encrypted token storage remains deferred until Milestone 4;
the explicitly authorized Gmail macOS Keychain exception is described above.

## OAuth security

- Use OAuth state validation.
- Protect against CSRF.
- Never expose client secrets.
- Never expose access or refresh tokens.
- Never log credentials.
- Use secure, HttpOnly cookies.
- Apply appropriate SameSite and Secure settings.
- Keep the BFF and backend authentication boundaries intact.

---

# 8. MCP Architecture and Permissions

Use the installed official Python MCP SDK.

Inspect the installed version before making changes.

Independent MCP servers:

- Gmail.
- Calendar.
- Documents.
- Places.

Each server must implement:

- Typed input schemas.
- Typed output schemas.
- Async operations.
- Permission validation.
- Authentication management.
- Timeouts.
- Error handling.
- Structured logging.
- Input validation.

MCP tools must independently enforce permissions.

The Supervisor must not have unrestricted access to MCP servers.

## Permission enforcement

Permissions must be validated before tool handlers execute.

Use the existing trusted registry and frozen execution scope.

Preserve:

- Exact permission grants.
- Frozen task identity.
- Frozen input scope.
- Shared workflow budgets.
- Private execution receipts.
- Evidence and receipt provenance.
- Human approval for consequential actions.

Never rely solely on model prompts for authorisation.

---

# 9. Result validation

The Supervisor delegates through the Personal Agent tool without an evaluator
gate or evaluator-driven revision loop. Trusted server code validates task
identity, permissions, scope, status and private receipt provenance before
projecting observations. The Supervisor must not present unsupported claims
as facts; a receipt records what the authorized tool returned, rather than
independent confirmation of an external provider's data. Maintain regression
tests for these deterministic boundaries.

---

# 10. Human Approval

Classify operations as:

**READ**
- Search emails.
- Read emails.
- Read calendar events.
- Search Places.
- Read documents.

**PROPOSE**
- Draft emails.
- Prepare calendar events.
- Prepare external communications.

**EXECUTE**
- Send emails.
- Create or modify calendar events.
- Send WhatsApp messages.
- Financial transactions.

Consequential operations require explicit approval for the exact proposed action and parameters.

Milestone 1 integrations remain read-only.

Do not implement unrestricted execution.

---

# 11. Frontend Architecture and UX

Frontend:

- Next.js App Router.
- React.
- TypeScript strict mode.
- Responsive dashboard.
- Chat interface.
- Google Maps integration.
- Structured execution status.

The frontend must provide a natural assistant experience rather than presenting every message as a workflow execution.

## 11.1 Chat Interface

The chat UI must support:

- Natural conversation.
- General knowledge questions.
- Actionable requests.
- Conversation continuity.
- OAuth Connect actions.
- Pending request review and retry.
- Loading and error states.
- Structured specialist execution results.
- TODO/task progress when an actual plan exists.
- Tool execution status.
- Evidence from authorized tool observations.

Never show fake execution progress.

Do not display a completed task when the underlying model or workflow failed.

## 11.2 Dashboard

The dashboard should render:

- Safe final workflow status.
- TODO progress.
- Tool statuses.
- Evidence derived from authorized tool observations only.
- Integration connection states.
- Relevant Places results.
- Clear errors and retry opportunities.

Never expose:

- Private receipts.
- Internal credentials.
- OAuth tokens.
- Unverified evidence.
- Raw internal model reasoning.

## 11.3 Inline Places Results

When a Places request succeeds:

- Render the relevant structured place results inline in the conversation.
- Display verified location information.
- Connect the result to the interactive map.
- Synchronise map markers and selected results.
- Support place detail panels.
- Preserve attribution.

Do not render fabricated or unverified places.

If a Places operation fails, display a useful, safe error instead of an empty success response.

## 11.4 Google Maps UI

The map must:

- Load lazily.
- Use the configured Map ID.
- Use Advanced Markers.
- Handle missing browser configuration.
- Handle API failures.
- Support responsive layouts.
- Display markers only for valid structured results.

Do not require the map to be permanently populated. It should populate when a successful location search returns results.

## 11.5 OAuth UI

When an integration is disconnected:

- Display an appropriate Connect action.
- Open the trusted authorisation flow.
- Preserve the original request.
- Return to the dashboard after authorisation.
- Resume Gmail reads once through the server-owned pending request; retain explicit retry for failed/expired resumptions and for other integrations.

Do not silently lose the user's pending request.

## 11.6 Frontend Security

Use Next.js as a controlled Backend-for-Frontend.

The browser must never receive:

- Google OAuth client secrets.
- OAuth access tokens.
- Refresh tokens.
- OpenAI API keys.
- Server-side Maps keys.
- Private workflow receipts.

Only the public Maps configuration may be exposed.

Keep server-only code and credentials on the server. Prefer Server Components by default and restrict Client Components to interactive UI requirements.

## 11.7 Contextual workspaces

The dashboard provides a conversation panel and contextual workspaces for
Email, Calendar, Documents, Places, recent activity, and settings. Only an
accepted, structured Gmail or Places result may automatically open its
workspace. Switching views preserves the in-memory conversation and selected
result; mobile layouts show one workspace at a time with an explicit route
back to the conversation.

The Email workspace accepts a bounded, validated frontend projection derived
only from authorized observations and private receipts. Null means
the provider did not return a field; it must never be rendered as fabricated
content. Email selections require a short-lived server-owned capability bound
to the browser OAuth session, conversation, and observed message identifiers.

The Places workspace uses the accepted map projection as the sole source of
cards and map markers. Card and Advanced Marker selection remain synchronized.
Search results use numbered Advanced Markers; the device marker remains visually
distinct. Generic category searches may use Nearby Search with a 5 km trusted
restriction, while named businesses and arbitrary terms use Text Search with a
5 km bias when a saved device location is available.
For a nearby follow-up around a selected place, the server obtains coordinates
only from the short-lived selected-place capability; client or model supplied
coordinates cannot replace them. A UI anchor marker may render only that
already verified selected place. A named landmark without a selected verified
result is a text-search input, never trusted coordinate evidence.

Reference:
https://nextjs.org/docs/app/getting-started/server-and-client-components

Reference:
https://nextjs.org/docs/app/guides/environment-variables

---

# 12. Async and Performance Standards

Async-first development is mandatory.

Use:

- asyncio.
- asyncio.TaskGroup.
- asyncio.Semaphore.
- Async HTTP clients.
- Async MCP clients.
- Explicit timeouts.
- Cancellation handling.

Use `asyncio.to_thread` for appropriate blocking I/O.

Avoid unbounded parallel requests.

Use concurrency limits and bounded retries.

Never retry non-idempotent actions blindly.

All background work must have observable lifecycle and failure reporting.

---

# 13. Security and Privacy

- Never commit secrets.
- Keep `.env` ignored.
- Maintain `.env.example`.
- Never expose OAuth tokens.
- Never expose server-side Maps credentials.
- Never log email bodies.
- Never log precise user location unnecessarily.
- Apply least-privilege permissions.
- Validate external inputs.
- Treat emails, documents and Places content as untrusted.
- Protect against prompt injection.
- Never execute arbitrary model-generated shell commands.
- Preserve audit metadata.
- Apply API rate limits.
- Validate file types and sizes.
- Require human approval for consequential operations.

Do not weaken security to make the UI appear functional.

---

# 14. Testing and Verification

All claims must be supported by actual execution results.

Backend checks:

- `uv lock --check`
- `uv run pytest -q`
- `uv run ruff check .`

Frontend checks:

- `npm run typecheck`
- `npm run lint`
- `npm test`
- `npm run build`

Also run:

- `git diff --check`
- Relevant integration tests.
- Security regression tests.
- OAuth flow tests.
- Places permission tests.
- Supervisor conversational-path tests.
- Supervisor actionable-request tests.
- Authorized workflow and receipt provenance tests.

## Required conversation regression tests

Test at minimum:

1. `Hi there` → natural greeting, no task plan.
2. `How are you?` → natural response, no tools.
3. `What is RAG?` → direct answer, no specialist.
4. `Check my email` without OAuth → Gmail Connect action.
5. `Check my email` with OAuth → actual read-only Gmail workflow.
6. `Find a coffee shop near me` without location consent → request consent or manual locality.
7. Nearby search with consent → trusted coordinates and Places execution.
8. Failed model invocation → failed status.
9. Failed Places request → safe error.
10. Successful Places request → verified results and inline UI.
11. Follow-up request → preserve available conversation context.
12. Authorization or specialist failure → no false success.

## Manual browser acceptance

Automated tests cannot replace browser verification.

Manually inspect:

- Chat behaviour.
- OAuth connection.
- Pending request recovery.
- Map loading.
- Advanced Markers.
- Place result synchronisation.
- Place detail panels.
- Responsive layout.
- Error and fallback states.

---

# 15. Codex Skills and Workflow

Before implementation inspect `.agents/skills/`.

Available skills include:

- `python-async-engineering`
- `fastapi-backend-engineering`
- `nextjs-frontend-engineering`
- `langgraph-agent-orchestration`
- `mcp-server-engineering`
- `python-concurrency-threading`
- `agent-testing-evaluation`

Load relevant skills only.

For every task:

1. Read this AGENTS.md.
2. Inspect repository status.
3. Read relevant skills.
4. Inspect existing code.
5. Verify installed dependency versions.
6. Consult official documentation when necessary.
7. Produce a design and implementation plan.
8. Identify risks.
9. Implement incrementally.
10. Run relevant tests.
11. Update documentation.
12. Report actual results.

Do not invent framework APIs.

Do not modify unrelated code.

---

# 16. Project Milestones

## Milestone 0 — Foundation

Completed.

## Milestone 1 — Supervisor and Personal Agent

### Phase 1.1–1.4
Agent contracts, Supervisor, Personal Agent and historical evaluation contracts.

Implemented; the evaluator is not part of the current execution runtime.

### Phase 1.5
Google OAuth.

Implemented; live account acceptance remains dependent on human verification.

### Phase 1.6
Gmail MCP.

Implemented; live account acceptance remains outstanding.

### Phase 1.7
Calendar MCP.

Implemented; live account acceptance remains outstanding.

### Phase 1.8
Google Documents integration.

Implemented for supported Google Documents operations.

Local PDF/DOCX/OCR capabilities remain outstanding.

### Phase 1.9
Google Maps and Places.

Implemented.

Live browser map and Advanced Marker verification remain outstanding.

### Phase 1.10
Integration and Acceptance.

Implemented continuation includes:

- Natural greetings without unnecessary planning.
- Bounded tool-free general conversation.
- Honest model failure reporting.
- Fixed incremental OAuth Connect actions.
- Dashboard return after OAuth.
- Pending request preservation.
- Explicit location consent.
- Browser-supplied coordinates bound into server-owned nearby-search scope; manual localities use text search.
- Inline Places search projections gated on receipt/evidence checks; details, hours and photos currently use separate UI requests.
- Structured safe Places errors.
- Safe operational logs.
- Local-host and cookie continuity improvements.
- Updated manual testing documentation.

Latest reported automated verification:

- Backend: 287 passed.
- Ruff lint: passed.
- Frontend TypeScript: passed.
- Frontend tests: 9 passed.
- Frontend lint: passed.
- Production build: passed.
- Dependency checks: passed.
- `git diff --check`: passed at the time of that earlier report; rerun for the current worktree.

Known outstanding items:

- Live OAuth consent and account testing.
- Live Gmail/Calendar/Documents retrieval.
- Browser visual map verification.
- Local PDF/DOCX/OCR implementation.
- Complete Milestone 1 acceptance.

**Do not start Milestone 2 until Milestone 1 is formally accepted.**

## Milestone 2 — Career and Coding Agents

Deferred.

### Phase 2.1 — Career Agent

- Job discovery.
- Job relevance evaluation.
- Job alert monitoring.
- CV analysis.
- CV updates and versioning.
- Application tracking.
- Interview preparation.
- Career research.

### Phase 2.2 — Coding Agent

- Repository analysis.
- GitHub integration.
- Codebase search.
- Implementation planning.
- Code review.
- Test execution.
- Pull request preparation.

### Phase 2.3 — Evaluation

- Career benchmarks.
- Coding benchmarks.
- Specialist permissions.
- Tool execution validation.

## Milestone 3 — Finance Agent

Deferred.

## Milestone 4 — Memory, RAG and Persistent Infrastructure

Deferred.

Includes:

- PostgreSQL.
- Qdrant.
- Persistent LangGraph checkpoints.
- Encrypted OAuth token storage.
- Long-term memory.
- RAG.
- LlamaIndex where appropriate.

## Milestone 5 — WhatsApp Communication

Deferred.

## Milestone 6 — Voice Assistant

Deferred.

## Milestone 7 — Reliability and Hardening

Deferred.

---

# 17. Milestone Scope Enforcement

The current authorised milestone remains:

**Milestone 1 — Supervisor and Personal Agent.**

Codex must not begin Milestones 2–7 unless explicitly authorised and all predecessor acceptance gates have passed.

Do not silently expand scope.

Do not introduce PostgreSQL, Qdrant, general persistent encrypted storage or RAG before Milestone 4. The approved Gmail-only native Keychain store is the sole current storage exception.

Do not implement local PDF/DOCX/OCR without explicit scope approval.

If a requirement cannot be completed within the current milestone, document the dependency and propose a separate phase.

---

# 18. Git and Change Management

- Preserve existing uncommitted work.
- Never discard user changes.
- Inspect `git status` before editing.
- Avoid unrelated formatting changes.
- Do not create commits unless explicitly authorised.
- Do not reset, clean or force-push.
- Report the current branch and HEAD.
- Report modified and untracked files.

---

# Final Engineering Principle

## Remediation status — 21 November 2026

On 24 November 2026 an isolated Chrome run at the configured local origin
showed Google's `BillingNotEnabledMapError` at desktop, tablet and mobile
widths. A nearby request with simulated, browser-authorized device coordinates
reached the authorized Places tool; Google Places returned HTTP 403 and the
workflow reported failure without results. The precise cause of that Places
403 remains unconfirmed. Live markers and selected-place follow-up therefore
remain unaccepted. The in-memory TODO tracker now uses authorized receipt
provenance; see `docs/supervisor-planning.md` for its execution boundaries.

The Places workspace now mounts its Google map before search results exist,
with a Karachi fallback center that does not request location permission. The
Maps core library supplies `LatLngBounds`; Google authentication failures
produce an actionable message. An earlier browser run observed
`ApiNotActivatedMapError`; after the asynchronous loader was corrected, a fresh
browser session loaded Google basemap tiles, controls and attribution at
desktop, tablet and mobile widths. A live agent-driven search failed and
marker interaction remains unverified; do not claim full Places acceptance.
The live search first failed closed on model-generated query terms, then
exceeded the bounded result size. The server now normalizes a text search to
the user's request before scope authorization and returns a truncated set of
real results when needed. A subsequent live model-driven run still ended in
evaluator rejection after repeated tool calls. The current remediation removes
the evaluator gate; live end-to-end acceptance must be verified again.

Frontend health checks retry failed checks with capped exponential backoff and
recheck when the window regains focus or browser connectivity. Gmail list
responses are condensed in the conversation while the accepted structured
result remains in the Email workspace. Sanitized HTML renders in a sandboxed,
network-blocked iframe; message content is bounded and truncation is signalled.
Live OAuth/Gmail acceptance and attachment-download browser acceptance remain
outstanding. Selected-email chat uses a bounded Gmail snippet and keeps the full
available body in the Email workspace. A POST event stream now carries fixed, non-sensitive
observed workflow and tool events; terminal status is emitted after the final
response is known. Browser-to-proxy cancellation and live integration activity
still require end-to-end acceptance. Calendar and Documents workspace projections
remain outstanding. Do not treat these outstanding items as completed.

**Igris must feel like a natural personal assistant while operating on a secure, verifiable agent architecture.**

A user should be able to say hello and receive a natural greeting, ask a question and receive an answer, or request an action and have Igris execute it through the correct specialist.

Every tool must enforce permissions. Important results must have checked provenance and be presented truthfully. Every consequential action must have an appropriate human approval boundary.

Build incrementally. Measure reliability. Never sacrifice security for autonomy.
