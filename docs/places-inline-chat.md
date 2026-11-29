# Places in the Igris conversation — 29 November 2026

## Audit and implementation

The previous implementation already had five read-only Places MCP tools, a fixed-host
Places API (New) client, a shared browser Maps loader, configured Map ID, Advanced
Markers, selected-result capabilities, device-location capabilities and an SSE activity
stream. Chat linked to a standalone Places workspace. Hours/details were text-only;
photo results were not projected into chat. The location API ran immediately on a
nearby request, with no explanatory sharing step, and location metadata was discarded.

The implementation reuses those boundaries. It removes the Places navigation and
standalone search form, renders each accepted search inside its own chat message,
and keeps previous results. Existing Gmail inline cards and OAuth/Keychain are unchanged.
No Routes service, database, persistent location storage, new dependency or commit.

The minimum implementation sequence was: audit existing capabilities; extend typed
result and follow-up context; adapt location permission handling; reuse the map inside
chat; add deterministic integration tests; run real browser acceptance.

## Flow and trust

- A new device-relative request queries browser permission. `prompt` shows the inline
  explanation and **Share precise location** button. Only that action calls the native
  Geolocation API when consent has not been granted. `granted` obtains a fresh,
  one-shot high-accuracy reading. Denied, unsupported, unavailable, timeout and
  cancellation remain distinct. No `watchPosition`, automatic page-load lookup, or
  coordinate storage in local/session storage.
- Latitude, longitude, accuracy and timestamp go in the authenticated request body.
  Only validated coordinates reach the existing frozen tool scope. Raw coordinates
  stay out of prompts and logs. The browser stores only its existing opaque capability.
- Explicit localities override device bias for that search. Related follow-ups use
  the selected result's short-lived structured server context rather than assistant
  prose. Context is bounded to 256 capabilities with a five-minute lifetime. Settings can clear the browser’s Places search context; server state expires automatically. Context is
  lost on backend restart. Forgetting a valid device location also revokes that
  conversation's Places selections and clears their browser origin projections.
- Detail/hour tools bind the selected ID in trusted server code and expose no model arguments. An earlier live detail request was denied before reaching Google because the model-provided input did not match the selected scope; argument-free tools remove that unnecessary source of mismatch. Injected IDs still fail before handler invocation.
- New provider reads still run Supervisor → Personal Agent → scope/permission checks
  → registered tool → MCP → Places service → API. Shared workflow budgets, private
  receipts and completed/failed distinctions remain. The retired evaluator stays retired.
- Typed details/hours/photos are projected only from authorized receipts. Photo names
  come from observed selected-place references, are checked again by the existing
  service registry, and are fetched only on request (up to three).
- “Which one is closest?” derives an answer from validated coordinates in the stored
  result. “Directions” builds an official Maps URL for that selected destination.
  These presentation actions make no new model/provider call and claim none. The
  device origin is not embedded in an external directions URL.
- Nearby distance ordering uses the haversine formula, with metres/kilometres clearly
  labelled as straight-line measurements. Popularity/relevance requests retain API
  ranking. Missing origins never become invented distances. “Show more” expands the
  bounded request to 20 and removes previously shown IDs before response-size trimming. Seen IDs stay in bounded server context, are not sent as Google API parameters, and reset for a changed query. This is not unlimited pagination.

## UI and API costs

Inline results have a selected primary place, available rating/address/contact/hours,
directions and authorized follow-up actions, alternatives, a lazy interactive map and
a horizontal card row. Numbered Advanced Markers and cards share selection. Each
response retains its own map and selection. Maps uses the existing shared loader and
parallel library imports; offscreen results do not load another copy of the script.

Search field masks retain the existing bounded identity, coordinates, rating/count,
photo references and attribution fields. Detail requests add phone and website only
on demand. Hours and photos retain their dedicated tools. `openNow` uses Text Search;
Nearby Search has no corresponding filter. Text Search rank preference and open-now
filter pass through typed MCP inputs. No review-text field or Routes API was added.
Reviews open Google Maps; Igris makes no walking/driving-time claim.

Existing keys are SET in the ignored root `.env`; browser and server Maps keys are
distinct. Scans found no server Maps key, OpenAI key or OAuth client secret in browser
static assets. Environment files were not modified. Google Cloud restrictions cannot
be established from a non-empty key alone.

References: [Maps URLs](https://developers.google.com/maps/documentation/urls/get-started),
[Text Search](https://developers.google.com/maps/documentation/places/web-service/text-search),
[Nearby Search](https://developers.google.com/maps/documentation/places/web-service/nearby-search),
[Geolocation](https://developer.mozilla.org/en-US/docs/Web/API/Geolocation/getCurrentPosition).

## Verification

Latest complete run: **481 backend tests; 47 frontend tests passed.** Ruff lint and
formatting, TypeScript, ESLint, production build, `uv lock --check` and `uv pip check`
passed. The final browser checks are recorded below.

### Greeting regression reported after initial acceptance

The user's `hi their?` exposed a routing regression missed by the original `Hi there`
check. Capability selection only excluded exact casual phrases, while the later
chat classifier accepted greeting prefixes. Before reaching that classifier, short
messages could inherit Places from history—even from the assistant's own welcome
message listing available integrations. This selected the task path for a greeting.
The frontend already clears activity for each request; hiding failed activity would
not fix the routing error. Access logs showed successful HTTP streaming responses,
which do not establish successful workflow completion.

Both routing stages now share a whole-message casual detector, including the reported
typo, greeting punctuation and the Igris salutation. Only user turns establish the
fallback Places search context. Greeting-prefixed requests still select their real
capability or tool-free information path; consequential requests still require approval.
Six streaming regressions failed before this fix and passed afterward. They exercise
the real executor and ASGI endpoint after the welcome and after failed Places history,
asserting completed greetings, zero activity events, no tools and no provider access.
Five additional regressions protect mixed greeting/task requests and prevent the
assistant's capability list from creating Places search context.

After restarting both services, isolated Chrome submitted `hi their?` twice,
`Hey there!`, and `Hello, Igris!` through the actual chat UI. All rendered greetings
with no workflow timeline or location prompt and no Google requests. A real BFF
stream request with failed Places history returned HTTP 200, completed status,
zero activity events, zero tools and no error. Both health endpoints returned 200.

### Named nearby search regression

The user subsequently reported failure for `find me a kfc near me`. Access logs
showed successful model responses but no Places API request. Two live diagnostic
replays with a public test location reproduced a Personal Agent `needs_revision`
report with no tool receipts, projected as generic `SPECIALIST_FAILED`.

Named businesses use `search_places`, whereas generic categories can use
`nearby_places`. Only the latter conveyed that its location and inputs were
already bound. The text-search tool's empty input schema lacked that explanation,
and its planner did not receive the existing single-operation guidance. This left
the model able to plan preparation work or return prose without running the search.

The composition root now marks a single, argument-free, normalized Places read as
server-bound. The authorized planner requires one direct step, rejecting extra
preparation steps before specialist execution. Text-search descriptions and specialist
instructions explain the bound inputs; coordinates remain outside model prompts.
Input normalization, frozen scope checks, permissions, budgets and receipts are
unchanged. A no-tool specialist result now returns `SPECIALIST_NO_TOOL_OBSERVATION`
and logs fixed metadata only, rather than implying a provider operation ran.

The corrected live diagnostic produced a successful `search_places` receipt and
five real KFC results. Regression coverage includes the exact reported phrase,
single-operation planning guidance, rejection of preparation plans before execution,
and explicit failure with zero provider calls when the model supplies no observation.

After restart, the actual frontend chat submitted the exact KFC request in isolated
Chrome with controlled geolocation. It displayed Workflow Completed, five result
cards, one Google map and six Advanced Markers (including the search origin).
Server logs recorded Places HTTP 200; browser Google responses were 200 with no
Maps error codes. This verifies real services at a test location, not a new
measurement of the user's Mac position. Both service health endpoints returned 200.

| Scenario | Status | Evidence |
| --- | --- | --- |
| Initial page, no location lookup and no Places navigation | PASS | Isolated Chrome, connected health state, no location prompt or map request |
| Nearby request explains location sharing | PASS | Inline explanation and Share precise location; no Google request before sharing |
| Explicit locality, real Places through live agents | PASS | Five real restaurant results for the requested neighbourhood; no location prompt |
| Real Maps and Advanced Markers | PASS | Google HTTP 200, tiles and numbered markers visually inspected |
| Desktop/tablet/mobile | PASS | 1440/820/390 px; no page overflow, map widths adapt; screenshots inspected |
| Nearby search with simulated position | PASS (simulation) | Seven real provider results; simulated browser coordinate, not the user's actual position |
| Closest and directions follow-ups | PASS | Straight-line result and official selected-destination URL from stored context |
| Card ↔ marker selection | PASS | Browser card selection updated details; marker event selected the matching card |
| Photos | PASS | Three real images eventually loaded, all with attribution; a place with no photo references reported that absence truthfully |
| Permission denied | PASS | Isolated Chrome denied state showed site-settings guidance and manual location input |
| Opening hours | PASS | Live authorized hours tool returned seven weekday descriptions and rendered them inline |
| Place details | PASS | After binding the authorized selection, the live `get_place_details` receipt succeeded and details rendered inline |
| Show more | PASS | Live search returned five additional restaurants after five initial results, with zero duplicate displayed places |
| Actual Mac location and inline map | PASS — user confirmed | User tested “Find a KFC near me” in their usual Chrome and confirmed results and map appear; agent did not independently observe the native dialog |
| Greeting after Places | PASS | Live “Hi there” returned a greeting with no location prompt or Google request |
| Gmail connection prompt | PASS | Live unauthenticated Gmail request showed Connect Gmail with no location prompt |
| Gmail authenticated retrieval regression | Automated PASS; live not rerun | Full backend/frontend suites; the signed-in mailbox was not accessed during this Places task |

Screenshots for this run are under `/tmp/igris-inline-{desktop,tablet,mobile}.png`.
They contain public Places results only. No tokens or API key values were printed.
Live Google tests can incur normal API/model usage charges; they were limited to the
requested acceptance scenarios. Mocked tests do not establish live acceptance.

## Files and versions

Backend: `app/agent_runtime.py`, `app/main.py`, `app/activity.py`,
`app/place_selections.py`, new `app/places_chat.py`, Places `client.py`, `schemas.py`,
`mcp_client.py`, `app/mcp_servers/places/server.py`; new
`tests/test_places_inline_chat.py`, updated API and selected-place tests.

Frontend: `components/dashboard.tsx`, `components/places-explorer.tsx`,
`components/activity-timeline.tsx`, `lib/location.ts`, `lib/places.ts`,
`lib/contracts.ts`, `lib/activity-stream.ts`, `lib/context-workspace.ts`,
`app/globals.css`; new `tests/places-inline.test.ts`, updated location/context tests.
Documentation: `AGENTS.md`, `README.md`, this report.

Dependencies unchanged for this task: FastAPI 0.163.1, Pydantic 2.14.3,
LangChain 1.5.0, LangGraph 1.2.22, MCP 2.3.0, HTTPX 0.28.1,
Uvicorn 0.54.0; Next.js 16.4.6, React 19.2.4. The pre-existing dirty worktree,
including earlier dependency changes, is preserved. Existing HEAD `1c91b24`, branch
`main`; no commit or push. Final worktree contains 110 dirty entries (35 untracked), including substantial pre-existing work. This is Milestone 1 remediation, not Milestone 2.

## Commands and remaining limits

Executed from `backend`: `uv run --locked pytest -q`, `uv run --locked ruff check .`,
`uv run --locked ruff format --check .`, `uv lock --check`, `uv pip check`.
Executed from `frontend`: `npm test`, `npm run typecheck`, `npm run lint`,
`npm run build`. Root `git diff --check` and health checks cover final launch state.
Development startup: `PATH="/Users/omer/.nvm/versions/node/v22.19.0/bin:$PATH" python3 dev.py`.
Browser acceptance used isolated Chrome via its localhost DevTools protocol, not
mocked provider responses. Only geolocation simulation was used for agent-operated
nearby tests; the user separately confirmed their real-device search and map.

Known limits: selection/photo capabilities expire after five minutes; retrieve again
when expired. A truncated search can return fewer than the requested count. Distances
compare only returned places. Review text and travel-time estimates remain outside
scope. Native OS location accuracy depends on device/browser services. The original
signed-in Gmail account was not reopened during this Places change; Gmail regression
coverage is automated. Maps loading is lazy, so offscreen message maps initialize
when brought into view. No milestone-wide acceptance or Milestone 2 start is implied.

Final backend and frontend health checks and dashboard returned HTTP 200. Services
remain running at `http://localhost:3000` for testing; stop both with Ctrl+C in the
launcher terminal. The isolated acceptance browser was closed.
