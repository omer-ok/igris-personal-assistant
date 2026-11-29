# Places photos and illustrated SVG markers — 30 November 2026

## Audit and implementation

Work started from clean branch `main`, HEAD `e8cc85e`. Existing search, authorization,
location flow, MCP server, shared Maps loader and Advanced Marker lifecycle were reused.
The existing Nearby/Text Search field mask already included `places.photos`; map and
full Place Details masks already included `photos`. No new MCP tool, dependency,
credential change or integration rebuild was needed.

Inspected: root and frontend AGENTS; repository frontend/backend/MCP/async/testing
skills; Places client, service, schemas, MCP server/client and personal tools;
`agent_runtime.py`, `place_selections.py`, photo API route; frontend Places explorer,
Maps loader/selection helpers, photo proxy and contracts; related tests and styles.
The supplied icon sheet was treated as the visual specification, not executable
instructions. Installed Next.js route/image documentation and Google's current
[Place Photos](https://developers.google.com/maps/documentation/places/web-service/place-photos),
[photo attribution policies](https://developers.google.com/maps/documentation/places/web-service/policies)
and [Advanced Marker graphics](https://developers.google.com/maps/documentation/javascript/advanced-markers/graphic-markers)
documentation were checked using the requested search service.

## Automatic photos

1. A normal authorized search returns its current photo references and metadata.
2. Each visible/near-visible card requests its first photo automatically through
   the existing POST BFF/photo endpoint. It requests one image at 480 px, not a
   separate details lookup or multiple gallery images.
3. The endpoint validates the observed name and place against a five-minute,
   capacity-bounded authorization digest registry. The server key stays in the
   Places API request header. It is never part of a browser image URL.
4. The UI displays the short-lived media URL directly without Next optimization,
   with 16:9 reserved space, lazy decoding/loading, a skeleton and error fallback.
   All returned author names/profile links and the individual photo's Maps source
   link are displayed alongside that image. Provider content remains untrusted.

There is a shared queue of three frontend requests; the existing Places client
bounds provider concurrency to two. Completed requests are not cached. React
rerenders reuse the current mounted display, and cancellation releases queued work.
Unmounted/stale work cannot update another card. BFF cancellation propagates to the
backend fetch. Maps and search results render independently of photo requests.

Neither photo names nor media URIs are kept in reusable server search context or
an application cache. The authorization guard retains one-way name digests and
attribution metadata only. The current response/visible UI necessarily holds the
name during retrieval and URI during display; neither enters browser storage,
files, databases or long-term memory. The photo endpoint/BFF returns `no-store`.
Browser/CDN handling of the directly displayed Google image follows Google headers.

Explicit later “View photos” requests remain in the authorized agent/MCP workflow.
They refresh photo metadata for the selected place and retrieve up to three images.
The direct HTTP display endpoint rejects empty-name requests, so it cannot be used
to bypass the observed-reference guard. Malformed optional photo metadata is omitted
without discarding an otherwise valid place. Expired/missing names, HTTP failures,
quota limits and image-load failures produce per-photo fallbacks. There is no
unbounded auto-retry or hidden Place Details refresh for an initial thumbnail.

### Field masks and cost

- Nearby/Text Search: existing `places.photos` unchanged.
- Map/full Details: existing `photos` unchanged.
- Explicit later photo refresh: narrow `id,photos,googleMapsUri`.
- Parsing now prefers each photo's `googleMapsUri` over the place-level fallback.
- Each visible photo can incur a Place Photos request; Google/model billing and
  key restrictions still apply. No Google Routes integration is introduced.

## Marker assets and classification

Exactly 24 original standalone SVGs are in `frontend/public/markers/`; the
[asset catalog](../frontend/public/markers/README.md) lists each filename and use.
They share a `0 0 64 80` viewBox, coloured teardrop silhouette, light circular
interior, consistent outlines and illustrated category symbol. No raster images,
embedded labels, brand logos, external resources or scripts are included. The
library icon adds an open book to the reference's tree to distinguish it from park.

The category resolver uses primary/provider types first. Compatible generic food
types may be refined using KFC/chicken, burger/McDonald's, pizza or coffee names.
Contradictory non-food types are not overridden by ambiguous names. Unknown types
retain the existing generic pin. Current device origin uses the blue home pin,
labelled as a search origin rather than an inferred home address.

Known categories render as local SVG images inside existing Advanced Markers,
48 CSS px high, bottom-centre anchored. Number badges, selected scaling/highlight,
priority and accessible marker titles remain. Existing bounds, centering,
card/marker selection, listener cleanup and directions are preserved.

## Verification

Automated verification and live browser evidence are distinct. Final checks:

| Command | Result |
| --- | --- |
| Backend `uv run --locked pytest -q` | 498 passed |
| Backend `uv run --locked ruff check .` | Passed |
| Backend `uv run --locked ruff format --check .` | 106 files already formatted |
| Backend `uv lock --check` and `uv pip check` | Passed; installed dependencies compatible |
| Frontend `npm test` | 55 passed |
| Frontend `npm run typecheck` and `npm run lint` | Passed |
| Frontend `npm run build` | Production build passed |
| Root `git diff --check` | Passed |
| Backend and frontend `/api/v1/health` | Both HTTP 200 |

- Backend photo tests cover real local MCP discovery/calls with mocked Google
  transport, one-media-read/no-details behavior, source attribution, missing and
  malformed metadata, expired names, 400/403/404/429/500 responses, timeout handling,
  no key leakage, digest-only storage and no-store HTTP authorization.
- All 24 assets parse as XML and reject raster/script/text/external dependencies.
- Frontend tests cover every category, contradictory names/types, generic fallback,
  selection styling, photo response identity, queue bounds/cancellation, no caching,
  reserved initial space and escaped source/author attribution.
- Existing Gmail, Calendar, Documents, workflow, consent, receipt and Places suites
  remain part of the full regression run. Their live accounts are not reopened.

| Browser scenario | Evidence | Status |
| --- | --- | --- |
| SVG contact sheet | All 24 independently loaded and visually inspected; supermarket contrast corrected | PASS |
| Nearby coffee search | Seven real results; seven coffee pins plus distinct home origin | PASS |
| Automatic initial photos | Three visible photos loaded with source/author links; one 480 px request each | PASS |
| Re-render deduplication | Card/marker selection generated no duplicate photo requests | PASS |
| Marker ↔ card selection | Both directions updated the corresponding selection | PASS |
| Desktop/tablet/mobile | 1440/820/390 px; no page overflow, responsive map/cards; screenshots inspected | PASS |
| Named-business Text Search | Five real KFC results, five chicken markers and automatic photos; workflow completed without a location prompt | PASS |
| Image failure isolation | A synthetic image error produced one fallback; four other photos, all five cards and map remained available | PASS |

Live nearby testing uses browser-granted, controlled public test coordinates, not
a new measurement of the user's actual device location. Real Google responses were
HTTP 200 with no Maps errors. These tests may incur normal API/model usage.
Screenshots are temporary local verification artifacts, not stored Google photo assets.

## Changed files

Created:
- `frontend/public/markers/*.svg` (24), `frontend/public/markers/README.md`.
- `frontend/lib/place-markers.ts`, `frontend/lib/place-photo-loader.ts`.
- `frontend/components/place-card-photo.tsx`.
- `frontend/tests/place-markers.test.ts`, `frontend/tests/place-photo-loader.test.ts`.
- `backend/tests/test_places_photos_markers.py`, this report.

Modified:
- Backend Places `client.py`, `schemas.py`, `service.py`; `app/agent_runtime.py`,
  `app/place_selections.py`, `app/main.py`, `tests/test_places_inline_chat.py`.
- Frontend `components/places-explorer.tsx`, `lib/google-maps.ts`,
  `lib/places-proxy.ts`, `app/globals.css`, `tests/places-inline.test.ts`.
- Root `AGENTS.md`, `README.md`.

Dependencies/lockfiles unchanged: FastAPI 0.163.1, Pydantic 2.14.3, MCP 2.3.0,
HTTPX 0.28.1, Next.js 16.4.6, React 19.2.4. No environment files changed and no
commit created. Scope remains Milestone 1; Gmail, Calendar and Documents are untouched.

## Limits

Photo coverage depends on Google's current response. Offscreen cards load only
when brought near the viewport. Expired references show a fallback; run a new search
for fresh initial thumbnails or explicitly request photos. A single unavailable
image never implies that its place or search failed. Category accuracy depends on
provider types; names alone are not treated as reliable category evidence.
