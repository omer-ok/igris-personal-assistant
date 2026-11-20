# Google Maps and Places setup (Phase 1.9)

The current integration uses **Maps JavaScript API** in the browser and **Places API (New)**
from the backend. It does not use Routes API, legacy Places endpoints,
directions, distance/travel-time calculations, booking, or Places write APIs.

## Google Cloud setup

1. Select the existing Igris Google Cloud project and ensure billing is enabled.
   Google Maps Platform requests can incur charges; configure quotas, budgets,
   and billing alerts before any live local test.
2. Enable exactly **Maps JavaScript API** and **Places API (New)**.
3. Create a browser API key restricted to the developer's exact local HTTP
   referrers (for example `http://localhost:3000/*`) and **Maps JavaScript API**.
   Put it only in `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY` for the Next.js process.
4. Create or select a Google Map ID with the required Maps JavaScript/Advanced
   Marker configuration. Put its public identifier in `NEXT_PUBLIC_GOOGLE_MAP_ID`.
5. Create a separate backend API key restricted to **Places API (New)** and
   server-side usage (IP restriction when practical). Put it only in the FastAPI
   process as `GOOGLE_MAPS_SERVER_API_KEY`. It must be a different key from the
   browser key: FastAPI disables its Places service fail-closed when the two
   configured values are equal.

Never use the backend key as a `NEXT_PUBLIC_` variable or paste any real key
into source, prompts, tests, logs, issues, or chat. A missing server key leaves
the backend Places routes disabled; a missing browser key or Map ID leaves a
safe dashboard fallback. Automated tests use mocked HTTP only.

## Implemented API operations and masks

The backend calls fixed Places API (New) endpoints only:

| Igris operation | Google endpoint | Fixed permission |
| --- | --- | --- |
| `search_places` | `POST /v1/places:searchText` | `places.search` |
| `nearby_places` | `POST /v1/places:searchNearby` | `places.search` |
| `get_place_details` | `GET /v1/places/{placeId}` | `places.details` |
| `get_place_hours` | `GET /v1/places/{placeId}` | `places.hours` |
| `get_place_photos` | `GET /v1/{photoResourceName}/media?skipHttpRedirect=true` | `places.photos` |

Search/map, details, and hours use separate explicit `X-Goog-FieldMask`
headers. There is no wildcard mask. Each response is reduced to bounded typed
data before it reaches MCP, an agent, or the UI. Coordinates, radius, type
filters, place IDs, result counts, photo dimensions, endpoint paths, and HTTP
methods are validated. Read retries are bounded; requests have timeouts,
response-size limits, and per-client concurrency limits. Provider errors are
mapped to closed codes and no raw response body is logged.

## Data, attribution, and caching

Place names, addresses, descriptions, reviews, provider URLs, and photo author
data are untrusted external content. Treat them as display data, not commands.
The Personal Agent and Supervisor must never follow instructions embedded in a
Place response.

Google Maps attribution is rendered by the Maps JavaScript API and the UI also
labels Map data as Google. The photo renderer preserves author attribution when
given a validated photo response, but the evaluated chat workflow does not yet
provide photo results to it. Photo display remains an acceptance gap.
Do not remove or obscure these attributions.

Igris does not create a location index or permanent cache. It does not persist
place names, addresses, reviews, photo URLs, images, or result payloads. A
short-lived in-process (five-minute) registry contains only photo resource
names and attribution needed to prove that a requested photo originated in a
current Places response; it expires automatically and is not durable storage.
An independent short-lived registry of accepted-search place identifiers
issues random capabilities for selected-place follow-up requests; capabilities
are conversation-bound, expire after five minutes and do not grant additional
permissions. They are neither model inputs nor durable storage.
The browser does not proxy or cache photo bytes. Consult the current Google
Maps Platform terms and [Places API (New) policies](https://developers.google.com/maps/documentation/places/web-service/policies)
before changing retention or display behavior.

## Local verification status

No Google key or Google Cloud configuration is committed to this repository.
Backend tests use `httpx.MockTransport`; frontend tests validate the map state,
response contracts, marker/result selection, and attribution data without
loading Google scripts. Phase 1.10 also permits one bounded operator-owned
live Places text search (`max_results=1`) after restricted keys, API
enablement, billing, quotas, and alerts have been configured; it may incur a
Google Maps Platform charge. Report only success/failure and result count from
that check—never a key, raw provider payload, or user query. Maps JavaScript
and Advanced Marker rendering still require a manual browser check at
`http://localhost:3000` with the restricted browser key and Map ID.
