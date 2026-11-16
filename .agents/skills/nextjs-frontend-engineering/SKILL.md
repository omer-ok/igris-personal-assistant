---
name: nextjs-frontend-engineering
description: Build or change Igris's Next.js App Router UI and its typed integration with the assistant backend.
---

# Next.js frontend engineering

Igris is intended to expose its assistant through a Next.js interface backed by FastAPI, agent orchestration and MCP services. Inspect the existing app, package versions, API contracts, authentication and test commands first; do not assume files or endpoints exist.

- Use App Router Server Components for server-side data access and initial rendering; add `"use client"` at the smallest boundary requiring state, effects, event handlers or browser APIs. Pass serializable props across that boundary. Keep secrets and privileged backend access on the server.
- Model requests, responses and stream events with TypeScript types and validate untrusted JSON at runtime; generated types alone do not validate data. Check HTTP status and show accessible loading, empty and error states. Match backend authentication and authorization; never embed secrets in browser bundles or logs.
- For assistant updates, agree on the backend's SSE or WebSocket event schema, render chunks incrementally, handle malformed events and errors, and clean up connections on unmount or changed input. Define completion and reconnect behavior to avoid duplicate messages. Browser `EventSource` is GET-only and cannot set arbitrary headers; use an appropriate authenticated transport if the backend requires POST or custom headers.
- Use `loading.tsx` or React `Suspense` for streamed server rendering where appropriate. Keep hooks at the top level and cancel stale fetches. Never place blocking work on the Python backend's asyncio event loop while integrating frontend requests.

Example client-side request with cancellation and runtime validation; adapt the URL and schema to the real API:

```tsx
"use client";
import { useEffect, useState } from "react";

type Status = { ready: boolean };
function isStatus(value: unknown): value is Status {
  return typeof value === "object" && value !== null &&
    "ready" in value && typeof value.ready === "boolean";
}

export function AssistantStatus() {
  const [status, setStatus] = useState<Status | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch("/api/status", { signal: controller.signal });
        if (!response.ok) throw new Error("Status request failed");
        const data: unknown = await response.json();
        if (!isStatus(data)) throw new Error("Invalid status response");
        setStatus(data);
      } catch {
        if (!controller.signal.aborted) setError(true);
      }
    }
    void load();
    return () => controller.abort();
  }, []);
  if (error) return <p role="alert">Status unavailable</p>;
  if (!status) return <p>Loading…</p>;
  return <p>{status.ready ? "Ready" : "Not ready"}</p>;
}
```

## Verify

Run the project's TypeScript, lint and focused frontend tests. Test user-visible loading, errors, malformed responses, streaming progress, completion, cancellation and reconnect behavior; cover authenticated flows and accessibility. Use browser end-to-end tests for async Server Components when unit tooling cannot support them, and mock backend services without real credentials.

Consult the official [App Router](https://nextjs.org/docs/app), [server and client components](https://nextjs.org/docs/app/getting-started/server-and-client-components), [backend integration](https://nextjs.org/docs/app/guides/backend-for-frontend), and [testing](https://nextjs.org/docs/app/guides/testing) documentation for the installed version.
