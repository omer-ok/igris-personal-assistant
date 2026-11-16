---
name: fastapi-backend-engineering
description: Build or change Igris's FastAPI API, lifecycle, streaming transports, and backend tests.
---

# FastAPI backend engineering

Igris is intended to connect a Next.js interface to an async agent orchestration and MCP layer. Inspect the actual app, dependency versions, contracts, and test commands before editing; do not assume routes or modules already exist.

- Keep HTTP and WebSocket handlers thin: validate inputs and outputs with typed Pydantic v2 models, inject agent services and other dependencies with `Depends`, and keep orchestration out of transport code. Use `model_validate`/`model_dump` for Pydantic v2 where needed.
- Own shared async clients and other resources in FastAPI's `lifespan` context; close them on shutdown. Await async I/O and use bounded timeouts. Offload unavoidable blocking I/O with `asyncio.to_thread`; don't run CPU-heavy work on the event loop.
- Authenticate and authorize every operation, including streams and WebSockets; validate origins where applicable, restrict CORS, bound request and message sizes, and never leak secrets or raw internal exceptions. Translate expected failures into appropriate sanitized responses while preserving cancellation.
- For one-way agent updates use SSE with a documented event schema, cancellation/disconnect cleanup, heartbeat and bounded buffering. FastAPI 0.135+ provides `fastapi.sse.EventSourceResponse`; for older installed versions use a compatible streaming implementation and correct SSE framing. For bidirectional interaction use WebSockets, handle `WebSocketDisconnect`, and release per-connection resources. Check proxy buffering and timeout settings.

Example of lifespan ownership and a typed dependency (adapt names and settings to the actual project):

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        app.state.http = client
        yield

app = FastAPI(lifespan=lifespan)

def http_client(request: Request) -> httpx.AsyncClient:
    return request.app.state.http

HttpClient = Annotated[httpx.AsyncClient, Depends(http_client)]
```

## Verify

Run the project's lint, type checks and focused pytest suite. Test validation, authorization, dependency overrides, upstream timeout/error mapping, cancellation, and resource cleanup. Exercise SSE framing/disconnect and WebSocket success, rejection and disconnect. For async tests use HTTPX `AsyncClient` with `ASGITransport`; manage app lifespan explicitly because the transport does not run it. Avoid real credentials and external services in tests.

Consult the official [lifespan](https://fastapi.tiangolo.com/advanced/events/), [async tests](https://fastapi.tiangolo.com/advanced/async-tests/), [SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events/), [WebSockets](https://fastapi.tiangolo.com/advanced/websockets/) and [Pydantic models](https://docs.pydantic.dev/latest/concepts/models/) documentation for the installed versions.
