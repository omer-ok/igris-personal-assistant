---
name: python-async-engineering
description: Implement or review asynchronous Python workflows for Igris, including concurrent API calls, cancellation, timeouts, and async HTTP clients.
---

# Python async engineering for Igris

Igris is intended to connect a FastAPI backend, agent orchestration, and MCP services. First inspect the actual code, Python version, dependency versions, and ownership of clients and tasks; do not assume paths or services exist. Check the [Python asyncio docs](https://docs.python.org/3/library/asyncio-task.html) and the installed HTTP client's official documentation for version-sensitive APIs.

- Prefer native async clients for network I/O, reuse clients within an appropriate application lifespan, configure connection and operation timeouts, and close them. Validate external responses at the boundary with typed models; keep credentials out of source, logs, and client responses. Restrict destinations when URLs can be influenced by users or tools.
- Use structured concurrency for related independent work, bound fan-out and upstream resource use, and decide explicitly whether one failure should cancel siblings or partial results are acceptable. `TaskGroup` raises an exception group for child failures. Both `TaskGroup` and `asyncio.timeout` require Python 3.11+; verify the project's supported version first.
- Propagate cancellation after cleanup; never silently swallow `CancelledError`. Apply an end-to-end deadline as well as network timeouts, and make retries bounded and safe for the operation's idempotency. Avoid synchronous I/O, `time.sleep`, or CPU-heavy work on the event loop; use an appropriate async API or offload after assessing thread safety.

Example: two required calls in parallel, sharing a caller-owned client and a total deadline. The fixed URLs stand in for trusted configured endpoints; validate the returned data before exposing or using it.

```python
import asyncio
import httpx

async def fetch_pair(client: httpx.AsyncClient) -> tuple[dict[str, object], dict[str, object]]:
    async def get_json(url: str) -> dict[str, object]:
        response = await client.get(url, timeout=5.0)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    async with asyncio.timeout(8):
        async with asyncio.TaskGroup() as group:
            first = group.create_task(get_json("https://api.example.com/first"))
            second = group.create_task(get_json("https://api.example.com/second"))
    return first.result(), second.result()
```

At the caller boundary, map timeout, HTTP, validation, and grouped failures to safe, observable errors without leaking secrets; do not turn cancellation into a normal response.

## Verify

Use the repository's configured async pytest plugin and HTTP mocks to cover success, one upstream failing, deadline expiry, cancellation and cleanup. Confirm concurrency is bounded, client resources close, and a slow operation does not stall unrelated requests. Run the relevant tests and type checks using the project's actual commands.
