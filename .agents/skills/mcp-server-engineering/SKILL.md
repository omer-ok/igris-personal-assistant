---
name: mcp-server-engineering
description: Build or integrate official Python MCP SDK clients and servers for Igris assistant tools and their transports.
---

# MCP engineering for Igris

Inspect Igris's existing server, agent-tool adapters, configuration, dependency versions, and tests before choosing an integration. The intended assistant uses MCP tools behind its agent/backend boundary; do not presume a particular repository layout. Consult the official SDK documentation for the installed major version: v2 uses `MCPServer` and `Client`; v1 has different APIs. Do not copy deprecated imports across versions.

- Define small, typed tools with clear docstrings, validated inputs, and structured results. Treat all model-provided arguments and remote responses as untrusted. Authenticate and authorize access per user, scope credentials, sanitize errors/logs, and use explicit network and filesystem allowlists where applicable.
- Use async I/O for network tools. Apply bounded timeouts, preserve cancellation, and close clients/transports with async context managers; manage shared resources in the server or hosting application's lifespan. Never call synchronous `run()` from a running event loop.
- Prefer Streamable HTTP for new remote integrations and stdio for local subprocesses; keep protocol stdout clean for stdio. Restrict origins/hosts and authenticate exposed HTTP endpoints. When embedding in FastAPI, follow the installed SDK's ASGI mounting and lifespan instructions. Legacy SSE transport is for compatibility only.
- Distinguish transport/protocol failures from tool errors (`is_error`); surface safe, actionable failures. Do not blindly retry mutations. Bound concurrency and response sizes, and avoid blocking the event loop with synchronous libraries.

Example using the official SDK v2 high-level server and in-process async client (use project-specific implementations for real tools):

```python
import asyncio

from mcp import Client
from mcp.server import MCPServer

mcp = MCPServer("Igris")

@mcp.tool()
async def describe_task(task: str) -> dict[str, str]:
    """Return a normalized task description."""
    return {"task": task.strip()}

async def check_tool() -> None:
    async with Client(mcp) as client:
        async with asyncio.timeout(5):
            result = await client.call_tool("describe_task", {"task": " review notes "})
        if result.is_error:
            raise RuntimeError("MCP tool failed")
        assert result.structured_content == {"task": "review notes"}
```

Test actual protocol discovery, schemas and calls with an in-process or mock server, then exercise the chosen HTTP or stdio transport and lifecycle. Cover invalid inputs, authorization, tool errors, connection loss, timeout, cancellation, and cleanup; verify no credentials appear in outputs or logs.

Official references: [SDK](https://py.sdk.modelcontextprotocol.io/), [client transports](https://py.sdk.modelcontextprotocol.io/client/transports/), [migration guide](https://py.sdk.modelcontextprotocol.io/migration/).
