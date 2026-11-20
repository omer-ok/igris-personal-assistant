"""Trusted composition of one Gmail session into selected Personal Agent tools.

This is application-side wiring, not an HTTP or model-facing API. A request
handler obtains the opaque browser session from its HttpOnly cookie after it
has selected the needed :class:`GmailOperation` values from trusted policy.
Neither value crosses an MCP argument, a tool schema, a report, or a model
prompt.
"""

from collections.abc import Iterable

import httpx

from app.integrations.google.gmail.client import GmailApiClient, GmailClientLimits
from app.integrations.google.gmail.mcp_client import GmailMCPClient
from app.integrations.google.gmail.service import GmailCredentialProvider, GmailService
from app.personal.gmail import GmailOperation, gmail_tool_specs
from app.personal.registry import PersonalToolRegistry


class GmailPersonalToolset:
    """Owns the local Gmail HTTP client behind a selected tool registry."""

    def __init__(self, *, registry: PersonalToolRegistry, api_client: GmailApiClient) -> None:
        self.registry = registry
        self._api_client = api_client

    async def aclose(self) -> None:
        """Release an internally owned async HTTP client, if any."""

        await self._api_client.aclose()


def build_gmail_personal_toolset(
    *,
    oauth: GmailCredentialProvider,
    browser_session_id: str,
    operations: Iterable[GmailOperation],
    client_limits: GmailClientLimits | None = None,
    http_client: httpx.AsyncClient | None = None,
    max_calls: int = 20,
    max_concurrency: int = 4,
) -> GmailPersonalToolset:
    """Create only the Gmail tools approved for one trusted specialist task.

    The resulting registry participates in the existing workflow-level
    ``ToolCallBudget`` when the Personal Agent binds it. This factory neither
    creates a budget nor grants a permission; those remain supervisor-owned.
    """

    api_client = GmailApiClient(limits=client_limits, http_client=http_client)
    service = GmailService(
        oauth=oauth,
        browser_session_id=browser_session_id,
        client=api_client,
    )
    mcp_client = GmailMCPClient(service)
    return GmailPersonalToolset(
        registry=PersonalToolRegistry(
            gmail_tool_specs(mcp_client, operations=operations),
            max_calls=max_calls,
            max_concurrency=max_concurrency,
        ),
        api_client=api_client,
    )
