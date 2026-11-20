"""Trusted composition of narrow Calendar tools for one Personal Agent task."""

from collections.abc import Iterable

import httpx

from app.integrations.google.calendar.client import CalendarApiClient, CalendarClientLimits
from app.integrations.google.calendar.mcp_client import CalendarMCPClient
from app.integrations.google.calendar.service import CalendarCredentialProvider, CalendarService
from app.personal.calendar import CalendarOperation, calendar_tool_specs
from app.personal.registry import PersonalToolRegistry
from app.runtime import RuntimeContext


class CalendarPersonalToolset:
    """Owns the Calendar HTTP client behind one limited tool registry."""

    def __init__(self, *, registry: PersonalToolRegistry, api_client: CalendarApiClient) -> None:
        self.registry = registry
        self._api_client = api_client

    async def aclose(self) -> None:
        await self._api_client.aclose()


def build_calendar_personal_toolset(
    *,
    oauth: CalendarCredentialProvider,
    browser_session_id: str,
    operations: Iterable[CalendarOperation],
    runtime_context: RuntimeContext,
    client_limits: CalendarClientLimits | None = None,
    http_client: httpx.AsyncClient | None = None,
    max_calls: int = 20,
    max_concurrency: int = 4,
) -> CalendarPersonalToolset:
    """Create only trusted-server-selected Calendar read tools.

    ``runtime_context`` is server-owned and supplies deterministic default
    time windows before scope authorization and receipt capture. The caller
    still binds the registry with the workflow's shared tool-call budget and
    exact frozen input authorizer.
    """

    if not isinstance(runtime_context, RuntimeContext):
        raise TypeError("Calendar tools require a trusted RuntimeContext")
    api_client = CalendarApiClient(limits=client_limits, http_client=http_client)
    service = CalendarService(
        oauth=oauth,
        browser_session_id=browser_session_id,
        client=api_client,
    )
    return CalendarPersonalToolset(
        registry=PersonalToolRegistry(
            calendar_tool_specs(
                CalendarMCPClient(service),
                operations=operations,
                runtime_context=runtime_context,
            ),
            max_calls=max_calls,
            max_concurrency=max_concurrency,
        ),
        api_client=api_client,
    )
