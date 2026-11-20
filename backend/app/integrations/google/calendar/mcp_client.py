"""Typed Personal-Agent-facing client for the dedicated Calendar MCP server."""

import asyncio
from typing import Any, TypeVar

from mcp import Client
from pydantic import BaseModel, ValidationError

from app.integrations.google.calendar.schemas import (
    CalendarEvent,
    CalendarEventPage,
    CalendarFreeBusyResult,
    CalendarGetCalendarInput,
    CalendarGetEventInput,
    CalendarGetFreeBusyInput,
    CalendarListCalendarsInput,
    CalendarListEventsInput,
    CalendarListPage,
    CalendarMetadata,
    CalendarSearchEventsInput,
)
from app.integrations.google.calendar.service import CalendarService
from app.mcp_servers.calendar import build_calendar_mcp_server

ResultT = TypeVar("ResultT", bound=BaseModel)
_SAFE_TOOL_ERRORS = frozenset(
    {
        "INVALID_INPUT",
        "CALENDAR_AUTHORIZATION_REQUIRED",
        "CALENDAR_NOT_FOUND",
        "CALENDAR_RATE_LIMITED",
        "CALENDAR_UPSTREAM_ERROR",
        "CALENDAR_TIMEOUT",
        "CALENDAR_NETWORK_ERROR",
        "CALENDAR_RESPONSE_TOO_LARGE",
        "CALENDAR_MALFORMED_RESPONSE",
        "CALENDAR_MALFORMED_REQUEST",
        "CALENDAR_REQUEST_FAILED",
    }
)


class CalendarMCPError(Exception):
    """Sanitized MCP error which contains no provider or calendar content."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class CalendarMCPClient:
    """Narrow client for one trusted Calendar service/session.

    The Personal Agent receives only the methods here. It cannot discover an
    OAuth token, browser session, raw provider client, or mutation endpoint.
    """

    def __init__(self, service: CalendarService, *, timeout_seconds: float = 15) -> None:
        if not isinstance(service, CalendarService):
            raise TypeError("Calendar MCP client requires a trusted CalendarService")
        if not 0 < timeout_seconds <= 60:
            raise ValueError("invalid Calendar MCP timeout")
        self._server = build_calendar_mcp_server(service)
        self._timeout_seconds = timeout_seconds

    async def list_calendars(self, request: CalendarListCalendarsInput) -> CalendarListPage:
        return await self._call("list_calendars", request.model_dump(mode="json"), CalendarListPage)

    async def get_calendar(self, request: CalendarGetCalendarInput) -> CalendarMetadata:
        return await self._call("get_calendar", request.model_dump(mode="json"), CalendarMetadata)

    async def list_events(self, request: CalendarListEventsInput) -> CalendarEventPage:
        return await self._call("list_events", request.model_dump(mode="json"), CalendarEventPage)

    async def get_event(self, request: CalendarGetEventInput) -> CalendarEvent:
        return await self._call("get_event", request.model_dump(mode="json"), CalendarEvent)

    async def search_events(self, request: CalendarSearchEventsInput) -> CalendarEventPage:
        return await self._call("search_events", request.model_dump(mode="json"), CalendarEventPage)

    async def get_free_busy(self, request: CalendarGetFreeBusyInput) -> CalendarFreeBusyResult:
        return await self._call(
            "get_free_busy", request.model_dump(mode="json"), CalendarFreeBusyResult
        )

    async def tool_names(self) -> tuple[str, ...]:
        """Protocol discovery for deterministic diagnostics and integration tests."""

        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    tools = await client.list_tools()
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            raise CalendarMCPError("CALENDAR_MCP_TIMEOUT") from None
        except Exception:  # noqa: BLE001 - MCP internals are not exposed
            raise CalendarMCPError("CALENDAR_MCP_UNAVAILABLE") from None
        return tuple(tool.name for tool in tools.tools)

    async def _call(
        self, name: str, arguments: dict[str, Any], result_type: type[ResultT]
    ) -> ResultT:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    result = await client.call_tool(name, arguments)
            if result.is_error:
                raise CalendarMCPError(_safe_tool_error(result))
            return result_type.model_validate(result.structured_content)
        except asyncio.CancelledError:
            raise
        except CalendarMCPError:
            raise
        except TimeoutError:
            raise CalendarMCPError("CALENDAR_MCP_TIMEOUT") from None
        except (ValidationError, TypeError, ValueError):
            raise CalendarMCPError("CALENDAR_MCP_INVALID_RESPONSE") from None
        except Exception:  # noqa: BLE001 - MCP protocol errors are untrusted details
            raise CalendarMCPError("CALENDAR_MCP_UNAVAILABLE") from None


def _safe_tool_error(result: object) -> str:
    content = getattr(result, "content", ())
    if isinstance(content, list):
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip() in _SAFE_TOOL_ERRORS:
                return text.strip()
    return "CALENDAR_TOOL_FAILED"
