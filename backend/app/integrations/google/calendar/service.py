"""Server-bound, read-only Calendar operations with private OAuth access."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from typing import Protocol, TypeVar

from app.integrations.google.auth.oauth import OAuthOperationError
from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.calendar.client import CalendarApiClient, CalendarApiError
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


class CalendarCredentialProvider(Protocol):
    """Private OAuth protocol used solely by the Calendar service."""

    async def get_access_token(
        self, *, browser_session_id: str, required_scope_groups: Iterable[ScopeGroup]
    ) -> str: ...

    async def invalidate_access_token(
        self, *, browser_session_id: str, required_scope_groups: Iterable[ScopeGroup]
    ) -> None: ...


class CalendarServiceError(Exception):
    """Closed, non-sensitive error which may cross the MCP boundary."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


ResultT = TypeVar("ResultT")


class CalendarService:
    """Read-only service bound to one trusted browser session.

    The constructor-only session ID never appears in tool input, model-visible
    contracts, MCP arguments, receipts, reports, or HTTP responses.  Each
    operation checks its narrow OAuth scope group immediately before calling
    the fixed Calendar REST client.
    """

    def __init__(
        self,
        *,
        oauth: CalendarCredentialProvider,
        browser_session_id: str,
        client: CalendarApiClient,
    ) -> None:
        if not isinstance(browser_session_id, str) or not 32 <= len(browser_session_id) <= 256:
            raise ValueError("a trusted browser session is required")
        self._oauth = oauth
        self._browser_session_id = browser_session_id
        self._client = client

    async def list_calendars(self, request: CalendarListCalendarsInput) -> CalendarListPage:
        return await self._with_credential(
            ScopeGroup.CALENDAR_LIST, lambda token: self._client.list_calendars(token, request)
        )

    async def get_calendar(self, request: CalendarGetCalendarInput) -> CalendarMetadata:
        return await self._with_credential(
            ScopeGroup.CALENDAR_LIST, lambda token: self._client.get_calendar(token, request)
        )

    async def list_events(self, request: CalendarListEventsInput) -> CalendarEventPage:
        return await self._with_credential(
            ScopeGroup.CALENDAR_EVENTS, lambda token: self._client.list_events(token, request)
        )

    async def get_event(self, request: CalendarGetEventInput) -> CalendarEvent:
        return await self._with_credential(
            ScopeGroup.CALENDAR_EVENTS, lambda token: self._client.get_event(token, request)
        )

    async def search_events(self, request: CalendarSearchEventsInput) -> CalendarEventPage:
        return await self._with_credential(
            ScopeGroup.CALENDAR_EVENTS, lambda token: self._client.search_events(token, request)
        )

    async def get_free_busy(self, request: CalendarGetFreeBusyInput) -> CalendarFreeBusyResult:
        return await self._with_credential(
            ScopeGroup.CALENDAR_FREE_BUSY,
            lambda token: self._client.get_free_busy(token, request),
        )

    async def _with_credential(
        self,
        group: ScopeGroup,
        operation: Callable[[str], Awaitable[ResultT]],
    ) -> ResultT:
        try:
            token = await self._oauth.get_access_token(
                browser_session_id=self._browser_session_id,
                required_scope_groups=(group,),
            )
        except OAuthOperationError:
            # Do not distinguish missing, expired, or revoked credentials to a
            # tool/model.  A fresh narrowly-scoped authorization is required.
            raise CalendarServiceError("CALENDAR_AUTHORIZATION_REQUIRED") from None
        try:
            return await operation(token)
        except CalendarApiError as exc:
            if exc.code == "CALENDAR_AUTHORIZATION_REQUIRED":
                await self._invalidate_after_authorization_failure(group)
            raise CalendarServiceError(exc.code) from None

    async def _invalidate_after_authorization_failure(self, group: ScopeGroup) -> None:
        try:
            await self._oauth.invalidate_access_token(
                browser_session_id=self._browser_session_id,
                required_scope_groups=(group,),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a recovery failure must not leak OAuth internals
            return
