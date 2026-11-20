"""Async, bounded read-only Google Calendar API client.

All endpoints are fixed. Event data is parsed into small typed contracts before
it reaches the specialist boundary; OAuth access tokens remain method-local
HTTP headers and never enter contracts, logs, exceptions, or return values.
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
from pydantic import Field, ValidationError

from app.contracts import Contract
from app.integrations.google.calendar.schemas import (
    CalendarAllDayTime,
    CalendarAttendee,
    CalendarBusyPeriod,
    CalendarConferenceSummary,
    CalendarEvent,
    CalendarEventPage,
    CalendarFreeBusyEntry,
    CalendarFreeBusyResult,
    CalendarGetCalendarInput,
    CalendarGetEventInput,
    CalendarGetFreeBusyInput,
    CalendarListCalendarsInput,
    CalendarListEventsInput,
    CalendarListPage,
    CalendarMetadata,
    CalendarSearchEventsInput,
    CalendarTimedTime,
    CalendarUntrustedText,
)

CALENDAR_API_ORIGIN = "https://www.googleapis.com/calendar/v3"
_MAX_EVENT_DESCRIPTION_CHARS = 2_048
_MAX_EVENT_TEXT_CHARS = 512
_MAX_ATTENDEE_TEXT_CHARS = 256
_MAX_ATTENDEES = 10
_MAX_RECURRENCE = 4
_MAX_CALENDARS = 25
_MAX_EVENTS = 10
_MAX_BUSY_PERIODS = 50
_MAX_PAGE_SERIALIZED_BYTES = 48_000
_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9@._+\-#]+")
_ERROR_CODE_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

Sleep = Callable[[float], Awaitable[None]]


class CalendarClientLimits(Contract):
    """Bounds remote Calendar response size, retries, and concurrency."""

    request_timeout_seconds: float = Field(default=10, gt=0, le=60)
    max_response_bytes: int = Field(default=524_288, strict=True, ge=4_096, le=2_000_000)
    max_concurrency: int = Field(default=2, strict=True, ge=1, le=10)
    max_retries: int = Field(default=2, strict=True, ge=0, le=3)
    retry_base_seconds: float = Field(default=1, gt=0, le=10)
    retry_max_seconds: float = Field(default=8, gt=0, le=60)


class CalendarApiError(Exception):
    """Closed, non-sensitive upstream failure for Calendar operations."""

    def __init__(self, code: str, *, retryable: bool = False) -> None:
        self.code = code
        self.retryable = retryable
        super().__init__(code)


class CalendarHttpLogRedactionFilter(logging.Filter):
    """Remove Calendar query strings and resource IDs from httpx access logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 2:
            return True
        target = args[1]
        try:
            parsed = urlsplit(str(target))
        except ValueError:
            return True
        if (
            parsed.scheme == "https"
            and parsed.netloc == "www.googleapis.com"
            and parsed.path.startswith("/calendar/v3/")
        ):
            record.args = (
                *args[:1],
                "https://www.googleapis.com/calendar/v3/[redacted]",
                *args[2:],
            )
        return True


class CalendarApiClient:
    """Read-only Calendar v3 client with one sanctioned free/busy POST query."""

    def __init__(
        self,
        *,
        limits: CalendarClientLimits | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if not callable(sleep):
            raise TypeError("sleep must be an async callable")
        self.limits = limits or CalendarClientLimits()
        self._client = http_client or httpx.AsyncClient(follow_redirects=False)
        self._owns_client = http_client is None
        self._sleep = sleep
        self._semaphore = asyncio.Semaphore(self.limits.max_concurrency)
        logger = logging.getLogger("httpx")
        if not any(isinstance(item, CalendarHttpLogRedactionFilter) for item in logger.filters):
            logger.addFilter(CalendarHttpLogRedactionFilter())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def list_calendars(
        self, access_token: str, request: CalendarListCalendarsInput
    ) -> CalendarListPage:
        payload = await self._request_json(
            access_token,
            "GET",
            "/users/me/calendarList",
            {
                "maxResults": request.max_results,
                "pageToken": request.page_token,
                "showDeleted": "false",
                "showHidden": "false",
                "fields": (
                    "items(id,summary,description,location,timeZone,primary,accessRole),"
                    "nextPageToken"
                ),
            },
        )
        raw_items = _required_list(payload, "items")
        if len(raw_items) > request.max_results:
            raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
        calendars = tuple(_parse_calendar(item) for item in raw_items)
        return CalendarListPage(
            calendars=calendars,
            next_page_token=_page_token(payload.get("nextPageToken")),
        )

    async def get_calendar(
        self, access_token: str, request: CalendarGetCalendarInput
    ) -> CalendarMetadata:
        # CalendarList.get uses only calendar.calendarlist.readonly. The more
        # general Calendars.get endpoint would require an unnecessary scope.
        payload = await self._request_json(
            access_token,
            "GET",
            f"/users/me/calendarList/{_quote_identifier(request.calendar_id)}",
            {
                "fields": "id,summary,description,location,timeZone,primary,accessRole",
            },
        )
        calendar = _parse_calendar(payload)
        if calendar.calendar_id != request.calendar_id:
            raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
        return calendar

    async def list_events(
        self, access_token: str, request: CalendarListEventsInput
    ) -> CalendarEventPage:
        return await self._event_page(access_token, request, query=None)

    async def search_events(
        self, access_token: str, request: CalendarSearchEventsInput
    ) -> CalendarEventPage:
        return await self._event_page(access_token, request, query=request.query)

    async def get_event(self, access_token: str, request: CalendarGetEventInput) -> CalendarEvent:
        payload = await self._request_json(
            access_token,
            "GET",
            (
                f"/calendars/{_quote_identifier(request.calendar_id)}/events/"
                f"{_quote_identifier(request.event_id)}"
            ),
            {"fields": _event_fields()},
        )
        event = _parse_event(payload, request.calendar_id)
        if event.event_id != request.event_id:
            raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
        return event

    async def get_free_busy(
        self, access_token: str, request: CalendarGetFreeBusyInput
    ) -> CalendarFreeBusyResult:
        if request.time_min is None or request.time_max is None or request.time_zone is None:
            raise CalendarApiError("CALENDAR_MALFORMED_REQUEST")
        payload = await self._request_json(
            access_token,
            "POST",
            "/freeBusy",
            {},
            json_body={
                "timeMin": _rfc3339(request.time_min),
                "timeMax": _rfc3339(request.time_max),
                "timeZone": request.time_zone,
                "calendarExpansionMax": len(request.calendar_ids),
                "items": [{"id": item} for item in request.calendar_ids],
            },
        )
        return _parse_free_busy(payload, request)

    async def _event_page(
        self,
        access_token: str,
        request: CalendarListEventsInput | CalendarSearchEventsInput,
        *,
        query: str | None,
    ) -> CalendarEventPage:
        if request.time_min is None or request.time_max is None:
            raise CalendarApiError("CALENDAR_MALFORMED_REQUEST")
        params: dict[str, object] = {
            "timeMin": _rfc3339(request.time_min),
            "timeMax": _rfc3339(request.time_max),
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": request.max_results,
            "pageToken": request.page_token,
            "fields": f"items({_event_fields()}),nextPageToken,timeZone",
        }
        if query is not None:
            params["q"] = query
        payload = await self._request_json(
            access_token,
            "GET",
            f"/calendars/{_quote_identifier(request.calendar_id)}/events",
            params,
        )
        raw_items = _required_list(payload, "items")
        if len(raw_items) > request.max_results:
            raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
        events: list[CalendarEvent] = []
        truncated = False
        for raw_event in raw_items:
            event = _parse_event(raw_event, request.calendar_id)
            candidate = CalendarEventPage(
                calendar_id=request.calendar_id,
                calendar_time_zone=_time_zone(payload.get("timeZone")),
                events=(*events, event),
                next_page_token=_page_token(payload.get("nextPageToken")),
                events_truncated=False,
            )
            if len(candidate.model_dump_json().encode("utf-8")) > _MAX_PAGE_SERIALIZED_BYTES:
                truncated = True
                break
            events.append(event)
        return CalendarEventPage(
            calendar_id=request.calendar_id,
            calendar_time_zone=_time_zone(payload.get("timeZone")),
            events=tuple(events),
            next_page_token=_page_token(payload.get("nextPageToken")),
            events_truncated=truncated,
        )

    async def _request_json(
        self,
        access_token: str,
        method: Literal["GET", "POST"],
        path: str,
        params: dict[str, object],
        *,
        json_body: dict[str, object] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(access_token, str) or not access_token or len(access_token) > 8_192:
            raise CalendarApiError("CALENDAR_AUTHORIZATION_REQUIRED")
        safe_to_retry = method == "GET" or path == "/freeBusy"
        for attempt in range(self.limits.max_retries + 1):
            try:
                status, payload, headers = await self._request_once(
                    access_token, method, path, params, json_body
                )
            except CalendarApiError as exc:
                if not safe_to_retry or not exc.retryable or attempt >= self.limits.max_retries:
                    raise
                await self._sleep(self._backoff_seconds(attempt, None))
                continue
            if 200 <= status < 300:
                if not isinstance(payload, dict):
                    raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
                return payload
            retryable = status in {429, 500, 502, 503, 504} or (
                status == 403
                and _error_reason(payload) in {"rateLimitExceeded", "userRateLimitExceeded"}
            )
            if safe_to_retry and retryable and attempt < self.limits.max_retries:
                await self._sleep(self._backoff_seconds(attempt, headers.get("retry-after")))
                continue
            if status == 401:
                raise CalendarApiError("CALENDAR_AUTHORIZATION_REQUIRED")
            if status == 404:
                raise CalendarApiError("CALENDAR_NOT_FOUND")
            if retryable:
                raise CalendarApiError(
                    "CALENDAR_RATE_LIMITED" if status in {403, 429} else "CALENDAR_UPSTREAM_ERROR"
                )
            raise CalendarApiError("CALENDAR_REQUEST_FAILED")
        raise CalendarApiError("CALENDAR_UPSTREAM_ERROR")

    async def _request_once(
        self,
        access_token: str,
        method: Literal["GET", "POST"],
        path: str,
        params: dict[str, object],
        json_body: dict[str, object] | None,
    ) -> tuple[int, object, dict[str, str]]:
        try:
            async with self._semaphore:
                async with asyncio.timeout(self.limits.request_timeout_seconds):
                    headers = {
                        "Authorization": f"Bearer {access_token}",
                        "Accept": "application/json",
                    }
                    if method == "POST":
                        headers["Content-Type"] = "application/json"
                    async with self._client.stream(
                        method,
                        f"{CALENDAR_API_ORIGIN}{path}",
                        params=params,
                        json=json_body,
                        headers=headers,
                    ) as response:
                        content_length = response.headers.get("content-length")
                        if content_length is not None:
                            try:
                                if int(content_length) > self.limits.max_response_bytes:
                                    raise CalendarApiError("CALENDAR_RESPONSE_TOO_LARGE")
                            except ValueError:
                                raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None
                        chunks: list[bytes] = []
                        size = 0
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > self.limits.max_response_bytes:
                                raise CalendarApiError("CALENDAR_RESPONSE_TOO_LARGE")
                            chunks.append(chunk)
                        raw = b"".join(chunks)
                        response_headers = {
                            key.lower(): value for key, value in response.headers.items()
                        }
                        status = response.status_code
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise CalendarApiError("CALENDAR_TIMEOUT", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise CalendarApiError("CALENDAR_NETWORK_ERROR", retryable=True) from exc
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if not 200 <= status < 300:
                payload = {}
            else:
                raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None
        return status, payload, response_headers

    def _backoff_seconds(self, attempt: int, retry_after: str | None) -> float:
        if retry_after is not None:
            try:
                parsed = float(retry_after)
            except ValueError:
                parsed = 0
            if parsed > 0:
                return min(parsed, self.limits.retry_max_seconds)
        return min(self.limits.retry_base_seconds * (2**attempt), self.limits.retry_max_seconds)


def _event_fields() -> str:
    return (
        "id,status,summary,description,location,start,end,recurringEventId,originalStartTime,"
        "recurrence,attendees(email,displayName,responseStatus),"
        "conferenceData(conferenceSolution(name),entryPoints(entryPointType))"
    )


def _quote_identifier(value: str) -> str:
    return quote(value, safe="")


def _required_identifier(value: object) -> str:
    if not isinstance(value, str) or _IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    return value


def _required_list(payload: dict[str, Any], key: str) -> list[object]:
    value = payload.get(key, [])
    if not isinstance(value, list):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    return value


def _page_token(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 1_024 or "\n" in value:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    return value


def _time_zone(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    try:
        return value if CalendarMetadata(time_zone=value, calendar_id="primary").time_zone else None
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _untrusted_text(value: object, maximum: int) -> CalendarUntrustedText:
    if not isinstance(value, str):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    return CalendarUntrustedText(text=value[:maximum], truncated=len(value) > maximum)


def _optional_untrusted_text(value: object, maximum: int) -> CalendarUntrustedText | None:
    return None if value is None else _untrusted_text(value, maximum)


def _parse_calendar(payload: object) -> CalendarMetadata:
    if not isinstance(payload, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    try:
        return CalendarMetadata(
            calendar_id=_required_identifier(payload.get("id")),
            summary=_optional_untrusted_text(payload.get("summary"), _MAX_EVENT_TEXT_CHARS),
            description=_optional_untrusted_text(
                payload.get("description"), _MAX_EVENT_DESCRIPTION_CHARS
            ),
            location=_optional_untrusted_text(payload.get("location"), _MAX_EVENT_TEXT_CHARS),
            time_zone=_time_zone(payload.get("timeZone")),
            primary=_strict_bool_or_default(payload.get("primary"), False),
            access_role=_optional_untrusted_text(payload.get("accessRole"), 64),
        )
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_event(payload: object, calendar_id: str) -> CalendarEvent:
    if not isinstance(payload, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    raw_recurrence = payload.get("recurrence", [])
    if not isinstance(raw_recurrence, list) or any(
        not isinstance(item, str) for item in raw_recurrence
    ):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    raw_attendees = payload.get("attendees", [])
    if not isinstance(raw_attendees, list):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    try:
        return CalendarEvent(
            event_id=_required_identifier(payload.get("id")),
            calendar_id=calendar_id,
            status=_optional_untrusted_text(payload.get("status"), 64),
            summary=_optional_untrusted_text(payload.get("summary"), _MAX_EVENT_TEXT_CHARS),
            description=_optional_untrusted_text(
                payload.get("description"), _MAX_EVENT_DESCRIPTION_CHARS
            ),
            location=_optional_untrusted_text(payload.get("location"), _MAX_EVENT_TEXT_CHARS),
            start=_parse_event_time(payload.get("start")),
            end=_parse_event_time(payload.get("end")),
            recurring_event_id=(
                _required_identifier(payload["recurringEventId"])
                if payload.get("recurringEventId") is not None
                else None
            ),
            original_start_time=(
                _parse_event_time(payload["originalStartTime"])
                if payload.get("originalStartTime") is not None
                else None
            ),
            recurrence=tuple(
                _untrusted_text(item, _MAX_EVENT_TEXT_CHARS)
                for item in raw_recurrence[:_MAX_RECURRENCE]
            ),
            recurrence_truncated=len(raw_recurrence) > _MAX_RECURRENCE,
            attendees=tuple(_parse_attendee(item) for item in raw_attendees[:_MAX_ATTENDEES]),
            attendees_truncated=len(raw_attendees) > _MAX_ATTENDEES,
            conference=_parse_conference(payload.get("conferenceData")),
        )
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_event_time(value: object) -> CalendarAllDayTime | CalendarTimedTime:
    if not isinstance(value, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    has_date = "date" in value
    has_date_time = "dateTime" in value
    if has_date == has_date_time:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    time_zone = _time_zone(value.get("timeZone"))
    try:
        if has_date:
            return CalendarAllDayTime(date=value["date"], time_zone=time_zone)
        return CalendarTimedTime(date_time=value["dateTime"], time_zone=time_zone)
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_attendee(value: object) -> CalendarAttendee:
    if not isinstance(value, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    try:
        return CalendarAttendee(
            email=_optional_untrusted_text(value.get("email"), _MAX_ATTENDEE_TEXT_CHARS),
            display_name=_optional_untrusted_text(
                value.get("displayName"), _MAX_ATTENDEE_TEXT_CHARS
            ),
            response_status=_optional_untrusted_text(value.get("responseStatus"), 64),
        )
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_conference(value: object) -> CalendarConferenceSummary | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    solution = value.get("conferenceSolution")
    if solution is not None and not isinstance(solution, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    entry_points = value.get("entryPoints", [])
    if not isinstance(entry_points, list):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    types: list[CalendarUntrustedText] = []
    for entry in entry_points[:4]:
        if not isinstance(entry, dict):
            raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
        entry_type = entry.get("entryPointType")
        if entry_type is not None:
            types.append(_untrusted_text(entry_type, 64))
    try:
        return CalendarConferenceSummary(
            provider=(
                _optional_untrusted_text(solution.get("name"), _MAX_EVENT_TEXT_CHARS)
                if solution is not None
                else None
            ),
            entry_point_types=tuple(types),
        )
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_free_busy(
    payload: dict[str, Any], request: CalendarGetFreeBusyInput
) -> CalendarFreeBusyResult:
    raw_calendars = payload.get("calendars")
    if not isinstance(raw_calendars, dict) or request.time_min is None or request.time_max is None:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    entries: list[CalendarFreeBusyEntry] = []
    for calendar_id in request.calendar_ids:
        raw_entry = raw_calendars.get(calendar_id)
        if not isinstance(raw_entry, dict):
            raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
        raw_busy = raw_entry.get("busy", [])
        raw_errors = raw_entry.get("errors", [])
        if not isinstance(raw_busy, list) or not isinstance(raw_errors, list):
            raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
        entries.append(
            CalendarFreeBusyEntry(
                calendar_id=calendar_id,
                busy=tuple(_parse_busy_period(item) for item in raw_busy[:_MAX_BUSY_PERIODS]),
                busy_truncated=len(raw_busy) > _MAX_BUSY_PERIODS,
                error_codes=tuple(_parse_error_code(item) for item in raw_errors[:5]),
            )
        )
    response_min = _parse_rfc3339(payload.get("timeMin"))
    response_max = _parse_rfc3339(payload.get("timeMax"))
    if response_min != request.time_min or response_max != request.time_max:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    try:
        return CalendarFreeBusyResult(
            time_min=response_min,
            time_max=response_max,
            time_zone=_time_zone(payload.get("timeZone")) or request.time_zone or "UTC",
            calendars=tuple(entries),
        )
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_busy_period(value: object) -> CalendarBusyPeriod:
    if not isinstance(value, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    try:
        return CalendarBusyPeriod(start=value.get("start"), end=value.get("end"))
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_rfc3339(value: object):
    try:
        return CalendarTimedTime(date_time=value).date_time
    except ValidationError:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE") from None


def _parse_error_code(value: object) -> str:
    if not isinstance(value, dict):
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    reason = value.get("reason")
    if not isinstance(reason, str) or _ERROR_CODE_PATTERN.fullmatch(reason) is None:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    return reason


def _strict_bool_or_default(value: object, default: bool) -> bool:
    if value is None:
        return default
    if type(value) is not bool:
        raise CalendarApiError("CALENDAR_MALFORMED_RESPONSE")
    return value


def _rfc3339(value) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise CalendarApiError("CALENDAR_MALFORMED_REQUEST")
    return value.isoformat()


def _error_reason(payload: object) -> str | None:
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    errors = error.get("errors")
    if not isinstance(errors, list):
        return None
    for item in errors:
        if isinstance(item, dict) and isinstance(item.get("reason"), str):
            return item["reason"]
    return None
