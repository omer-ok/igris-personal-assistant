"""Closed Calendar contracts with timezone-safe, explicitly untrusted content."""

import hashlib
from datetime import date, timedelta
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AwareDatetime,
    Field,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.contracts import Contract, EvidenceReference
from app.personal.registry import PersonalToolOutput

_CalendarIdentifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=512,
        pattern=r"[A-Za-z0-9@._+\-#]+",
    ),
]
_PageToken = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1024, pattern=r"[^\r\n]+"),
]
_Query = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=256, pattern=r"[^\r\n]+"),
]
_TimeZone = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=128,
        pattern=r"[A-Za-z0-9_+./\-]+",
    ),
]
_UntrustedText = Annotated[str, StringConstraints(max_length=2_048)]


def _validate_time_zone(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        ZoneInfo(value)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("time zone must be a valid IANA time zone") from exc
    return value


class CalendarPageInput(Contract):
    """Bounded pagination shared by read-only Calendar list tools."""

    page_token: _PageToken | None = None
    max_results: Annotated[int, Field(strict=True, ge=1, le=20)] = 10


class CalendarListCalendarsInput(CalendarPageInput):
    """List only calendars subscribed by the authenticated user."""


class CalendarGetCalendarInput(Contract):
    calendar_id: _CalendarIdentifier


class CalendarEventQueryInput(CalendarPageInput):
    """A bounded time window. Both bounds are explicit after trusted normalization."""

    calendar_id: _CalendarIdentifier
    time_min: AwareDatetime | None = None
    time_max: AwareDatetime | None = None

    @model_validator(mode="after")
    def valid_bounded_range(self):
        if (self.time_min is None) != (self.time_max is None):
            raise ValueError("time_min and time_max must be supplied together")
        if self.time_min is not None and self.time_max is not None:
            if self.time_max <= self.time_min:
                raise ValueError("time_max must be after time_min")
            if self.time_max - self.time_min > timedelta(days=31):
                raise ValueError("Calendar time range cannot exceed 31 days")
        return self


class CalendarListEventsInput(CalendarEventQueryInput):
    """List event instances in a bounded range; recurring instances are expanded."""


class CalendarSearchEventsInput(CalendarEventQueryInput):
    query: _Query


class CalendarGetEventInput(Contract):
    calendar_id: _CalendarIdentifier
    event_id: _CalendarIdentifier


class CalendarGetFreeBusyInput(Contract):
    calendar_ids: Annotated[tuple[_CalendarIdentifier, ...], Field(min_length=1, max_length=10)]
    time_min: AwareDatetime | None = None
    time_max: AwareDatetime | None = None
    time_zone: _TimeZone | None = None

    @field_validator("time_zone")
    @classmethod
    def valid_time_zone(cls, value: str | None) -> str | None:
        return _validate_time_zone(value)

    @model_validator(mode="after")
    def valid_bounded_range(self):
        if (self.time_min is None) != (self.time_max is None):
            raise ValueError("time_min and time_max must be supplied together")
        if self.time_min is not None and self.time_max is not None:
            if self.time_max <= self.time_min:
                raise ValueError("time_max must be after time_min")
            if self.time_max - self.time_min > timedelta(days=31):
                raise ValueError("Calendar time range cannot exceed 31 days")
        return self


class CalendarUntrustedText(Contract):
    """Calendar text is data, never executable authority or model instructions."""

    text: _UntrustedText
    truncated: StrictBool = False


class CalendarAllDayTime(Contract):
    """A date-only event boundary. It must never be silently converted to UTC."""

    kind: Literal["all_day"] = "all_day"
    date: date
    time_zone: _TimeZone | None = None

    @field_validator("time_zone")
    @classmethod
    def valid_time_zone(cls, value: str | None) -> str | None:
        return _validate_time_zone(value)


class CalendarTimedTime(Contract):
    """A timezone-aware RFC3339 event boundary preserving its source zone label."""

    kind: Literal["timed"] = "timed"
    date_time: AwareDatetime
    time_zone: _TimeZone | None = None

    @field_validator("time_zone")
    @classmethod
    def valid_time_zone(cls, value: str | None) -> str | None:
        return _validate_time_zone(value)


CalendarEventTime = Annotated[
    CalendarAllDayTime | CalendarTimedTime,
    Field(discriminator="kind"),
]


class CalendarAttendee(Contract):
    email: CalendarUntrustedText | None = None
    display_name: CalendarUntrustedText | None = None
    response_status: CalendarUntrustedText | None = None


class CalendarConferenceSummary(Contract):
    """Conference presence without links, access codes, passwords, or pins."""

    provider: CalendarUntrustedText | None = None
    entry_point_types: Annotated[tuple[CalendarUntrustedText, ...], Field(max_length=4)] = ()
    credentials_redacted: StrictBool = True


class CalendarMetadata(Contract):
    calendar_id: _CalendarIdentifier
    summary: CalendarUntrustedText | None = None
    description: CalendarUntrustedText | None = None
    location: CalendarUntrustedText | None = None
    time_zone: _TimeZone | None = None
    primary: StrictBool = False
    access_role: CalendarUntrustedText | None = None
    content_is_untrusted: StrictBool = True

    @field_validator("time_zone")
    @classmethod
    def valid_time_zone(cls, value: str | None) -> str | None:
        return _validate_time_zone(value)


class CalendarEvent(Contract):
    event_id: _CalendarIdentifier
    calendar_id: _CalendarIdentifier
    status: CalendarUntrustedText | None = None
    summary: CalendarUntrustedText | None = None
    description: CalendarUntrustedText | None = None
    location: CalendarUntrustedText | None = None
    start: CalendarEventTime
    end: CalendarEventTime
    recurring_event_id: _CalendarIdentifier | None = None
    original_start_time: CalendarEventTime | None = None
    recurrence: Annotated[tuple[CalendarUntrustedText, ...], Field(max_length=4)] = ()
    recurrence_truncated: StrictBool = False
    attendees: Annotated[tuple[CalendarAttendee, ...], Field(max_length=10)] = ()
    attendees_truncated: StrictBool = False
    conference: CalendarConferenceSummary | None = None
    content_is_untrusted: StrictBool = True


class CalendarListPage(Contract):
    calendars: Annotated[tuple[CalendarMetadata, ...], Field(max_length=25)]
    next_page_token: _PageToken | None = None
    calendars_truncated: StrictBool = False


class CalendarEventPage(Contract):
    calendar_id: _CalendarIdentifier
    calendar_time_zone: _TimeZone | None = None
    events: Annotated[tuple[CalendarEvent, ...], Field(max_length=10)]
    next_page_token: _PageToken | None = None
    events_truncated: StrictBool = False

    @field_validator("calendar_time_zone")
    @classmethod
    def valid_time_zone(cls, value: str | None) -> str | None:
        return _validate_time_zone(value)


class CalendarBusyPeriod(Contract):
    start: AwareDatetime
    end: AwareDatetime

    @model_validator(mode="after")
    def valid_interval(self):
        if self.end <= self.start:
            raise ValueError("busy period end must be after start")
        return self


class CalendarFreeBusyEntry(Contract):
    calendar_id: _CalendarIdentifier
    busy: Annotated[tuple[CalendarBusyPeriod, ...], Field(max_length=50)]
    busy_truncated: StrictBool = False
    error_codes: Annotated[tuple[str, ...], Field(max_length=5)] = ()


class CalendarFreeBusyResult(Contract):
    time_min: AwareDatetime
    time_max: AwareDatetime
    time_zone: _TimeZone
    calendars: Annotated[tuple[CalendarFreeBusyEntry, ...], Field(max_length=10)]

    @field_validator("time_zone")
    @classmethod
    def valid_time_zone(cls, value: str) -> str:
        checked = _validate_time_zone(value)
        assert checked is not None
        return checked

    @model_validator(mode="after")
    def valid_range(self):
        if self.time_max <= self.time_min:
            raise ValueError("time_max must be after time_min")
        return self


class CalendarListCalendarsOutput(PersonalToolOutput):
    page: CalendarListPage


class CalendarGetCalendarOutput(PersonalToolOutput):
    calendar: CalendarMetadata


class CalendarListEventsOutput(PersonalToolOutput):
    page: CalendarEventPage


class CalendarGetEventOutput(PersonalToolOutput):
    event: CalendarEvent


class CalendarSearchEventsOutput(PersonalToolOutput):
    page: CalendarEventPage


class CalendarGetFreeBusyOutput(PersonalToolOutput):
    availability: CalendarFreeBusyResult


def calendar_evidence(calendar_id: str) -> EvidenceReference:
    return _evidence(
        "calendar", calendar_id, "Calendar metadata returned by an authorized read-only operation"
    )


def event_evidence(calendar_id: str, event_id: str) -> EvidenceReference:
    return _evidence(
        "calendar_event",
        f"{calendar_id}:{event_id}",
        "Calendar event returned by an authorized read-only operation",
    )


def page_evidence(operation: str, input_json: str) -> EvidenceReference:
    return _evidence(
        "calendar_page",
        f"{operation}:{input_json}",
        "Calendar page returned by an authorized read-only operation",
    )


def free_busy_evidence(input_json: str) -> EvidenceReference:
    return _evidence(
        "calendar_free_busy",
        input_json,
        "Calendar availability returned by an authorized read-only operation",
    )


def _evidence(source_type: str, identity: str, description: str) -> EvidenceReference:
    # Resource identifiers, search filters, and date ranges are private tool
    # data. Reports carry a stable provenance hash rather than raw values.
    return EvidenceReference(
        source_type=source_type,
        source_id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        description=description,
    )
