"""Closed, server-owned Google OAuth scope groups.

There is intentionally no API that accepts an arbitrary OAuth scope string
from a browser, model, or user prompt.  A future integration selects one or
more of these named groups in trusted server code.
"""

from collections.abc import Iterable
from enum import StrEnum


class ScopeGroup(StrEnum):
    IDENTITY = "identity"
    GMAIL = "gmail"
    CALENDAR_LIST = "calendar_list"
    CALENDAR_EVENTS = "calendar_events"
    CALENDAR_FREE_BUSY = "calendar_free_busy"
    DOCUMENTS = "documents"
    DRIVE_METADATA = "drive_metadata"


SCOPE_GROUPS: dict[ScopeGroup, frozenset[str]] = {
    ScopeGroup.IDENTITY: frozenset(
        {
            "openid",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/userinfo.profile",
        }
    ),
    ScopeGroup.GMAIL: frozenset({"https://www.googleapis.com/auth/gmail.readonly"}),
    ScopeGroup.CALENDAR_LIST: frozenset(
        {"https://www.googleapis.com/auth/calendar.calendarlist.readonly"}
    ),
    ScopeGroup.CALENDAR_EVENTS: frozenset(
        {"https://www.googleapis.com/auth/calendar.events.readonly"}
    ),
    ScopeGroup.CALENDAR_FREE_BUSY: frozenset({"https://www.googleapis.com/auth/calendar.freebusy"}),
    ScopeGroup.DOCUMENTS: frozenset({"https://www.googleapis.com/auth/documents.readonly"}),
    ScopeGroup.DRIVE_METADATA: frozenset(
        {"https://www.googleapis.com/auth/drive.metadata.readonly"}
    ),
}

KNOWN_SCOPES = frozenset().union(*SCOPE_GROUPS.values())


def normalize_scope_groups(groups: Iterable[ScopeGroup]) -> frozenset[ScopeGroup]:
    """Return a non-empty closed set of known groups.

    ``ScopeGroup`` is a ``str`` subclass, so explicitly reject bare strings.
    That keeps a deserialized prompt or query value from becoming an authority
    to request OAuth permissions without a server-side conversion.
    """

    normalized: set[ScopeGroup] = set()
    for group in groups:
        if not isinstance(group, ScopeGroup):
            raise TypeError("scope groups must be selected by trusted server code")
        normalized.add(group)
    if not normalized:
        raise ValueError("at least one OAuth scope group is required")
    return frozenset(normalized)


def scopes_for_groups(groups: Iterable[ScopeGroup]) -> frozenset[str]:
    return frozenset().union(*(SCOPE_GROUPS[group] for group in normalize_scope_groups(groups)))


def fully_granted_groups(scopes: Iterable[str]) -> frozenset[ScopeGroup]:
    granted = frozenset(scopes)
    return frozenset(group for group, required in SCOPE_GROUPS.items() if required <= granted)
