"""Typed task context and an explicitly injected clock.

Context is a snapshot, not proof of authorization. Only trusted application code
may supply the access context to the factory; future execution boundaries must
resolve and enforce authorization from server-owned state, never from a prompt,
model output, or a deserialized context.
"""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)
]
Clock = Callable[[], datetime]
DEFAULT_TIMEZONE = "Asia/Karachi"


def system_utc_clock() -> datetime:
    """Default clock adapter for composition roots that do not inject one.

    Business paths receive a ``Clock`` dependency and never call the system
    clock themselves.  Tests supply a deterministic clock directly.
    """

    return datetime.now(UTC)


class RuntimeModel(BaseModel):
    """Immutable, closed data shared with a specialist."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PermissionCategory(StrEnum):
    READ = "read"
    PROPOSE = "propose"
    EXECUTE = "execute"


class PermissionGrant(RuntimeModel):
    permission: NonEmptyText
    category: PermissionCategory


class ApprovalPolicy(RuntimeModel):
    # Conservatively require approval for all execute actions; narrower policies
    # can be designed when actual execution exists.
    require_approval_for: frozenset[PermissionCategory] = frozenset({PermissionCategory.EXECUTE})

    @model_validator(mode="after")
    def require_execute_approval(self) -> Self:
        if PermissionCategory.EXECUTE not in self.require_approval_for:
            raise ValueError("execute actions require approval")
        return self


class TrustedAccessContext(RuntimeModel):
    """Access selected by a trusted server boundary, never by an agent request.

    This type validates structure but does not establish the provenance of its
    contents; authorization decisions must be made by the future server boundary.
    """

    permissions: tuple[PermissionGrant, ...] = ()
    approval_policy: ApprovalPolicy = Field(default_factory=ApprovalPolicy)


class MemoryReference(RuntimeModel):
    """Opaque reference only; no memory content or storage is implemented."""

    reference_id: NonEmptyText
    kind: NonEmptyText


class UserPreferences(RuntimeModel):
    language: NonEmptyText | None = None


def _zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("timezone must be a valid IANA timezone") from exc


class RuntimeContext(RuntimeModel):
    """A validated snapshot; serialized values are not authorization evidence."""

    task_id: NonEmptyText
    conversation_id: NonEmptyText
    timestamp_utc: AwareDatetime
    timestamp_local: AwareDatetime
    timezone: NonEmptyText = DEFAULT_TIMEZONE
    local_date: date
    available_permissions: tuple[PermissionGrant, ...] = ()
    approval_policy: ApprovalPolicy = Field(default_factory=ApprovalPolicy)
    preferences: UserPreferences | None = None
    memory_references: tuple[MemoryReference, ...] | None = None

    @model_validator(mode="after")
    def validate_time_snapshot(self) -> Self:
        zone = _zone(self.timezone)
        if self.timestamp_utc.utcoffset() != timedelta(0):
            raise ValueError("timestamp_utc must be in UTC")
        expected = self.timestamp_utc.astimezone(zone)
        if (
            self.timestamp_local.replace(tzinfo=None) != expected.replace(tzinfo=None)
            or self.timestamp_local.utcoffset() != expected.utcoffset()
        ):
            raise ValueError("timestamp_local must correspond to timestamp_utc and timezone")
        if self.local_date != expected.date():
            raise ValueError("local_date must correspond to timestamp_local")
        return self


def build_runtime_context(
    *,
    task_id: str,
    conversation_id: str,
    clock: Clock,
    trusted_access: TrustedAccessContext,
    timezone: str = DEFAULT_TIMEZONE,
    preferences: UserPreferences | None = None,
    memory_references: tuple[MemoryReference, ...] | None = None,
) -> RuntimeContext:
    """Build one task snapshot from a clock and server-owned access context.

    Pass a freshly resolved trusted access context per request. A model or an
    untrusted request must not construct or supply that access context.
    """
    if not isinstance(trusted_access, TrustedAccessContext):
        raise TypeError("trusted_access must be a server-provided TrustedAccessContext")
    current = clock()
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("clock must return a timezone-aware datetime")
    utc = current.astimezone(UTC)
    local = utc.astimezone(_zone(timezone))
    return RuntimeContext(
        task_id=task_id,
        conversation_id=conversation_id,
        timestamp_utc=utc,
        timestamp_local=local,
        timezone=timezone,
        local_date=local.date(),
        available_permissions=trusted_access.permissions,
        approval_policy=trusted_access.approval_policy,
        preferences=preferences,
        memory_references=memory_references,
    )
