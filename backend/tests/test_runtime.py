from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.runtime import (
    ApprovalPolicy,
    MemoryReference,
    PermissionCategory,
    PermissionGrant,
    RuntimeContext,
    TrustedAccessContext,
    UserPreferences,
    build_runtime_context,
)


def make_context(instant: datetime, **kwargs: object) -> RuntimeContext:
    return build_runtime_context(
        task_id="task-1",
        conversation_id="conversation-1",
        clock=lambda: instant,
        trusted_access=TrustedAccessContext(),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("instant", "local_time", "local_date"),
    [
        (datetime(2026, 11, 16, 18, 59, tzinfo=UTC), (23, 59), date(2026, 11, 16)),
        (datetime(2026, 11, 16, 19, 0, tzinfo=UTC), (0, 0), date(2026, 11, 17)),
    ],
)
def test_karachi_rollover(instant: datetime, local_time: tuple[int, int], local_date: date) -> None:
    context = make_context(instant)
    assert context.timestamp_utc == instant
    assert context.timestamp_utc.utcoffset() == timedelta(0)
    assert context.timestamp_local.utcoffset() == timedelta(hours=5)
    assert (context.timestamp_local.hour, context.timestamp_local.minute) == local_time
    assert context.local_date == local_date
    assert context.timezone == "Asia/Karachi"


def test_injected_clock_refreshes_per_task_and_normalizes_utc() -> None:
    source = iter(
        [
            datetime(2026, 11, 17, 0, 0, tzinfo=timezone(timedelta(hours=5))),
            datetime(2026, 11, 17, 0, 1, tzinfo=timezone(timedelta(hours=5))),
        ]
    )
    access = TrustedAccessContext()
    first = build_runtime_context(
        task_id="one",
        conversation_id="conversation",
        clock=lambda: next(source),
        trusted_access=access,
        timezone="UTC",
    )
    second = build_runtime_context(
        task_id="two",
        conversation_id="conversation",
        clock=lambda: next(source),
        trusted_access=access,
        timezone="UTC",
    )
    assert first.timestamp_utc == datetime(2026, 11, 16, 19, 0, tzinfo=UTC)
    assert first.timestamp_local == first.timestamp_utc
    assert first.local_date == date(2026, 11, 16)
    assert second.timestamp_utc - first.timestamp_utc == timedelta(minutes=1)


def test_round_trip_preserves_time_access_and_optional_memory_references() -> None:
    access = TrustedAccessContext(
        permissions=(PermissionGrant(permission="gmail.search", category=PermissionCategory.READ),),
    )
    context = build_runtime_context(
        task_id="task-1",
        conversation_id="conversation-1",
        clock=lambda: datetime(2026, 11, 16, 19, 0, tzinfo=UTC),
        trusted_access=access,
        preferences=UserPreferences(language="en"),
        memory_references=(MemoryReference(reference_id="ref-1", kind="future"),),
    )
    restored = RuntimeContext.model_validate_json(context.model_dump_json())
    assert restored == context
    assert restored.timestamp_local.utcoffset() == timedelta(hours=5)
    assert restored.local_date == date(2026, 11, 17)
    assert restored.available_permissions == access.permissions
    assert restored.memory_references is not None
    assert restored.memory_references[0].reference_id == "ref-1"
    assert make_context(datetime(2026, 11, 16, tzinfo=UTC)).memory_references is None


@pytest.mark.parametrize("timezone_name", ["Invalid/Zone", "", "../UTC"])
def test_invalid_timezone_is_rejected(timezone_name: str) -> None:
    with pytest.raises(ValueError):
        make_context(datetime(2026, 11, 16, tzinfo=UTC), timezone=timezone_name)


def test_naive_clock_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        make_context(datetime(2026, 11, 16))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timestamp_utc", "2026-11-16T19:00:00"),
        ("timestamp_utc", "2026-11-17T00:00:00+05:00"),
        ("timestamp_local", "2026-11-16T19:00:00+00:00"),
        ("timestamp_local", "2026-11-17T00:00:00"),
        ("local_date", "2026-11-16"),
        ("timezone", "Invalid/Zone"),
    ],
)
def test_incoherent_deserialized_context_is_rejected(field: str, value: str) -> None:
    context = make_context(datetime(2026, 11, 16, 19, 0, tzinfo=UTC))
    payload = context.model_dump(mode="json")
    payload[field] = value
    with pytest.raises(ValidationError):
        RuntimeContext.model_validate(payload)


def test_trusted_access_is_explicit_and_immutable() -> None:
    grant = PermissionGrant(permission="documents.read", category=PermissionCategory.READ)
    access = TrustedAccessContext(permissions=(grant,))
    context = build_runtime_context(
        task_id="task-1",
        conversation_id="conversation-1",
        clock=lambda: datetime(2026, 11, 16, tzinfo=UTC),
        trusted_access=access,
    )
    assert context.available_permissions == (grant,)
    with pytest.raises(ValidationError):
        grant.permission = "documents.write"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        context.available_permissions = ()  # type: ignore[misc]
    with pytest.raises(TypeError, match="server-provided"):
        build_runtime_context(
            task_id="task-1",
            conversation_id="conversation-1",
            clock=lambda: datetime(2026, 11, 16, tzinfo=UTC),
            trusted_access={"permissions": []},  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        ApprovalPolicy(require_approval_for=frozenset())
    with pytest.raises(ValidationError):
        TrustedAccessContext.model_validate({"permissions": [], "untrusted_grant": "execute"})
