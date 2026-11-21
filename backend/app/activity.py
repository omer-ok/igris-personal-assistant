"""Request-local, bounded, non-sensitive workflow activity observations."""

from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime

from app.contracts import Contract


class ActivityEvent(Contract):
    task_id: str
    event_id: str
    stage: Literal[
        "planning", "specialist", "tool", "verification", "revision", "approval", "workflow"
    ]
    status: Literal[
        "started", "running", "completed", "failed", "cancelled", "needs_approval", "needs_revision"
    ]
    timestamp: AwareDatetime
    tool_name: str | None = None


ActivitySink = Callable[[ActivityEvent], None]
activity_sink: ContextVar[ActivitySink | None] = ContextVar("activity_sink", default=None)
activity_task: ContextVar[str | None] = ContextVar("activity_task", default=None)

_EVENTS = {
    "task_accepted": ("planning", "started"),
    "plan_created": ("planning", "completed"),
    "specialist_invoked": ("specialist", "started"),
    "specialist_finished": ("specialist", "completed"),
    "evaluation_started": ("verification", "started"),
    "evaluation_accepted": ("verification", "completed"),
    "evaluation_rejected": ("verification", "failed"),
    "revision_requested": ("revision", "started"),
    "approval_required": ("approval", "needs_approval"),
    "workflow_completed": ("workflow", "completed"),
    "workflow_failed": ("workflow", "failed"),
}


def emit_workflow_event(name: str, timestamp: datetime) -> None:
    mapped = _EVENTS.get(name)
    sink, task = activity_sink.get(), activity_task.get()
    if sink is None or task is None or mapped is None:
        return
    stage, status = mapped
    # The mapping is entirely server-owned; no plan, prompt, model output or
    # provider payload is sent through this channel.
    sink(
        ActivityEvent(
            task_id=task, event_id=uuid4().hex, stage=stage, status=status, timestamp=timestamp
        )
    )


def emit_tool_event(name: str, status: str, timestamp: datetime) -> None:
    sink, task = activity_sink.get(), activity_task.get()
    if sink is None or task is None:
        return
    # Registered tool names are implementation identifiers, not model text.
    # Collapse them to a fixed category; never send arguments or results.
    category = (
        "gmail"
        if name.startswith("gmail_")
        else "calendar"
        if name in {"list_events", "search_events", "get_event", "get_free_busy", "list_calendars"}
        else "places"
        if name
        in {
            "search_places",
            "nearby_places",
            "get_place_details",
            "get_place_hours",
            "get_place_photos",
        }
        else "documents"
        if "document" in name
        else "specialist"
    )
    safe_status = {"started": "started", "succeeded": "completed", "cancelled": "cancelled"}.get(
        status, "failed"
    )
    sink(
        ActivityEvent(
            task_id=task,
            event_id=uuid4().hex,
            stage="tool",
            status=safe_status,
            timestamp=timestamp.astimezone(UTC),
            tool_name=category,
        )
    )
