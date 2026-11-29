"""Request-local, bounded, non-sensitive workflow activity observations."""

from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import AwareDatetime, Field, model_validator

from app.contracts import Contract


class ActivityEvent(Contract):
    task_id: str
    event_id: str
    stage: Literal["planning", "specialist", "tool", "approval", "workflow"]
    status: Literal["started", "running", "completed", "failed", "cancelled", "needs_approval"]
    timestamp: AwareDatetime
    tool_name: str | None = None
    step_index: Annotated[int, Field(strict=True, ge=1, le=20)] | None = None
    step_count: Annotated[int, Field(strict=True, ge=1, le=20)] | None = None

    @model_validator(mode="after")
    def validate_steps(self) -> Self:
        if (self.step_index is None) != (self.step_count is None):
            raise ValueError("step index and count must be provided together")
        if (
            self.step_index is not None
            and self.step_count is not None
            and (self.step_index > self.step_count or self.stage != "specialist")
        ):
            raise ValueError("invalid specialist step")
        return self


ActivitySink = Callable[[ActivityEvent], None]
activity_sink: ContextVar[ActivitySink | None] = ContextVar("activity_sink", default=None)
activity_task: ContextVar[str | None] = ContextVar("activity_task", default=None)

_EVENTS = {
    "task_accepted": ("planning", "started"),
    "plan_created": ("planning", "completed"),
    "specialist_invoked": ("specialist", "started"),
    "specialist_finished": ("specialist", "completed"),
    "approval_required": ("approval", "needs_approval"),
    "workflow_completed": ("workflow", "completed"),
    "workflow_failed": ("workflow", "failed"),
}


def emit_workflow_event(
    name: str, timestamp: datetime, *, step_index: int | None = None, step_count: int | None = None
) -> None:
    mapped = _EVENTS.get(name)
    sink, task = activity_sink.get(), activity_task.get()
    if sink is None or task is None or mapped is None:
        return
    stage, status = mapped
    # The mapping is entirely server-owned; no plan, prompt, model output or
    # provider payload is sent through this channel.
    sink(
        ActivityEvent(
            task_id=task,
            event_id=uuid4().hex,
            stage=stage,
            status=status,
            timestamp=timestamp,
            step_index=step_index,
            step_count=step_count,
        )
    )


def emit_tool_event(name: str, status: str, timestamp: datetime) -> None:
    sink, task = activity_sink.get(), activity_task.get()
    if sink is None or task is None:
        return
    # Registered tool names are implementation identifiers, not model text.
    # Collapse them to a fixed category; never send arguments or results.
    category = (
        name
        if name
        in {
            "search_places",
            "nearby_places",
            "get_place_details",
            "get_place_hours",
            "get_place_photos",
            "gmail_search_messages",
            "gmail_list_messages",
            "gmail_get_message",
            "gmail_get_thread",
            "gmail_list_attachment_metadata",
        }
        else "gmail"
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
