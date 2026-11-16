"""Typed, execution-independent contracts for agent tasks and reports.

Only the external request is intended for untrusted input. Internal task
contexts must be constructed by trusted server code; model validation does not
authenticate the origin of a serialized context or of a specialist report.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.runtime import PermissionCategory, PermissionGrant, RuntimeContext

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Contract(BaseModel):
    """Reject unrecognized fields and prevent accidental in-place mutation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_APPROVAL = "needs_approval"
    NEEDS_REVISION = "needs_revision"


class EvaluationOutcome(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    NEEDS_REVISION = "needs_revision"
    NEEDS_HUMAN_APPROVAL = "needs_human_approval"


class ToolExecutionStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class AgentTaskRequest(Contract):
    """User-provided request; it cannot grant permissions or supply runtime context."""

    conversation_id: NonEmptyString
    objective: NonEmptyString


class AgentTaskResponse(Contract):
    task_id: NonEmptyString
    conversation_id: NonEmptyString
    status: TaskStatus
    summary: NonEmptyString


class SpecialistTaskInput(Contract):
    """Internal task; the caller must supply server-constructed trusted context."""

    task_id: NonEmptyString
    objective: NonEmptyString
    instructions: NonEmptyString
    expected_output: NonEmptyString
    context: RuntimeContext

    @model_validator(mode="after")
    def task_matches_context(self) -> Self:
        if self.task_id != self.context.task_id:
            raise ValueError("task_id must match the runtime context")
        return self


class FailureInfo(Contract):
    """A safe, observable failure description, never a raw exception or secret."""

    code: NonEmptyString
    message: NonEmptyString
    retryable: StrictBool = False


class EvidenceReference(Contract):
    """A reference to supplied evidence; creation does not verify its existence."""

    source_type: NonEmptyString
    source_id: NonEmptyString
    description: NonEmptyString
    filename: NonEmptyString | None = None
    page_number: Annotated[int, Field(strict=True, ge=1)] | None = None
    extraction_method: NonEmptyString | None = None


class ToolExecutionMetadata(Contract):
    tool_name: NonEmptyString
    execution_id: NonEmptyString
    status: ToolExecutionStatus
    started_at: AwareDatetime
    finished_at: AwareDatetime
    failure: FailureInfo | None = None

    @field_validator("started_at", "finished_at")
    @classmethod
    def normalize_to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_outcome_and_timing(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("tool completion must not precede its start")
        if (self.status == ToolExecutionStatus.SUCCEEDED) != (self.failure is None):
            raise ValueError("successful tools cannot have a failure; other outcomes require one")
        return self


class ActionParameter(Contract):
    """Named scalar argument describing an action; values are not credentials."""

    name: NonEmptyString
    value: str | int | float | bool | None


class ProposedAction(Contract):
    action_id: NonEmptyString
    description: NonEmptyString
    target_resource: NonEmptyString
    parameters: tuple[ActionParameter, ...]
    required_permission: PermissionGrant
    approval_required: StrictBool

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if len({parameter.name for parameter in self.parameters}) != len(self.parameters):
            raise ValueError("action parameter names must be unique")
        if (
            self.required_permission.category == PermissionCategory.EXECUTE
            and not self.approval_required
        ):
            raise ValueError("execution actions require approval")
        return self


class ResultField(Contract):
    name: NonEmptyString
    value: str | int | float | bool | None


class SpecialistResult(Contract):
    """Minimal structured result; later specialists may extend this schema."""

    fields: tuple[ResultField, ...]


class SpecialistTaskReport[ResultT: SpecialistResult](Contract):
    """A claim; parameterize with the specialist result type at both boundaries.

    Evaluation and evidence verification occur in later phases.
    """

    task_id: NonEmptyString
    agent_name: NonEmptyString
    status: TaskStatus
    summary: NonEmptyString
    result: ResultT | None
    evidence: tuple[EvidenceReference, ...]
    tool_metadata: tuple[ToolExecutionMetadata, ...]
    proposed_actions: tuple[ProposedAction, ...]
    approval_required: StrictBool
    warnings: tuple[NonEmptyString, ...]
    errors: tuple[FailureInfo, ...]

    @model_validator(mode="after")
    def validate_status(self) -> Self:
        if self.status == TaskStatus.COMPLETED and (self.result is None or self.errors):
            raise ValueError("completed reports need a result and cannot report task errors")
        if self.status == TaskStatus.FAILED and not self.errors:
            raise ValueError("failed reports need a failure explanation")
        pending_approval = any(action.approval_required for action in self.proposed_actions)
        if self.status == TaskStatus.NEEDS_APPROVAL:
            if not self.approval_required or not pending_approval:
                raise ValueError("approval-needed reports must identify an action needing approval")
        elif self.approval_required or pending_approval:
            raise ValueError("actions needing approval require needs_approval status")
        return self


class EvaluationCheck(Contract):
    name: NonEmptyString
    passed: StrictBool
    explanation: NonEmptyString


class EvaluationResult(Contract):
    task_id: NonEmptyString
    agent_name: NonEmptyString
    outcome: EvaluationOutcome
    summary: NonEmptyString
    checks: tuple[EvaluationCheck, ...]

    @model_validator(mode="after")
    def accepted_checks_are_passing(self) -> Self:
        if self.outcome == EvaluationOutcome.ACCEPTED and any(
            not check.passed for check in self.checks
        ):
            raise ValueError("accepted results cannot contain failed checks")
        return self
