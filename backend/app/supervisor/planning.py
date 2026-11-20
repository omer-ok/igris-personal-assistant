"""Server-owned, in-memory planning and TODO state for one Supervisor run.

The plan emitted by a language model is only a proposal.  This module turns a
validated proposal into immutable, observable progress state, but it is not an
authorization mechanism: ``EvaluatedWorkflow`` remains responsible for plan
approval, frozen scopes, exact tool-input checks, private receipts, budgets,
and evaluation.

No object in this module is persisted.  It deliberately contains only safe
progress metadata and identifiers; private receipt data, tool arguments,
credentials, raw external content, and model reasoning do not enter lifecycle
events.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from threading import Lock
from typing import Annotated, Self
from uuid import uuid4

from pydantic import AwareDatetime, Field, StringConstraints, field_validator, model_validator

from app.contracts import (
    Contract,
    EvaluationCheck,
    EvaluationOutcome,
    EvaluationResult,
    EvidenceReference,
    FailureInfo,
)
from app.runtime import PermissionGrant

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Identifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=128,
        pattern=r"[A-Za-z0-9][A-Za-z0-9_.:-]*",
    ),
]
Clock = Callable[[], datetime]


class TodoStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class PlanStatus(StrEnum):
    PROPOSED = "proposed"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_APPROVAL = "needs_approval"
    NEEDS_REVISION = "needs_revision"
    CANCELLED = "cancelled"


class PlanningEventType(StrEnum):
    PLAN_CREATED = "plan_created"
    PLAN_SUBMITTED_FOR_APPROVAL = "plan_submitted_for_approval"
    PLAN_APPROVED = "plan_approved"
    PLAN_REVISED = "plan_revised"
    TODO_CREATED = "todo_created"
    TODO_STARTED = "todo_started"
    TODO_COMPLETED = "todo_completed"
    TODO_BLOCKED = "todo_blocked"
    TODO_CANCELLED = "todo_cancelled"
    SPECIALIST_STARTED = "specialist_started"
    SPECIALIST_COMPLETED = "specialist_completed"
    EVALUATION_COMPLETED = "evaluation_completed"
    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"


class FrozenToolGrant(Contract):
    """One tool/grant pair frozen by trusted server code after plan approval."""

    tool_name: Identifier
    permission: PermissionGrant


class FrozenPlanScope(Contract):
    """Safe snapshot for observability; it is not authorization evidence.

    Actual authorization continues to use the private ``ApprovedScope`` and
    registry attestation in the evaluated workflow.  This separate snapshot is
    intentionally immutable so a plan revision cannot modify what was approved.
    """

    scope_id: Identifier
    original_objective: Text
    permissions: tuple[PermissionGrant, ...]
    tool_manifest: tuple[FrozenToolGrant, ...]
    approved_at: AwareDatetime

    @field_validator("approved_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_manifest(self) -> Self:
        names = [entry.tool_name for entry in self.tool_manifest]
        if len(names) != len(set(names)):
            raise ValueError("frozen tool names must be unique")
        if any(entry.permission not in self.permissions for entry in self.tool_manifest):
            raise ValueError("frozen tools must use approved permissions")
        return self


class SupervisorPlanStep(Contract):
    """A server-normalized model plan step.

    ``proposed_*`` fields make model suggestions observable only.  They cannot
    select a registered tool, grant a permission, or change an approved scope.
    """

    step_id: Identifier
    description: Text
    expected_output: Text
    proposed_specialist: Identifier | None = None
    proposed_permissions: tuple[PermissionGrant, ...] = ()
    approval_required: bool = False
    dependency_step_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def unique_proposed_permissions(self) -> Self:
        values = [(grant.permission, grant.category) for grant in self.proposed_permissions]
        if len(values) != len(set(values)):
            raise ValueError("proposed permissions must be unique")
        if self.step_id in self.dependency_step_ids:
            raise ValueError("a plan step cannot depend on itself")
        if len(self.dependency_step_ids) != len(set(self.dependency_step_ids)):
            raise ValueError("plan step dependencies must be unique")
        return self


class TodoItem(Contract):
    """Immutable snapshot of one work item in an execution plan."""

    todo_id: Identifier
    plan_step_id: Identifier
    description: Text
    status: TodoStatus = TodoStatus.PENDING
    dependency_ids: tuple[Identifier, ...] = ()
    specialist: Identifier | None = None
    execution_task_id: Identifier | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    completion_evidence: EvidenceReference | None = None
    evaluation: EvaluationResult | None = None
    blocker: FailureInfo | None = None

    @field_validator("created_at", "updated_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if self.updated_at < self.created_at:
            raise ValueError("todo update cannot precede creation")
        if self.todo_id in self.dependency_ids:
            raise ValueError("a todo cannot depend on itself")
        if len(self.dependency_ids) != len(set(self.dependency_ids)):
            raise ValueError("todo dependencies must be unique")
        if self.status == TodoStatus.COMPLETED:
            if (
                self.execution_task_id is None
                or self.completion_evidence is None
                or self.evaluation is None
                or self.evaluation.outcome != EvaluationOutcome.ACCEPTED
                or self.blocker is not None
            ):
                raise ValueError("completed todos require accepted verified execution evidence")
        elif self.completion_evidence is not None:
            raise ValueError("only completed todos may retain completion evidence")
        if self.status == TodoStatus.BLOCKED and self.blocker is None:
            raise ValueError("blocked todos require a safe blocker explanation")
        if self.status != TodoStatus.BLOCKED and self.blocker is not None:
            raise ValueError("only blocked todos may retain a blocker explanation")
        return self


class PlanRevision(Contract):
    """A bounded retry of an existing step, never a new authorization request."""

    revision_id: Identifier
    plan_id: Identifier
    todo_id: Identifier
    revision_number: Annotated[int, Field(strict=True, ge=1)]
    frozen_scope_id: Identifier
    reason: Text
    failed_checks: tuple[EvaluationCheck, ...]
    created_at: AwareDatetime

    @field_validator("created_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


class SupervisorExecutionPlan(Contract):
    """The server-normalized plan and its in-memory observable progress."""

    plan_id: Identifier
    workflow_task_id: Identifier
    conversation_id: Identifier
    original_objective: Text
    steps: tuple[SupervisorPlanStep, ...]
    todos: tuple[TodoItem, ...]
    tracking_enabled: bool
    status: PlanStatus
    created_at: AwareDatetime
    updated_at: AwareDatetime
    frozen_scope: FrozenPlanScope | None = None
    revisions: tuple[PlanRevision, ...] = ()

    @field_validator("created_at", "updated_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        if not self.steps:
            raise ValueError("an execution plan requires at least one step")
        if self.updated_at < self.created_at:
            raise ValueError("plan update cannot precede creation")
        step_ids = [step.step_id for step in self.steps]
        todo_ids = [todo.todo_id for todo in self.todos]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("plan step IDs must be unique")
        if len(todo_ids) != len(set(todo_ids)):
            raise ValueError("todo IDs must be unique")
        if self.tracking_enabled != bool(self.todos):
            raise ValueError("tracking plans must have todos; trivial plans must not")
        if any(todo.plan_step_id not in step_ids for todo in self.todos):
            raise ValueError("todos must reference a known plan step")
        known_todos = set(todo_ids)
        if any(not set(todo.dependency_ids).issubset(known_todos) for todo in self.todos):
            raise ValueError("todo dependencies must reference known todos")
        _assert_acyclic_dependencies(self.todos)
        if self.frozen_scope is None and self.status in {
            PlanStatus.APPROVED,
            PlanStatus.EXECUTING,
            PlanStatus.COMPLETED,
            PlanStatus.NEEDS_APPROVAL,
            PlanStatus.NEEDS_REVISION,
        }:
            raise ValueError("an executing plan requires a frozen server scope")
        if self.status == PlanStatus.COMPLETED and any(
            todo.status != TodoStatus.COMPLETED for todo in self.todos
        ):
            raise ValueError("a completed plan cannot have incomplete todos")
        if any(revision.plan_id != self.plan_id for revision in self.revisions):
            raise ValueError("revisions must belong to their plan")
        if self.frozen_scope is not None and any(
            revision.frozen_scope_id != self.frozen_scope.scope_id for revision in self.revisions
        ):
            raise ValueError("revisions cannot change the frozen scope")
        return self


class PlanningLifecycleEvent(Contract):
    """Safe event for UI progress; it never contains receipt or external data."""

    event: PlanningEventType
    workflow_task_id: Identifier
    conversation_id: Identifier
    plan_id: Identifier
    timestamp: AwareDatetime
    todo_id: Identifier | None = None
    specialist_task_id: Identifier | None = None
    evaluation_outcome: EvaluationOutcome | None = None
    summary: Text | None = None

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class VerifiedTodoCompletion:
    """Private proof handed to the progress tracker by trusted workflow code.

    This intentionally is not a Pydantic contract or model-visible value.  The
    evaluated workflow creates it only after the independent evaluator accepted
    evidence marked verified.  Its public projection is the evidence reference
    and accepted evaluation stored on ``TodoItem``.
    """

    execution_task_id: str
    evaluation: EvaluationResult
    evidence: EvidenceReference

    def __post_init__(self) -> None:
        if (
            not self.execution_task_id
            or self.evaluation.task_id != self.execution_task_id
            or self.evaluation.outcome != EvaluationOutcome.ACCEPTED
        ):
            raise ValueError("verified completion must bind accepted evaluation to execution")


def _assert_acyclic_dependencies(todos: Sequence[TodoItem]) -> None:
    dependencies = {todo.todo_id: todo.dependency_ids for todo in todos}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(todo_id: str) -> None:
        if todo_id in visited:
            return
        if todo_id in visiting:
            raise ValueError("todo dependencies cannot contain a cycle")
        visiting.add(todo_id)
        for dependency in dependencies[todo_id]:
            visit(dependency)
        visiting.remove(todo_id)
        visited.add(todo_id)

    for todo_id in dependencies:
        visit(todo_id)


class PlanningTracker:
    """Thread-safe, ephemeral state transitions for exactly one workflow run.

    The tracker accepts only server-created plan data and a server-supplied
    clock.  It is deliberately synchronous: no transition awaits I/O, keeping
    each snapshot and event append atomic under the lock.
    """

    def __init__(self, plan: SupervisorExecutionPlan, *, clock: Clock) -> None:
        if not isinstance(plan, SupervisorExecutionPlan) or not callable(clock):
            raise TypeError("planning tracker requires a server plan and clock")
        self._plan = SupervisorExecutionPlan.model_validate(plan.model_dump(mode="python"))
        self._clock = clock
        self._events: list[PlanningLifecycleEvent] = []
        self._lock = Lock()

    @classmethod
    def create(
        cls,
        *,
        workflow_task_id: str,
        conversation_id: str,
        original_objective: str,
        steps: Sequence[SupervisorPlanStep],
        tracking_enabled: bool,
        clock: Clock,
    ) -> PlanningTracker:
        if not steps:
            raise ValueError("planning requires at least one normalized step")
        now = _clock_now(clock)
        plan_id = uuid4().hex
        normalized_steps = tuple(SupervisorPlanStep.model_validate(step) for step in steps)
        positions = {step.step_id: index + 1 for index, step in enumerate(normalized_steps)}
        if any(not set(step.dependency_step_ids).issubset(positions) for step in normalized_steps):
            raise ValueError("plan step dependencies must reference known steps")
        todos = (
            tuple(
                TodoItem(
                    todo_id=f"todo-{index + 1}",
                    plan_step_id=step.step_id,
                    description=step.description,
                    dependency_ids=tuple(
                        f"todo-{positions[dependency]}" for dependency in step.dependency_step_ids
                    ),
                    specialist=step.proposed_specialist,
                    created_at=now,
                    updated_at=now,
                )
                for index, step in enumerate(normalized_steps)
            )
            if tracking_enabled
            else ()
        )
        tracker = cls(
            SupervisorExecutionPlan(
                plan_id=plan_id,
                workflow_task_id=workflow_task_id,
                conversation_id=conversation_id,
                original_objective=original_objective,
                steps=normalized_steps,
                todos=todos,
                tracking_enabled=tracking_enabled,
                status=PlanStatus.PROPOSED,
                created_at=now,
                updated_at=now,
            ),
            clock=clock,
        )
        tracker._emit(PlanningEventType.PLAN_CREATED)
        for todo in todos:
            tracker._emit(PlanningEventType.TODO_CREATED, todo_id=todo.todo_id)
        return tracker

    @property
    def plan(self) -> SupervisorExecutionPlan:
        with self._lock:
            return self._plan

    @property
    def events(self) -> tuple[PlanningLifecycleEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def todo_for_step(self, step_index: int) -> TodoItem | None:
        with self._lock:
            if not self._plan.tracking_enabled:
                return None
            return self._plan.todos[step_index]

    def submit_for_approval(self) -> None:
        with self._lock:
            self._require_plan_status(PlanStatus.PROPOSED)
            self._set_plan(status=PlanStatus.AWAITING_APPROVAL)
            self._emit(PlanningEventType.PLAN_SUBMITTED_FOR_APPROVAL)

    def approve(
        self,
        *,
        permissions: Sequence[PermissionGrant],
        tool_manifest: Sequence[FrozenToolGrant],
    ) -> None:
        with self._lock:
            self._require_plan_status(PlanStatus.AWAITING_APPROVAL)
            now = self._now()
            frozen = FrozenPlanScope(
                scope_id=uuid4().hex,
                original_objective=self._plan.original_objective,
                permissions=tuple(permissions),
                tool_manifest=tuple(tool_manifest),
                approved_at=now,
            )
            self._set_plan(status=PlanStatus.APPROVED, frozen_scope=frozen, at=now)
            self._emit(PlanningEventType.PLAN_APPROVED, timestamp=now)

    def start_todo(self, todo_id: str, *, specialist_task_id: str) -> None:
        with self._lock:
            if self._plan.status not in {PlanStatus.APPROVED, PlanStatus.EXECUTING}:
                raise ValueError("a todo cannot start before plan approval")
            todo = self._todo(todo_id)
            if todo.status != TodoStatus.PENDING:
                raise ValueError("only pending todos can start")
            if todo.execution_task_id not in (None, specialist_task_id):
                raise ValueError("a todo cannot change its linked specialist task")
            dependencies = {item.todo_id: item for item in self._plan.todos}
            if any(
                dependencies[item].status != TodoStatus.COMPLETED for item in todo.dependency_ids
            ):
                raise ValueError("todo dependencies must complete before dispatch")
            updated = todo.model_copy(
                update={
                    "status": TodoStatus.IN_PROGRESS,
                    "execution_task_id": specialist_task_id,
                    "updated_at": self._now(),
                }
            )
            self._replace_todo(updated)
            self._set_plan(status=PlanStatus.EXECUTING)
            self._emit(
                PlanningEventType.TODO_STARTED,
                todo_id=todo_id,
                specialist_task_id=specialist_task_id,
            )

    def specialist_started(self, todo_id: str, *, specialist_task_id: str) -> None:
        with self._lock:
            todo = self._todo(todo_id)
            self._require_active_todo(todo, specialist_task_id)
            self._emit(
                PlanningEventType.SPECIALIST_STARTED,
                todo_id=todo_id,
                specialist_task_id=specialist_task_id,
            )

    def specialist_completed(self, todo_id: str, *, specialist_task_id: str) -> None:
        with self._lock:
            todo = self._todo(todo_id)
            self._require_active_todo(todo, specialist_task_id)
            self._emit(
                PlanningEventType.SPECIALIST_COMPLETED,
                todo_id=todo_id,
                specialist_task_id=specialist_task_id,
            )

    def record_evaluation(
        self, todo_id: str, *, specialist_task_id: str, evaluation: EvaluationResult
    ) -> None:
        with self._lock:
            todo = self._todo(todo_id)
            self._require_active_todo(todo, specialist_task_id)
            if evaluation.task_id != specialist_task_id:
                raise ValueError("evaluation must match the specialist task")
            updated = todo.model_copy(update={"evaluation": evaluation, "updated_at": self._now()})
            self._replace_todo(updated)
            self._emit(
                PlanningEventType.EVALUATION_COMPLETED,
                todo_id=todo_id,
                specialist_task_id=specialist_task_id,
                evaluation_outcome=evaluation.outcome,
            )

    def complete_todo(self, todo_id: str, *, completion: VerifiedTodoCompletion) -> None:
        with self._lock:
            todo = self._todo(todo_id)
            self._require_active_todo(todo, completion.execution_task_id)
            if todo.evaluation != completion.evaluation:
                raise ValueError("todo completion requires its recorded accepted evaluation")
            updated = todo.model_copy(
                update={
                    "status": TodoStatus.COMPLETED,
                    "completion_evidence": completion.evidence,
                    "updated_at": self._now(),
                }
            )
            self._replace_todo(updated)
            self._emit(
                PlanningEventType.TODO_COMPLETED,
                todo_id=todo_id,
                specialist_task_id=completion.execution_task_id,
                evaluation_outcome=completion.evaluation.outcome,
            )

    def block_todo(
        self, todo_id: str, *, failure: FailureInfo, specialist_task_id: str | None = None
    ) -> None:
        with self._lock:
            todo = self._todo(todo_id)
            if todo.status not in {TodoStatus.PENDING, TodoStatus.IN_PROGRESS, TodoStatus.BLOCKED}:
                raise ValueError("completed or cancelled todos cannot be blocked")
            if specialist_task_id is not None and todo.execution_task_id not in (
                None,
                specialist_task_id,
            ):
                raise ValueError("blocker must match the linked specialist task")
            updated = todo.model_copy(
                update={
                    "status": TodoStatus.BLOCKED,
                    "blocker": failure,
                    "updated_at": self._now(),
                }
            )
            self._replace_todo(updated)
            self._emit(
                PlanningEventType.TODO_BLOCKED,
                todo_id=todo_id,
                specialist_task_id=specialist_task_id,
                summary=failure.message,
            )

    def cancel_todo(self, todo_id: str, *, specialist_task_id: str | None = None) -> None:
        with self._lock:
            todo = self._todo(todo_id)
            if todo.status in {TodoStatus.COMPLETED, TodoStatus.CANCELLED}:
                raise ValueError("completed or cancelled todos cannot be cancelled")
            if specialist_task_id is not None and todo.execution_task_id not in (
                None,
                specialist_task_id,
            ):
                raise ValueError("cancellation must match the linked specialist task")
            updated = todo.model_copy(
                update={"status": TodoStatus.CANCELLED, "blocker": None, "updated_at": self._now()}
            )
            self._replace_todo(updated)
            self._set_plan(status=PlanStatus.CANCELLED)
            self._emit(
                PlanningEventType.TODO_CANCELLED,
                todo_id=todo_id,
                specialist_task_id=specialist_task_id,
                summary="Workflow cancellation was requested; executed external work is not reversed.",
            )

    def revise_todo(
        self, todo_id: str, *, reason: str, failed_checks: Sequence[EvaluationCheck]
    ) -> None:
        with self._lock:
            todo = self._todo(todo_id)
            if (
                todo.status != TodoStatus.IN_PROGRESS
                or todo.evaluation is None
                or todo.evaluation.outcome != EvaluationOutcome.NEEDS_REVISION
                or self._plan.frozen_scope is None
            ):
                raise ValueError("only evaluated in-progress todos can be revised")
            revision = PlanRevision(
                revision_id=uuid4().hex,
                plan_id=self._plan.plan_id,
                todo_id=todo_id,
                revision_number=len(self._plan.revisions) + 1,
                frozen_scope_id=self._plan.frozen_scope.scope_id,
                reason=reason,
                failed_checks=tuple(failed_checks),
                created_at=self._now(),
            )
            updated = todo.model_copy(
                update={"status": TodoStatus.PENDING, "updated_at": revision.created_at}
            )
            self._replace_todo(updated, revisions=(*self._plan.revisions, revision))
            self._emit(
                PlanningEventType.PLAN_REVISED,
                todo_id=todo_id,
                specialist_task_id=todo.execution_task_id,
                evaluation_outcome=EvaluationOutcome.NEEDS_REVISION,
                summary=reason,
                timestamp=revision.created_at,
            )

    def workflow_completed(self) -> None:
        with self._lock:
            if self._plan.status not in {
                PlanStatus.APPROVED,
                PlanStatus.EXECUTING,
                PlanStatus.NEEDS_REVISION,
            }:
                raise ValueError("workflow cannot complete from its current plan state")
            if any(todo.status != TodoStatus.COMPLETED for todo in self._plan.todos):
                raise ValueError("workflow completion requires all tracked todos to complete")
            self._set_plan(status=PlanStatus.COMPLETED)
            self._emit(PlanningEventType.WORKFLOW_COMPLETED)

    def block_open_todos(self, *, failure: FailureInfo) -> None:
        """Record a safe terminal workflow blocker without rewriting history."""

        with self._lock:
            for todo in tuple(self._plan.todos):
                if todo.status not in {TodoStatus.PENDING, TodoStatus.IN_PROGRESS}:
                    continue
                updated = todo.model_copy(
                    update={
                        "status": TodoStatus.BLOCKED,
                        "blocker": failure,
                        "updated_at": self._now(),
                    }
                )
                self._replace_todo(updated)
                self._emit(
                    PlanningEventType.TODO_BLOCKED,
                    todo_id=todo.todo_id,
                    specialist_task_id=todo.execution_task_id,
                    summary=failure.message,
                )

    def cancel_open_todos(self) -> None:
        """Represent cancellation without claiming to reverse side effects."""

        with self._lock:
            for todo in tuple(self._plan.todos):
                if todo.status not in {
                    TodoStatus.PENDING,
                    TodoStatus.IN_PROGRESS,
                    TodoStatus.BLOCKED,
                }:
                    continue
                updated = todo.model_copy(
                    update={
                        "status": TodoStatus.CANCELLED,
                        "blocker": None,
                        "updated_at": self._now(),
                    }
                )
                self._replace_todo(updated)
                self._emit(
                    PlanningEventType.TODO_CANCELLED,
                    todo_id=todo.todo_id,
                    specialist_task_id=todo.execution_task_id,
                    summary="Workflow cancellation was requested; executed external work is not reversed.",
                )
            if self._plan.status != PlanStatus.COMPLETED:
                self._set_plan(status=PlanStatus.CANCELLED)

    def workflow_failed(self) -> None:
        with self._lock:
            if self._plan.status == PlanStatus.COMPLETED:
                raise ValueError("completed workflow cannot be marked failed")
            self._set_plan(status=PlanStatus.FAILED)
            self._emit(PlanningEventType.WORKFLOW_FAILED)

    def workflow_needs_approval(self) -> None:
        with self._lock:
            if self._plan.frozen_scope is None:
                raise ValueError("approval state requires an approved frozen scope")
            self._set_plan(status=PlanStatus.NEEDS_APPROVAL)

    def workflow_needs_revision(self) -> None:
        with self._lock:
            if self._plan.frozen_scope is None:
                raise ValueError("revision state requires an approved frozen scope")
            self._set_plan(status=PlanStatus.NEEDS_REVISION)

    def _todo(self, todo_id: str) -> TodoItem:
        for todo in self._plan.todos:
            if todo.todo_id == todo_id:
                return todo
        raise ValueError("unknown todo")

    def _require_plan_status(self, expected: PlanStatus) -> None:
        if self._plan.status != expected:
            raise ValueError("invalid plan status transition")

    @staticmethod
    def _require_active_todo(todo: TodoItem, specialist_task_id: str) -> None:
        if todo.status != TodoStatus.IN_PROGRESS or todo.execution_task_id != specialist_task_id:
            raise ValueError("todo is not active for this specialist task")

    def _replace_todo(
        self, updated: TodoItem, *, revisions: tuple[PlanRevision, ...] | None = None
    ) -> None:
        # ``model_copy`` is intentionally used to preserve immutable snapshots,
        # but it does not validate updates. Re-parse the serialized value before
        # it becomes tracker state so a transition cannot bypass TodoItem rules.
        updated = TodoItem.model_validate(updated.model_dump(mode="python"))
        todos = tuple(
            updated if todo.todo_id == updated.todo_id else todo for todo in self._plan.todos
        )
        self._set_plan(
            todos=todos, revisions=self._plan.revisions if revisions is None else revisions
        )

    def _set_plan(self, *, at: datetime | None = None, **updates: object) -> None:
        payload = self._plan.model_dump(mode="python")
        payload.update(updates)
        payload["updated_at"] = at or self._now()
        self._plan = SupervisorExecutionPlan.model_validate(payload)

    def _now(self) -> datetime:
        return _clock_now(self._clock)

    def _emit(
        self,
        event: PlanningEventType,
        *,
        todo_id: str | None = None,
        specialist_task_id: str | None = None,
        evaluation_outcome: EvaluationOutcome | None = None,
        summary: str | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        self._events.append(
            PlanningLifecycleEvent(
                event=event,
                workflow_task_id=self._plan.workflow_task_id,
                conversation_id=self._plan.conversation_id,
                plan_id=self._plan.plan_id,
                timestamp=timestamp or self._now(),
                todo_id=todo_id,
                specialist_task_id=specialist_task_id,
                evaluation_outcome=evaluation_outcome,
                summary=summary,
            )
        )


def _clock_now(clock: Clock) -> datetime:
    value = clock()
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("planning clock must return a timezone-aware datetime")
    return value.astimezone(UTC)
