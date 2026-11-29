"""Deterministic tests for server-owned Supervisor plan and TODO progress."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from app.contracts import (
    EvidenceReference,
    FailureInfo,
    ToolExecutionMetadata,
    ToolExecutionStatus,
)
from app.personal.registry import ToolAuthorizationReceipt, ToolReceipt
from app.runtime import PermissionCategory, PermissionGrant
from app.supervisor.core import PlanStep, TaskPlan
from app.supervisor.planning import (
    FrozenToolGrant,
    PlanningEventType,
    PlanningTracker,
    PlanStatus,
    SupervisorExecutionPlan,
    SupervisorPlanStep,
    TodoItem,
    TodoStatus,
    VerifiedTodoCompletion,
)

NOW = datetime(2026, 11, 19, 10, 30, tzinfo=UTC)
READ = PermissionGrant(permission="fixture.read", category=PermissionCategory.READ)
EXECUTE = PermissionGrant(permission="fixture.execute", category=PermissionCategory.EXECUTE)


def fixed_clock():
    return NOW


def steps(*, dependencies: bool = False, proposes_execute: bool = False):
    return (
        SupervisorPlanStep(
            step_id="step-1",
            description="Read the first trusted source.",
            expected_output="First verified observation.",
            proposed_specialist="personal",
            proposed_permissions=(EXECUTE,) if proposes_execute else (),
        ),
        SupervisorPlanStep(
            step_id="step-2",
            description="Read the second trusted source.",
            expected_output="Second verified observation.",
            proposed_specialist="personal",
            dependency_step_ids=("step-1",) if dependencies else (),
        ),
    )


def tracker(*, dependencies: bool = False, proposes_execute: bool = False) -> PlanningTracker:
    return PlanningTracker.create(
        workflow_task_id="workflow-1",
        conversation_id="conversation-1",
        original_objective="Collect two verified observations.",
        steps=steps(dependencies=dependencies, proposes_execute=proposes_execute),
        tracking_enabled=True,
        clock=fixed_clock,
    )


def approve(value: PlanningTracker) -> None:
    value.submit_for_approval()
    value.approve(
        permissions=(READ,),
        tool_manifest=(FrozenToolGrant(tool_name="fixture_lookup", permission=READ),),
    )


def evidence() -> EvidenceReference:
    return EvidenceReference(
        source_type="fixture",
        source_id="verified-observation",
        description="Verified fixture observation.",
    )


def receipt(task_id: str) -> ToolReceipt:
    input_json = '{"key":"alpha"}'
    tool_name = "fixture_lookup"
    authorization = ToolAuthorizationReceipt(
        task_id=task_id,
        conversation_id="conversation-1",
        tool_name=tool_name,
        required_permission=READ,
        input_sha256=hashlib.sha256(input_json.encode()).hexdigest(),
        authorized=True,
    )
    return ToolReceipt(
        task_id=task_id,
        conversation_id="conversation-1",
        metadata=ToolExecutionMetadata(
            tool_name=tool_name,
            execution_id="call-1",
            status=ToolExecutionStatus.SUCCEEDED,
            started_at=NOW,
            finished_at=NOW,
        ),
        required_permission=READ,
        input_json=input_json,
        output_json=json.dumps({"evidence": [evidence().model_dump(mode="json")]}),
        evidence=(evidence(),),
        proposed_actions=(),
        authorization=authorization,
    )


def complete(value: PlanningTracker, todo_id: str, task_id: str) -> None:
    value.start_todo(todo_id, specialist_task_id=task_id)
    value.specialist_started(todo_id, specialist_task_id=task_id)
    value.specialist_completed(todo_id, specialist_task_id=task_id)
    value.complete_todo(
        todo_id,
        completion=VerifiedTodoCompletion.from_receipts(
            execution_task_id=task_id,
            conversation_id="conversation-1",
            receipts=(receipt(task_id),),
        ),
    )


def test_trivial_plan_has_no_todos_or_unnecessary_progress_updates():
    value = PlanningTracker.create(
        workflow_task_id="workflow-1",
        conversation_id="conversation-1",
        original_objective="Read one source.",
        steps=(
            SupervisorPlanStep(
                step_id="step-1",
                description="Read one trusted source.",
                expected_output="One verified observation.",
            ),
        ),
        tracking_enabled=False,
        clock=fixed_clock,
    )

    assert value.plan.todos == ()
    assert [event.event for event in value.events] == [PlanningEventType.PLAN_CREATED]


def test_task_plan_rejects_invalid_dependency_proposals_and_trivial_todo_requests():
    with pytest.raises(ValidationError, match="multi-step"):
        TaskPlan(
            objective="Read one source.",
            track_progress=True,
            steps=(PlanStep(description="Read.", expected_output="Observation."),),
        )
    with pytest.raises(ValidationError, match="known step"):
        TaskPlan(
            objective="Read two sources.",
            steps=(
                PlanStep(description="First.", expected_output="First.", depends_on=(2,)),
                PlanStep(description="Second.", expected_output="Second.", depends_on=(3,)),
            ),
        )
    with pytest.raises(ValidationError, match="cycle"):
        TaskPlan(
            objective="Read two sources.",
            steps=(
                PlanStep(description="First.", expected_output="First.", depends_on=(2,)),
                PlanStep(description="Second.", expected_output="Second.", depends_on=(1,)),
            ),
        )


def test_complex_plan_tracks_dependency_aware_verified_completion_and_safe_events():
    value = tracker(dependencies=True)
    approve(value)

    assert value.plan.frozen_scope is not None
    assert value.plan.status == PlanStatus.APPROVED
    assert value.plan.todos[1].dependency_ids == ("todo-1",)
    with pytest.raises(ValueError, match="dependencies"):
        value.start_todo("todo-2", specialist_task_id="specialist-2")

    complete(value, "todo-1", "specialist-1")
    complete(value, "todo-2", "specialist-2")
    value.workflow_completed()

    assert value.plan.status == PlanStatus.COMPLETED
    assert [todo.status for todo in value.plan.todos] == [
        TodoStatus.COMPLETED,
        TodoStatus.COMPLETED,
    ]
    assert value.plan.todos[0].completion_evidence == evidence()
    assert [event.event for event in value.events] == [
        PlanningEventType.PLAN_CREATED,
        PlanningEventType.TODO_CREATED,
        PlanningEventType.TODO_CREATED,
        PlanningEventType.PLAN_SUBMITTED_FOR_APPROVAL,
        PlanningEventType.PLAN_APPROVED,
        PlanningEventType.TODO_STARTED,
        PlanningEventType.SPECIALIST_STARTED,
        PlanningEventType.SPECIALIST_COMPLETED,
        PlanningEventType.TODO_COMPLETED,
        PlanningEventType.TODO_STARTED,
        PlanningEventType.SPECIALIST_STARTED,
        PlanningEventType.SPECIALIST_COMPLETED,
        PlanningEventType.TODO_COMPLETED,
        PlanningEventType.WORKFLOW_COMPLETED,
    ]
    assert all(event.timestamp.tzinfo is not None for event in value.events)
    assert all(event.workflow_task_id == "workflow-1" for event in value.events)
    assert "trusted source" not in value.events[-1].model_dump_json()


def test_plan_contract_rejects_duplicate_ids_unknown_dependencies_and_cycles():
    first = TodoItem(
        todo_id="todo-1",
        plan_step_id="step-1",
        description="First.",
        created_at=NOW,
        updated_at=NOW,
    )
    second = TodoItem(
        todo_id="todo-2",
        plan_step_id="step-2",
        description="Second.",
        dependency_ids=("todo-1",),
        created_at=NOW,
        updated_at=NOW,
    )
    base = {
        "plan_id": "plan-1",
        "workflow_task_id": "workflow-1",
        "conversation_id": "conversation-1",
        "original_objective": "Collect observations.",
        "steps": steps(),
        "tracking_enabled": True,
        "status": PlanStatus.PROPOSED,
        "created_at": NOW,
        "updated_at": NOW,
    }
    with pytest.raises(ValidationError, match="todo IDs"):
        SupervisorExecutionPlan(**base, todos=(first, first))
    with pytest.raises(ValidationError, match="known todos"):
        SupervisorExecutionPlan(
            **base,
            todos=(
                first,
                second.model_copy(update={"dependency_ids": ("missing",)}),
            ),
        )
    with pytest.raises(ValidationError, match="cycle"):
        SupervisorExecutionPlan(
            **base,
            todos=(
                first.model_copy(update={"dependency_ids": ("todo-2",)}),
                second,
            ),
        )


def test_completed_todo_requires_authorized_receipts_and_history_is_immutable():
    with pytest.raises(ValidationError, match="authorized execution evidence"):
        TodoItem(
            todo_id="todo-1",
            plan_step_id="step-1",
            description="First.",
            status=TodoStatus.COMPLETED,
            execution_task_id="specialist-1",
            created_at=NOW,
            updated_at=NOW,
        )

    value = tracker()
    approve(value)
    value.start_todo("todo-1", specialist_task_id="specialist-1")
    with pytest.raises(ValueError, match="private receipts"):
        VerifiedTodoCompletion.from_receipts(
            execution_task_id="specialist-1", conversation_id="conversation-1", receipts=()
        )

    value = tracker()
    approve(value)
    complete(value, "todo-1", "specialist-1")
    completed = value.plan.todos[0]
    with pytest.raises(ValueError, match="completed or cancelled"):
        value.block_todo("todo-1", failure=FailureInfo(code="LATE_FAILURE", message="Too late."))
    with pytest.raises(ValidationError):
        completed.description = "rewrite completed history"  # type: ignore[misc]
    assert value.plan.todos[0] == completed


def test_model_plan_text_cannot_grant_permissions_or_expand_frozen_scope():
    value = tracker(proposes_execute=True)
    approve(value)
    frozen = value.plan.frozen_scope
    assert frozen is not None
    assert frozen.permissions == (READ,)
    assert frozen.tool_manifest == (FrozenToolGrant(tool_name="fixture_lookup", permission=READ),)
    assert value.plan.steps[0].proposed_permissions == (EXECUTE,)

    assert value.plan.frozen_scope == frozen
    with pytest.raises(ValueError, match="invalid plan status"):
        value.approve(
            permissions=(READ, EXECUTE),
            tool_manifest=(FrozenToolGrant(tool_name="fixture_write", permission=EXECUTE),),
        )


@pytest.mark.parametrize(
    "tampering", ["identity", "authorization", "input", "output", "scope", "failed"]
)
def test_completion_fails_closed_for_forged_or_out_of_scope_receipts(tampering):
    value = tracker()
    approve(value)
    value.start_todo("todo-1", specialist_task_id="specialist-1")
    observed = receipt("specialist-1")
    if tampering == "identity":
        observed = replace(observed, task_id="other")
    elif tampering == "authorization":
        observed = replace(observed, authorization=None)
    elif tampering == "input":
        observed = replace(observed, input_json='{"key":"forged"}')
    elif tampering == "output":
        observed = replace(observed, output_json='{"evidence":[]}')
    elif tampering == "scope":
        other = PermissionGrant(permission="fixture.other", category=PermissionCategory.READ)
        observed = replace(
            observed,
            required_permission=other,
            authorization=replace(observed.authorization, required_permission=other),
        )
    else:
        observed = replace(
            observed,
            metadata=ToolExecutionMetadata(
                tool_name="fixture_lookup",
                execution_id="call-1",
                status=ToolExecutionStatus.FAILED,
                started_at=NOW,
                finished_at=NOW,
                failure=FailureInfo(code="TOOL_FAILURE", message="Read failed."),
            ),
        )
    with pytest.raises(ValueError):
        proof = VerifiedTodoCompletion.from_receipts(
            execution_task_id="specialist-1", conversation_id="conversation-1", receipts=(observed,)
        )
        value.complete_todo("todo-1", completion=proof)
    assert value.plan.todos[0].status == TodoStatus.IN_PROGRESS


def test_model_or_api_values_cannot_be_used_as_receipt_proof():
    with pytest.raises(TypeError, match="private tool receipts"):
        VerifiedTodoCompletion.from_receipts(
            execution_task_id="specialist-1", conversation_id="conversation-1", receipts=({},)
        )


def test_block_and_cancellation_never_claim_completion_or_side_effect_reversal():
    value = tracker()
    approve(value)
    value.start_todo("todo-1", specialist_task_id="specialist-1")
    value.block_todo(
        "todo-1",
        specialist_task_id="specialist-1",
        failure=FailureInfo(code="TOOL_FAILURE", message="The trusted tool did not complete."),
    )
    assert value.plan.todos[0].status == TodoStatus.BLOCKED
    with pytest.raises(ValueError, match="all tracked todos"):
        value.workflow_completed()
    value.cancel_open_todos()
    assert value.plan.status == PlanStatus.CANCELLED
    assert value.plan.todos[0].status == TodoStatus.CANCELLED
    assert PlanningEventType.TODO_CANCELLED in [event.event for event in value.events]
    assert all(todo.status != TodoStatus.COMPLETED for todo in value.plan.todos)


def test_time_normalization_is_utc_for_plans_todos_and_events():
    karachi = NOW.astimezone(ZoneInfo("Asia/Karachi"))
    value = PlanningTracker.create(
        workflow_task_id="workflow-1",
        conversation_id="conversation-1",
        original_objective="Collect two verified observations.",
        steps=steps(),
        tracking_enabled=True,
        clock=lambda: karachi,
    )
    assert value.plan.created_at.utcoffset() == timedelta(0)
    assert all(event.timestamp.utcoffset() == timedelta(0) for event in value.events)
