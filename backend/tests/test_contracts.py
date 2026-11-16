from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.contracts import (
    ActionParameter,
    AgentTaskRequest,
    AgentTaskResponse,
    EvaluationCheck,
    EvaluationOutcome,
    EvaluationResult,
    EvidenceReference,
    FailureInfo,
    ProposedAction,
    ResultField,
    SpecialistResult,
    SpecialistTaskInput,
    SpecialistTaskReport,
    TaskStatus,
    ToolExecutionMetadata,
    ToolExecutionStatus,
)
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)


def report_data() -> dict:
    return {
        "task_id": "task-1",
        "agent_name": "personal",
        "status": TaskStatus.RUNNING,
        "summary": "Working on the task",
        "result": None,
        "evidence": (),
        "tool_metadata": (),
        "proposed_actions": (),
        "approval_required": False,
        "warnings": (),
        "errors": (),
    }


def approval_action() -> ProposedAction:
    return ProposedAction(
        action_id="action-1",
        description="Modify a resource",
        target_resource="resource-1",
        parameters=(ActionParameter(name="subject", value="Example"),),
        required_permission=PermissionGrant(
            permission="modify", category=PermissionCategory.EXECUTE
        ),
        approval_required=True,
    )


def test_status_and_outcome_sets_match_blueprint() -> None:
    assert {status.value for status in TaskStatus} == {
        "pending",
        "running",
        "completed",
        "failed",
        "needs_approval",
        "needs_revision",
    }
    assert {outcome.value for outcome in EvaluationOutcome} == {
        "accepted",
        "rejected",
        "needs_revision",
        "needs_human_approval",
    }


@pytest.mark.parametrize("status", list(TaskStatus))
def test_all_task_statuses_validate(status: TaskStatus) -> None:
    data = report_data()
    data["status"] = status
    if status == TaskStatus.COMPLETED:
        data["result"] = SpecialistResult(fields=(ResultField(name="count", value=2),))
    elif status == TaskStatus.FAILED:
        data["errors"] = (FailureInfo(code="TOOL_ERROR", message="The task failed"),)
    elif status == TaskStatus.NEEDS_APPROVAL:
        data["approval_required"] = True
        data["proposed_actions"] = (approval_action(),)
    report = SpecialistTaskReport[SpecialistResult].model_validate(data)
    assert report.status == status
    assert (
        SpecialistTaskReport[SpecialistResult].model_validate_json(report.model_dump_json())
        == report
    )


@pytest.mark.parametrize("outcome", list(EvaluationOutcome))
def test_all_evaluation_outcomes_validate_and_round_trip(outcome: EvaluationOutcome) -> None:
    evaluation = EvaluationResult(
        task_id="task-1",
        agent_name="personal",
        outcome=outcome,
        summary="Review recorded",
        checks=(EvaluationCheck(name="schema", passed=True, explanation="Valid"),),
    )
    assert EvaluationResult.model_validate_json(evaluation.model_dump_json()) == evaluation


@pytest.mark.parametrize(
    "field",
    ["permissions", "available_permissions", "approval_policy", "context", "runtime_context"],
)
def test_untrusted_requests_reject_permission_and_context_claims(field: str) -> None:
    data = {"conversation_id": "conv-1", "objective": "Find a document", field: {}}
    with pytest.raises(ValidationError):
        AgentTaskRequest.model_validate(data)


def test_request_and_response_validate_and_round_trip() -> None:
    request = AgentTaskRequest(conversation_id="conv-1", objective="  Find a document  ")
    assert request.objective == "Find a document"
    assert AgentTaskRequest.model_validate_json(request.model_dump_json()) == request
    response = AgentTaskResponse(
        task_id="task-1", conversation_id="conv-1", status="pending", summary="Queued"
    )
    assert AgentTaskResponse.model_validate_json(response.model_dump_json()) == response
    with pytest.raises(ValidationError):
        AgentTaskRequest(conversation_id="conv-1", objective=" ")
    with pytest.raises(ValidationError):
        AgentTaskResponse(task_id="task-1", conversation_id="conv-1", status="unknown", summary="x")


def test_internal_task_matches_its_runtime_context() -> None:
    context = build_runtime_context(
        task_id="task-1",
        conversation_id="conv-1",
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        trusted_access=TrustedAccessContext(),
    )
    data = {
        "task_id": "task-1",
        "objective": "Find",
        "instructions": "Search",
        "expected_output": "Sources",
        "context": context,
    }
    task = SpecialistTaskInput(**data)
    assert SpecialistTaskInput.model_validate_json(task.model_dump_json()) == task
    with pytest.raises(ValidationError):
        SpecialistTaskInput(**{**data, "task_id": "another-task"})


def test_evidence_tool_metadata_and_failure_are_explicit_and_round_trip() -> None:
    evidence = EvidenceReference(
        source_type="document",
        source_id="sample-1",
        description="Referenced page",
        filename="example.pdf",
        page_number=2,
        extraction_method="text",
    )
    offset = timezone(timedelta(hours=5))
    failure = FailureInfo(code="TIMEOUT", message="Tool timed out", retryable=True)
    tool = ToolExecutionMetadata(
        tool_name="read_document",
        execution_id="exec-1",
        status=ToolExecutionStatus.TIMED_OUT,
        started_at=datetime(2026, 1, 1, 5, tzinfo=offset),
        finished_at=datetime(2026, 1, 1, 5, 1, tzinfo=offset),
        failure=failure,
    )
    assert tool.started_at == datetime(2026, 1, 1, tzinfo=UTC)
    data = report_data()
    data.update(status="failed", errors=(failure,), tool_metadata=(tool,), evidence=(evidence,))
    report = SpecialistTaskReport[SpecialistResult].model_validate(data)
    restored = SpecialistTaskReport[SpecialistResult].model_validate_json(report.model_dump_json())
    assert restored == report
    assert restored.evidence[0].page_number == 2
    assert restored.tool_metadata[0].failure == failure


def test_evidence_is_not_fabricated_or_required_for_schema_validation() -> None:
    data = report_data()
    data.update(status="completed", result=SpecialistResult(fields=()))
    assert SpecialistTaskReport[SpecialistResult].model_validate(data).evidence == ()
    with pytest.raises(ValidationError):
        EvidenceReference(source_type="document", source_id=" ", description="source")
    with pytest.raises(ValidationError):
        EvidenceReference(
            source_type="document", source_id="s", description="source", page_number=0
        )


def test_specialist_specific_result_round_trips_when_parameterized() -> None:
    class ExampleResult(SpecialistResult):
        source_count: int

    data = report_data()
    data.update(status="completed", result=ExampleResult(fields=(), source_count=2))
    report = SpecialistTaskReport[ExampleResult].model_validate(data)
    restored = SpecialistTaskReport[ExampleResult].model_validate_json(report.model_dump_json())
    assert restored.result is not None
    assert restored.result.source_count == 2


def test_report_status_and_approval_consistency() -> None:
    data = report_data()
    for invalid in (
        {"status": "completed"},
        {
            "status": "completed",
            "result": SpecialistResult(fields=()),
            "errors": (FailureInfo(code="x", message="bad"),),
        },
        {"status": "failed"},
        {"status": "needs_approval"},
        {"status": "needs_approval", "approval_required": True},
        {"status": "running", "approval_required": True},
        {
            "status": "completed",
            "result": SpecialistResult(fields=()),
            "proposed_actions": (approval_action(),),
        },
        {
            "status": "failed",
            "errors": (FailureInfo(code="x", message="bad"),),
            "proposed_actions": (approval_action(),),
        },
        {"status": "not-a-status"},
    ):
        with pytest.raises(ValidationError):
            SpecialistTaskReport[SpecialistResult].model_validate({**data, **invalid})


def test_action_requires_explicit_approval_and_exact_unique_parameters() -> None:
    action = approval_action()
    with pytest.raises(ValidationError):
        ProposedAction.model_validate({**action.model_dump(), "approval_required": False})
    with pytest.raises(ValidationError):
        ProposedAction.model_validate(
            {
                **action.model_dump(),
                "parameters": [
                    {"name": "subject", "value": "a"},
                    {"name": "subject", "value": "b"},
                ],
            }
        )


def test_invalid_tool_timing_and_failure_states_are_rejected() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    data = {
        "tool_name": "t",
        "execution_id": "e",
        "status": "succeeded",
        "started_at": start,
        "finished_at": start,
    }
    assert ToolExecutionMetadata(**data).failure is None
    for invalid in (
        {"started_at": datetime(2026, 1, 1)},
        {"finished_at": start - timedelta(seconds=1)},
        {"status": "failed"},
        {"failure": FailureInfo(code="x", message="bad")},
    ):
        with pytest.raises(ValidationError):
            ToolExecutionMetadata(**{**data, **invalid})


def test_evaluation_rejects_unknown_outcome_and_untyped_boolean() -> None:
    with pytest.raises(ValidationError):
        EvaluationResult(task_id="t", agent_name="a", outcome="unknown", summary="s", checks=())
    with pytest.raises(ValidationError):
        EvaluationCheck(name="schema", passed="true", explanation="not a boolean")
    with pytest.raises(ValidationError):
        EvaluationResult(
            task_id="t",
            agent_name="a",
            outcome="accepted",
            summary="s",
            checks=(EvaluationCheck(name="schema", passed=False, explanation="invalid"),),
        )
