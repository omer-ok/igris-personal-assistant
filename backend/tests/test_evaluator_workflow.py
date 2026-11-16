"""Full evaluated workflow with only deterministic in-memory fakes."""

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

from app.contracts import (
    ActionParameter,
    AgentTaskRequest,
    Contract,
    EvaluationOutcome,
    EvidenceReference,
    ProposedAction,
    TaskStatus,
)
from app.evaluator import Evaluator
from app.personal import PersonalAgent
from app.personal.registry import PersonalToolOutput, PersonalToolRegistry, PersonalToolSpec
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)
from app.supervisor import Supervisor
from app.supervisor.workflow import EvaluatedWorkflow, WorkflowLimits

NOW = datetime(2026, 11, 16, 19, tzinfo=UTC)
READ = PermissionGrant(permission="fixture.read", category=PermissionCategory.READ)


class Query(Contract):
    key: str


class Lookup(PersonalToolOutput):
    value: str


class FakeModel(FakeMessagesListChatModel):
    calls: int = 0
    seen: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        self.seen.extend(str(message.content) for message in messages)
        return super()._generate(messages, *args, **kwargs)


def call(name: str, args: dict[str, Any], ident: str = "call") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": ident, "type": "tool_call"}]
    )


def plan() -> AIMessage:
    return call(
        "TaskPlan",
        {
            "objective": "lookup alpha",
            "steps": [{"description": "lookup alpha", "expected_output": "fixture"}],
        },
    )


def fixture_model() -> FakeModel:
    return FakeModel(
        responses=[
            call("fixture_lookup", {"key": "alpha"}),
            call("PersonalDraft", {"summary": "Looked up fixture."}),
        ]
    )


def context():
    return build_runtime_context(
        task_id="parent",
        conversation_id="conv",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=(READ,)),
    )


async def verified_evidence(receipt, evidence):
    return evidence.source_id == "alpha" and evidence in receipt.evidence


async def verified_completion(data):
    return data.task.objective == "lookup alpha" and len(data.receipts) == 1


async def verified_scope(data, receipt):
    return receipt.input_json == '{"key":"alpha"}'


async def authorize_plan(request, approved_plan):
    return request.objective == approved_plan.objective == "lookup alpha"


async def authorize_input(scope, spec, query):
    return spec.name == "fixture_lookup" and query.key == "alpha"


def setup(
    *,
    evaluator=None,
    limits=None,
    personal_model=None,
    plan_authorizer=authorize_plan,
    input_authorizer=authorize_input,
    handler_override=None,
):
    calls = []

    async def lookup(query: Query) -> Lookup:
        calls.append(query.key)
        if handler_override is not None:
            return await handler_override(query)
        return Lookup(
            value="fixture alpha",
            evidence=(
                EvidenceReference(
                    source_type="fixture", source_id=query.key, description="Local evidence"
                ),
            ),
        )

    async def completed(task, observations):
        return task.objective == "lookup alpha" and observations[0].input == Query(key="alpha")

    registry = PersonalToolRegistry(
        (
            PersonalToolSpec(
                name="fixture_lookup",
                description="Read local fixture",
                permission=READ,
                input_schema=Query,
                output_schema=Lookup,
                handler=lookup,
            ),
        )
    )
    personal = PersonalAgent(
        personal_model or fixture_model(),
        registry,
        completion_criterion=completed,
        response_mode="tool",
        clock=lambda: NOW,
    )
    evaluator = evaluator or Evaluator(
        evidence_verifier=verified_evidence,
        completion_verifier=verified_completion,
        tool_scope_verifier=verified_scope,
    )
    workflow = EvaluatedWorkflow(
        evaluator,
        approve_plan=plan_authorizer,
        authorize_tool_input=input_authorizer,
        limits=limits,
    )
    supervisor = Supervisor(
        FakeModel(responses=[plan()]),
        personal_agent=personal,
        evaluated_workflow=workflow,
        response_mode="tool",
        clock=lambda: NOW,
    )
    return supervisor, calls


@pytest.mark.asyncio
async def test_full_workflow_accepts_only_verified_work():
    supervisor, calls = setup()
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.COMPLETED
    assert calls == ["alpha"]
    assert len(result.attempts) == 1
    assert result.attempts[0].evaluation.outcome == EvaluationOutcome.ACCEPTED
    assert result.attempts[0].evaluation_details is not None
    assert result.attempts[0].evaluation_details.evidence[0].provenance == "verified"
    assert result.personal_reports[0].evidence[0].source_id == "alpha"
    assert [e.event for e in result.trace] == [
        "task_accepted",
        "plan_created",
        "specialist_invoked",
        "specialist_finished",
        "evaluation_started",
        "evaluation_accepted",
        "workflow_completed",
    ]


@pytest.mark.asyncio
async def test_revision_retains_identity_and_reevaluates():
    outcomes = iter([False, True])

    async def sometimes_verified(receipt, evidence):
        return next(outcomes)

    evaluator = Evaluator(
        evidence_verifier=sometimes_verified,
        completion_verifier=verified_completion,
        tool_scope_verifier=verified_scope,
    )
    supervisor, calls = setup(evaluator=evaluator)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.COMPLETED
    assert calls == ["alpha", "alpha"]
    assert [a.evaluation.outcome for a in result.attempts] == [
        EvaluationOutcome.NEEDS_REVISION,
        EvaluationOutcome.ACCEPTED,
    ]
    assert result.attempts[0].task_id == result.attempts[1].task_id
    assert "revision_requested" in [event.event for event in result.trace]


@pytest.mark.asyncio
async def test_revision_exhaustion_never_completes():
    async def unverified(receipt, evidence):
        return False

    evaluator = Evaluator(
        evidence_verifier=unverified,
        completion_verifier=verified_completion,
        tool_scope_verifier=verified_scope,
    )
    supervisor, calls = setup(evaluator=evaluator, limits=WorkflowLimits(max_revisions=0))
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.NEEDS_REVISION
    assert len(result.attempts) == 1
    assert calls == ["alpha"]


@pytest.mark.asyncio
async def test_scope_denial_happens_before_tool_execution():
    async def deny(scope, spec, query):
        return False

    supervisor, calls = setup(input_authorizer=deny)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert calls == []
    assert result.personal_reports[0].tool_metadata[0].failure.code == "SCOPE_DENIED"


@pytest.mark.asyncio
async def test_failed_evaluator_preserves_attempt_without_exception_leak():
    class BrokenEvaluator(Evaluator):
        async def evaluate_agent_task(self, data):
            raise RuntimeError("private evaluator detail")

    evaluator = BrokenEvaluator(
        evidence_verifier=verified_evidence,
        completion_verifier=verified_completion,
        tool_scope_verifier=verified_scope,
    )
    supervisor, _ = setup(evaluator=evaluator)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "EVALUATION_ERROR"
    assert len(result.attempts) == 1
    assert result.attempts[0].evaluation.outcome == EvaluationOutcome.REJECTED
    assert "private evaluator detail" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_workflow_timeout_fails_without_completion():
    started = asyncio.Event()

    async def blocked_plan(request, approved_plan):
        started.set()
        await asyncio.Event().wait()

    supervisor, calls = setup(
        plan_authorizer=blocked_plan, limits=WorkflowLimits(timeout_seconds=0.01)
    )
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert started.is_set()
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"
    assert calls == []


@pytest.mark.asyncio
async def test_unvalidated_context_cannot_reach_model_or_tools():
    supervisor, calls = setup()
    invalid = context().model_copy(update={"available_permissions": ["invalid"]})
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), invalid
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "VALIDATION_ERROR"
    assert calls == []


def proposal():
    return ProposedAction(
        action_id="proposed-action",
        description="Review proposed write",
        target_resource="fixture",
        parameters=(ActionParameter(name="key", value="alpha"),),
        required_permission=PermissionGrant(
            permission="fixture.write", category=PermissionCategory.EXECUTE
        ),
        approval_required=True,
    )


@pytest.mark.asyncio
async def test_approval_stops_workflow_without_execution():
    async def propose(query):
        return Lookup(value="proposal", proposed_actions=(proposal(),))

    supervisor, calls = setup(handler_override=propose)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.NEEDS_APPROVAL
    assert result.report.proposed_actions == (proposal(),)
    assert result.pending_proposals == (proposal(),)
    assert result.attempts[0].evaluation.outcome == EvaluationOutcome.NEEDS_HUMAN_APPROVAL
    assert calls == ["alpha"]
    assert result.trace[-1].event == "approval_required"


@pytest.mark.asyncio
async def test_failed_after_proposal_keeps_pending_proposal_and_failed_report():
    async def propose(query):
        return Lookup(value="proposal", proposed_actions=(proposal(),))

    bad_model = FakeModel(
        responses=[call("fixture_lookup", {"key": "alpha"}), call("PersonalDraft", {"summary": 5})]
    )
    supervisor, _ = setup(handler_override=propose, personal_model=bad_model)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.pending_proposals == (proposal(),)
    assert result.personal_reports[0].status == TaskStatus.FAILED
    assert result.report.proposed_actions == ()
    assert "retained separately" in result.report.warnings[0]


@pytest.mark.asyncio
async def test_global_tool_budget_is_not_reset_across_revision():
    async def not_verified(receipt, evidence):
        return False

    evaluator = Evaluator(
        evidence_verifier=not_verified,
        completion_verifier=verified_completion,
        tool_scope_verifier=verified_scope,
    )
    supervisor, calls = setup(
        evaluator=evaluator, limits=WorkflowLimits(max_specialist_tool_calls=1)
    )
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert calls == ["alpha"]
    assert len(result.attempts) == 2
    assert result.attempts[1].report.status == TaskStatus.FAILED


@pytest.mark.asyncio
async def test_tool_failure_is_not_completed():
    async def broken(query):
        raise RuntimeError("private upstream details")

    supervisor, _ = setup(handler_override=broken)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.personal_reports[0].tool_metadata[0].failure.code == "TOOL_ERROR"
    assert "private upstream details" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_evaluator_model_budget_fails_before_model_call():
    async def redacted_context(data):
        return "Fixture result available."

    evaluator = Evaluator(
        evidence_verifier=verified_evidence,
        completion_verifier=verified_completion,
        tool_scope_verifier=verified_scope,
        semantic_context_builder=redacted_context,
        semantic_model=FakeModel(responses=[plan()]),
        require_semantic=True,
    )
    supervisor, calls = setup(
        evaluator=evaluator, limits=WorkflowLimits(max_evaluator_model_calls=0)
    )
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "EVALUATOR_MODEL_LIMIT"
    assert len(result.attempts) == 1
    assert calls == ["alpha"]


@pytest.mark.asyncio
async def test_graph_budget_is_global_across_revision():
    async def unverified(receipt, evidence):
        return False

    evaluator = Evaluator(
        evidence_verifier=unverified,
        completion_verifier=verified_completion,
        tool_scope_verifier=verified_scope,
    )
    supervisor, calls = setup(evaluator=evaluator, limits=WorkflowLimits(max_graph_steps=60))
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "GRAPH_LIMIT"
    assert len(result.attempts) == 1
    assert calls == ["alpha"]


@pytest.mark.asyncio
async def test_external_cancellation_not_swallowed_by_plan_authorizer():
    started = asyncio.Event()

    async def suppress_cancel(request, approved_plan):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return True

    supervisor, calls = setup(plan_authorizer=suppress_cancel)
    task = asyncio.create_task(
        supervisor.run(
            AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
        )
    )
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == []
