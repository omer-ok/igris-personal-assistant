"""Authorized workflow fixtures and resilience tests with in-memory fakes."""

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
    EvidenceReference,
    ProposedAction,
    TaskStatus,
)
from app.personal import PersonalAgent
from app.personal.registry import PersonalToolOutput, PersonalToolRegistry, PersonalToolSpec
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)
from app.supervisor import Supervisor
from app.supervisor.authorized_workflow import AuthorizedWorkflow, WorkflowLimits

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


async def authorize_plan(request, approved_plan):
    return request.objective == approved_plan.objective == "lookup alpha"


async def authorize_input(scope, spec, query):
    return spec.name == "fixture_lookup" and query.key == "alpha"


def setup(
    *,
    limits=None,
    personal_model=None,
    plan_authorizer=authorize_plan,
    input_authorizer=authorize_input,
    handler_override=None,
    supervisor_model=None,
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
        return (
            bool(observations)
            and task.objective == "lookup alpha"
            and observations[0].input == Query(key="alpha")
        )

    personal = PersonalAgent(
        personal_model or fixture_model(),
        PersonalToolRegistry(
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
        ),
        completion_criterion=completed,
        response_mode="tool",
        clock=lambda: NOW,
    )
    supervisor = Supervisor(
        supervisor_model
        or FakeModel(
            responses=[
                plan(),
                call(
                    "call_personal_agent",
                    {
                        "objective": "lookup alpha",
                        "instructions": "lookup alpha",
                        "expected_output": "fixture",
                    },
                ),
                call("SupervisorInterpretation", {"summary": "The lookup completed."}),
            ]
        ),
        personal_agent=personal,
        authorized_workflow=AuthorizedWorkflow(
            approve_plan=plan_authorizer,
            authorize_tool_input=input_authorizer,
            limits=limits,
        ),
        response_mode="tool",
        clock=lambda: NOW,
    )
    return supervisor, calls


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


def request():
    return AgentTaskRequest(conversation_id="conv", objective="lookup alpha")


@pytest.mark.asyncio
async def test_authorized_task_completes_with_private_receipt_and_no_evaluation():
    supervisor, calls = setup()
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.COMPLETED
    assert calls == ["alpha"]
    assert result.authorized_receipts[0].evidence[0].source_id == "alpha"
    assert "authorized_receipts" not in result.model_dump_json()
    assert not any("evaluation" in event.event for event in result.trace)


@pytest.mark.asyncio
async def test_rejected_plan_stops_before_specialist_dispatch():
    async def reject(*_):
        return False

    supervisor, calls = setup(plan_authorizer=reject)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "SCOPE_DENIED"
    assert calls == []


@pytest.mark.asyncio
async def test_out_of_scope_tool_arguments_reach_frozen_policy_before_handler():
    observed = []

    async def authorize(scope, spec, query):
        observed.append((spec.name, query.key))
        return query.key == "alpha"

    model = FakeModel(
        responses=[
            call("fixture_lookup", {"key": "outside"}),
            call("PersonalDraft", {"summary": "not used"}),
        ]
    )
    supervisor, calls = setup(personal_model=model, input_authorizer=authorize)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert observed == [("fixture_lookup", "outside")]
    assert calls == []
    assert result.authorized_receipts[0].metadata.failure.code == "SCOPE_DENIED"


@pytest.mark.asyncio
async def test_workflow_timeout_fails_without_completion():
    started = asyncio.Event()

    async def blocked_plan(*_):
        started.set()
        await asyncio.Event().wait()

    supervisor, calls = setup(
        plan_authorizer=blocked_plan, limits=WorkflowLimits(timeout_seconds=0.1)
    )
    task = asyncio.create_task(supervisor.run(request(), context()))
    await asyncio.wait_for(started.wait(), 1)
    result = await task
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"
    assert calls == []


@pytest.mark.asyncio
async def test_mismatched_context_cannot_reach_model_or_tools():
    supervisor, calls = setup()
    mismatched = context().model_copy(update={"conversation_id": "different"})
    result = await supervisor.run(request(), mismatched)
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "CONTEXT_MISMATCH"
    assert calls == []


@pytest.mark.asyncio
async def test_approval_preserves_proposal_without_executing_a_write():
    async def propose(query):
        return Lookup(value="proposal", proposed_actions=(proposal(),))

    supervisor, calls = setup(handler_override=propose)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.NEEDS_APPROVAL
    assert result.report.proposed_actions == (proposal(),)
    assert result.pending_proposals == (proposal(),)
    assert calls == ["alpha"]


@pytest.mark.asyncio
async def test_failed_report_preserves_pending_proposal():
    async def propose(query):
        return Lookup(value="proposal", proposed_actions=(proposal(),))

    bad_model = FakeModel(
        responses=[call("fixture_lookup", {"key": "alpha"}), call("PersonalDraft", {"summary": 5})]
    )
    supervisor, _ = setup(handler_override=propose, personal_model=bad_model)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert result.pending_proposals == (proposal(),)
    assert result.report.proposed_actions == ()
    assert result.authorized_receipts


@pytest.mark.asyncio
async def test_invalid_specialist_report_preserves_receipts_and_pending_proposal():
    from app.personal import PersonalRun

    async def propose(query):
        return Lookup(value="proposal", proposed_actions=(proposal(),))

    supervisor, _ = setup(handler_override=propose)
    delegate = supervisor._personal_agent

    class InvalidReport:
        limits = delegate.limits
        tool_manifest = delegate.tool_manifest

        async def run(self, *args, **kwargs):
            valid = await delegate.run(*args, **kwargs)
            result = PersonalRun.model_construct(report={"invalid": "report"}, trace=valid.trace)
            result._receipts = valid.receipts
            return result

    supervisor._personal_agent = InvalidReport()
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert result.pending_proposals == (proposal(),)
    assert result.report.proposed_actions == ()
    assert len(result.authorized_receipts) == 1


@pytest.mark.asyncio
async def test_concurrent_workflows_respect_limit_and_isolate_trusted_context():
    first_entered, release_first = asyncio.Event(), asyncio.Event()
    authorizations, scoped_permissions = [], []

    async def approve(task, approved):
        authorizations.append(task.conversation_id)
        if len(authorizations) == 1:
            first_entered.set()
            await release_first.wait()
        return task.objective == approved.objective == "lookup alpha"

    async def authorize(scope, spec, query):
        scoped_permissions.append(tuple(grant.permission for grant in scope.permissions))
        return spec.name == "fixture_lookup" and query.key == "alpha"

    delegation = {
        "objective": "lookup alpha",
        "instructions": "lookup alpha",
        "expected_output": "fixture",
    }
    model = FakeModel(
        responses=[
            plan(),
            call("call_personal_agent", delegation, "first-delegate"),
            call("SupervisorInterpretation", {"summary": "Done."}, "first-result"),
            plan(),
            call("call_personal_agent", delegation, "second-delegate"),
            call("SupervisorInterpretation", {"summary": "Done."}, "second-result"),
        ]
    )
    supervisor, calls = setup(
        supervisor_model=model,
        plan_authorizer=approve,
        input_authorizer=authorize,
        limits=WorkflowLimits(max_concurrency=1),
    )
    extra = PermissionGrant(permission="fixture.other", category=PermissionCategory.READ)
    second_context = build_runtime_context(
        task_id="parent-2",
        conversation_id="conv-2",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=(READ, extra)),
    )
    first = asyncio.create_task(supervisor.run(request(), context()))
    await asyncio.wait_for(first_entered.wait(), 2)
    second = asyncio.create_task(
        supervisor.run(
            AgentTaskRequest(conversation_id="conv-2", objective="lookup alpha"), second_context
        )
    )
    await asyncio.sleep(0)
    assert authorizations == ["conv"]
    release_first.set()
    results = await asyncio.wait_for(asyncio.gather(first, second), 3)
    assert all(result.response.status == TaskStatus.COMPLETED for result in results)
    assert authorizations == ["conv", "conv-2"]
    assert scoped_permissions == [(READ.permission,), (READ.permission, extra.permission)]
    assert calls == ["alpha", "alpha"]
    assert results[0].personal_reports[0].task_id != results[1].personal_reports[0].task_id


@pytest.mark.asyncio
async def test_shared_model_budget_does_not_reset_for_next_specialist():
    from test_authorized_security import Result, make_supervisor, request_and_context

    calls = []

    async def handler(query):
        calls.append(query.key)
        return Result(
            value="fixture",
            evidence=(
                EvidenceReference(
                    source_type="fixture", source_id=query.key, description="Fixture"
                ),
            ),
        )

    supervisor = make_supervisor(handler, limits=WorkflowLimits(max_model_calls=5))
    task, trusted = request_and_context()
    result = await supervisor.run(task, trusted)
    assert result.response.status == TaskStatus.FAILED
    assert calls == ["alpha"]
    assert len(result.authorized_receipts) == 1


@pytest.mark.asyncio
async def test_tool_failure_is_not_completed_and_error_is_sanitized():
    async def broken(query):
        raise RuntimeError("private upstream details")

    supervisor, _ = setup(handler_override=broken)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert result.authorized_receipts[0].metadata.failure.code == "TOOL_ERROR"
    assert "private upstream details" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_shared_model_budget_fails_without_silently_completing():
    supervisor, _ = setup(limits=WorkflowLimits(max_model_calls=1))
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED


@pytest.mark.asyncio
async def test_graph_budget_fails_closed_before_tool_execution():
    supervisor, calls = setup(limits=WorkflowLimits(max_graph_steps=2))
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert calls == []


@pytest.mark.asyncio
async def test_external_cancellation_not_swallowed_by_plan_authorizer():
    started = asyncio.Event()

    async def suppress_cancel(*_):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return True

    supervisor, calls = setup(plan_authorizer=suppress_cancel)
    task = asyncio.create_task(supervisor.run(request(), context()))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == []
