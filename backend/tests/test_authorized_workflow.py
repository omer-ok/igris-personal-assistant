"""The Supervisor delegates under a frozen scope without an evaluator."""

import asyncio

import pytest
from langchain_core.messages import AIMessage
from test_authorized_resilience import (
    NOW,
    READ,
    FakeModel,
    Lookup,
    Query,
    authorize_input,
    authorize_plan,
    call,
    context,
    fixture_model,
    plan,
)

from app.contracts import AgentTaskRequest, EvidenceReference, TaskStatus
from app.personal import PersonalAgent
from app.personal.registry import PersonalToolRegistry, PersonalToolSpec
from app.supervisor import Supervisor
from app.supervisor.authorized_workflow import AuthorizedWorkflow


def supervisor_for(
    *,
    authorize=authorize_input,
    approve=authorize_plan,
    handler_override=None,
    personal_model=None,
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
        return task.objective == "lookup alpha" and observations[0].input == Query(key="alpha")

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
    workflow = AuthorizedWorkflow(approve_plan=approve, authorize_tool_input=authorize)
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
        authorized_workflow=workflow,
        response_mode="tool",
        clock=lambda: NOW,
    )
    return supervisor, calls


@pytest.mark.asyncio
async def test_supervisor_delegates_and_returns_private_authorized_receipts():
    supervisor, calls = supervisor_for()
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.COMPLETED
    assert calls == ["alpha"]
    assert len(result.personal_reports) == len(result.authorized_receipts) == 1
    assert result.authorized_receipts[0].evidence[0].source_id == "alpha"
    assert "authorized_receipts" not in result.model_dump_json()
    assert all("evaluation" not in item.event for item in result.trace)


@pytest.mark.asyncio
async def test_scope_denial_prevents_handler_invocation():
    async def reject(*_):
        return False

    supervisor, calls = supervisor_for(authorize=reject)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert not calls
    assert len(result.authorized_receipts) == 1
    authorization = result.authorized_receipts[0].authorization
    assert authorization is None or not authorization.authorized


@pytest.mark.asyncio
async def test_plan_denial_prevents_specialist_dispatch():
    async def reject(*_):
        return False

    supervisor, calls = supervisor_for(approve=reject)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert not calls and not result.authorized_receipts


@pytest.mark.asyncio
async def test_repeated_read_receipts_are_preserved_without_a_revision_gate():
    model = FakeModel(
        responses=[
            call("fixture_lookup", {"key": "alpha"}, "first"),
            call("fixture_lookup", {"key": "alpha"}, "second"),
            call("PersonalDraft", {"summary": "Looked up fixture."}),
        ]
    )
    supervisor, calls = supervisor_for(personal_model=model)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.COMPLETED
    assert calls == ["alpha", "alpha"]
    assert len(result.authorized_receipts) == 2


@pytest.mark.asyncio
async def test_cancellation_propagates_during_personal_tool_execution():
    started = asyncio.Event()

    async def wait_for_cancel(_query):
        started.set()
        await asyncio.Event().wait()

    supervisor, _ = supervisor_for(handler_override=wait_for_cancel)
    task = asyncio.create_task(
        supervisor.run(
            AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_supervisor_must_call_the_specialist_to_complete():
    model = FakeModel(responses=[plan(), call("SupervisorInterpretation", {"summary": "Done."})])
    supervisor, calls = supervisor_for(supervisor_model=model)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert not calls and not result.authorized_receipts


@pytest.mark.asyncio
async def test_supervisor_cannot_change_the_frozen_delegation():
    model = FakeModel(
        responses=[
            plan(),
            call(
                "call_personal_agent",
                {
                    "objective": "lookup beta",
                    "instructions": "lookup beta",
                    "expected_output": "fixture",
                },
            ),
            call("SupervisorInterpretation", {"summary": "Done."}),
        ]
    )
    supervisor, calls = supervisor_for(supervisor_model=model)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.FAILED
    assert not calls and not result.authorized_receipts


@pytest.mark.asyncio
async def test_graph_budget_is_shared_fairly_between_approved_steps():
    step = {"description": "lookup alpha", "expected_output": "fixture"}
    delegation = {
        "objective": "lookup alpha",
        "instructions": "lookup alpha",
        "expected_output": "fixture",
    }
    model = FakeModel(
        responses=[
            call("TaskPlan", {"objective": "lookup alpha", "steps": [step, step]}),
            call("call_personal_agent", delegation, "delegate-1"),
            call("SupervisorInterpretation", {"summary": "First lookup complete."}),
            call("call_personal_agent", delegation, "delegate-2"),
            call("SupervisorInterpretation", {"summary": "Second lookup complete."}),
        ]
    )
    supervisor, calls = supervisor_for(supervisor_model=model)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert result.response.status == TaskStatus.COMPLETED
    assert calls == ["alpha", "alpha"]
    assert len(result.authorized_receipts) == 2


@pytest.mark.asyncio
async def test_parallel_duplicate_dispatch_cannot_run_handler_twice():
    args = {
        "objective": "lookup alpha",
        "instructions": "lookup alpha",
        "expected_output": "fixture",
    }
    parallel = AIMessage(
        content="",
        tool_calls=[
            {"name": "call_personal_agent", "args": args, "id": "first", "type": "tool_call"},
            {"name": "call_personal_agent", "args": args, "id": "second", "type": "tool_call"},
        ],
    )
    model = FakeModel(
        responses=[
            plan(),
            parallel,
            call("SupervisorInterpretation", {"summary": "Lookup attempted."}),
        ]
    )
    supervisor, calls = supervisor_for(supervisor_model=model)
    result = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert len(calls) <= 1
    assert result.response.status == TaskStatus.FAILED
