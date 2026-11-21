"""Offline security checks for the authorized multi-step workflow."""

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from app.contracts import AgentTaskRequest, Contract, EvidenceReference, TaskStatus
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

NOW = datetime(2026, 11, 16, tzinfo=UTC)
READ = PermissionGrant(permission="fixture.read", category=PermissionCategory.READ)


class Query(Contract):
    key: str


class Result(PersonalToolOutput):
    value: str


class Model(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> "Model":
        return self


def call(name: str, args: dict, ident: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": ident, "type": "tool_call"}]
    )


def make_supervisor(handler, *, limits: WorkflowLimits | None = None) -> Supervisor:
    registry = PersonalToolRegistry(
        (
            PersonalToolSpec(
                name="fixture_lookup",
                description="Look up a fixture",
                permission=READ,
                input_schema=Query,
                output_schema=Result,
                handler=handler,
            ),
        )
    )

    async def complete(task, observations):
        return len(observations) == 1 and observations[0].output is not None

    async def approve(request, plan):
        return request.objective == plan.objective == "lookup alpha twice"

    async def authorize(scope, spec, query):
        return spec.name == "fixture_lookup" and query.key == "alpha"

    personal = PersonalAgent(
        Model(
            responses=[
                call("fixture_lookup", {"key": "alpha"}, "first"),
                call("PersonalDraft", {"summary": "done"}, "first-result"),
                call("fixture_lookup", {"key": "alpha"}, "second"),
                call("PersonalDraft", {"summary": "done"}, "second-result"),
            ]
        ),
        registry,
        completion_criterion=complete,
        response_mode="tool",
        clock=lambda: NOW,
    )
    planner = Model(
        responses=[
            call(
                "TaskPlan",
                {
                    "objective": "lookup alpha twice",
                    "steps": [
                        {"description": "lookup alpha", "expected_output": "first"},
                        {"description": "lookup alpha", "expected_output": "second"},
                    ],
                },
                "plan",
            ),
            call(
                "call_personal_agent",
                {
                    "objective": "lookup alpha",
                    "instructions": "lookup alpha",
                    "expected_output": "first",
                },
                "delegate-first",
            ),
            call("SupervisorInterpretation", {"summary": "First task finished."}, "reply-first"),
            call(
                "call_personal_agent",
                {
                    "objective": "lookup alpha",
                    "instructions": "lookup alpha",
                    "expected_output": "second",
                },
                "delegate-second",
            ),
            call("SupervisorInterpretation", {"summary": "Second task finished."}, "reply-second"),
        ]
    )
    return Supervisor(
        planner,
        personal_agent=personal,
        authorized_workflow=AuthorizedWorkflow(
            approve_plan=approve, authorize_tool_input=authorize, limits=limits
        ),
        response_mode="tool",
        clock=lambda: NOW,
    )


def request_and_context():
    request = AgentTaskRequest(conversation_id="conv", objective="lookup alpha twice")
    context = build_runtime_context(
        task_id="parent",
        conversation_id="conv",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=(READ,)),
    )
    return request, context


@pytest.mark.asyncio
async def test_shared_tool_budget_does_not_reset_for_a_second_specialist():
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

    supervisor = make_supervisor(handler, limits=WorkflowLimits(max_specialist_tool_calls=1))
    request, context = request_and_context()
    result = await supervisor.run(request, context)
    assert calls == ["alpha"], (result.response, result.report.errors, result.trace)
    assert result.response.status == TaskStatus.FAILED
    assert len(result.authorized_receipts) >= 1
    assert "fixture" not in result.response.summary


@pytest.mark.asyncio
async def test_cancellation_propagates_during_specialist_handler():
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(query):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    request, context = request_and_context()
    task = asyncio.create_task(make_supervisor(handler).run(request, context))
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_supervisor_cannot_change_approved_delegation():
    calls = []

    async def handler(query):
        calls.append(query.key)
        raise AssertionError("An unapproved task reached its handler")

    supervisor = make_supervisor(handler)
    supervisor._model.responses[1] = call(
        "call_personal_agent",
        {
            "objective": "read everything",
            "instructions": "lookup alpha",
            "expected_output": "first",
        },
        "unapproved-delegation",
    )
    request, context = request_and_context()
    result = await supervisor.run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert calls == []


@pytest.mark.asyncio
async def test_supervisor_cannot_claim_completion_without_delegation():
    calls = []

    async def handler(query):
        calls.append(query.key)
        raise AssertionError("No specialist call was requested")

    supervisor = make_supervisor(handler)
    supervisor._model.responses[1] = call(
        "SupervisorInterpretation", {"summary": "Task complete."}, "no-delegation"
    )
    request, context = request_and_context()
    result = await supervisor.run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert calls == []
