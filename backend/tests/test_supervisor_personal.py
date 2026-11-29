"""Offline tests of the narrow Supervisor-to-Personal-Agent boundary."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, ValidationError

from app.contracts import (
    AgentTaskRequest,
    TaskStatus,
)
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)
from app.supervisor import Supervisor, SupervisorLimits
from app.supervisor.core import PersonalDelegationInput

_NOW = datetime(2026, 11, 16, 19, 0, tzinfo=UTC)
_LATER = _NOW + timedelta(minutes=10)


class ScriptedModel(FakeMessagesListChatModel):
    bound_names: list[str] = Field(default_factory=list)
    observed_messages: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        self.bound_names = [getattr(tool, "name", "structured_output") for tool in tools]
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.observed_messages.extend(str(message.content) for message in messages)
        return super()._generate(messages, *args, **kwargs)


def tool_call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": "test-call", "type": "tool_call"}],
    )


def plan_message() -> AIMessage:
    return tool_call(
        "TaskPlan",
        {
            "objective": "Find a local sample",
            "steps": [{"description": "Review the specialist report", "expected_output": "Plan"}],
        },
    )


def request_and_context(permission: str = "test.read"):
    request = AgentTaskRequest(conversation_id="conversation-1", objective="Find a local sample")
    grant = PermissionGrant(permission=permission, category=PermissionCategory.READ)
    context = build_runtime_context(
        task_id="task-1",
        conversation_id="conversation-1",
        clock=lambda: _NOW,
        trusted_access=TrustedAccessContext(permissions=(grant,)),
    )
    return request, context


@pytest.mark.parametrize("claim", ["permissions", "context", "task_id", "available_permissions"])
def test_model_visible_schema_rejects_security_sensitive_claims(claim):
    with pytest.raises(ValidationError):
        PersonalDelegationInput.model_validate(
            {"objective": "task", "instructions": "do", "expected_output": "result", claim: {}}
        )


@pytest.mark.asyncio
async def test_forged_model_permission_claim_never_reaches_specialist():
    from test_authorized_resilience import FakeModel, call, context, plan, request, setup

    model = FakeModel(
        responses=[
            plan(),
            call(
                "call_personal_agent",
                {
                    "objective": "lookup alpha",
                    "instructions": "lookup alpha",
                    "expected_output": "fixture",
                    "permissions": ["all"],
                },
            ),
        ]
    )
    supervisor, calls = setup(supervisor_model=model)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert calls == []


@pytest.mark.asyncio
async def test_report_for_wrong_task_is_rejected_and_not_exposed(caplog):
    from test_authorized_resilience import context, request, setup

    supervisor, _ = setup()
    delegate = supervisor._personal_agent

    class WrongIdentity:
        limits = delegate.limits
        tool_manifest = delegate.tool_manifest

        async def run(self, *args, **kwargs):
            result = await delegate.run(*args, **kwargs)
            result.report = result.report.model_copy(update={"task_id": "wrong"})
            return result

    supervisor._personal_agent = WrongIdentity()
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert result.personal_reports == ()
    assert "wrong" not in result.model_dump_json()
    assert "wrong" not in caplog.text


@pytest.mark.asyncio
async def test_private_specialist_data_is_not_given_to_supervisor_model():
    from test_authorized_resilience import (
        EvidenceReference,
        FakeModel,
        Lookup,
        call,
        context,
        plan,
        request,
        setup,
    )

    sentinel = "private-specialist-content-test-only"

    async def lookup(query):
        return Lookup(
            value=sentinel,
            evidence=(
                EvidenceReference(
                    source_type="fixture", source_id=query.key, description="Fixture"
                ),
            ),
        )

    model = FakeModel(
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
            call("SupervisorInterpretation", {"summary": "Done."}),
        ]
    )
    supervisor, _ = setup(supervisor_model=model, handler_override=lookup)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.COMPLETED
    assert all(sentinel not in message for message in model.seen)
    assert sentinel not in result.model_dump_json()


@pytest.mark.asyncio
async def test_report_survives_later_supervisor_model_failure():
    from test_authorized_resilience import FakeModel, call, context, plan, request, setup

    class LaterFailure(FakeModel):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(messages[-1], ToolMessage):
                raise RuntimeError("private-provider-failure")  # noqa: TRY004 - simulated failure
            return super()._generate(messages, *args, **kwargs)

    model = LaterFailure(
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
        ]
    )
    supervisor, calls = setup(supervisor_model=model)
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert calls == ["alpha"]
    assert len(result.authorized_receipts) == 1
    assert "private-provider-failure" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_parallel_specialist_calls_fail_closed_and_do_not_duplicate_execution():
    from test_authorized_resilience import FakeModel, call, context, plan, request, setup

    args = {
        "objective": "lookup alpha",
        "instructions": "lookup alpha",
        "expected_output": "fixture",
    }
    batch = AIMessage(
        content="",
        tool_calls=[
            {"name": "call_personal_agent", "args": args, "id": "one", "type": "tool_call"},
            {"name": "call_personal_agent", "args": args, "id": "two", "type": "tool_call"},
        ],
    )
    supervisor, calls = setup(
        supervisor_model=FakeModel(
            responses=[
                plan(),
                batch,
                call("SupervisorInterpretation", {"summary": "Attempted."}),
            ]
        )
    )
    result = await supervisor.run(request(), context())
    assert result.response.status == TaskStatus.FAILED
    assert len(calls) <= 1


@pytest.mark.asyncio
async def test_outer_workflow_timeout_cancels_personal_invocation():
    from test_authorized_resilience import WorkflowLimits, context, request, setup

    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def blocked(_):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    supervisor, _ = setup(handler_override=blocked, limits=WorkflowLimits(timeout_seconds=0.1))
    result = await supervisor.run(request(), context())
    assert entered.is_set() and cancelled.is_set()
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"


@pytest.mark.asyncio
async def test_cancelling_workflow_propagates_into_personal_invocation():
    from test_authorized_resilience import context, request, setup

    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def blocked(_):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    supervisor, _ = setup(handler_override=blocked)
    task = asyncio.create_task(supervisor.run(request(), context()))
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_model_suppressing_timeout_cannot_turn_expired_run_into_success():
    class CancellationSuppressingModel(ScriptedModel):
        async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return ChatResult(generations=[ChatGeneration(message=plan_message())])

    request, context = request_and_context()
    result = await Supervisor(
        CancellationSuppressingModel(responses=[plan_message()]),
        response_mode="tool",
        clock=lambda: _LATER,
        limits=SupervisorLimits(timeout_seconds=0.01),
    ).run(request, context)
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"


@pytest.mark.asyncio
async def test_caller_cancellation_is_not_swallowed_by_a_model():
    class CancellationSuppressingModel(ScriptedModel):
        started: asyncio.Event = Field(default_factory=asyncio.Event)
        suppressed: bool = False

        async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
            self.started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.suppressed = True
                return ChatResult(generations=[ChatGeneration(message=plan_message())])

    request, context = request_and_context()
    model = CancellationSuppressingModel(responses=[plan_message()])
    supervisor = Supervisor(model, response_mode="tool", clock=lambda: _LATER)
    task = asyncio.create_task(supervisor.run(request, context))
    try:
        await asyncio.wait_for(model.started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert model.suppressed
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
