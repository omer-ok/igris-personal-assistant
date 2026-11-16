"""Offline tests of the narrow Supervisor-to-Personal-Agent boundary."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, ValidationError

from app.contracts import (
    ActionParameter,
    AgentTaskRequest,
    EvidenceReference,
    FailureInfo,
    ProposedAction,
    SpecialistTaskReport,
    TaskStatus,
    ToolExecutionMetadata,
    ToolExecutionStatus,
)
from app.personal import PersonalResult, PersonalRun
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


def personal_call(**extra: Any) -> AIMessage:
    return tool_call(
        "call_personal_agent",
        {
            "objective": "Find a local sample",
            "instructions": "Use the available tools",
            "expected_output": "Sample reference",
            **extra,
        },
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


def make_report(status: TaskStatus = TaskStatus.COMPLETED, *, task_id: str = "task-1"):
    failure = FailureInfo(code="TEST_FAILURE", message="A local test tool failed.")
    evidence = EvidenceReference(
        source_type="local_test", source_id="sample-1", description="Sample"
    )
    metadata = ToolExecutionMetadata(
        tool_name="private_test_tool",
        execution_id="call-1",
        status=ToolExecutionStatus.SUCCEEDED,
        started_at=_NOW,
        finished_at=_NOW,
    )
    action = ProposedAction(
        action_id="action-1",
        description="Review future action",
        target_resource="test-resource",
        parameters=(ActionParameter(name="subject", value="example"),),
        required_permission=PermissionGrant(
            permission="test.write", category=PermissionCategory.EXECUTE
        ),
        approval_required=True,
    )
    return SpecialistTaskReport[PersonalResult](
        task_id=task_id,
        agent_name="personal",
        status=status,
        summary="Local specialist result",
        result=PersonalResult(fields=(), model_summary="Unverified model text")
        if status != TaskStatus.FAILED
        else None,
        evidence=(evidence,),
        tool_metadata=(metadata,),
        proposed_actions=(action,) if status == TaskStatus.NEEDS_APPROVAL else (),
        approval_required=status == TaskStatus.NEEDS_APPROVAL,
        warnings=(),
        errors=(failure,) if status == TaskStatus.FAILED else (),
    )


class StubPersonal:
    def __init__(self, status: TaskStatus = TaskStatus.COMPLETED, *, wrong_id: bool = False):
        self.status = status
        self.wrong_id = wrong_id
        self.tasks = []

    async def run(self, task):
        self.tasks.append(task)
        return PersonalRun(
            report=make_report(self.status, task_id="wrong" if self.wrong_id else task.task_id),
            trace=(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("specialist_status", "supervisor_status"),
    [
        (TaskStatus.COMPLETED, TaskStatus.PENDING),
        (TaskStatus.FAILED, TaskStatus.FAILED),
        (TaskStatus.NEEDS_APPROVAL, TaskStatus.NEEDS_APPROVAL),
    ],
)
async def test_real_supervisor_graph_preserves_validated_report_and_status(
    specialist_status, supervisor_status
):
    request, context = request_and_context()
    model = ScriptedModel(responses=[personal_call(), plan_message()])
    personal = StubPersonal(specialist_status)
    result = await Supervisor(
        model, personal_agent=personal, response_mode="tool", clock=lambda: _LATER
    ).run(request, context)
    assert result.response.status == supervisor_status
    assert result.report.status == supervisor_status
    assert len(result.personal_reports) == 1
    report = result.personal_reports[0]
    assert report == make_report(specialist_status, task_id=personal.tasks[0].task_id)
    assert report.task_id != context.task_id
    assert result.report.evidence == report.evidence
    assert result.report.tool_metadata == report.tool_metadata
    if specialist_status == TaskStatus.FAILED:
        assert result.report.errors == report.errors
    if specialist_status == TaskStatus.NEEDS_APPROVAL:
        assert result.report.approval_required
        assert result.report.proposed_actions == report.proposed_actions
    if specialist_status == TaskStatus.COMPLETED:
        assert "await" in result.report.summary
    assert "call_personal_agent" in model.bound_names
    assert "private_test_tool" not in model.bound_names
    assert personal.tasks[0].context.available_permissions == context.available_permissions
    assert personal.tasks[0].context.timestamp_utc == _LATER
    assert personal.tasks[0].context.local_date == context.local_date
    assert personal.tasks[0].context.timestamp_local.hour == 0
    assert personal.tasks[0].context.timestamp_local.minute == 10


@pytest.mark.asyncio
async def test_no_delegation_does_not_mark_user_request_complete():
    request, context = request_and_context()
    result = await Supervisor(
        ScriptedModel(responses=[plan_message()]),
        personal_agent=StubPersonal(),
        response_mode="tool",
        clock=lambda: _LATER,
    ).run(request, context)
    assert result.response.status == TaskStatus.PENDING
    assert result.personal_reports == ()


@pytest.mark.parametrize("claim", ["permissions", "context", "task_id", "available_permissions"])
def test_model_visible_schema_rejects_security_sensitive_claims(claim):
    with pytest.raises(ValidationError):
        PersonalDelegationInput.model_validate(
            {
                "objective": "task",
                "instructions": "do",
                "expected_output": "result",
                claim: {},
            }
        )


@pytest.mark.asyncio
async def test_forged_model_permission_claim_never_reaches_specialist():
    request, context = request_and_context()
    personal = StubPersonal()
    result = await Supervisor(
        ScriptedModel(responses=[personal_call(permissions=["all"])]),
        personal_agent=personal,
        response_mode="tool",
        clock=lambda: _LATER,
    ).run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert personal.tasks == []


@pytest.mark.asyncio
async def test_report_for_wrong_task_is_rejected_and_not_exposed(caplog):
    request, context = request_and_context()
    result = await Supervisor(
        ScriptedModel(responses=[personal_call()]),
        personal_agent=StubPersonal(wrong_id=True),
        response_mode="tool",
        clock=lambda: _LATER,
    ).run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert result.personal_reports == ()
    assert "wrong" not in result.model_dump_json()
    assert "specialist report identity mismatch" not in caplog.text


@pytest.mark.asyncio
async def test_specialist_report_content_is_not_given_to_supervisor_model():
    request, context = request_and_context()
    sentinel = "private-specialist-content-test-only"

    class PrivatePersonal(StubPersonal):
        async def run(self, task):
            report = make_report(task_id=task.task_id)
            return PersonalRun(
                report=report.model_copy(
                    update={
                        "result": PersonalResult(fields=(), model_summary=sentinel),
                    }
                ),
                trace=(),
            )

    model = ScriptedModel(responses=[personal_call(), plan_message()])
    result = await Supervisor(
        model,
        personal_agent=PrivatePersonal(),
        response_mode="tool",
        clock=lambda: _LATER,
    ).run(request, context)
    assert result.personal_reports[0].result.model_summary == sentinel
    assert all(sentinel not in message for message in model.observed_messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("specialist_status", [TaskStatus.COMPLETED, TaskStatus.NEEDS_APPROVAL])
async def test_report_survives_a_later_supervisor_model_failure(specialist_status):
    class LaterFailureModel(ScriptedModel):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(messages[-1], ToolMessage):
                raise RuntimeError("private-provider-failure")  # noqa: TRY004 - simulated provider error
            return super()._generate(messages, *args, **kwargs)

    request, context = request_and_context()
    personal = StubPersonal(specialist_status)
    result = await Supervisor(
        LaterFailureModel(responses=[personal_call()]),
        personal_agent=personal,
        response_mode="tool",
        clock=lambda: _LATER,
    ).run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert len(result.personal_reports) == 1
    assert result.report.evidence == result.personal_reports[0].evidence
    assert result.report.tool_metadata == result.personal_reports[0].tool_metadata
    assert "private-provider-failure" not in result.model_dump_json()
    if specialist_status == TaskStatus.NEEDS_APPROVAL:
        assert result.personal_reports[0].approval_required
        assert "Pending approval requests remain" in result.report.warnings[0]
        assert not result.report.approval_required


class RoutingModel(ScriptedModel):
    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(messages[-1], HumanMessage):
            self.responses = [personal_call()]
        elif isinstance(messages[-1], ToolMessage):
            self.responses = [plan_message()]
        return super()._generate(messages, *args, **kwargs)


class ConcurrentPersonal(StubPersonal):
    def __init__(self):
        super().__init__()
        self.ready = asyncio.Event()

    async def run(self, task):
        self.tasks.append(task)
        if len(self.tasks) == 2:
            self.ready.set()
        await self.ready.wait()
        return PersonalRun(report=make_report(task_id=task.task_id), trace=())


@pytest.mark.asyncio
async def test_concurrent_supervisor_runs_keep_trusted_context_isolated():
    personal = ConcurrentPersonal()
    model = RoutingModel(responses=[personal_call()])
    supervisor = Supervisor(
        model, personal_agent=personal, response_mode="tool", clock=lambda: _LATER
    )
    request_a, context_a = request_and_context("permission-a")
    request_b, context_b = request_and_context("permission-b")
    results = await asyncio.wait_for(
        asyncio.gather(
            supervisor.run(request_a, context_a),
            supervisor.run(request_b, context_b),
        ),
        timeout=3,
    )
    assert all(result.response.status == TaskStatus.PENDING for result in results)
    observed = {task.context.available_permissions[0].permission for task in personal.tasks}
    assert observed == {"permission-a", "permission-b"}
    assert len({task.task_id for task in personal.tasks}) == 2


@pytest.mark.asyncio
async def test_parallel_specialist_calls_receive_distinct_server_generated_task_ids():
    request, context = request_and_context()
    personal = ConcurrentPersonal()
    first = personal_call().tool_calls[0]
    second = {**first, "id": "second-call"}
    batch = AIMessage(content="", tool_calls=[first, second])
    result = await Supervisor(
        ScriptedModel(responses=[batch, plan_message()]),
        personal_agent=personal,
        response_mode="tool",
        clock=lambda: _LATER,
    ).run(request, context)
    assert result.response.status == TaskStatus.PENDING
    assert len(result.personal_reports) == 2
    assert len({report.task_id for report in result.personal_reports}) == 2
    assert all(report.task_id != context.task_id for report in result.personal_reports)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "statuses",
    [
        (TaskStatus.NEEDS_APPROVAL, TaskStatus.NEEDS_APPROVAL),
        (TaskStatus.FAILED, TaskStatus.NEEDS_APPROVAL),
    ],
)
async def test_parallel_mixed_outcomes_do_not_hide_or_ambiguously_merge_approvals(statuses):
    class ParallelOutcomes(StubPersonal):
        def __init__(self):
            super().__init__()
            self.remaining = iter(statuses)

        async def run(self, task):
            return PersonalRun(
                report=make_report(next(self.remaining), task_id=task.task_id), trace=()
            )

    request, context = request_and_context()
    first = personal_call().tool_calls[0]
    second = {**first, "id": "second-call"}
    result = await Supervisor(
        ScriptedModel(
            responses=[AIMessage(content="", tool_calls=[first, second]), plan_message()]
        ),
        personal_agent=ParallelOutcomes(),
        response_mode="tool",
        clock=lambda: _LATER,
    ).run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert result.report.status == TaskStatus.FAILED
    assert result.report.proposed_actions == ()
    assert not result.report.approval_required
    assert "Pending approval requests remain" in result.report.warnings[0]
    assert len(result.personal_reports) == 2
    assert any(r.status == TaskStatus.NEEDS_APPROVAL for r in result.personal_reports)
    if statuses[0] == TaskStatus.NEEDS_APPROVAL:
        assert result.report.errors[0].code == "AMBIGUOUS_ACTION_IDS"
    else:
        assert result.report.errors[0].code == "TEST_FAILURE"


class BlockingPersonal(StubPersonal):
    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()
        self.cancelled = False

    async def run(self, task):
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


@pytest.mark.asyncio
async def test_outer_supervisor_timeout_cancels_personal_invocation():
    request, context = request_and_context()
    personal = BlockingPersonal()
    result = await Supervisor(
        ScriptedModel(responses=[personal_call()]),
        personal_agent=personal,
        response_mode="tool",
        clock=lambda: _LATER,
        limits=SupervisorLimits(timeout_seconds=0.05),
    ).run(request, context)
    assert personal.started.is_set()
    assert personal.cancelled
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"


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
async def test_cancelling_supervisor_propagates_into_personal_invocation():
    request, context = request_and_context()
    personal = BlockingPersonal()
    supervisor = Supervisor(
        ScriptedModel(responses=[personal_call()]),
        personal_agent=personal,
        response_mode="tool",
        clock=lambda: _LATER,
    )
    task = asyncio.create_task(supervisor.run(request, context))
    try:
        await asyncio.wait_for(personal.started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert personal.cancelled
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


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
