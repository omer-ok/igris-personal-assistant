"""Personal Agent tests use actual local graphs and inert, typed fixture tools."""

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, ValidationError

from app.contracts import (
    ActionParameter,
    Contract,
    EvidenceReference,
    ProposedAction,
    SpecialistTaskInput,
    TaskStatus,
    ToolExecutionStatus,
)
from app.personal import PersonalAgent, PersonalLimits
from app.personal.core import _log_exception
from app.personal.registry import PersonalToolOutput, PersonalToolRegistry, PersonalToolSpec
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)

NOW = datetime(2026, 11, 16, 19, 0, tzinfo=UTC)
READ = PermissionGrant(permission="fixture.read", category=PermissionCategory.READ)


class Query(Contract):
    key: str


class Output(PersonalToolOutput):
    value: str


class ScriptedModel(FakeMessagesListChatModel):
    calls: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super()._generate(*args, **kwargs)


class FailingModel(ScriptedModel):
    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("private model diagnostic")


@pytest.mark.asyncio
async def test_personal_model_error_logs_only_a_fixed_stage_and_exception_type(monkeypatch):
    events: list[tuple[str, dict[str, object]]] = []

    def capture(message, *, extra):
        events.append((message, extra))

    monkeypatch.setattr(logging.getLogger("igris"), "warning", capture)
    result = await PersonalAgent(
        FailingModel(responses=[draft()]), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "MODEL_ERROR"
    assert events == [
        (
            "agent_execution_error",
            {"safe_metadata": {"stage": "personal_model", "exception_type": "RuntimeError"}},
        )
    ]
    assert "private model diagnostic" not in repr(events)


def test_unknown_exception_class_names_and_messages_do_not_enter_diagnostics(monkeypatch):
    events = []
    monkeypatch.setattr(
        logging.getLogger("igris"),
        "warning",
        lambda message, *, extra: events.append((message, extra)),
    )
    private_exception = type("sensitive_user_data", (Exception,), {})
    _log_exception("personal_execution", private_exception("private provider text"))
    assert events == [
        (
            "agent_execution_error",
            {"safe_metadata": {"stage": "personal_execution", "exception_type": "OtherError"}},
        )
    ]


class FailAfterFirstCall(ScriptedModel):
    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        if self.calls:
            raise RuntimeError("private model diagnostic")
        return super()._generate(*args, **kwargs)


class CapturingModel(ScriptedModel):
    observed: list[str] = Field(default_factory=list)

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.observed = [str(message.content) for message in messages]
        return super()._generate(messages, *args, **kwargs)


class BlockingModel(ScriptedModel):
    started: asyncio.Event = Field(default_factory=asyncio.Event)
    cancelled: bool = False

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class CancellationSuppressingModel(ScriptedModel):
    started: asyncio.Event = Field(default_factory=asyncio.Event)

    async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return ChatResult(generations=[ChatGeneration(message=draft())])


def call(name: str, args: dict[str, Any], ident: str = "call-1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": ident, "type": "tool_call"}]
    )


def draft(summary: str = "Fixture lookup attempted.") -> AIMessage:
    return call("PersonalDraft", {"summary": summary})


def task(
    *, permissions: tuple[PermissionGrant, ...] = (READ,), objective: str = "lookup alpha"
) -> SpecialistTaskInput:
    context = build_runtime_context(
        task_id="task-1",
        conversation_id="conv-1",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=permissions),
    )
    return SpecialistTaskInput(
        task_id="task-1",
        objective=objective,
        instructions="Use the fixture",
        expected_output="fixture",
        context=context,
    )


def registry(handler, *, timeout_seconds: float = 5.0) -> PersonalToolRegistry:
    return PersonalToolRegistry(
        (
            PersonalToolSpec(
                name="fixture_lookup",
                description="Look up an inert local fixture.",
                permission=READ,
                input_schema=Query,
                output_schema=Output,
                handler=handler,
                timeout_seconds=timeout_seconds,
            ),
        )
    )


async def criterion(original_task: SpecialistTaskInput, observations) -> bool:
    return (
        original_task.objective == "lookup alpha"
        and len(observations) == 1
        and observations[0].input == Query(key="alpha")
        and observations[0].output is not None
        and observations[0].output.value == "fixture alpha"
    )


async def lookup(query: Query) -> Output:
    return Output(
        value=f"fixture {query.key}",
        evidence=(
            EvidenceReference(
                source_type="fixture", source_id=query.key, description="Local fixture"
            ),
        ),
    )


@pytest.mark.asyncio
async def test_model_response_alone_is_not_task_completion():
    agent = PersonalAgent(
        ScriptedModel(responses=[draft("All done")]), response_mode="tool", clock=lambda: NOW
    )
    result = await agent.run(task())
    assert result.report.status == TaskStatus.NEEDS_REVISION
    assert result.report.evidence == ()
    assert result.report.tool_metadata == ()
    assert result.report.summary == "Task completion is not verified."
    assert result.report.result is not None
    assert result.report.result.model_summary == "All done"
    assert [e.event for e in result.trace] == ["started", "execution_started", "needs_revision"]


@pytest.mark.asyncio
async def test_independent_prompt_receives_runtime_time_without_permissions():
    model = CapturingModel(responses=[draft()])
    result = await PersonalAgent(model, response_mode="tool", clock=lambda: NOW).run(task())
    assert result.report.status == TaskStatus.NEEDS_REVISION
    prompt = "\n".join(model.observed)
    assert "You are the Igris Personal Agent" in prompt
    assert "Asia/Karachi" in prompt
    assert "2026-11-17T00:00:00+05:00" in prompt
    assert "fixture.read" not in prompt


@pytest.mark.asyncio
async def test_completion_requires_task_specific_trusted_receipts():
    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"}), draft()])
    result = await PersonalAgent(
        model,
        registry(lookup),
        completion_criterion=criterion,
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert result.report.status == TaskStatus.COMPLETED
    assert result.report.evidence[0].source_id == "alpha"
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.SUCCEEDED
    assert result.report.proposed_actions == ()
    assert result.trace[-1].event == "completed"


@pytest.mark.asyncio
async def test_irrelevant_successful_tool_does_not_complete_request():
    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "beta"}), draft("Completed")])
    result = await PersonalAgent(
        model,
        registry(lookup),
        completion_criterion=criterion,
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert result.report.status == TaskStatus.NEEDS_REVISION
    assert result.report.evidence[0].source_id == "beta"


@pytest.mark.asyncio
async def test_read_tool_can_propose_but_never_execute_action_requiring_approval():
    action = ProposedAction(
        action_id="action-1",
        description="Prepare an action",
        target_resource="fixture",
        parameters=(ActionParameter(name="value", value="alpha"),),
        required_permission=PermissionGrant(
            permission="fixture.write", category=PermissionCategory.EXECUTE
        ),
        approval_required=True,
    )

    async def propose(query: Query) -> Output:
        return Output(value=query.key, proposed_actions=(action,))

    async def should_not_run(*_: Any) -> bool:
        raise RuntimeError("completion must not run before approval")

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"}), draft()])
    result = await PersonalAgent(
        model,
        registry(propose),
        completion_criterion=should_not_run,
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert result.report.status == TaskStatus.NEEDS_APPROVAL
    assert result.report.approval_required is True
    assert result.report.proposed_actions == (action,)
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_failure_after_proposal_warns_without_misrepresenting_approval():
    action = ProposedAction(
        action_id="action-1",
        description="Prepare an action",
        target_resource="fixture",
        parameters=(ActionParameter(name="value", value="alpha"),),
        required_permission=PermissionGrant(
            permission="fixture.write", category=PermissionCategory.EXECUTE
        ),
        approval_required=True,
    )

    async def propose(query: Query) -> Output:
        return Output(value=query.key, proposed_actions=(action,))

    model = FailAfterFirstCall(responses=[call("fixture_lookup", {"key": "alpha"})])
    result = await PersonalAgent(
        model, registry(propose), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "MODEL_ERROR"
    assert result.report.approval_required is False
    assert result.report.proposed_actions == ()
    assert result.report.warnings == (
        "A pending proposal was not returned because the run failed.",
    )
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_tool_denial_is_failed_and_recorded_without_permission_escalation():
    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"})])
    result = await PersonalAgent(
        model, registry(lookup), response_mode="tool", clock=lambda: NOW
    ).run(task(permissions=()))
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "PERMISSION_DENIED"
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.DENIED
    assert result.report.tool_metadata[0].failure.code == "PERMISSION_DENIED"


@pytest.mark.asyncio
async def test_invalid_model_claims_cannot_set_evidence_or_status():
    model = ScriptedModel(
        responses=[
            call(
                "PersonalDraft",
                {"summary": "Done", "status": "completed", "evidence": ["invented"]},
            )
        ]
    )
    result = await PersonalAgent(model, response_mode="tool", clock=lambda: NOW).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "VALIDATION_ERROR"
    assert result.report.evidence == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", ["", 42, "x" * 2001])
async def test_invalid_or_oversized_model_summary_fails(summary):
    model = ScriptedModel(responses=[call("PersonalDraft", {"summary": summary})])
    result = await PersonalAgent(model, response_mode="tool", clock=lambda: NOW).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_duplicate_proposal_ids_across_tools_fail_report_validation():
    action = ProposedAction(
        action_id="same-id",
        description="Prepare an action",
        target_resource="fixture",
        parameters=(ActionParameter(name="value", value="alpha"),),
        required_permission=PermissionGrant(
            permission="fixture.write", category=PermissionCategory.EXECUTE
        ),
        approval_required=True,
    )

    async def propose(query: Query) -> Output:
        return Output(value=query.key, proposed_actions=(action,))

    batch = AIMessage(
        content="",
        tool_calls=[
            {"name": "fixture_lookup", "args": {"key": key}, "id": key, "type": "tool_call"}
            for key in ("alpha", "beta")
        ],
    )
    model = ScriptedModel(responses=[batch, draft()])
    result = await PersonalAgent(
        model, registry(propose), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "VALIDATION_ERROR"
    assert len(result.report.tool_metadata) == 2


@pytest.mark.asyncio
async def test_broken_trace_clock_returns_sanitized_failure():
    def bad_clock() -> datetime:
        raise ValueError("private clock diagnostic")

    model = ScriptedModel(responses=[draft()])
    result = await PersonalAgent(model, response_mode="tool", clock=bad_clock).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "INTERNAL_ERROR"
    assert result.trace[-1].timestamp == NOW
    assert "private clock diagnostic" not in result.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{"key": 123}, {"key": "alpha", "permissions": ["execute"]}])
async def test_invalid_tool_inputs_are_rejected_and_recorded(args):
    model = ScriptedModel(responses=[call("fixture_lookup", args)])
    result = await PersonalAgent(
        model, registry(lookup), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "INVALID_TOOL_INPUT"
    assert result.report.tool_metadata[0].failure.code == "INVALID_INPUT"


@pytest.mark.asyncio
async def test_invalid_tool_output_fails_with_safe_metadata():
    async def invalid(_: Query):
        return {"value": 123, "extra": "private detail"}

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"})])
    result = await PersonalAgent(
        model, registry(invalid), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "INVALID_TOOL_OUTPUT"
    assert result.report.tool_metadata[0].failure.code == "INVALID_OUTPUT"
    assert "private detail" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_tool_timeout_is_reported_and_recorded():
    async def slow(_: Query) -> Output:
        await asyncio.Event().wait()
        return Output(value="unused")

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"})])
    result = await PersonalAgent(
        model, registry(slow, timeout_seconds=0.01), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TOOL_TIMEOUT"
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.TIMED_OUT


@pytest.mark.asyncio
async def test_tool_failure_preserves_safe_metadata_and_hides_diagnostics(caplog):
    async def broken(_: Query) -> Output:
        raise RuntimeError("private tool diagnostic")

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"})])
    result = await PersonalAgent(
        model, registry(broken), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TOOL_ERROR"
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.FAILED
    assert "private tool diagnostic" not in result.model_dump_json()
    assert "private tool diagnostic" not in caplog.text


@pytest.mark.asyncio
async def test_model_failure_and_timeout_are_sanitized():
    failed = await PersonalAgent(
        FailingModel(responses=[draft()]), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert failed.report.status == TaskStatus.FAILED
    assert failed.report.errors[0].code == "MODEL_ERROR"
    assert "private model diagnostic" not in failed.model_dump_json()
    blocked = BlockingModel(responses=[draft()])
    timeout = await PersonalAgent(
        blocked,
        limits=PersonalLimits(timeout_seconds=0.01),
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert timeout.report.status == TaskStatus.FAILED
    assert timeout.report.errors[0].code == "TIMEOUT"
    assert blocked.cancelled


@pytest.mark.asyncio
async def test_completion_criterion_obeys_total_deadline_and_reports_timeout():
    async def never_finish(*_: Any) -> bool:
        await asyncio.Event().wait()
        return True

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"}), draft()])
    result = await PersonalAgent(
        model,
        registry(lookup),
        limits=PersonalLimits(timeout_seconds=0.02),
        completion_criterion=never_finish,
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_completion_criterion_cannot_suppress_expired_deadline():
    async def suppress_cancellation(*_: Any) -> bool:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return True

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"}), draft()])
    result = await PersonalAgent(
        model,
        registry(lookup),
        limits=PersonalLimits(timeout_seconds=0.02),
        completion_criterion=suppress_cancellation,
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"
    assert result.report.tool_metadata[0].status == ToolExecutionStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_model_cannot_suppress_expired_deadline():
    model = CancellationSuppressingModel(responses=[draft()])
    result = await PersonalAgent(
        model, limits=PersonalLimits(timeout_seconds=0.01), response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"


@pytest.mark.asyncio
async def test_external_cancellation_is_not_swallowed_by_model():
    model = CancellationSuppressingModel(responses=[draft()])
    work = asyncio.create_task(
        PersonalAgent(model, response_mode="tool", clock=lambda: NOW).run(task())
    )
    await asyncio.wait_for(model.started.wait(), timeout=2)
    work.cancel()
    with pytest.raises(asyncio.CancelledError):
        await work


@pytest.mark.asyncio
async def test_external_cancellation_is_not_swallowed_by_criterion():
    started = asyncio.Event()

    async def suppress_cancellation(*_: Any) -> bool:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return True

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"}), draft()])
    agent = PersonalAgent(
        model,
        registry(lookup),
        completion_criterion=suppress_cancellation,
        response_mode="tool",
        clock=lambda: NOW,
    )
    work = asyncio.create_task(agent.run(task()))
    await asyncio.wait_for(started.wait(), timeout=2)
    work.cancel()
    with pytest.raises(asyncio.CancelledError):
        await work


@pytest.mark.asyncio
async def test_criterion_failure_is_sanitized():
    async def fail(*_: Any) -> bool:
        raise ValueError("private criterion diagnostic")

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"}), draft()])
    result = await PersonalAgent(
        model, registry(lookup), completion_criterion=fail, response_mode="tool", clock=lambda: NOW
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "INTERNAL_ERROR"
    assert "private criterion diagnostic" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_cancellation_propagates_to_model():
    model = BlockingModel(responses=[draft()])
    agent = PersonalAgent(
        model, limits=PersonalLimits(timeout_seconds=10), response_mode="tool", clock=lambda: NOW
    )
    work = asyncio.create_task(agent.run(task()))
    await asyncio.wait_for(model.started.wait(), timeout=2)
    work.cancel()
    with pytest.raises(asyncio.CancelledError):
        await work
    assert model.cancelled


@pytest.mark.asyncio
async def test_cancellation_propagates_to_running_tool():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocking(_: Query) -> Output:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"})])
    agent = PersonalAgent(model, registry(blocking), response_mode="tool", clock=lambda: NOW)
    work = asyncio.create_task(agent.run(task()))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert cancelled.is_set()
    finally:
        if not work.done():
            work.cancel()
            with pytest.raises(asyncio.CancelledError):
                await work


@pytest.mark.asyncio
async def test_model_cannot_launch_an_oversized_parallel_tool_batch():
    calls = []

    async def counted(query: Query) -> Output:
        calls.append(query.key)
        return Output(value=query.key)

    batch = AIMessage(
        content="",
        tool_calls=[
            {"name": "fixture_lookup", "args": {"key": key}, "id": key, "type": "tool_call"}
            for key in ("alpha", "beta")
        ],
    )
    model = ScriptedModel(responses=[batch])
    result = await PersonalAgent(
        model,
        registry(counted),
        limits=PersonalLimits(max_tool_calls=1),
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TOOL_CALL_LIMIT"
    assert calls == []


@pytest.mark.asyncio
async def test_model_and_graph_limits_return_failures():
    model = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"})])
    result = await PersonalAgent(
        model,
        registry(lookup),
        limits=PersonalLimits(max_model_calls=1, recursion_limit=50),
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "MODEL_CALL_LIMIT"
    assert len(result.report.tool_metadata) == 1
    model2 = ScriptedModel(responses=[call("fixture_lookup", {"key": "alpha"})])
    graph = await PersonalAgent(
        model2,
        registry(lookup),
        limits=PersonalLimits(max_model_calls=30, recursion_limit=1),
        response_mode="tool",
        clock=lambda: NOW,
    ).run(task())
    assert graph.report.status == TaskStatus.FAILED
    assert graph.report.errors[0].code == "RECURSION_LIMIT"


def test_limits_and_context_claims_are_validated():
    with pytest.raises(ValidationError):
        PersonalLimits(max_model_calls=0)
    with pytest.raises(ValidationError):
        SpecialistTaskInput.model_validate({**task().model_dump(), "permissions": ["execute"]})
