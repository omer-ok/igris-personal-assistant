"""Offline tests for the actual create_agent-backed Supervisor."""

import asyncio
import json
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langsmith.utils import tracing_is_enabled
from pydantic import Field, ValidationError

from app.contracts import AgentTaskRequest, TaskStatus
from app.runtime import TrustedAccessContext, build_runtime_context
from app.supervisor import (
    ModelSettings,
    SpecialistModelSettings,
    Supervisor,
    SupervisorLimits,
    create_openai_model,
)


class ScriptedChatModel(FakeMessagesListChatModel):
    """Drive the real graph without a provider; messages contain scripted tool calls."""

    calls: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super()._generate(*args, **kwargs)


class FailingChatModel(ScriptedChatModel):
    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise RuntimeError("private upstream diagnostic")


class BlockingChatModel(ScriptedChatModel):
    started: asyncio.Event = Field(default_factory=asyncio.Event)
    cancelled: bool = False

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class CapturingChatModel(ScriptedChatModel):
    observed: list[str] = Field(default_factory=list)

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.observed = [str(message.content) for message in messages]
        return super()._generate(messages, *args, **kwargs)


class TracingCaptureModel(ScriptedChatModel):
    observed_tracing: bool | None = None

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self.observed_tracing = tracing_is_enabled()
        return super()._generate(*args, **kwargs)


def model_tool_call(name: str, args: dict[str, Any], call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


def plan_message() -> AIMessage:
    return model_tool_call(
        "TaskPlan",
        {
            "objective": "Organize the request",
            "steps": [{"description": "Identify the work", "expected_output": "A task outline"}],
        },
    )


def request_and_context():
    request = AgentTaskRequest(conversation_id="conversation-1", objective="Organize the request")
    context = build_runtime_context(
        task_id="task-1",
        conversation_id="conversation-1",
        clock=lambda: datetime(2026, 11, 16, 19, tzinfo=UTC),
        trusted_access=TrustedAccessContext(),
    )
    return request, context


def test_model_configuration_is_external_and_retries_are_disabled(monkeypatch):
    monkeypatch.setenv("IGRIS_MODEL", "sample-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key-not-a-real-secret")
    settings = ModelSettings()
    captured = {}

    def fake_provider(**kwargs: Any):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("app.supervisor.model.ChatOpenAI", fake_provider)
    create_openai_model(settings)
    assert captured["model"] == "sample-model"
    assert captured["timeout"] == 30.0
    assert captured["max_retries"] == 0
    assert captured["store"] is False
    assert captured["use_responses_api"] is True
    assert captured["api_key"].get_secret_value() == "test-openai-key-not-a-real-secret"
    monkeypatch.delenv("IGRIS_MODEL")
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValidationError):
        ModelSettings()


def test_specialist_model_uses_its_distinct_server_only_name(monkeypatch):
    monkeypatch.setenv("SPECIALIST_MODEL", "specialist-test-model")
    monkeypatch.setenv("IGRIS_MODEL_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key-not-a-real-secret")
    settings = SpecialistModelSettings()
    assert settings.model == "specialist-test-model"
    assert settings.model_timeout_seconds == 12
    assert settings.openai_api_key is not None
    monkeypatch.delenv("SPECIALIST_MODEL")
    monkeypatch.delenv("IGRIS_MODEL_TIMEOUT_SECONDS")
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValidationError):
        SpecialistModelSettings()


@pytest.mark.parametrize(
    "invalid",
    [
        {"max_model_calls": 0},
        {"recursion_limit": 0},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("inf")},
    ],
)
def test_invalid_execution_limits_are_rejected(invalid):
    with pytest.raises(ValidationError):
        SupervisorLimits(**invalid)


@pytest.mark.asyncio
async def test_actual_graph_validates_plan_and_returns_phase_one_contracts():
    request, context = request_and_context()
    model = ScriptedChatModel(responses=[plan_message()])
    supervisor = Supervisor(model, limits=SupervisorLimits(), response_mode="tool")

    result = await supervisor.run(request, context)

    assert result.response.task_id == context.task_id
    assert result.response.conversation_id == context.conversation_id
    assert result.report.task_id == context.task_id
    assert result.report.status == TaskStatus.COMPLETED
    assert result.response.status == TaskStatus.COMPLETED
    assert result.plan is not None
    assert result.plan.objective == "Organize the request"
    assert result.plan.steps[0].description == "Identify the work"
    assert result.report.evidence == ()
    assert result.report.proposed_actions == ()
    assert "no task work or external actions were executed" in result.report.summary
    assert [event.event for event in result.trace] == [
        "planning_started",
        "execution_started",
        "completed",
    ]
    assert all(event.task_id == context.task_id for event in result.trace)
    assert all(event.timestamp.utcoffset().total_seconds() == 0 for event in result.trace)
    assert model.calls == 1


@pytest.mark.asyncio
async def test_runtime_local_time_and_request_reach_model_without_trusting_model_permissions():
    request, context = request_and_context()
    model = CapturingChatModel(responses=[plan_message()])
    fixed_clock = lambda: datetime(2026, 11, 17, 0, tzinfo=timezone(timedelta(hours=5)))
    result = await Supervisor(
        model, limits=SupervisorLimits(), response_mode="tool", clock=fixed_clock
    ).run(request, context)
    assert result.report.status == TaskStatus.COMPLETED
    prompt = "\n".join(model.observed)
    assert "2026-11-17T00:00:00+05:00" in prompt
    assert "Asia/Karachi" in prompt
    assert request.objective in prompt
    assert all(event.timestamp == fixed_clock() for event in result.trace)
    assert all(event.timestamp.utcoffset() == timedelta(0) for event in result.trace)


@pytest.mark.asyncio
async def test_ambient_external_tracing_is_disabled_within_graph(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    request, context = request_and_context()
    model = TracingCaptureModel(responses=[plan_message()])
    result = await Supervisor(model, limits=SupervisorLimits(), response_mode="tool").run(
        request, context
    )
    assert result.report.status == TaskStatus.COMPLETED
    assert model.observed_tracing is False


@pytest.mark.asyncio
async def test_provider_native_structured_output_strategy_with_real_agent_graph():
    request, context = request_and_context()
    args = plan_message().tool_calls[0]["args"]
    model = ScriptedChatModel(responses=[AIMessage(content=json.dumps(args))])
    result = await Supervisor(model, limits=SupervisorLimits(), response_mode="provider").run(
        request, context
    )
    assert result.report.status == TaskStatus.COMPLETED
    assert result.plan is not None
    assert result.plan.steps[0].expected_output == "A task outline"
    assert model.calls == 1


@pytest.mark.asyncio
async def test_openai_adapter_uses_native_strict_schema_without_network_or_storage(caplog):
    request, context = request_and_context()
    captured: list[dict[str, Any]] = []
    dummy_key = "placeholder-for-mock-only"

    def handler(outgoing: httpx.Request) -> httpx.Response:
        captured.append(json.loads(outgoing.content))
        response = {
            "id": "mock-response",
            "object": "chat.completion",
            "created": 0,
            "model": "mock-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(plan_message().tool_calls[0]["args"]),
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        return httpx.Response(200, json=response)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = ChatOpenAI(
            model="mock-model",
            api_key=dummy_key,
            max_retries=0,
            store=False,
            http_async_client=client,
        )
        result = await Supervisor(model, response_mode="provider").run(request, context)

    assert result.report.status == TaskStatus.COMPLETED
    assert len(captured) == 1
    assert captured[0]["store"] is False
    assert captured[0]["response_format"]["type"] == "json_schema"
    assert captured[0]["response_format"]["json_schema"]["strict"] is True
    assert dummy_key not in result.model_dump_json()
    assert dummy_key not in caplog.text


@pytest.mark.asyncio
async def test_invalid_structured_plan_fails_without_an_automatic_retry():
    request, context = request_and_context()
    model = ScriptedChatModel(responses=[model_tool_call("TaskPlan", {"objective": 7})])
    result = await Supervisor(model, limits=SupervisorLimits(), response_mode="tool").run(
        request, context
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "VALIDATION_ERROR"
    assert [event.event for event in result.trace] == [
        "planning_started",
        "execution_started",
        "failed",
    ]
    assert model.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("claim", ["permissions", "available_permissions", "evidence"])
async def test_model_generated_permission_and_evidence_claims_are_not_accepted(claim: str):
    request, context = request_and_context()
    args = dict(plan_message().tool_calls[0]["args"])
    args[claim] = ["invented"]
    model = ScriptedChatModel(responses=[model_tool_call("TaskPlan", args)])
    result = await Supervisor(model, limits=SupervisorLimits(), response_mode="tool").run(
        request, context
    )
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "VALIDATION_ERROR"
    assert result.report.evidence == ()


@pytest.mark.asyncio
async def test_action_claim_in_untrusted_plan_does_not_become_executed_action():
    request, context = request_and_context()
    model = ScriptedChatModel(
        responses=[
            model_tool_call(
                "TaskPlan",
                {
                    "objective": "Organize the request",
                    "steps": [{"description": "Sent payment", "expected_output": "Receipt"}],
                },
            )
        ]
    )
    result = await Supervisor(model, limits=SupervisorLimits(), response_mode="tool").run(
        request, context
    )
    assert result.plan is not None
    assert result.plan.steps[0].description == "Sent payment"
    assert "no task work or external actions were executed" in result.report.summary
    assert result.report.evidence == ()
    assert result.report.tool_metadata == ()
    assert result.report.proposed_actions == ()


@pytest.mark.parametrize("claim", ["permissions", "available_permissions", "approval_policy"])
def test_external_task_requests_cannot_supply_permission_claims(claim: str):
    with pytest.raises(ValidationError):
        AgentTaskRequest.model_validate(
            {"objective": "Organize", "conversation_id": "conversation-1", claim: ["execute"]}
        )


@pytest.mark.asyncio
async def test_context_conversation_mismatch_fails_without_calling_model():
    _, context = request_and_context()
    request = AgentTaskRequest(conversation_id="different", objective="Organize")
    model = ScriptedChatModel(responses=[plan_message()])
    result = await Supervisor(model, limits=SupervisorLimits(), response_mode="tool").run(
        request, context
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "CONTEXT_MISMATCH"
    assert [event.event for event in result.trace] == ["planning_started", "failed"]
    assert model.calls == 0


@pytest.mark.asyncio
async def test_model_call_limit_is_enforced_by_the_actual_agent_graph():
    request, context = request_and_context()

    @tool
    async def local_noop() -> str:
        """Perform a harmless test operation."""
        return "ok"

    model = ScriptedChatModel(responses=[model_tool_call("local_noop", {})])
    limits = SupervisorLimits(max_model_calls=2, recursion_limit=50)
    result = await Supervisor(model, limits=limits, tools=(local_noop,), response_mode="tool").run(
        request, context
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "MODEL_CALL_LIMIT"
    assert model.calls == 2


@pytest.mark.asyncio
async def test_graph_recursion_limit_is_enforced_by_the_actual_agent_graph():
    request, context = request_and_context()

    @tool
    async def local_noop() -> str:
        """Perform a harmless test operation."""
        return "ok"

    model = ScriptedChatModel(responses=[model_tool_call("local_noop", {})])
    limits = SupervisorLimits(max_model_calls=30, recursion_limit=3)
    result = await Supervisor(model, limits=limits, tools=(local_noop,), response_mode="tool").run(
        request, context
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "RECURSION_LIMIT"
    assert model.calls < limits.max_model_calls


def test_synchronous_registered_tool_is_rejected():
    @tool
    def synchronous_tool() -> str:
        """A synchronous tool must not outlive a timed-out run."""
        return "unused"

    model = ScriptedChatModel(responses=[plan_message()])
    with pytest.raises(ValueError, match="async"):
        Supervisor(model, tools=(synchronous_tool,), response_mode="tool")


@pytest.mark.asyncio
async def test_parallel_tool_batch_cannot_exceed_limit():
    request, context = request_and_context()
    calls: list[str] = []

    @tool
    async def local_noop(value: str) -> str:
        """Record an inert value for a test."""
        calls.append(value)
        return value

    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "local_noop", "args": {"value": str(i)}, "id": str(i), "type": "tool_call"}
            for i in range(2)
        ],
    )
    model = ScriptedChatModel(responses=[message])
    result = await Supervisor(
        model,
        limits=SupervisorLimits(max_tool_calls=1),
        tools=(local_noop,),
        response_mode="tool",
    ).run(request, context)

    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TOOL_CALL_LIMIT"
    assert calls == []
    assert model.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "expected_status"), [(1, TaskStatus.FAILED), (2, TaskStatus.COMPLETED)]
)
async def test_fallback_schema_tool_counts_toward_the_call_budget(budget, expected_status):
    request, context = request_and_context()
    calls: list[str] = []

    @tool
    async def local_noop() -> str:
        """Record an inert tool call for a test."""
        calls.append("called")
        return "ok"

    model = ScriptedChatModel(responses=[model_tool_call("local_noop", {}), plan_message()])
    result = await Supervisor(
        model,
        limits=SupervisorLimits(max_tool_calls=budget),
        tools=(local_noop,),
        response_mode="tool",
    ).run(request, context)

    assert calls == ["called"]
    assert result.report.status == expected_status
    if expected_status == TaskStatus.FAILED:
        assert result.report.errors[0].code == "TOOL_CALL_LIMIT"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_clock", ["naive", "raises"])
@pytest.mark.parametrize("failure_at", [0, 1, 2])
async def test_invalid_trace_clock_fails_safely_without_false_completion(bad_clock, failure_at):
    request, context = request_and_context()
    clock_calls = 0

    def clock():
        nonlocal clock_calls
        current_call = clock_calls
        clock_calls += 1
        if current_call == failure_at:
            if bad_clock == "raises":
                raise RuntimeError("private clock diagnostic")
            return datetime(2026, 11, 17)
        return datetime(2026, 11, 17, tzinfo=UTC)

    result = await Supervisor(
        ScriptedChatModel(responses=[plan_message()]), response_mode="tool", clock=clock
    ).run(request, context)

    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "INTERNAL_ERROR"
    assert result.trace[-1].event == "failed"
    assert all(event.event != "completed" for event in result.trace)
    assert all(event.timestamp.utcoffset() == timedelta(0) for event in result.trace)
    assert "private clock diagnostic" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_model_failure_is_sanitized_in_reports_and_logs(caplog):
    request, context = request_and_context()
    model = FailingChatModel(responses=[plan_message()])
    result = await Supervisor(model, limits=SupervisorLimits(), response_mode="tool").run(
        request, context
    )
    assert result.response.status == TaskStatus.FAILED
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "MODEL_ERROR"
    assert "private upstream diagnostic" not in result.model_dump_json()
    assert "private upstream diagnostic" not in caplog.text
    assert model.calls == 1


@pytest.mark.asyncio
async def test_tool_execution_failure_is_not_reported_as_success(caplog):
    request, context = request_and_context()

    @tool
    async def broken_tool() -> str:
        """A test tool that always fails."""
        raise RuntimeError("private tool diagnostic")

    model = ScriptedChatModel(responses=[model_tool_call("broken_tool", {})])
    result = await Supervisor(
        model, limits=SupervisorLimits(), tools=(broken_tool,), response_mode="tool"
    ).run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TOOL_ERROR"
    assert "private tool diagnostic" not in result.model_dump_json()
    assert "private tool diagnostic" not in caplog.text


@pytest.mark.asyncio
async def test_timeout_cancels_model_and_returns_failed_report():
    request, context = request_and_context()
    model = BlockingChatModel(responses=[plan_message()])
    result = await Supervisor(
        model, limits=SupervisorLimits(timeout_seconds=0.01), response_mode="tool"
    ).run(request, context)
    assert result.response.status == TaskStatus.FAILED
    assert result.report.status == TaskStatus.FAILED
    assert result.report.errors[0].code == "TIMEOUT"
    assert model.cancelled


@pytest.mark.asyncio
async def test_external_cancellation_propagates_and_cancels_model():
    request, context = request_and_context()
    model = BlockingChatModel(responses=[plan_message()])
    supervisor = Supervisor(
        model, limits=SupervisorLimits(timeout_seconds=10), response_mode="tool"
    )
    task = asyncio.create_task(supervisor.run(request, context))
    try:
        await asyncio.wait_for(model.started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert model.cancelled
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
