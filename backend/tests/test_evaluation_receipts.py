"""Trust-boundary regressions for the evaluator's in-memory receipts."""

import asyncio
import hashlib
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

from app.contracts import (
    ActionParameter,
    Contract,
    EvaluationCheck,
    ProposedAction,
    SpecialistTaskInput,
    TaskStatus,
    ToolExecutionStatus,
)
from app.personal import PersonalAgent
from app.personal.registry import (
    PersonalToolOutput,
    PersonalToolRegistry,
    PersonalToolSpec,
    RegistryToolError,
    ToolCallBudget,
)
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
READ = PermissionGrant(permission="fixture.read", category=PermissionCategory.READ)


class Query(Contract):
    value: str


class Output(PersonalToolOutput):
    value: str


class FakeModel(FakeMessagesListChatModel):
    observed: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.observed.extend(str(message.content) for message in messages)
        return super()._generate(messages, *args, **kwargs)


def call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])


def context():
    return build_runtime_context(
        task_id="task-1",
        conversation_id="conv-1",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=(READ,)),
    )


def task():
    return SpecialistTaskInput(
        task_id="task-1",
        objective="read fixture",
        instructions="look up fixture",
        expected_output="result",
        context=context(),
    )


def registry(handler, timeout_seconds: float = 5.0):
    return PersonalToolRegistry(
        (
            PersonalToolSpec(
                name="lookup",
                description="Read a fixture",
                permission=READ,
                input_schema=Query,
                output_schema=Output,
                handler=handler,
                timeout_seconds=timeout_seconds,
            ),
        )
    )


@pytest.mark.asyncio
async def test_shared_budget_is_enforced_before_handler_across_runs():
    invoked: list[str] = []

    async def lookup(query: Query) -> Output:
        invoked.append(query.value)
        return Output(value=query.value)

    budget = ToolCallBudget(1)
    first = registry(lookup).bind(context(), lambda: NOW, budget=budget)
    second = registry(lookup).bind(context(), lambda: NOW, budget=budget)
    await first.tools[0].ainvoke({"value": "one"})
    with pytest.raises(RegistryToolError, match="CALL_LIMIT"):
        await second.tools[0].ainvoke({"value": "two"})
    assert invoked == ["one"]
    assert budget.used == 1
    assert second.receipts[0].metadata.status == ToolExecutionStatus.DENIED


@pytest.mark.asyncio
async def test_shared_budget_is_atomic_for_parallel_tool_attempts():
    invoked: list[str] = []

    async def lookup(query: Query) -> Output:
        invoked.append(query.value)
        await asyncio.sleep(0)
        return Output(value=query.value)

    budget = ToolCallBudget(1)
    bound = registry(lookup).bind(context(), lambda: NOW, budget=budget)
    results = await asyncio.gather(
        *(bound.tools[0].ainvoke({"value": str(i)}) for i in range(5)),
        return_exceptions=True,
    )
    assert len(invoked) == 1
    assert budget.used == 1
    assert sum(isinstance(value, RegistryToolError) for value in results) == 4


@pytest.mark.asyncio
async def test_every_over_limit_attempt_is_receipted_without_running_the_handler():
    invoked: list[str] = []

    async def lookup(query: Query) -> Output:
        invoked.append(query.value)
        return Output(value=query.value)

    budget = ToolCallBudget(10)
    bound = registry(lookup).bind(context(), lambda: NOW, max_calls=1, budget=budget)
    await bound.tools[0].ainvoke({"value": "first"})
    for value in ("second", "third", "fourth"):
        with pytest.raises(RegistryToolError, match="CALL_LIMIT"):
            await bound.tools[0].ainvoke({"value": value})

    assert invoked == ["first"]
    assert len(bound.receipts) == 4
    assert [receipt.metadata.status for receipt in bound.receipts] == [
        ToolExecutionStatus.SUCCEEDED,
        ToolExecutionStatus.DENIED,
        ToolExecutionStatus.DENIED,
        ToolExecutionStatus.DENIED,
    ]
    assert [
        receipt.metadata.failure.code if receipt.metadata.failure else None
        for receipt in bound.receipts
    ] == [
        None,
        "CALL_LIMIT",
        "CALL_LIMIT",
        "CALL_LIMIT",
    ]
    assert budget.used == 4


@pytest.mark.asyncio
async def test_scope_authorization_is_attested_before_the_handler_runs():
    authorized: list[str] = []
    handled: list[str] = []

    async def lookup(query: Query) -> Output:
        handled.append(query.value)
        return Output(value=query.value)

    async def allow(spec, query):
        authorized.append(query.value)
        assert handled == []
        return spec.name == "lookup" and query.value == "allowed"

    bound = registry(lookup).bind(context(), lambda: NOW, tool_input_authorizer=allow)
    await bound.tools[0].ainvoke({"value": "allowed"})

    receipt = bound.receipts[0]
    assert authorized == ["allowed"]
    assert handled == ["allowed"]
    assert receipt.authorization is not None
    assert receipt.authorization.authorized is True
    assert receipt.authorization.task_id == "task-1"
    assert receipt.authorization.conversation_id == "conv-1"
    assert receipt.authorization.tool_name == "lookup"
    assert receipt.authorization.required_permission == READ
    assert (
        receipt.authorization.input_sha256
        == hashlib.sha256(receipt.input_json.encode("utf-8")).hexdigest()
    )


@pytest.mark.asyncio
async def test_scope_denied_and_timeout_suppression_never_run_handler():
    invoked: list[str] = []

    async def lookup(query: Query) -> Output:
        invoked.append(query.value)
        return Output(value=query.value)

    async def deny(spec, query):
        return False

    denied = registry(lookup).bind(context(), lambda: NOW, tool_input_authorizer=deny)
    with pytest.raises(RegistryToolError, match="SCOPE_DENIED"):
        await denied.tools[0].ainvoke({"value": "outside"})
    assert denied.receipts[0].metadata.status == ToolExecutionStatus.DENIED

    async def suppress_timeout(spec, query):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return True

    timed = registry(lookup, 0.01).bind(
        context(), lambda: NOW, tool_input_authorizer=suppress_timeout
    )
    with pytest.raises(RegistryToolError, match="TIMEOUT"):
        await timed.tools[0].ainvoke({"value": "late"})
    assert timed.receipts[0].metadata.status == ToolExecutionStatus.TIMED_OUT
    assert invoked == []

    async def upstream_timeout(spec, query):
        raise TimeoutError("private upstream timeout")

    upstream = registry(lookup).bind(context(), lambda: NOW, tool_input_authorizer=upstream_timeout)
    with pytest.raises(RegistryToolError, match="TIMEOUT"):
        await upstream.tools[0].ainvoke({"value": "late"})
    assert upstream.receipts[0].metadata.status == ToolExecutionStatus.TIMED_OUT
    assert "private upstream timeout" not in repr(upstream.receipts)
    assert invoked == []


@pytest.mark.asyncio
async def test_scope_authorizer_cannot_swallow_caller_cancellation():
    invoked: list[str] = []
    started = asyncio.Event()

    async def lookup(query: Query) -> Output:
        invoked.append(query.value)
        return Output(value=query.value)

    async def suppress_cancel(spec, query):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return True

    bound = registry(lookup).bind(context(), lambda: NOW, tool_input_authorizer=suppress_cancel)
    running = asyncio.create_task(bound.tools[0].ainvoke({"value": "cancelled"}))
    await asyncio.wait_for(started.wait(), 1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert invoked == []
    assert bound.receipts[0].metadata.status == ToolExecutionStatus.CANCELLED


@pytest.mark.asyncio
async def test_cancelled_handler_is_not_reported_as_success_or_reversed():
    started = asyncio.Event()
    side_effects: list[str] = []

    async def handler(query: Query) -> Output:
        side_effects.append(query.value)
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # A remote operation may already have happened.  Suppressing the
            # exception here must not turn the registry receipt into success.
            return Output(value=query.value)

    bound = registry(handler).bind(context(), lambda: NOW)
    running = asyncio.create_task(bound.tools[0].ainvoke({"value": "external-effect"}))
    await asyncio.wait_for(started.wait(), 1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert side_effects == ["external-effect"]
    assert bound.receipts[0].metadata.status == ToolExecutionStatus.CANCELLED


@pytest.mark.asyncio
async def test_failed_run_keeps_proposal_receipt_private_and_out_of_model_dump():
    action = ProposedAction(
        action_id="action-1",
        description="propose",
        target_resource="fixture",
        parameters=(ActionParameter(name="value", value="sample"),),
        required_permission=PermissionGrant(permission="fixture.write", category="execute"),
        approval_required=True,
    )

    async def lookup(query: Query) -> Output:
        return Output(value="sensitive-fixture", proposed_actions=(action,))

    class FailingModel(FakeModel):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if self.i:
                raise RuntimeError("private diagnostic")
            return super()._generate(messages, *args, **kwargs)

    agent = PersonalAgent(
        FailingModel(responses=[call("lookup", {"value": "sample"})]),
        registry(lookup),
        response_mode="tool",
        clock=lambda: NOW,
    )
    run = await agent.run(task())
    assert run.report.status == TaskStatus.FAILED
    assert run.pending_proposals == (action,)
    assert len(run.receipts) == 1
    receipt = run.receipts[0]
    assert receipt.required_permission == READ
    assert receipt.task_id == "task-1"
    assert "sensitive-fixture" not in repr(receipt)
    assert "sensitive-fixture" not in run.model_dump_json()
    assert "action-1" not in run.model_dump_json()


@pytest.mark.asyncio
async def test_revision_feedback_uses_only_fixed_safe_messages():
    sentinel = "INJECTED_PRIVATE_DIAGNOSTIC"
    model = FakeModel(responses=[call("PersonalDraft", {"summary": "No completion"})])
    run = await PersonalAgent(model, response_mode="tool", clock=lambda: NOW).run(
        task(),
        revision_feedback=(
            EvaluationCheck(name="evidence", passed=False, explanation=sentinel),
            EvaluationCheck(name=sentinel, passed=False, explanation=sentinel),
        ),
    )
    assert run.report.status == TaskStatus.NEEDS_REVISION
    assert any("required evidence" in message for message in model.observed)
    assert all(sentinel not in message for message in model.observed)
