"""Offline tests for the trusted, isolated Personal Agent registry."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from pydantic import AliasChoices, ConfigDict, Field, ValidationError

from app.contracts import Contract, EvidenceReference, ProposedAction, ToolExecutionStatus
from app.personal.registry import (
    PersonalToolOutput,
    PersonalToolRegistry,
    PersonalToolSpec,
    RegistryToolError,
)
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)


class ExampleInput(Contract):
    query: str


class ExampleOutput(PersonalToolOutput):
    answer: str


NOW = datetime(2026, 11, 16, tzinfo=UTC)
GRANT = PermissionGrant(permission="local.read", category=PermissionCategory.READ)


def context(grants: tuple[PermissionGrant, ...] = (GRANT,), task_id: str = "task-1"):
    return build_runtime_context(
        task_id=task_id,
        conversation_id="conversation-1",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=grants),
    )


def spec(handler, *, permission=GRANT, timeout_seconds=5.0, input_schema=ExampleInput):
    return PersonalToolSpec(
        name="local_lookup",
        description="A deterministic local test tool.",
        permission=permission,
        input_schema=input_schema,
        output_schema=ExampleOutput,
        handler=handler,
        timeout_seconds=timeout_seconds,
    )


@pytest.mark.asyncio
async def test_valid_tool_output_and_provenance_are_observed_per_task():
    evidence = EvidenceReference(source_type="fixture", source_id="fixture-1", description="Sample")
    proposal = ProposedAction(
        action_id="action-1",
        description="Prepare a hypothetical action",
        target_resource="example",
        parameters=(),
        required_permission=PermissionGrant(
            permission="future", category=PermissionCategory.EXECUTE
        ),
        approval_required=True,
    )

    async def handler(value):
        return ExampleOutput(answer=value.query, evidence=(evidence,), proposed_actions=(proposal,))

    registry = PersonalToolRegistry((spec(handler),))
    bound = registry.bind(context(), lambda: NOW)
    other = registry.bind(context(task_id="task-2"), lambda: NOW)
    output = ExampleOutput.model_validate_json(await bound.tools[0].ainvoke({"query": "example"}))
    assert output.evidence == (evidence,)
    assert output.proposed_actions == (proposal,)
    assert bound.observations[0].input == ExampleInput(query="example")
    assert bound.observations[0].metadata.status == ToolExecutionStatus.SUCCEEDED
    assert bound.observations[0].output == output
    assert other.observations == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grants",
    [
        (),
        (PermissionGrant(permission="other", category=PermissionCategory.READ),),
        (PermissionGrant(permission="local.read", category=PermissionCategory.PROPOSE),),
    ],
)
async def test_exact_bound_permission_name_and_category_are_required(grants):
    called = False

    async def handler(value):
        nonlocal called
        called = True
        return ExampleOutput(answer=value.query)

    bound = PersonalToolRegistry((spec(handler),)).bind(context(grants), lambda: NOW)
    with pytest.raises(RegistryToolError, match="PERMISSION_DENIED"):
        await bound.tools[0].ainvoke({"query": "example"})
    assert not called
    assert bound.observations[0].metadata.status == ToolExecutionStatus.DENIED
    assert bound.observations[0].metadata.failure.code == "PERMISSION_DENIED"


@pytest.mark.asyncio
@pytest.mark.parametrize("claim", ["permissions", "context", "approval_policy"])
async def test_untrusted_arguments_cannot_smuggle_permissions_or_context(claim):
    called = False

    async def handler(value):
        nonlocal called
        called = True
        return ExampleOutput(answer=value.query)

    bound = PersonalToolRegistry((spec(handler),)).bind(context(), lambda: NOW)
    with pytest.raises(RegistryToolError, match="INVALID_INPUT"):
        await bound.tools[0].ainvoke({"query": "example", claim: "forged"})
    assert not called
    assert bound.observations[0].metadata.status == ToolExecutionStatus.FAILED
    assert bound.observations[0].metadata.failure.code == "INVALID_INPUT"


def test_registration_rejects_untrusted_shapes_sync_tools_and_write_grants():
    async def handler(value):
        return ExampleOutput(answer=value.query)

    class ForgedInput(Contract):
        permissions: list[str]

    with pytest.raises(ValueError, match="permissions"):
        spec(handler, input_schema=ForgedInput)

    class ForgedAlias(Contract):
        query: str = Field(validation_alias=AliasChoices("query", "permissions"))

    with pytest.raises(ValueError, match="permissions"):
        spec(handler, input_schema=ForgedAlias)
    with pytest.raises(ValueError, match="read"):
        spec(handler, permission=PermissionGrant(permission="modify", category="execute"))
    with pytest.raises(ValueError, match="async"):
        spec(lambda value: ExampleOutput(answer=value.query))
    with pytest.raises(ValueError, match="reserved"):
        replace(spec(handler), name="PersonalDraft")
    with pytest.raises(ValueError, match="unique"):
        PersonalToolRegistry((spec(handler), spec(handler)))
    with pytest.raises(ValidationError):
        PersonalToolOutput(
            proposed_actions=(
                ProposedAction(
                    action_id="a",
                    description="x",
                    target_resource="y",
                    parameters=(),
                    required_permission=GRANT,
                    approval_required=False,
                ),
            )
        )


def test_model_visible_schema_cannot_accept_unknown_fields_or_security_claims():
    async def handler(value):
        return ExampleOutput(answer=value.query)

    class OpenInput(Contract):
        model_config = ConfigDict(extra="allow")

    class ForgedInput(Contract):
        context: str

    class ForgedAlias(Contract):
        text: str = Field(validation_alias=AliasChoices("text", "permissions"))

    for schema in (OpenInput, ForgedInput, ForgedAlias):
        with pytest.raises(ValueError):
            replace(
                spec(handler),
                model_input_schema=schema,
                input_normalizer=lambda _: ExampleInput(query="trusted"),
            )
    with pytest.raises(ValueError, match="normalizer"):
        replace(spec(handler), model_input_schema=ExampleInput)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["wrong-type", "exception", "oversized"])
async def test_output_validation_and_error_sanitization(mode, caplog):
    async def handler(_):
        if mode == "wrong-type":
            return {"answer": 42}
        if mode == "exception":
            raise RuntimeError("private handler diagnostic")
        return ExampleOutput(answer="x" * 70_000)

    bound = PersonalToolRegistry((spec(handler),)).bind(context(), lambda: NOW)
    code = {
        "wrong-type": "INVALID_OUTPUT",
        "exception": "TOOL_ERROR",
        "oversized": "OUTPUT_TOO_LARGE",
    }[mode]
    with pytest.raises(RegistryToolError, match=code):
        await bound.tools[0].ainvoke({"query": "private input"})
    observation = bound.observations[0]
    assert observation.metadata.failure.code == code
    assert observation.output is None
    assert "private input" not in observation.metadata.model_dump_json()
    assert "private handler diagnostic" not in caplog.text


@pytest.mark.asyncio
async def test_timeout_and_cancellation_stop_cooperative_handler():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(_):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    bound = PersonalToolRegistry((spec(handler, timeout_seconds=0.01),)).bind(
        context(), lambda: NOW
    )
    with pytest.raises(RegistryToolError, match="TIMEOUT"):
        await bound.tools[0].ainvoke({"query": "example"})
    assert cancelled.is_set()
    assert bound.observations[0].metadata.status == ToolExecutionStatus.TIMED_OUT

    started.clear()
    cancelled.clear()
    bound = PersonalToolRegistry((spec(handler),)).bind(context(), lambda: NOW)
    task = asyncio.create_task(bound.tools[0].ainvoke({"query": "example"}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()
    assert bound.observations[0].metadata.status == ToolExecutionStatus.CANCELLED


@pytest.mark.asyncio
async def test_tool_cannot_return_success_after_suppressing_timeout_cancellation():
    async def handler(_):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return ExampleOutput(answer="late result")

    bound = PersonalToolRegistry((spec(handler, timeout_seconds=0.01),)).bind(
        context(), lambda: NOW
    )
    with pytest.raises(RegistryToolError, match="TIMEOUT"):
        await bound.tools[0].ainvoke({"query": "example"})
    assert bound.observations[0].metadata.status == ToolExecutionStatus.TIMED_OUT
    assert bound.observations[0].output is None


@pytest.mark.asyncio
async def test_tool_cannot_consume_caller_cancellation():
    started = asyncio.Event()

    async def handler(_):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return ExampleOutput(answer="late result")

    bound = PersonalToolRegistry((spec(handler),)).bind(context(), lambda: NOW)
    task = asyncio.create_task(bound.tools[0].ainvoke({"query": "example"}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert bound.observations[0].metadata.status == ToolExecutionStatus.CANCELLED
    assert bound.observations[0].output is None


@pytest.mark.asyncio
async def test_call_limit_and_concurrency_are_per_binding():
    first_started = asyncio.Event()
    release = asyncio.Event()
    seen: list[str] = []

    async def handler(value):
        seen.append(value.query)
        first_started.set()
        await release.wait()
        return ExampleOutput(answer=value.query)

    registry = PersonalToolRegistry((spec(handler),), max_calls=2, max_concurrency=1)
    bound = registry.bind(context(), lambda: NOW)
    first = asyncio.create_task(bound.tools[0].ainvoke({"query": "first"}))
    await first_started.wait()
    second = asyncio.create_task(bound.tools[0].ainvoke({"query": "second"}))
    await asyncio.sleep(0)
    assert seen == ["first"]
    release.set()
    await asyncio.gather(first, second)
    with pytest.raises(RegistryToolError, match="CALL_LIMIT"):
        await bound.tools[0].ainvoke({"query": "third"})
    assert len(bound.observations) == 3
    with pytest.raises(RegistryToolError, match="CALL_LIMIT"):
        await bound.tools[0].ainvoke({"query": "fourth"})
    assert len(bound.observations) == 4
    assert all(
        observation.metadata.status == ToolExecutionStatus.DENIED
        for observation in bound.observations[2:]
    )
    other = registry.bind(context(task_id="task-2"), lambda: NOW)
    await other.tools[0].ainvoke({"query": "independent"})
    assert len(other.observations) == 1


@pytest.mark.asyncio
async def test_handler_cannot_mutate_recorded_nested_input():
    class NestedInput(Contract):
        values: list[str]

    async def handler(value):
        value.values.append("modified")
        return ExampleOutput(answer="done")

    bound = PersonalToolRegistry((spec(handler, input_schema=NestedInput),)).bind(
        context(), lambda: NOW
    )
    await bound.tools[0].ainvoke({"values": ["original"]})
    assert bound.observations[0].input.values == ["original"]
