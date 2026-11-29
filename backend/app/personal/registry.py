"""Isolated, server-configured local tool registry for the Personal Agent.

No MCP connection is made here. A future adapter can implement the protocol
below; its tools must still pass the same registry and permission boundaries.
"""

import asyncio
import hashlib
import inspect
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import Any, Protocol, Self
from uuid import uuid4

from langchain_core.tools import StructuredTool
from pydantic import AliasChoices, AliasPath, ValidationError, model_validator

from app.activity import emit_tool_event
from app.contracts import (
    Contract,
    EvidenceReference,
    FailureInfo,
    ProposedAction,
    ToolExecutionMetadata,
    ToolExecutionStatus,
)
from app.runtime import PermissionCategory, PermissionGrant, RuntimeContext

Clock = Callable[[], datetime]
ToolInputNormalizer = Callable[[Contract], Contract]
_MAX_TOOL_INPUT_BYTES = 16_384
_MAX_TOOL_OUTPUT_BYTES = 65_536
_RESERVED_INPUTS = frozenset(
    {
        "permission",
        "permissions",
        "available_permissions",
        "required_permission",
        "context",
        "runtime_context",
        "approval_policy",
        "trusted_access",
    }
)


class _StrictStructuredTool(StructuredTool):
    """Validate even empty schemas; LangChain otherwise silently drops all input."""

    def _to_args_and_kwargs(
        self, tool_input: str | dict[str, Any], tool_call_id: str | None
    ) -> tuple[tuple, dict]:
        schema = self.args_schema
        if isinstance(schema, type) and issubclass(schema, Contract) and not schema.model_fields:
            schema.model_validate(tool_input)
            return (), {}
        return super()._to_args_and_kwargs(tool_input, tool_call_id)


def _alias_names(alias: str | AliasPath | AliasChoices | None) -> set[str]:
    if isinstance(alias, str):
        return {alias}
    if isinstance(alias, AliasPath):
        return {part for part in alias.path if isinstance(part, str)}
    if isinstance(alias, AliasChoices):
        return set().union(*(_alias_names(choice) for choice in alias.choices))
    return set()


def _validate_input_schema(schema: type[Contract]) -> None:
    """The canonical and model-facing schemas obey the same trust boundary."""
    if schema.model_config.get("extra") != "forbid":
        raise ValueError("tool inputs must reject unrecognized fields")
    names = set(schema.model_fields)
    names.update(schema.model_json_schema().get("properties", {}))
    for field_info in schema.model_fields.values():
        names.update(_alias_names(field_info.alias))
        names.update(_alias_names(field_info.validation_alias))
        names.update(_alias_names(field_info.serialization_alias))
    if _RESERVED_INPUTS.intersection(names):
        raise ValueError("tool input cannot supply permissions or runtime context")


class PersonalToolOutput(Contract):
    """Validated tool output. Evidence and actions are claims from the tool."""

    evidence: tuple[EvidenceReference, ...] = ()
    proposed_actions: tuple[ProposedAction, ...] = ()

    @model_validator(mode="after")
    def validate_proposals(self) -> Self:
        if any(not action.approval_required for action in self.proposed_actions):
            raise ValueError("proposed actions must require approval")
        if len({action.action_id for action in self.proposed_actions}) != len(
            self.proposed_actions
        ):
            raise ValueError("proposed action IDs must be unique")
        return self


@dataclass(frozen=True)
class PersonalToolSpec:
    """A tool explicitly supplied by trusted server code, never by a model."""

    name: str
    description: str
    permission: PermissionGrant
    input_schema: type[Contract]
    output_schema: type[PersonalToolOutput]
    handler: Callable[[Contract], Awaitable[PersonalToolOutput]]
    timeout_seconds: float = 5.0
    input_normalizer: ToolInputNormalizer | None = None
    model_input_schema: type[Contract] | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", self.name):
            raise ValueError("invalid tool name")
        if self.name == "PersonalDraft":
            raise ValueError("tool name is reserved for structured output")
        if not self.description.strip():
            raise ValueError("tool description is required")
        if not isinstance(self.permission, PermissionGrant):
            raise TypeError("permission must be a PermissionGrant")
        if self.permission.category != PermissionCategory.READ:
            raise ValueError("only read tools can be registered in this phase")
        if not isinstance(self.input_schema, type) or not issubclass(self.input_schema, Contract):
            raise TypeError("input schema must be a closed Contract")
        if not isinstance(self.output_schema, type) or not issubclass(
            self.output_schema, PersonalToolOutput
        ):
            raise TypeError("output schema must extend PersonalToolOutput")
        _validate_input_schema(self.input_schema)
        if self.output_schema.model_config.get("extra") != "forbid":
            raise ValueError("tool outputs must reject unrecognized fields")
        if not inspect.iscoroutinefunction(self.handler):
            raise ValueError("tool handler must be async")
        if not 0 < self.timeout_seconds <= 300:
            raise ValueError("invalid tool timeout")
        if self.input_normalizer is not None and (
            not callable(self.input_normalizer)
            or inspect.iscoroutinefunction(self.input_normalizer)
        ):
            raise ValueError("tool input normalizer must be a synchronous callable")
        if self.model_input_schema is not None and (
            not isinstance(self.model_input_schema, type)
            or not issubclass(self.model_input_schema, Contract)
            or self.input_normalizer is None
        ):
            raise ValueError("a separate model input schema requires a trusted normalizer")
        if self.model_input_schema is not None:
            _validate_input_schema(self.model_input_schema)


class MCPToolRegistry(Protocol):
    """Future MCP registry boundary; this phase implements no connection."""

    async def tool_specs(self) -> tuple[PersonalToolSpec, ...]: ...


@dataclass(frozen=True)
class ToolObservation:
    """Per-run observation; input is internal and must not be logged or reported."""

    input: Contract | None = field(repr=False)
    output: PersonalToolOutput | None = field(repr=False)
    metadata: ToolExecutionMetadata


@dataclass(frozen=True, slots=True)
class ToolAuthorizationReceipt:
    """Server-side evidence that exact validated input passed the scope gate.

    This record is made inside :class:`BoundPersonalTools`, immediately after
    the trusted authorizer accepts a canonical input snapshot and before the
    handler can begin.  It is deliberately not a Pydantic/model-facing
    contract.  It cannot grant a permission; it records the decision that the
    registry already enforced for one tool invocation.
    """

    task_id: str
    conversation_id: str
    tool_name: str
    required_permission: PermissionGrant
    input_sha256: str
    authorized: bool


@dataclass(frozen=True, slots=True)
class ToolReceipt:
    """Immutable, in-process registry record; not proof of external evidence truth.

    JSON snapshots may contain sensitive tool data and must never enter logs or
    model prompts. A caller must obtain receipts from a live trusted run, not
    treat deserialized/model-supplied records as authority.
    """

    task_id: str
    conversation_id: str
    metadata: ToolExecutionMetadata
    required_permission: PermissionGrant
    input_json: str | None = field(repr=False)
    output_json: str | None = field(repr=False)
    evidence: tuple[EvidenceReference, ...] = field(repr=False)
    proposed_actions: tuple[ProposedAction, ...] = field(repr=False)
    authorization: ToolAuthorizationReceipt | None = field(default=None, repr=False)


class ToolCallBudget:
    """Server-owned workflow budget shared atomically across all attempts."""

    def __init__(self, limit: int) -> None:
        if type(limit) is not int or limit < 0:
            raise ValueError("invalid workflow tool-call limit")
        self._limit = limit
        self._used = 0
        self._lock = Lock()

    def claim(self) -> bool:
        with self._lock:
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    @property
    def used(self) -> int:
        with self._lock:
            return self._used


ToolInputAuthorizer = Callable[[PersonalToolSpec, Contract], Awaitable[bool]]


class RegistryToolError(Exception):
    """Sanitized failure that never carries input or upstream exception text."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class PersonalToolRegistry:
    """Explicit registration of trusted async local tools; empty by default."""

    def __init__(
        self,
        specs: Sequence[PersonalToolSpec] = (),
        *,
        max_calls: int = 20,
        max_concurrency: int = 4,
    ) -> None:
        if type(max_calls) is not int or not 1 <= max_calls <= 100:
            raise ValueError("invalid call limit")
        if type(max_concurrency) is not int or not 1 <= max_concurrency <= 20:
            raise ValueError("invalid concurrency limit")
        self._specs = tuple(specs)
        if any(not isinstance(spec, PersonalToolSpec) for spec in self._specs):
            raise TypeError("registry accepts PersonalToolSpec entries only")
        if len({spec.name for spec in self._specs}) != len(self._specs):
            raise ValueError("tool names must be unique")
        self._max_calls = max_calls
        self._max_concurrency = max_concurrency

    @property
    def manifest(self) -> dict[str, PermissionGrant]:
        """Return a fresh server-owned name-to-grant snapshot."""
        return {spec.name: spec.permission for spec in self._specs}

    def bind(
        self,
        context: RuntimeContext,
        clock: Clock,
        *,
        max_calls: int | None = None,
        budget: ToolCallBudget | None = None,
        tool_input_authorizer: ToolInputAuthorizer | None = None,
    ) -> "BoundPersonalTools":
        """Bind server-selected context afresh for one task invocation.

        A Pydantic context does not prove provenance. The caller must construct it
        from server-owned access state and must not accept it from a model.
        """
        if not isinstance(context, RuntimeContext) or not callable(clock):
            raise TypeError("a trusted runtime context and clock are required")
        if max_calls is not None and (type(max_calls) is not int or max_calls < 0):
            raise ValueError("invalid per-run tool-call limit")
        if budget is not None and not isinstance(budget, ToolCallBudget):
            raise TypeError("budget must be a server-owned ToolCallBudget")
        if tool_input_authorizer is not None and not inspect.iscoroutinefunction(
            tool_input_authorizer
        ):
            raise TypeError("tool input authorizer must be async")
        return BoundPersonalTools(
            self._specs,
            context,
            clock,
            min(self._max_calls, max_calls) if max_calls is not None else self._max_calls,
            self._max_concurrency,
            budget,
            tool_input_authorizer,
        )


class BoundPersonalTools:
    """Private per-run tool closures and observations, never shared across tasks."""

    def __init__(
        self,
        specs: tuple[PersonalToolSpec, ...],
        context: RuntimeContext,
        clock: Clock,
        max_calls: int,
        max_concurrency: int,
        budget: ToolCallBudget | None,
        tool_input_authorizer: ToolInputAuthorizer | None,
    ) -> None:
        self._context = context
        self._clock = clock
        self._max_calls = max_calls
        self._budget = budget
        self._tool_input_authorizer = tool_input_authorizer
        self._attempts = 0
        self._attempt_lock = Lock()
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._observations: list[ToolObservation] = []
        self._receipts: list[ToolReceipt] = []
        self.tools = tuple(self._make_tool(spec) for spec in specs)

    @property
    def observations(self) -> tuple[ToolObservation, ...]:
        return tuple(self._observations)

    @property
    def receipts(self) -> tuple[ToolReceipt, ...]:
        return tuple(self._receipts)

    def _claim_call(self) -> bool:
        # This method has no await point, but a lock also keeps direct registry
        # use safe if a host invokes bound tools from more than one thread.
        with self._attempt_lock:
            self._attempts += 1
            locally_allowed = self._attempts <= self._max_calls
        globally_allowed = self._budget is None or self._budget.claim()
        return locally_allowed and globally_allowed

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise RegistryToolError("CLOCK_ERROR")
        return value.astimezone(UTC)

    def _record(
        self,
        spec: PersonalToolSpec,
        execution_id: str,
        started: datetime,
        status: ToolExecutionStatus,
        *,
        input_value: Contract | None = None,
        output: PersonalToolOutput | None = None,
        authorization: ToolAuthorizationReceipt | None = None,
        code: str | None = None,
    ) -> None:
        try:
            finished = self._now()
            if finished < started:
                raise RegistryToolError("CLOCK_ERROR")
        except Exception:  # noqa: BLE001 - clocks are injected and errors must be sanitized
            # A broken clock cannot produce a trustworthy duration. Preserve the
            # start instant, report a fixed clock failure, and do not expose data.
            finished = started
            status = ToolExecutionStatus.FAILED
            code = "CLOCK_ERROR"
            output = None
        failure = FailureInfo(code=code, message="Tool execution failed.") if code else None
        metadata = ToolExecutionMetadata(
            tool_name=spec.name,
            execution_id=execution_id,
            status=status,
            started_at=started,
            finished_at=finished,
            failure=failure,
        )
        self._observations.append(
            ToolObservation(input=input_value, output=output, metadata=metadata)
        )
        self._receipts.append(
            ToolReceipt(
                task_id=self._context.task_id,
                conversation_id=self._context.conversation_id,
                metadata=metadata,
                required_permission=spec.permission,
                input_json=input_value.model_dump_json() if input_value is not None else None,
                output_json=output.model_dump_json() if output is not None else None,
                evidence=output.evidence if output is not None else (),
                proposed_actions=output.proposed_actions if output is not None else (),
                authorization=authorization,
            )
        )
        emit_tool_event(spec.name, status.value, finished)

    def _make_tool(self, spec: PersonalToolSpec) -> StructuredTool:
        def invalid_input(_: ValidationError) -> str:
            allowed = self._claim_call()
            try:
                started = self._now()
            except Exception:  # noqa: BLE001 - reject an invalid injected clock safely
                started = self._context.timestamp_utc
            code = "INVALID_INPUT" if allowed else "CALL_LIMIT"
            self._record(spec, str(uuid4()), started, ToolExecutionStatus.FAILED, code=code)
            raise RegistryToolError(code) from None

        async def invoke(**kwargs: object) -> str:
            allowed = self._claim_call()
            execution_id = str(uuid4())
            try:
                started = self._now()
            except Exception:  # noqa: BLE001 - reject an invalid injected clock safely
                started = self._context.timestamp_utc
                self._record(
                    spec, execution_id, started, ToolExecutionStatus.FAILED, code="CLOCK_ERROR"
                )
                raise RegistryToolError("CLOCK_ERROR") from None

            input_value: Contract | None = None
            authorization: ToolAuthorizationReceipt | None = None
            try:
                if not allowed:
                    raise RegistryToolError("CALL_LIMIT")
                # Compare both server-registered name and category; prompts and
                # tool arguments cannot create or change the bound grant.
                if spec.permission not in self._context.available_permissions:
                    raise RegistryToolError("PERMISSION_DENIED")
                exposed_schema = spec.model_input_schema or spec.input_schema
                exposed_input = exposed_schema.model_validate(kwargs)
                if len(exposed_input.model_dump_json().encode("utf-8")) > _MAX_TOOL_INPUT_BYTES:
                    raise RegistryToolError("INPUT_TOO_LARGE")
                if spec.input_normalizer is not None:
                    normalized = spec.input_normalizer(exposed_input.model_copy(deep=True))
                    if not isinstance(normalized, spec.input_schema):
                        raise RegistryToolError("INVALID_INPUT")
                    input_value = spec.input_schema.model_validate(
                        normalized.model_dump(mode="python")
                    )
                else:
                    input_value = spec.input_schema.model_validate(exposed_input.model_dump())
                if len(input_value.model_dump_json().encode("utf-8")) > _MAX_TOOL_INPUT_BYTES:
                    raise RegistryToolError("INPUT_TOO_LARGE")
                async with asyncio.timeout(spec.timeout_seconds) as deadline:
                    async with self._semaphore:
                        if self._tool_input_authorizer is not None:
                            try:
                                scope_allowed = await self._tool_input_authorizer(
                                    spec, input_value.model_copy(deep=True)
                                )
                            except asyncio.CancelledError:
                                raise
                            except TimeoutError:
                                raise
                            except Exception:  # noqa: BLE001 - fail closed without leaking details
                                raise RegistryToolError("SCOPE_DENIED") from None
                            if scope_allowed is not True:
                                raise RegistryToolError("SCOPE_DENIED")
                            # Do not run a handler after a scope checker has
                            # swallowed its deadline or caller cancellation.
                            if deadline.expired():
                                raise TimeoutError
                            current = asyncio.current_task()
                            if current is not None and current.cancelling():
                                raise asyncio.CancelledError
                            # Capture an immutable fingerprint only after the
                            # trusted scope gate has approved this exact typed
                            # input, and before the handler can run.
                            authorization = ToolAuthorizationReceipt(
                                task_id=self._context.task_id,
                                conversation_id=self._context.conversation_id,
                                tool_name=spec.name,
                                required_permission=spec.permission,
                                input_sha256=hashlib.sha256(
                                    input_value.model_dump_json().encode("utf-8")
                                ).hexdigest(),
                                authorized=True,
                            )
                        # Keep a separate snapshot for completion checks, even if
                        # a handler mutates nested containers in its own input.
                        emit_tool_event(spec.name, "started", self._now())
                        raw_output = await spec.handler(input_value.model_copy(deep=True))
                # A coroutine can suppress cancellation. Its late result must
                # never be represented as a successful tool execution.
                if deadline.expired():
                    raise TimeoutError
                # Likewise, a handler must not consume cancellation requested by
                # its caller and turn the interrupted invocation into success.
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    raise asyncio.CancelledError
                payload = (
                    raw_output.model_dump() if isinstance(raw_output, Contract) else raw_output
                )
                try:
                    output = spec.output_schema.model_validate(payload)
                except ValidationError:
                    raise RegistryToolError("INVALID_OUTPUT") from None
                serialized_output = output.model_dump_json()
                if len(serialized_output.encode("utf-8")) > _MAX_TOOL_OUTPUT_BYTES:
                    raise RegistryToolError("OUTPUT_TOO_LARGE")
            except asyncio.CancelledError:
                self._record(
                    spec,
                    execution_id,
                    started,
                    ToolExecutionStatus.CANCELLED,
                    input_value=input_value,
                    authorization=authorization,
                    code="CANCELLED",
                )
                raise
            except TimeoutError:
                self._record(
                    spec,
                    execution_id,
                    started,
                    ToolExecutionStatus.TIMED_OUT,
                    input_value=input_value,
                    authorization=authorization,
                    code="TIMEOUT",
                )
                raise RegistryToolError("TIMEOUT") from None
            except RegistryToolError as exc:
                status = (
                    ToolExecutionStatus.DENIED
                    if exc.code in {"PERMISSION_DENIED", "SCOPE_DENIED", "CALL_LIMIT"}
                    else ToolExecutionStatus.FAILED
                )
                self._record(
                    spec,
                    execution_id,
                    started,
                    status,
                    input_value=input_value,
                    authorization=authorization,
                    code=exc.code,
                )
                raise
            except ValidationError:
                self._record(
                    spec,
                    execution_id,
                    started,
                    ToolExecutionStatus.FAILED,
                    input_value=input_value,
                    authorization=authorization,
                    code="INVALID_INPUT",
                )
                raise RegistryToolError("INVALID_INPUT") from None
            except Exception:  # noqa: BLE001 - never expose handler exception details
                self._record(
                    spec,
                    execution_id,
                    started,
                    ToolExecutionStatus.FAILED,
                    input_value=input_value,
                    authorization=authorization,
                    code="TOOL_ERROR",
                )
                raise RegistryToolError("TOOL_ERROR") from None
            self._record(
                spec,
                execution_id,
                started,
                ToolExecutionStatus.SUCCEEDED,
                input_value=input_value,
                output=output,
                authorization=authorization,
            )
            if self._observations[-1].metadata.status != ToolExecutionStatus.SUCCEEDED:
                raise RegistryToolError("CLOCK_ERROR")
            return serialized_output

        return _StrictStructuredTool.from_function(
            coroutine=invoke,
            name=spec.name,
            description=spec.description,
            args_schema=spec.model_input_schema or spec.input_schema,
            handle_validation_error=invalid_input,
        )
