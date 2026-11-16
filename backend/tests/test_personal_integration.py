"""Exercise the actual Supervisor, Personal Agent and registry graphs together."""

from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

from app.contracts import (
    AgentTaskRequest,
    Contract,
    EvidenceReference,
    TaskStatus,
    ToolExecutionStatus,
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

NOW = datetime(2026, 11, 16, 19, tzinfo=UTC)
READ = PermissionGrant(permission="fixture.read", category=PermissionCategory.READ)


class Query(Contract):
    key: str


class LookupResult(PersonalToolOutput):
    value: str


class FakeModel(FakeMessagesListChatModel):
    bound_names: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        self.bound_names = [getattr(item, "name", "structured_output") for item in tools]
        return self


def call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": name, "type": "tool_call"}]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("permitted", [True, False])
async def test_actual_nested_graphs_enforce_permission_and_preserve_report(permitted: bool) -> None:
    calls: list[str] = []

    async def lookup(query: Query) -> LookupResult:
        calls.append(query.key)
        return LookupResult(
            value="fixture alpha",
            evidence=(
                EvidenceReference(
                    source_type="fixture", source_id=query.key, description="Local test fixture"
                ),
            ),
        )

    async def completes(task, observations) -> bool:
        return (
            task.objective == "lookup alpha"
            and len(observations) == 1
            and observations[0].input == Query(key="alpha")
            and observations[0].output is not None
            and observations[0].output.value == "fixture alpha"
        )

    registry = PersonalToolRegistry(
        (
            PersonalToolSpec(
                name="fixture_lookup",
                description="Read local fixture.",
                permission=READ,
                input_schema=Query,
                output_schema=LookupResult,
                handler=lookup,
            ),
        )
    )
    personal_model = FakeModel(
        responses=[
            call("fixture_lookup", {"key": "alpha"}),
            call("PersonalDraft", {"summary": "Lookup attempted."}),
        ]
    )
    personal = PersonalAgent(
        personal_model,
        registry,
        completion_criterion=completes,
        response_mode="tool",
        clock=lambda: NOW,
    )
    supervisor_model = FakeModel(
        responses=[
            call(
                "call_personal_agent",
                {
                    "objective": "lookup alpha",
                    "instructions": "Use fixture",
                    "expected_output": "fixture",
                },
            ),
            call(
                "TaskPlan",
                {
                    "objective": "lookup alpha",
                    "steps": [
                        {"description": "Review specialist report", "expected_output": "Report"}
                    ],
                },
            ),
        ]
    )
    request = AgentTaskRequest(conversation_id="conv-1", objective="lookup alpha")
    context = build_runtime_context(
        task_id="parent",
        conversation_id="conv-1",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=(READ,) if permitted else ()),
    )

    result = await Supervisor(
        supervisor_model, personal_agent=personal, response_mode="tool", clock=lambda: NOW
    ).run(request, context)

    assert len(result.personal_reports) == 1
    report = result.personal_reports[0]
    assert "call_personal_agent" in supervisor_model.bound_names
    assert "fixture_lookup" not in supervisor_model.bound_names
    assert result.report.tool_metadata == report.tool_metadata
    assert result.report.evidence == report.evidence
    if permitted:
        assert calls == ["alpha"]
        assert report.status == TaskStatus.COMPLETED
        assert report.evidence[0].source_id == "alpha"
        assert report.tool_metadata[0].status == ToolExecutionStatus.SUCCEEDED
        assert result.response.status == TaskStatus.PENDING
    else:
        assert calls == []
        assert report.status == TaskStatus.FAILED
        assert report.tool_metadata[0].status == ToolExecutionStatus.DENIED
        assert report.tool_metadata[0].failure.code == "PERMISSION_DENIED"
        assert result.response.status == TaskStatus.FAILED
