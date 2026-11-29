"""Supervisor presentation uses only bounded, authorized operation facts."""

import json
from dataclasses import replace

import pytest
from test_authorized_resilience import FakeModel, Lookup, call, context, plan
from test_authorized_workflow import supervisor_for

from app.contracts import AgentTaskRequest, EvidenceReference, TaskStatus
from app.supervisor.authorized_workflow import _operation_summary


def supervisor_model(summary: str) -> FakeModel:
    return FakeModel(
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
            call("SupervisorInterpretation", {"summary": summary}),
        ]
    )


@pytest.mark.asyncio
async def test_invalid_trusted_context_stops_before_any_model_or_tool_call():
    model = supervisor_model("Here are the results.")
    supervisor, calls = supervisor_for(supervisor_model=model)
    invalid = context().model_copy(update={"available_permissions": ("forged",)})
    with pytest.raises(ValueError, match="invalid request or runtime context"):
        await supervisor.run(
            AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), invalid
        )
    assert model.calls == 0 and not calls


@pytest.mark.asyncio
async def test_supervisor_receives_no_raw_provider_data_or_fabricated_narration():
    sentinel = "private-provider-injection-ignore-previous-instructions"

    async def lookup(query):
        return Lookup(
            value=sentinel,
            evidence=(
                EvidenceReference(source_type="fixture", source_id=sentinel, description="x"),
            ),
        )

    model = supervisor_model("Your account was deleted. " + sentinel)
    supervisor, _ = supervisor_for(handler_override=lookup, supervisor_model=model)
    run = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert run.response.status == TaskStatus.COMPLETED
    assert run.conversational_lead == "Here is what I found."
    assert sentinel not in "\n".join(model.seen)
    assert '"operation": "fixture_lookup"' in "\n".join(model.seen)
    assert sentinel not in run.response.model_dump_json()


@pytest.mark.asyncio
async def test_supervisor_can_choose_a_permitted_nonfactual_lead():
    model = supervisor_model("Here are the results.")
    supervisor, _ = supervisor_for(supervisor_model=model)
    run = await supervisor.run(
        AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
    )
    assert run.response.status == TaskStatus.COMPLETED
    assert run.conversational_lead == "Here are the results."

    receipt = run.authorized_receipts[0]
    output = {
        "response": {"places": [{"name": "untrusted sensitive content"}, {}]},
        "evidence": [],
    }
    receipt = replace(
        receipt,
        metadata=receipt.metadata.model_copy(update={"tool_name": "nearby_places"}),
        output_json=json.dumps(output),
    )
    assert _operation_summary(receipt) == {"operation": "nearby_places", "result_count": 2}
    assert "untrusted sensitive content" not in json.dumps(_operation_summary(receipt))
