"""Workflow progress reflects authorized receipt-backed execution."""

import asyncio

import pytest
from test_authorized_resilience import FakeModel, call, context, request
from test_authorized_workflow import supervisor_for

from app.activity import activity_sink, activity_task
from app.agent_runtime import _project_run
from app.contracts import EvidenceReference, TaskStatus
from app.supervisor.planning import PlanningEventType, PlanStatus, TodoStatus


def two_step_model():
    step = {"description": "lookup alpha", "expected_output": "fixture"}
    dependent = {**step, "depends_on": [1]}
    delegation = {
        "objective": "lookup alpha",
        "instructions": "lookup alpha",
        "expected_output": "fixture",
    }
    return FakeModel(
        responses=[
            call(
                "TaskPlan",
                {"objective": "lookup alpha", "track_progress": True, "steps": [step, dependent]},
                "plan",
            ),
            call("call_personal_agent", delegation, "first-delegate"),
            call("SupervisorInterpretation", {"summary": "First lookup finished."}, "first-reply"),
            call("call_personal_agent", delegation, "second-delegate"),
            call(
                "SupervisorInterpretation", {"summary": "Second lookup finished."}, "second-reply"
            ),
        ]
    )


def personal_model(second_key):
    return FakeModel(
        responses=[
            call("fixture_lookup", {"key": "alpha"}, "first-tool"),
            call("PersonalDraft", {"summary": "First complete."}, "first-result"),
            call("fixture_lookup", {"key": second_key}, "second-tool"),
            call("PersonalDraft", {"summary": "Second complete."}, "second-result"),
        ]
    )


@pytest.mark.asyncio
async def test_single_step_chat_does_not_publish_empty_todo_progress():
    supervisor, _ = supervisor_for()
    run = await supervisor.run(request(), context())
    assert run.response.status == TaskStatus.COMPLETED
    assert not run.execution_plan.tracking_enabled
    assert _project_run(run).progress is None


@pytest.mark.asyncio
async def test_workflow_progress_completes_steps_only_after_authorized_receipts():
    supervisor, calls = supervisor_for(
        supervisor_model=two_step_model(), personal_model=personal_model("alpha")
    )
    run = await supervisor.run(request(), context())
    assert run.response.status == TaskStatus.COMPLETED
    assert calls == ["alpha", "alpha"]
    assert run.execution_plan.status == PlanStatus.COMPLETED
    assert [todo.status for todo in run.execution_plan.todos] == [TodoStatus.COMPLETED] * 2
    assert run.execution_plan.todos[1].dependency_ids == ("todo-1",)
    assert len({todo.execution_task_id for todo in run.execution_plan.todos}) == 2
    assert all(todo.completion_evidence is not None for todo in run.execution_plan.todos)
    events = [event.event for event in run.planning_events]
    assert events.count(PlanningEventType.TODO_COMPLETED) == 2
    assert events.index(PlanningEventType.TODO_COMPLETED) < max(
        i for i, event in enumerate(events) if event == PlanningEventType.TODO_STARTED
    )
    assert not any("evaluation" in event.value for event in events)
    response = _project_run(run)
    assert response.progress is not None
    assert [todo["status"] for todo in response.progress["todos"]] == ["completed", "completed"]
    assert "private_receipts" not in response.model_dump_json()


@pytest.mark.asyncio
async def test_streamed_progress_waits_for_actual_completion_before_next_step():
    from test_authorized_resilience import Lookup

    entered, release = asyncio.Event(), asyncio.Event()
    events = []
    count = 0

    async def blocked_first(query):
        nonlocal count
        count += 1
        if count == 1:
            entered.set()
            await release.wait()
        return Lookup(
            value="fixture",
            evidence=(
                EvidenceReference(
                    source_type="fixture", source_id=query.key, description="Local evidence"
                ),
            ),
        )

    supervisor, _ = supervisor_for(
        supervisor_model=two_step_model(),
        personal_model=personal_model("alpha"),
        handler_override=blocked_first,
    )
    sink_token = activity_sink.set(events.append)
    task_token = activity_task.set("parent")
    running = None
    try:
        running = asyncio.create_task(supervisor.run(request(), context()))
        await asyncio.wait_for(entered.wait(), 2)
        specialist = [(e.status, e.step_index) for e in events if e.stage == "specialist"]
        assert specialist == [("started", 1)]
        assert not any(
            event.status == "completed" and event.stage == "workflow" for event in events
        )
        release.set()
        run = await asyncio.wait_for(running, 3)
        assert run.response.status == TaskStatus.COMPLETED
        assert [(e.status, e.step_index) for e in events if e.stage == "specialist"] == [
            ("started", 1),
            ("completed", 1),
            ("started", 2),
            ("completed", 2),
        ]
    finally:
        release.set()
        if running is not None and not running.done():
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        activity_sink.reset(sink_token)
        activity_task.reset(task_token)


@pytest.mark.asyncio
async def test_workflow_progress_preserves_completed_step_and_blocks_failed_step():
    supervisor, calls = supervisor_for(
        supervisor_model=two_step_model(), personal_model=personal_model("beta")
    )
    run = await supervisor.run(request(), context())
    assert run.response.status == TaskStatus.FAILED
    assert calls == ["alpha"]
    assert run.execution_plan.status == PlanStatus.FAILED
    assert [todo.status for todo in run.execution_plan.todos] == [
        TodoStatus.COMPLETED,
        TodoStatus.BLOCKED,
    ]
    assert run.execution_plan.todos[1].completion_evidence is None
    assert [event.event for event in run.planning_events].count(
        PlanningEventType.TODO_COMPLETED
    ) == 1
    assert _project_run(run).status == TaskStatus.FAILED


@pytest.mark.asyncio
async def test_rejected_plan_blocks_all_todos_without_starting_or_completing():
    async def reject(*_):
        return False

    supervisor, calls = supervisor_for(supervisor_model=two_step_model(), approve=reject)
    run = await supervisor.run(request(), context())
    assert run.response.status == TaskStatus.FAILED
    assert calls == []
    assert run.execution_plan.status == PlanStatus.FAILED
    assert all(todo.status == TodoStatus.BLOCKED for todo in run.execution_plan.todos)
    assert all(todo.execution_task_id is None for todo in run.execution_plan.todos)
    assert not any(
        event.event in {PlanningEventType.TODO_STARTED, PlanningEventType.TODO_COMPLETED}
        for event in run.planning_events
    )


@pytest.mark.asyncio
async def test_approval_required_preserves_proposal_and_does_not_complete_pending_step():
    from test_authorized_resilience import Lookup, proposal

    count = 0

    async def propose_second(query):
        nonlocal count
        count += 1
        if count == 2:
            return Lookup(value="approval", proposed_actions=(proposal(),))
        return Lookup(
            value="fixture",
            evidence=(
                EvidenceReference(
                    source_type="fixture", source_id=query.key, description="Local evidence"
                ),
            ),
        )

    supervisor, calls = supervisor_for(
        supervisor_model=two_step_model(),
        personal_model=personal_model("alpha"),
        handler_override=propose_second,
    )
    run = await supervisor.run(request(), context())
    assert calls == ["alpha", "alpha"]
    assert run.response.status == TaskStatus.NEEDS_APPROVAL
    assert run.pending_proposals == (proposal(),)
    assert run.execution_plan.status == PlanStatus.NEEDS_APPROVAL
    assert [todo.status for todo in run.execution_plan.todos] == [
        TodoStatus.COMPLETED,
        TodoStatus.BLOCKED,
    ]
    assert run.execution_plan.todos[1].completion_evidence is None
    assert [event.event for event in run.planning_events].count(
        PlanningEventType.TODO_COMPLETED
    ) == 1
