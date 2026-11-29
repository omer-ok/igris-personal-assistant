"""Live ASGI streaming and cancellation without providers or model calls."""

import asyncio
import json
from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.activity import ActivityEvent, activity_sink, activity_task, emit_workflow_event
from app.agent_runtime import ChatExecution, ChatExecutionService
from app.config import Settings
from app.contracts import Contract, TaskStatus
from app.main import create_app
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

TOKEN = "test-only-token-0123456789abcdef"


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_places", [False, True])
@pytest.mark.parametrize("greeting", ["hi their?", "Hey there!", "Hello, Igris!"])
async def test_greeting_after_history_has_no_workflow_or_provider_calls(greeting, prior_places):
    def no_model():
        raise AssertionError("A greeting must not initialize a model or specialist")

    settings = Settings(_env_file=None, local_api_token=TOKEN)
    executor = ChatExecutionService(
        settings=settings,
        oauth_service=None,
        places_service=None,
        supervisor_settings_factory=no_model,
        specialist_settings_factory=no_model,
    )
    app = create_app(settings, chat_executor=executor)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        first = await client.post("/api/v1/chat", json={"message": "Hi"}, headers=headers)
        assert first.status_code == 200
        welcome = first.json()
        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": welcome["message"]},
        ]
        if prior_places:
            history += [
                {"role": "user", "content": "Find restaurants nearby"},
                {"role": "assistant", "content": "The Places search failed. Please retry."},
            ]
        response = await client.post(
            "/api/v1/chat/stream",
            json={
                "message": greeting,
                "history": history,
                "conversation_id": welcome["conversation_id"],
            },
            headers=headers,
        )
    assert response.status_code == 200
    assert "event: activity" not in response.text
    results = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert len(results) == 1
    result = results[0]
    assert result["status"] == "completed"
    assert result["error"] is None
    assert not result["tools"]
    assert not result["progress"]
    assert result["location_request"] is None
    assert result["places"] is None
    assert "Hi" in result["message"]


@pytest.mark.parametrize(
    ("stage", "index", "count"),
    [
        ("specialist", 1, None),
        ("specialist", None, 1),
        ("specialist", 0, 1),
        ("specialist", 2, 1),
        ("specialist", 1, 21),
        ("specialist", True, 2),
        ("tool", 1, 2),
    ],
)
def test_activity_rejects_invalid_or_misleading_step_counts(stage, index, count):
    with pytest.raises(ValidationError):
        ActivityEvent(
            task_id="task1",
            event_id="event1",
            stage=stage,
            status="started",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            step_index=index,
            step_count=count,
        )


class ControlledExecutor:
    def __init__(self, status=TaskStatus.COMPLETED):
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.status = status

    async def execute(self, **_):
        activity_task.set("task1")
        emit_workflow_event("task_accepted", datetime(2026, 1, 1, tzinfo=UTC))
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return ChatExecution(
            task_id="task1",
            conversation_id="conversation1",
            status=self.status,
            message="Done",
        )


def make_scope():
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/v1/chat/stream",
        "raw_path": b"/api/v1/chat/stream",
        "query_string": b"",
        "server": ("test", 80),
        "client": ("127.0.0.1", 5000),
        "root_path": "",
        "headers": [
            (b"host", b"test"),
            (b"content-type", b"application/json"),
            (b"authorization", f"Bearer {TOKEN}".encode()),
        ],
    }


@pytest.mark.asyncio
async def test_activity_is_sent_before_final_result_and_is_sanitized():
    executor = ControlledExecutor()
    app = create_app(Settings(local_api_token=TOKEN), chat_executor=executor)
    seen = asyncio.Event()
    disconnect = asyncio.Event()
    messages = []
    first = True

    async def receive():
        nonlocal first
        if first:
            first = False
            return {
                "type": "http.request",
                "body": b'{"message":"private input"}',
                "more_body": False,
            }
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)
        if message["type"] == "http.response.body" and b"event: activity" in message.get(
            "body", b""
        ):
            seen.set()

    task = asyncio.create_task(app(make_scope(), receive, send))
    try:
        await asyncio.wait_for(seen.wait(), 3)
        assert not task.done()
        executor.release.set()
        await asyncio.wait_for(task, 3)
        payload = b"".join(item.get("body", b"") for item in messages).decode()
        assert payload.index("event: activity") < payload.index("event: result")
        assert '"stage": "workflow", "status": "completed"' in payload
        assert "private input" not in payload
        assert '"stage": "planning"' in payload
        assert '"status": "completed"' in payload
    finally:
        disconnect.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_disconnect_cancels_running_executor():
    executor = ControlledExecutor()
    app = create_app(Settings(local_api_token=TOKEN), chat_executor=executor)
    seen = asyncio.Event()
    disconnect = asyncio.Event()
    first = True

    async def receive():
        nonlocal first
        if first:
            first = False
            return {"type": "http.request", "body": b'{"message":"hello"}', "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and b"event: activity" in message.get(
            "body", b""
        ):
            seen.set()

    task = asyncio.create_task(app(make_scope(), receive, send))
    try:
        await asyncio.wait_for(seen.wait(), 3)
        disconnect.set()
        await asyncio.wait_for(executor.cancelled.wait(), 3)
        await asyncio.wait_for(task, 3)
    finally:
        disconnect.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_stream_and_authenticated_health_reject_missing_token():
    app = create_app(Settings(local_api_token=TOKEN), chat_executor=ControlledExecutor())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/v1/ready")).status_code == 401
        assert (
            await client.post("/api/v1/chat/stream", json={"message": "hello"})
        ).status_code == 401
        assert (
            await client.get("/api/v1/ready", headers={"Authorization": f"Bearer {TOKEN}"})
        ).json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_terminal_event_reflects_final_failure_after_activity():
    executor = ControlledExecutor(status=TaskStatus.FAILED)
    executor.release.set()
    app = create_app(Settings(local_api_token=TOKEN), chat_executor=executor)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat/stream",
            json={"message": "fixture"},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
    assert response.status_code == 200
    assert '"stage": "workflow", "status": "failed"' in response.text
    assert '"stage": "workflow", "status": "completed"' not in response.text


@pytest.mark.asyncio
async def test_tool_events_only_start_after_authorization_and_hide_input():
    class Input(Contract):
        query: str

    class Output(PersonalToolOutput):
        answer: str

    now = datetime(2026, 1, 1, tzinfo=UTC)
    permission = PermissionGrant(permission="local.read", category=PermissionCategory.READ)
    entered, release = asyncio.Event(), asyncio.Event()

    async def handler(value):
        entered.set()
        await release.wait()
        return Output(answer=value.query)

    spec = PersonalToolSpec(
        name="local_lookup",
        description="Fixture",
        permission=permission,
        input_schema=Input,
        output_schema=Output,
        handler=handler,
    )
    context = build_runtime_context(
        task_id="child",
        conversation_id="conversation",
        clock=lambda: now,
        trusted_access=TrustedAccessContext(permissions=(permission,)),
    )
    events = []
    sink_token = activity_sink.set(events.append)
    task_token = activity_task.set("task1")
    try:
        bound = PersonalToolRegistry((spec,)).bind(context, lambda: now)
        running = asyncio.create_task(bound.tools[0].ainvoke({"query": "private input"}))
        await asyncio.wait_for(entered.wait(), 3)
        assert [(event.stage, event.status) for event in events] == [("tool", "started")]
        assert "private input" not in events[0].model_dump_json()
        release.set()
        await running
        assert [(event.stage, event.status) for event in events] == [
            ("tool", "started"),
            ("tool", "completed"),
        ]

        denied_context = build_runtime_context(
            task_id="child",
            conversation_id="conversation",
            clock=lambda: now,
            trusted_access=TrustedAccessContext(permissions=()),
        )
        denied = PersonalToolRegistry((spec,)).bind(denied_context, lambda: now)
        events.clear()
        with pytest.raises(RegistryToolError):
            await denied.tools[0].ainvoke({"query": "private input"})
        assert [(event.stage, event.status) for event in events] == [("tool", "failed")]
    finally:
        activity_sink.reset(sink_token)
        activity_task.reset(task_token)


@pytest.mark.asyncio
async def test_authorized_workflow_emits_only_observed_stages_before_finalization():
    from test_authorized_resilience import Lookup, context
    from test_authorized_workflow import supervisor_for

    from app.contracts import AgentTaskRequest, EvidenceReference

    entered, release = asyncio.Event(), asyncio.Event()
    events = []

    async def delayed(query):
        entered.set()
        await release.wait()
        return Lookup(
            value="private fixture result",
            evidence=(
                EvidenceReference(
                    source_type="fixture", source_id=query.key, description="Local evidence"
                ),
            ),
        )

    supervisor, _ = supervisor_for(handler_override=delayed)
    sink_token = activity_sink.set(events.append)
    task_token = activity_task.set("parent")
    try:
        run = asyncio.create_task(
            supervisor.run(
                AgentTaskRequest(conversation_id="conv", objective="lookup alpha"), context()
            )
        )
        await asyncio.wait_for(entered.wait(), 3)
        assert ("tool", "started") in [(event.stage, event.status) for event in events]
        assert not any(
            event.stage == "verification"
            or event.status == "completed"
            and event.stage == "workflow"
            for event in events
        )
        release.set()
        result = await asyncio.wait_for(run, 3)
        assert result.response.status == TaskStatus.COMPLETED
        assert ("specialist", "completed") in [(event.stage, event.status) for event in events]
        assert not any(event.stage == "verification" for event in events)
        # The transport emits terminal status only after response projection.
        assert ("workflow", "completed") not in [(event.stage, event.status) for event in events]
        assert "alpha" not in "".join(event.model_dump_json() for event in events)
    finally:
        activity_sink.reset(sink_token)
        activity_task.reset(task_token)
