"""Recent Gmail metadata uses only IDs from the same authorized list."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from app.agent_runtime import ChatExecutionService, _gmail_operations, _render_observation
from app.config import Settings
from app.contracts import TaskStatus, ToolExecutionStatus
from app.integrations.google.auth.oauth import OAuthOperationError
from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.gmail.client import GmailApiClient
from app.integrations.google.gmail.mcp_client import GmailMCPClient, _safe_tool_error
from app.integrations.google.gmail.schemas import (
    GmailRecentMessage,
    GmailRecentMessagesOutput,
    GmailUntrustedText,
)
from app.integrations.google.gmail.service import GmailService
from app.personal.gmail import GMAIL_READ_PERMISSION, GmailOperation, gmail_tool_specs
from app.personal.registry import PersonalToolRegistry, RegistryToolError, ToolCallBudget
from app.runtime import TrustedAccessContext, build_runtime_context

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SESSION = "s" * 43


def test_recent_operation_is_selected_only_for_explicit_latest_five():
    assert _gmail_operations("Show my latest 5 emails") == (GmailOperation.RECENT_MESSAGE_METADATA,)
    assert _gmail_operations("Show my five most recent Gmail messages") == (
        GmailOperation.RECENT_MESSAGE_METADATA,
    )
    assert _gmail_operations("Find my five latest emails from Alice") != (
        GmailOperation.RECENT_MESSAGE_METADATA,
    )
    assert _gmail_operations("Show my latest 10 emails") != (
        GmailOperation.RECENT_MESSAGE_METADATA,
    )


def test_recent_projection_only_contains_requested_metadata():
    output = GmailRecentMessagesOutput(
        messages=(
            GmailRecentMessage(
                message_id="message1",
                thread_id="thread1",
                sender=GmailUntrustedText(text="Sender"),
                subject=GmailUntrustedText(text="Subject"),
            ),
        )
    )
    rendered = _render_observation(output)
    assert rendered is not None
    assert all(value in rendered for value in ("Sender", "Subject", "message1"))
    assert "thread1" not in rendered


def test_mcp_error_parser_accepts_only_fixed_sdk_wrapper_and_safe_codes():
    def result(text):
        return SimpleNamespace(content=[SimpleNamespace(text=text)])

    assert (
        _safe_tool_error(
            result("Error executing tool gmail_list_messages: GMAIL_AUTHORIZATION_REQUIRED"),
            tool_name="gmail_list_messages",
        )
        == "GMAIL_AUTHORIZATION_REQUIRED"
    )
    for raw in (
        "Error executing tool other: GMAIL_AUTHORIZATION_REQUIRED",
        "Error executing tool gmail_list_messages: GMAIL_AUTHORIZATION_REQUIRED private",
        "Error executing tool gmail_list_messages: private",
    ):
        assert _safe_tool_error(result(raw), tool_name="gmail_list_messages") == "GMAIL_TOOL_FAILED"


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.asyncio
async def test_recent_messages_through_supervisor_specialist_mcp_and_evaluator(monkeypatch):
    objective = "Show my latest 5 Gmail emails"
    models = iter(
        [
            ScriptedModel(
                responses=[
                    AIMessage(
                        content=json.dumps(
                            {
                                "objective": objective,
                                "steps": [
                                    {"description": objective, "expected_output": "Gmail metadata"}
                                ],
                            }
                        )
                    )
                ]
            ),
            ScriptedModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "gmail_recent_message_metadata",
                                "args": {},
                                "id": "fixture-call",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content=json.dumps({"summary": "Metadata retrieved."})),
                ]
            ),
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    requests = []

    def handler(request):
        requests.append(request.url.path)
        if request.url.path.endswith("/messages"):
            return httpx.Response(200, json={"messages": [{"id": "m1", "threadId": "t1"}]})
        return httpx.Response(
            200,
            json={
                "id": "m1",
                "threadId": "t1",
                "labelIds": [],
                "payload": {
                    "headers": [
                        {"name": "From", "value": "Fixture Sender"},
                        {"name": "Subject", "value": "Fixture Subject"},
                    ]
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        api = GmailApiClient(http_client=http)
        monkeypatch.setattr("app.agent_runtime.GmailApiClient", lambda: api)
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=OAuth(),
            places_service=None,
            clock=lambda: NOW,
            supervisor_settings_factory=lambda: None,
            specialist_settings_factory=lambda: None,
        )
        result = await service.execute(objective=objective, browser_session_id=SESSION)
        assert result.status == TaskStatus.COMPLETED
        assert all(value in result.message for value in ("Fixture Sender", "Fixture Subject", "m1"))
        assert result.email is not None
        assert len(result.email.messages) == 1
        assert result.email.messages[0].sender == "Fixture Sender"
        assert result.email.messages[0].subject == "Fixture Subject"
        assert result.email.messages[0].body_text is None
        assert result.email_selection_token
        assert result.evidence
        assert requests == ["/gmail/v1/users/me/messages", "/gmail/v1/users/me/messages/m1"]
        assert "fixture-token" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_selected_email_followup_uses_only_session_bound_verified_identifier(monkeypatch):
    objective = "Show my latest 5 Gmail emails"
    followup = "Read this email (selected Gmail message ID: m1)"

    def planner(text):
        return ScriptedModel(
            responses=[
                AIMessage(
                    content=json.dumps(
                        {
                            "objective": text,
                            "steps": [{"description": text, "expected_output": "Gmail result"}],
                        }
                    )
                )
            ]
        )

    def specialist(name, args):
        return ScriptedModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": name, "args": args, "id": "fixture", "type": "tool_call"}
                    ],
                ),
                AIMessage(content=json.dumps({"summary": "Retrieved."})),
            ]
        )

    models = iter(
        [
            planner(objective),
            specialist("gmail_recent_message_metadata", {}),
            planner(followup),
            specialist("gmail_get_message", {"message_id": "forged"}),
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    paths = []

    def handler(request):
        paths.append(request.url.path)
        if request.url.path.endswith("/messages"):
            return httpx.Response(200, json={"messages": [{"id": "m1", "threadId": "t1"}]})
        return httpx.Response(
            200,
            json={
                "id": "m1",
                "threadId": "t1",
                "labelIds": ["INBOX"],
                "payload": {
                    "mimeType": "text/plain",
                    "headers": [
                        {"name": "From", "value": "Fixture Sender"},
                        {"name": "Subject", "value": "Fixture Subject"},
                    ],
                    "body": {"data": "SGVsbG8gZnJvbSB0aGUgZml4dHVyZS4"},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        api = GmailApiClient(http_client=http)
        monkeypatch.setattr("app.agent_runtime.GmailApiClient", lambda: api)
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=OAuth(),
            places_service=None,
            clock=lambda: NOW,
            supervisor_settings_factory=lambda: None,
            specialist_settings_factory=lambda: None,
        )
        first = await service.execute(objective=objective, browser_session_id=SESSION)
        assert first.email_selection_token
        invalid = await service.execute(
            objective="Read this email",
            browser_session_id="x" * 43,
            conversation_id=first.conversation_id,
            selected_email_id="m1",
            email_selection_token=first.email_selection_token,
        )
        assert invalid.status == TaskStatus.FAILED
        assert invalid.error and invalid.error.code == "EMAIL_SELECTION_INVALID"
        selected = await service.execute(
            objective="Read this email",
            browser_session_id=SESSION,
            conversation_id=first.conversation_id,
            selected_email_id="m1",
            email_selection_token=first.email_selection_token,
        )
        assert selected.status == TaskStatus.COMPLETED
        assert selected.email and selected.email.messages[0].body_text == "Hello from the fixture."
        assert paths == [
            "/gmail/v1/users/me/messages",
            "/gmail/v1/users/me/messages/m1",
            "/gmail/v1/users/me/messages/m1",
        ]


@pytest.mark.asyncio
async def test_recent_messages_missing_grant_returns_reconnect_through_workflow(monkeypatch):
    objective = "Show my latest 5 Gmail emails"
    models = iter(
        [
            ScriptedModel(
                responses=[
                    AIMessage(
                        content=json.dumps(
                            {
                                "objective": objective,
                                "steps": [
                                    {"description": objective, "expected_output": "Gmail metadata"}
                                ],
                            }
                        )
                    )
                ]
            ),
            ScriptedModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "gmail_recent_message_metadata",
                                "args": {},
                                "id": "fixture-call",
                                "type": "tool_call",
                            }
                        ],
                    )
                ]
            ),
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        api = GmailApiClient(http_client=http)
        monkeypatch.setattr("app.agent_runtime.GmailApiClient", lambda: api)
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=OAuth(fail=True),
            places_service=None,
            clock=lambda: NOW,
            supervisor_settings_factory=lambda: None,
            specialist_settings_factory=lambda: None,
        )
        result = await service.execute(objective=objective, browser_session_id=SESSION)
        assert result.status == TaskStatus.FAILED
        assert (
            result.authorization_actions and result.authorization_actions[0].integration == "gmail"
        )
        assert result.error and result.error.code == "GOOGLE_AUTHORIZATION_REQUIRED"
        assert not calls


class OAuth:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls = 0

    async def get_access_token(self, *, browser_session_id, required_scope_groups):
        assert browser_session_id == SESSION
        assert tuple(required_scope_groups) == (ScopeGroup.GMAIL,)
        self.calls += 1
        if self.fail:
            raise OAuthOperationError("reauthorization_required")
        return "fixture-token"

    async def invalidate_access_token(self, **kwargs):
        pass


def runtime(*, allowed=True):
    return build_runtime_context(
        task_id="task",
        conversation_id="conversation",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(
            permissions=(GMAIL_READ_PERMISSION,) if allowed else ()
        ),
    )


@pytest.mark.asyncio
async def test_recent_metadata_is_bounded_scoped_and_receipted():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/messages"):
            return httpx.Response(
                200,
                json={
                    "messages": [{"id": f"message{i}", "threadId": f"thread{i}"} for i in range(5)],
                    "nextPageToken": "private-cursor",
                },
            )
        number = request.url.path[-1]
        return httpx.Response(
            200,
            json={
                "id": f"message{number}",
                "threadId": f"thread{number}",
                "labelIds": ["INBOX"],
                "payload": {
                    "headers": [
                        {"name": "From", "value": f"Sender {number} <sender@example.test>"},
                        {"name": "Subject", "value": f"Subject {number}"},
                        {"name": "To", "value": "private-recipient@example.test"},
                    ]
                },
                "snippet": "private body must not be returned",
            },
        )

    oauth = OAuth()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        service = GmailService(
            oauth=oauth, browser_session_id=SESSION, client=GmailApiClient(http_client=http)
        )
        registry = PersonalToolRegistry(
            gmail_tool_specs(
                GmailMCPClient(service), operations=(GmailOperation.RECENT_MESSAGE_METADATA,)
            )
        )
        denied = registry.bind(runtime(allowed=False), lambda: NOW)
        with pytest.raises(RegistryToolError, match="PERMISSION_DENIED"):
            await denied.tools[0].ainvoke({})
        assert not requests

        async def authorize(spec, args):
            return spec.name == "gmail_recent_message_metadata" and args.model_dump() == {}

        budget = ToolCallBudget(1)
        bound = registry.bind(
            runtime(), lambda: NOW, budget=budget, tool_input_authorizer=authorize
        )
        await bound.tools[0].ainvoke({})
        receipt = bound.receipts[0]
        assert receipt.metadata.status == ToolExecutionStatus.SUCCEEDED
        output = GmailRecentMessagesOutput.model_validate_json(receipt.output_json)
        assert [item.message_id for item in output.messages] == [f"message{i}" for i in range(5)]
        assert output.messages[0].sender.text.startswith("Sender 0")
        assert output.messages[0].subject.text == "Subject 0"
        assert output.has_more is True
        assert len(output.evidence) == 6
        assert len(requests) == 6 and oauth.calls == 6
        assert requests[0].url.params["maxResults"] == "5"
        assert all(request.url.params["format"] == "metadata" for request in requests[1:])
        assert "private body" not in receipt.output_json
        assert "private-recipient" not in receipt.output_json
        assert "private-cursor" not in receipt.output_json
        assert "fixture-token" not in json.dumps(output.model_dump(mode="json"))
        with pytest.raises(RegistryToolError, match="CALL_LIMIT"):
            await bound.tools[0].ainvoke({})
        assert len(requests) == 6


@pytest.mark.asyncio
async def test_recent_metadata_fails_closed_on_missing_grant():
    calls: list[httpx.Request] = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"messages": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        service = GmailService(
            oauth=OAuth(fail=True),
            browser_session_id=SESSION,
            client=GmailApiClient(http_client=http),
        )
        registry = PersonalToolRegistry(
            gmail_tool_specs(
                GmailMCPClient(service), operations=(GmailOperation.RECENT_MESSAGE_METADATA,)
            )
        )
        bound = registry.bind(runtime(), lambda: NOW)
        with pytest.raises(RegistryToolError, match="GMAIL_AUTHORIZATION_REQUIRED"):
            await bound.tools[0].ainvoke({})
        assert not calls
        assert bound.receipts[0].output_json is None
