"""Regression coverage for reusable location scope and private Gmail batches."""

import asyncio
import base64
import json
from datetime import UTC, datetime

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from app.agent_runtime import (
    ChatExecutionService,
    ChatHistoryTurn,
    _gmail_fetch_request,
)
from app.config import Settings
from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.gmail.client import GmailApiClient
from app.integrations.google.gmail.mcp_client import GmailMCPClient
from app.integrations.google.gmail.schemas import (
    GmailFetchMessagesInput,
    GmailFetchMessagesOutput,
)
from app.integrations.google.gmail.service import GmailService
from app.integrations.google.places.client import PlacesApiClient
from app.integrations.google.places.schemas import PlaceCoordinate
from app.integrations.google.places.service import PlacesService
from app.location_capabilities import LocationCapabilities
from app.personal.gmail import (
    GMAIL_READ_PERMISSION,
    GmailOperation,
    GmailWorkspaceCapture,
    gmail_tool_specs,
)
from app.personal.registry import PersonalToolRegistry
from app.runtime import TrustedAccessContext, build_runtime_context

NOW = datetime(2026, 11, 25, 7, tzinfo=UTC)
SESSION = "s" * 43


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def structured(value: dict) -> AIMessage:
    return AIMessage(content=json.dumps(value))


def planner(objective: str) -> ScriptedModel:
    return ScriptedModel(
        responses=[
            structured(
                {
                    "objective": objective,
                    "steps": [{"description": objective, "expected_output": "Verified results"}],
                }
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "call_personal_agent",
                        "args": {
                            "objective": objective,
                            "instructions": objective,
                            "expected_output": "Verified results",
                        },
                        "id": "delegate",
                        "type": "tool_call",
                    }
                ],
            ),
            structured({"summary": "The authorized lookup completed."}),
        ]
    )


def specialist(tool_name: str) -> ScriptedModel:
    return ScriptedModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": tool_name, "args": {}, "id": "tool", "type": "tool_call"}],
            ),
            structured({"summary": "Results retrieved."}),
        ]
    )


def test_location_capabilities_are_conversation_bound_revocable_and_bounded():
    store = LocationCapabilities(max_entries=2)
    coordinate = PlaceCoordinate(latitude=24.86, longitude=67.0)
    first = store.issue("conversation-1", coordinate)
    assert "24.86" not in first and "67.0" not in first
    assert store.resolve(first, "other-conversation") is None
    assert store.resolve(first, "conversation-1") == coordinate
    assert store.revoke(first, "other-conversation") is False
    assert store.revoke(first, "conversation-1") is True
    assert store.resolve(first, "conversation-1") is None

    oldest = store.issue("conversation-1", coordinate)
    store.issue("conversation-2", coordinate)
    store.issue("conversation-3", coordinate)
    assert store.resolve(oldest, "conversation-1") is None


@pytest.mark.asyncio
async def test_places_reuses_device_location_and_manual_area_is_one_search_override(monkeypatch):
    requests: list[tuple[str, dict]] = []

    def provider(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        return httpx.Response(
            200,
            json={
                "places": [
                    {
                        "id": f"ChIJresult{len(requests)}",
                        "displayName": {"text": "Fixture Place"},
                        "formattedAddress": "Fixture Street",
                        "location": {"latitude": 24.861, "longitude": 67.001},
                    }
                ]
            },
        )

    first_objective = "Find coffee shops near me"
    second_objective = "Burger O Clock"
    manual_objective = "Find Burger O Clock"
    manual_effective = f"{manual_objective} near Lahore"
    stale_manual_objective = "Find pharmacies"
    stale_manual_effective = f"{stale_manual_objective} near Islamabad"
    models = iter(
        [
            planner(first_objective),
            specialist("nearby_places"),
            planner(second_objective),
            specialist("search_places"),
            planner(manual_effective),
            specialist("search_places"),
            planner(stale_manual_effective),
            specialist("search_places"),
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    locations = LocationCapabilities()
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=None,
            places_service=PlacesService(
                client=PlacesApiClient(
                    api_key=SecretStr("fixture-key-not-a-real-secret"),
                    http_client=http,
                ),
                clock=lambda: NOW,
            ),
            clock=lambda: NOW,
            supervisor_settings_factory=lambda: None,
            specialist_settings_factory=lambda: None,
            location_capabilities=locations,
        )
        first = await service.execute(
            objective=first_objective,
            browser_session_id=None,
            location=PlaceCoordinate(latitude=24.86, longitude=67.0),
        )
        assert first.location_capability_token
        assert first.location_context and first.location_context.reused is False
        assert first.location_context.radius_meters == 5_000
        assert requests[0][0].endswith(":searchNearby")
        assert requests[0][1]["locationRestriction"]["circle"]["radius"] == 5_000
        assert requests[0][1]["rankPreference"] == "DISTANCE"

        history = (
            ChatHistoryTurn(role="user", content=first_objective),
            ChatHistoryTurn(role="assistant", content="Open the Places workspace."),
        )
        second = await service.execute(
            objective=second_objective,
            browser_session_id=None,
            conversation_id=first.conversation_id,
            history=history,
            location_capability_token=first.location_capability_token,
        )
        assert second.location_capability_token == first.location_capability_token
        assert second.location_context and second.location_context.reused is True
        assert requests[1][0].endswith(":searchText")
        assert requests[1][1]["textQuery"] == second_objective
        assert requests[1][1]["locationBias"]["circle"]["radius"] == 5_000

        manual = await service.execute(
            objective=manual_objective,
            browser_session_id=None,
            conversation_id=first.conversation_id,
            location_hint="Lahore",
            location_capability_token=first.location_capability_token,
        )
        assert manual.location_capability_token == first.location_capability_token
        assert manual.location_context is None
        assert requests[2][1]["textQuery"] == manual_effective
        assert "locationBias" not in requests[2][1]

        assert locations.revoke(first.location_capability_token, first.conversation_id)
        stale_manual = await service.execute(
            objective=stale_manual_objective,
            browser_session_id=None,
            conversation_id=first.conversation_id,
            location_hint="Islamabad",
            location_capability_token=first.location_capability_token,
        )
        assert stale_manual.status.value == "completed"
        assert stale_manual.location_capability_token is None
        assert requests[3][1]["textQuery"] == stale_manual_effective
        assert "locationBias" not in requests[3][1]

        invalid = await service.execute(
            objective="Find pharmacies nearby",
            browser_session_id=None,
            conversation_id=first.conversation_id,
            location_capability_token=first.location_capability_token,
        )
        assert invalid.error and invalid.error.code == "LOCATION_SESSION_INVALID"
        assert len(requests) == 4


class OAuth:
    async def get_access_token(self, *, browser_session_id, required_scope_groups):
        assert browser_session_id == SESSION
        assert tuple(required_scope_groups) == (ScopeGroup.GMAIL,)
        return "fixture-token"

    async def invalidate_access_token(self, **kwargs):
        return None


def gmail_context():
    return build_runtime_context(
        task_id="task",
        conversation_id="conversation",
        clock=lambda: NOW,
        trusted_access=TrustedAccessContext(permissions=(GMAIL_READ_PERMISSION,)),
    )


def test_gmail_natural_filters_are_server_owned_and_bounded():
    request = _gmail_fetch_request(
        "Find my last 20 job emails from Nazi Omer since 2026-11-01",
        gmail_context(),
    )
    assert request.max_results == 20
    assert request.query is not None
    assert 'from:"Nazi Omer"' in request.query
    assert "recruiter" in request.query
    assert "after:2026/11/01" in request.query
    assert _gmail_fetch_request("Check my email", gmail_context()).max_results == 10
    assert _gmail_fetch_request("Check my email", gmail_context()).query is None
    named_sender = _gmail_fetch_request(
        "Find an email from a recipient named Nazi Omer from my Gmail",
        gmail_context(),
    )
    assert named_sender.query == 'from:"Nazi Omer"'
    named_recipient = _gmail_fetch_request(
        "Find emails sent to Nazi Omer from my Gmail",
        gmail_context(),
    )
    assert named_recipient.query == 'to:"Nazi Omer"'
    categories = _gmail_fetch_request(
        "Find unread newsletter emails with attachments from yesterday",
        gmail_context(),
    )
    assert categories.query is not None
    assert "is:unread" in categories.query
    assert "has:attachment" in categories.query
    assert "newsletter" in categories.query
    assert "after:2026/11/24" in categories.query
    assert "before:2026/11/25" in categories.query


@pytest.mark.asyncio
async def test_gmail_batch_fetch_is_concurrent_bounded_and_body_private_from_receipt():
    active = 0
    maximum_active = 0
    two_started = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, maximum_active
        if request.url.path.endswith("/messages"):
            return httpx.Response(
                200,
                json={
                    "messages": [{"id": f"m{index}", "threadId": f"t{index}"} for index in range(3)]
                },
            )
        active += 1
        maximum_active = max(maximum_active, active)
        if active >= 2:
            two_started.set()
        await asyncio.wait_for(two_started.wait(), timeout=1)
        message_id = request.url.path.rsplit("/", 1)[-1]
        index = message_id.removeprefix("m")
        payload = base64.urlsafe_b64encode(f"private body {index}".encode()).decode().rstrip("=")
        active -= 1
        return httpx.Response(
            200,
            json={
                "id": message_id,
                "threadId": f"t{index}",
                "labelIds": ["INBOX", "UNREAD"],
                "snippet": f"Preview {index}",
                "payload": {
                    "mimeType": "text/plain",
                    "headers": [
                        {"name": "From", "value": f"Sender {index}"},
                        {"name": "Subject", "value": f"Subject {index}"},
                    ],
                    "body": {"data": payload},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        capture = GmailWorkspaceCapture()
        specs = gmail_tool_specs(
            GmailMCPClient(
                GmailService(
                    oauth=OAuth(),
                    browser_session_id=SESSION,
                    client=GmailApiClient(http_client=http),
                )
            ),
            operations=(GmailOperation.FETCH_MESSAGES,),
            fetch_request=GmailFetchMessagesInput(max_results=3),
            workspace_capture=capture,
        )
        registry = PersonalToolRegistry(specs, max_calls=1)

        async def authorize(_, __):
            return True

        bound = registry.bind(gmail_context(), lambda: NOW, tool_input_authorizer=authorize)
        await bound.tools[0].ainvoke({})
        receipt = bound.receipts[0]
        assert receipt.output_json is not None
        assert "private body" not in receipt.output_json
        output = GmailFetchMessagesOutput.model_validate_json(receipt.output_json)
        captured = capture.resolve(output.capture_sha256)
        assert captured is not None
        assert [item.body_text.text for item in captured if item.body_text] == [
            "private body 0",
            "private body 1",
            "private body 2",
        ]
        assert maximum_active == 2


@pytest.mark.asyncio
async def test_selected_gmail_message_body_stays_private_from_model_visible_output():
    body = base64.urlsafe_b64encode(b"selected private body").decode().rstrip("=")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/messages/selected1")
        return httpx.Response(
            200,
            json={
                "id": "selected1",
                "threadId": "thread1",
                "labelIds": ["INBOX"],
                "snippet": "Bounded preview",
                "payload": {
                    "mimeType": "text/plain",
                    "headers": [{"name": "Subject", "value": "Selected subject"}],
                    "body": {"data": body},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        capture = GmailWorkspaceCapture()
        specs = gmail_tool_specs(
            GmailMCPClient(
                GmailService(
                    oauth=OAuth(),
                    browser_session_id=SESSION,
                    client=GmailApiClient(http_client=http),
                )
            ),
            operations=(GmailOperation.GET_MESSAGE,),
            workspace_capture=capture,
            selected_message_id="selected1",
        )
        registry = PersonalToolRegistry(specs, max_calls=1)

        async def authorize(_, value):
            return value.model_dump() == {"message_id": "selected1"}

        bound = registry.bind(gmail_context(), lambda: NOW, tool_input_authorizer=authorize)
        await bound.tools[0].ainvoke({})
        receipt = bound.receipts[0]
        assert receipt.input_json == '{"message_id":"selected1"}'
        assert receipt.output_json is not None
        assert "selected private body" not in receipt.output_json
        output = GmailFetchMessagesOutput.model_validate_json(receipt.output_json)
        captured = capture.resolve(output.capture_sha256)
        assert captured is not None and captured[0].body_text is not None
        assert captured[0].body_text.text == "selected private body"
