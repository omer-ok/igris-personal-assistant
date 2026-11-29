"""End-to-end selected-place scope and projection with inert local providers."""

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, SystemMessage
from pydantic import Field, SecretStr

from app.agent_runtime import ChatExecutionService
from app.config import Settings
from app.contracts import TaskStatus
from app.integrations.google.places.client import PlacesApiClient
from app.integrations.google.places.service import PlacesService

NOW = datetime(2026, 11, 20, 8, tzinfo=UTC)
PLACE_ID = "ChIJfixture_1"


class ScriptedModel(FakeMessagesListChatModel):
    system_messages: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.system_messages.extend(
            str(message.content) for message in messages if isinstance(message, SystemMessage)
        )
        return super()._generate(messages, *args, **kwargs)


def structured(value: dict[str, Any]) -> AIMessage:
    return AIMessage(content=json.dumps(value))


def tool_call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": "fixture-call", "type": "tool_call"}],
    )


def planner(objective: str) -> ScriptedModel:
    return ScriptedModel(
        responses=[
            structured(
                {
                    "objective": objective,
                    "steps": [{"description": objective, "expected_output": "Place observation"}],
                }
            ),
            tool_call(
                "call_personal_agent",
                {
                    "objective": objective,
                    "instructions": objective,
                    "expected_output": "Place observation",
                },
            ),
            structured({"summary": "The authorized lookup was attempted."}),
        ]
    )


@pytest.mark.asyncio
async def test_places_model_query_is_normalized_to_user_scope_before_provider(monkeypatch):
    objective = "Find coffee shops in Karachi"
    models = iter(
        [
            planner(objective),
            ScriptedModel(
                responses=[
                    tool_call(
                        "search_places",
                        {},
                    ),
                    structured({"summary": "Search complete."}),
                ]
            ),
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    requests = []

    def provider(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "places": [
                    {
                        "id": PLACE_ID,
                        "displayName": {"text": "Fixture"},
                        "location": {"latitude": 24.86, "longitude": 67.0},
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        client = PlacesApiClient(
            api_key=SecretStr("fixture-key-not-a-real-secret"), http_client=http
        )
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=None,
            places_service=PlacesService(client=client),
            clock=lambda: NOW,
            supervisor_settings_factory=lambda: None,
            specialist_settings_factory=lambda: None,
        )
        result = await service.execute(objective=objective, browser_session_id=None)
        assert result.status == TaskStatus.COMPLETED
        assert result.places and result.place_selection_token
        assert requests[0]["textQuery"] == objective
        assert "includedType" not in requests[0]


@pytest.mark.asyncio
async def test_selected_place_follows_accepted_search_through_scope_and_receipt_projection(
    monkeypatch,
):
    requests: list[str] = []

    def provider(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        place = {
            "id": PLACE_ID,
            "displayName": {"text": "Fixture Cafe"},
            "formattedAddress": "Fixture Street",
            "location": {"latitude": 24.86, "longitude": 67.0},
            "regularOpeningHours": {"weekdayDescriptions": ["Monday: 9 AM – 5 PM"]},
        }
        if request.url.path.endswith(":searchText"):
            return httpx.Response(200, json={"places": [place]})
        assert request.url.path.endswith(f"/places/{PLACE_ID}")
        return httpx.Response(200, json=place)

    objective = "Find cafes in Karachi"
    followup = "Show opening hours of this place"
    effective_followup = f"{followup} (selected place ID: {PLACE_ID})"
    models = iter(
        [
            planner(objective),
            ScriptedModel(
                responses=[
                    tool_call("search_places", {}),
                    structured({"summary": "Search complete."}),
                ]
            ),
            planner(effective_followup),
            ScriptedModel(
                responses=[
                    tool_call("get_place_hours", {}),
                    structured({"summary": "Hours found."}),
                ]
            ),
            planner(effective_followup),
            ScriptedModel(responses=[tool_call("get_place_hours", {"place_id": "ChIJother"})]),
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    provider_client = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    try:
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=None,
            places_service=PlacesService(
                client=PlacesApiClient(
                    api_key=SecretStr("fixture-key-not-a-real-secret"), http_client=provider_client
                ),
                clock=lambda: NOW,
            ),
            clock=lambda: NOW,
            supervisor_settings_factory=lambda: None,
            specialist_settings_factory=lambda: None,
        )
        first = await service.execute(objective=objective, browser_session_id=None)
        assert first.status == TaskStatus.COMPLETED
        assert first.places is not None and first.places.search.places[0].place_id == PLACE_ID
        assert first.place_selection_token
        second = await service.execute(
            objective=followup,
            browser_session_id=None,
            conversation_id=first.conversation_id,
            selected_place_id=PLACE_ID,
            place_selection_token=first.place_selection_token,
        )
        assert second.status == TaskStatus.COMPLETED
        assert second.place_hours is not None
        assert (
            "Monday: 9 AM" in second.place_hours.regular_opening_hours.weekday_descriptions[0].text
        )
        assert any(
            tool["tool_name"] == "get_place_hours" and tool["status"] == "succeeded"
            for tool in second.tools
        )
        assert second.evidence
        assert "private_receipts" not in second.model_dump_json()
        denied = await service.execute(
            objective=followup,
            browser_session_id=None,
            conversation_id=first.conversation_id,
            selected_place_id=PLACE_ID,
            place_selection_token=first.place_selection_token,
        )
        assert denied.status == TaskStatus.FAILED
        assert denied.places is None
        assert any(tool["status"] in {"denied", "failed"} for tool in denied.tools)
        # A selected-place tool accepts no model IDs; extra arguments fail before a handler.
        assert requests == ["/v1/places:searchText", f"/v1/places/{PLACE_ID}"]
    finally:
        await provider_client.aclose()


@pytest.mark.asyncio
async def test_nearby_followup_uses_only_coordinates_from_verified_selected_result(monkeypatch):
    calls: list[httpx.Request] = []

    def provider(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        place = {
            "id": PLACE_ID,
            "displayName": {"text": "Masjid Quba"},
            "formattedAddress": "Fixture Street",
            "location": {"latitude": 24.86, "longitude": 67.0},
        }
        if request.url.path.endswith(":searchText"):
            return httpx.Response(200, json={"places": [place]})
        assert request.url.path.endswith(":searchNearby")
        return httpx.Response(200, json={"places": [{**place, "id": "ChIJcafe"}]})

    objective = "Find mosques in Karachi"
    followup = "Show coffee shops near Masjid Quba"
    effective = f"{followup} (selected place ID: {PLACE_ID})"
    nearby_planner = planner(effective)
    nearby_specialist = ScriptedModel(
        responses=[
            tool_call("nearby_places", {}),
            structured({"summary": "Nearby places found."}),
        ]
    )
    models = iter(
        [
            planner(objective),
            ScriptedModel(
                responses=[
                    tool_call("search_places", {}),
                    structured({"summary": "Search complete."}),
                ]
            ),
            nearby_planner,
            nearby_specialist,
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    client = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    try:
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=None,
            places_service=PlacesService(
                client=PlacesApiClient(
                    api_key=SecretStr("fixture-key-not-a-real-secret"), http_client=client
                ),
                clock=lambda: NOW,
            ),
            clock=lambda: NOW,
            supervisor_settings_factory=lambda: None,
            specialist_settings_factory=lambda: None,
        )
        first = await service.execute(objective=objective, browser_session_id=None)
        assert first.status == TaskStatus.COMPLETED
        assert first.place_selection_token is not None
        result = await service.execute(
            objective=followup,
            browser_session_id=None,
            conversation_id=first.conversation_id,
            selected_place_id=PLACE_ID,
            place_selection_token=first.place_selection_token,
            location={"latitude": 3, "longitude": 4},
        )
        assert result.status == TaskStatus.COMPLETED
        assert result.places is not None
        assert result.places.search.places[0].place_id == "ChIJcafe"
        request = json.loads(calls[1].content)
        assert request["locationRestriction"]["circle"]["center"] == {
            "latitude": 24.86,
            "longitude": 67.0,
        }
        assert request["includedTypes"] == ["cafe"]
        assert result.evidence
        assert "server-authorized location" in " ".join(nearby_planner.system_messages)
        assert "call nearby_places with an empty object" in " ".join(
            nearby_specialist.system_messages
        )
        assert "24.86" not in " ".join(nearby_planner.system_messages)
        assert "24.86" not in " ".join(nearby_specialist.system_messages)
    finally:
        await client.aclose()
