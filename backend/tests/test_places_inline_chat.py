"""Chat Places acceptance through the real workflow/MCP with fake providers."""

import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pydantic import SecretStr
from test_selected_place_workflow import NOW, ScriptedModel, planner, structured, tool_call

from app.agent_runtime import ChatExecutionService, select_capabilities
from app.config import Settings
from app.contracts import TaskStatus
from app.integrations.google.places.client import PlacesApiClient
from app.integrations.google.places.schemas import (
    Place,
    PlaceCoordinate,
    PlaceSearchResponse,
    map_response,
)
from app.integrations.google.places.service import PlacesService
from app.place_selections import PlaceSelections
from app.places_chat import PlaceSearchContext, directions_url, distance_meters


def specialist(name, args=None):
    return ScriptedModel(
        responses=[tool_call(name, args or {}), structured({"summary": "Read finished."})]
    )


def runtime(http):
    return ChatExecutionService(
        settings=Settings(),
        oauth_service=None,
        places_service=PlacesService(
            client=PlacesApiClient(
                api_key=SecretStr("fixture-key-not-a-real-secret"), http_client=http
            )
        ),
        clock=lambda: NOW,
        supervisor_settings_factory=lambda: None,
        specialist_settings_factory=lambda: None,
    )


@pytest.mark.parametrize(
    ("objective", "operation", "kind"),
    [
        ("Find a KFC near me", "search_places", None),
        ("find me a kfc near me", "search_places", None),
        ("Find coffee shops nearby", "nearby_places", "cafe"),
        ("Show restaurants near my current location", "nearby_places", "restaurant"),
        ("Find the nearest pharmacy", "nearby_places", "pharmacy"),
        ("Find petrol stations near me", "nearby_places", "gas_station"),
        ("Find best-rated restaurants around me", "nearby_places", "restaurant"),
        ("Find restaurants open now near me", "search_places", None),
    ],
)
async def test_search_frozen_location(monkeypatch, objective, operation, kind):
    supervisor_model, personal_model = planner(objective), specialist(operation)
    models = iter([supervisor_model, personal_model])
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    observed = []

    def provider(request):
        observed.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "places": [
                    {"id": "far", "location": {"latitude": 1, "longitude": 1}},
                    {"id": "near", "location": {"latitude": 0.001, "longitude": 0}},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        result = await runtime(http).execute(
            objective=objective,
            browser_session_id=None,
            location=PlaceCoordinate(latitude=0, longitude=0),
        )
    assert result.status == TaskStatus.COMPLETED, result.error
    assert result.places and result.place_selection_token and result.evidence
    if operation == "search_places":
        assert any("exactly one plan step" in text for text in supervisor_model.system_messages)
        assert any("argument-free read tool" in text for text in personal_model.system_messages)
    key = "locationRestriction" if kind else "locationBias"
    assert observed[0][key]["circle"]["center"] == {"latitude": 0, "longitude": 0}
    if kind:
        assert observed[0]["includedTypes"] == [kind]
    if "best-rated" in objective:
        assert observed[0]["rankPreference"] == "POPULARITY"
        assert result.places.selected_place_id == "far"
    else:
        assert result.places.selected_place_id == "near"
    if "open now" in objective:
        assert observed[0]["openNow"] is True


@pytest.mark.parametrize("failure", ["preparation_plan", "no_tool_call"])
async def test_bound_places_search_rejects_preparation_and_unexecuted_search(monkeypatch, failure):
    objective = "find me a kfc near me"
    supervisor_model = planner(objective)
    if failure == "preparation_plan":
        supervisor_model.responses[0] = structured(
            {
                "objective": objective,
                "steps": [
                    {"description": "Determine the search inputs", "expected_output": "Inputs"},
                    {"description": objective, "expected_output": "Place observation"},
                ],
            }
        )
    personal_model = ScriptedModel(
        responses=[structured({"summary": "Please provide a location."})]
    )
    models = iter([supervisor_model, personal_model])
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    provider_calls = []

    def provider(request):
        provider_calls.append(request)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        result = await runtime(http).execute(
            objective=objective,
            browser_session_id=None,
            location=PlaceCoordinate(latitude=0, longitude=0),
        )
    assert result.status == TaskStatus.FAILED
    assert result.error.code == (
        "SCOPE_DENIED" if failure == "preparation_plan" else "SPECIALIST_NO_TOOL_OBSERVATION"
    )
    assert not provider_calls and not result.tools and result.places is None
    if failure == "preparation_plan":
        assert not personal_model.system_messages  # rejected before specialist execution


async def test_structured_followups_and_authorized_photos(monkeypatch):
    first, hours, photos = (
        "Find coffee shops nearby",
        "Show opening hours of this place",
        "Show photos of this place",
    )
    models = iter(
        [
            planner(first),
            specialist("nearby_places"),
            planner(f"{hours} (selected place ID: fixture_near)"),
            specialist("get_place_hours"),
            planner(f"{photos} (selected place ID: fixture_near)"),
            specialist("get_place_photos"),
        ]
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    observed = []
    place = {
        "id": "fixture_near",
        "displayName": {"text": "Fixture cafe"},
        "location": {"latitude": 0.001, "longitude": 0},
        "photos": [
            {
                "name": "places/fixture_near/photos/fixture_photo",
                "authorAttributions": [
                    {"displayName": "Fixture author", "uri": "https://example.test/author"}
                ],
            }
        ],
        "currentOpeningHours": {"openNow": True},
    }

    def provider(request):
        observed.append(request.url.path)
        if request.url.path.endswith("/media"):
            return httpx.Response(200, json={"photoUri": "https://example.test/fixture-photo"})
        return httpx.Response(200, json={"places": [place]} if request.method == "POST" else place)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        service = runtime(http)
        found = await service.execute(
            objective=first,
            browser_session_id=None,
            location=PlaceCoordinate(latitude=0, longitude=0),
        )
        assert found.status == TaskStatus.COMPLETED
        args = {
            "browser_session_id": None,
            "conversation_id": found.conversation_id,
            "selected_place_id": "fixture_near",
            "place_selection_token": found.place_selection_token,
        }
        closest = await service.execute(objective="Which one is closest?", **args)
        assert closest.status == TaskStatus.COMPLETED and "111 m" in closest.message
        direction = await service.execute(objective="Show me directions", **args)
        assert parse_qs(urlsplit(direction.directions_url).query)["destination_place_id"] == [
            "fixture_near"
        ]
        assert len(observed) == 1
        opened = await service.execute(objective=hours, **args)
        assert (
            opened.status == TaskStatus.COMPLETED
            and opened.place_hours.current_opening_hours.open_now
        )
        viewed = await service.execute(objective=photos, **args)
        assert viewed.status == TaskStatus.COMPLETED, viewed.error
        assert viewed.place_photos.photos[0].photo_uri == "https://example.test/fixture-photo"
        denied = await service.execute(
            objective=hours, **{**args, "selected_place_id": "unobserved"}
        )
        assert denied.status == TaskStatus.FAILED and denied.error.code == "PLACE_SELECTION_INVALID"
        # Explicit photos refresh metadata rather than reuse a stored photo name.
        assert len(observed) == 4


async def test_explicit_location_overrides_saved_scope(monkeypatch):
    objective = "Find restaurants in Gulshan-e-Iqbal"
    models = iter([planner(objective), specialist("search_places")])
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    observed = []

    def provider(request):
        observed.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"places": [{"id": "fixture_place", "location": {"latitude": 1, "longitude": 1}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        service = runtime(http)
        token = service._locations.issue(
            "conversation-explicit", PlaceCoordinate(latitude=0, longitude=0)
        )
        result = await service.execute(
            objective=objective,
            browser_session_id=None,
            conversation_id="conversation-explicit",
            location_capability_token=token,
        )
        assert result.status == TaskStatus.COMPLETED and result.location_context is None
        assert "locationBias" not in observed[0]
        missing = await service.execute(
            objective="Which one is closest?",
            browser_session_id=None,
            conversation_id=result.conversation_id,
            place_selection_token=result.place_selection_token,
            selected_place_id="fixture_place",
        )
        assert missing.error.code == "PLACE_ORIGIN_UNAVAILABLE"


def test_context_expiry_and_direction_privacy():
    now = [0]
    store = PlaceSelections(clock=lambda: now[0])
    place = Place(place_id="fixture", location=PlaceCoordinate(latitude=0, longitude=1))
    origin = PlaceCoordinate(latitude=0, longitude=0)
    result = map_response(
        PlaceSearchResponse(search_mode="nearby", places=(place,), result_count=1)
    )
    token = store.issue(
        "conversation",
        ("fixture",),
        context=PlaceSearchContext(result, "Find cafes nearby", origin),
    )
    assert store.context(token, "other-conversation") is None
    assert store.context(token, "conversation").query == "Find cafes nearby"
    assert 111000 < distance_meters(origin, place.location) < 112000
    assert "origin" not in parse_qs(urlsplit(directions_url(place)).query)
    now[0] = 301
    assert store.context(token, "conversation") is None


@pytest.mark.parametrize(
    "message",
    ["Hello", "How are you?", "Find emails from university graduation team", "Read my Gmail"],
)
def test_unrelated_requests_do_not_gain_places(message):
    assert not select_capabilities(message).places


@pytest.mark.parametrize(
    ("prompt", "effective", "operation"),
    [
        ("Show more restaurants", "Find restaurants nearby", "nearby_places"),
        ("Find coffee shops near the same location", "Find coffee shops", "nearby_places"),
        ("Show only places open now", "Find restaurants nearby", "search_places"),
    ],
)
async def test_followup_search_keeps_structured_origin(monkeypatch, prompt, effective, operation):
    models = iter([planner(effective), specialist(operation)])
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    observed = []

    def provider(request):
        observed.append(json.loads(request.content))
        return httpx.Response(200, json={"places": [{"id": "old"}, {"id": "new"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        service = runtime(http)
        result = map_response(
            PlaceSearchResponse(
                search_mode="nearby", places=(Place(place_id="old"),), result_count=1
            )
        )
        origin = PlaceCoordinate(latitude=1, longitude=2)
        token = service._place_selections.issue(
            "context-conversation",
            ("old",),
            context=PlaceSearchContext(result, "Find restaurants nearby", origin),
        )
        response = await service.execute(
            objective=prompt,
            browser_session_id=None,
            conversation_id="context-conversation",
            selected_place_id="old",
            place_selection_token=token,
        )
    assert response.status == TaskStatus.COMPLETED, response.error
    key = "locationRestriction" if operation == "nearby_places" else "locationBias"
    assert observed[0][key]["circle"]["center"] == {"latitude": 1, "longitude": 2}
    assert observed[0]["maxResultCount"] == 20
    if prompt.startswith("Show more"):
        assert [p.place_id for p in response.places.search.places] == ["new"]
    if "open now" in prompt:
        assert observed[0]["openNow"] is True


async def test_missing_location_does_not_invoke_a_model_or_provider(monkeypatch):
    def unexpected(*args):
        raise AssertionError("No handler or model may run without location")

    monkeypatch.setattr("app.agent_runtime.create_openai_model", unexpected)
    async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected)) as http:
        response = await runtime(http).execute(
            objective="Find the nearest pharmacy", browser_session_id=None
        )
    assert response.status == TaskStatus.FAILED
    assert response.location_request and response.error.code == "LOCATION_REQUIRED"


def test_forgetting_context_revokes_origin_and_selection():
    store = PlaceSelections()
    result = map_response(
        PlaceSearchResponse(search_mode="text", places=(Place(place_id="fixture"),), result_count=1)
    )
    token = store.issue(
        "conversation",
        ("fixture",),
        context=PlaceSearchContext(result, "Find cafes", PlaceCoordinate(latitude=1, longitude=2)),
    )
    store.revoke_conversation("different")
    assert store.permits(token, "conversation", "fixture")
    store.revoke_conversation("conversation")
    assert store.context(token, "conversation") is None
    assert not store.permits(token, "conversation", "fixture")


def test_website_navigation_accepts_http_but_rejects_credentials_and_script():
    from pydantic import ValidationError

    assert Place(place_id="fixture", website_uri="http://example.test").website_uri
    for value in ["javascript:alert(1)", "https://username:password@example.test"]:
        with pytest.raises(ValidationError):
            Place(place_id="fixture", website_uri=value)


@pytest.mark.parametrize("greeting", ["Hi there", "Hello", "How are you?", "Thanks"])
def test_places_history_does_not_hijack_greetings(greeting):
    from app.agent_runtime import ChatHistoryTurn

    selection = select_capabilities(
        greeting, history=(ChatHistoryTurn(role="user", content="Find restaurants nearby"),)
    )
    assert not selection.places


async def test_more_excludes_seen_results_before_response_budget(monkeypatch):
    from app.integrations.google.places.mcp_client import PlacesMCPClient
    from app.integrations.google.places.schemas import PlaceTextSearchInput

    monkeypatch.setattr(
        "app.integrations.google.places.client._MAX_RESPONSE_SERIALIZED_BYTES", 1000
    )
    seen = tuple(f"old_{i}" for i in range(19))

    def provider(request):
        body = json.loads(request.content)
        assert (
            "exclude_place_ids" not in body
        )  # internal presentation filter, not a Google parameter
        return httpx.Response(200, json={"places": [{"id": value} for value in (*seen, "new")]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        client = PlacesMCPClient(
            PlacesService(
                client=PlacesApiClient(
                    api_key=SecretStr("fixture-key-not-a-real-secret"), http_client=http
                )
            )
        )
        result = await client.search_places(
            PlaceTextSearchInput(query="Find cafes", max_results=20, exclude_place_ids=seen)
        )
    assert [place.place_id for place in result.places] == ["new"]
