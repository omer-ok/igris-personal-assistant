"""Photo display authorization, policy and failure isolation; no external services."""

import xml.etree.ElementTree as ET
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from test_places_integration import KEY, NOW, place, stack

from app.integrations.google.places.client import PlacesClientLimits
from app.integrations.google.places.schemas import (
    PlacePhotosInput,
    PlaceTextSearchInput,
    map_response,
)
from app.integrations.google.places.service import PlacesServiceError
from app.place_selections import PlaceSelections
from app.places_chat import PlaceSearchContext


async def test_search_photos_use_one_media_read_with_attribution_and_no_details_or_name_cache():
    requests = []
    value = place()
    value["photos"][0]["googleMapsUri"] = "https://www.google.com/maps/photo/fixture"

    def handler(request):
        requests.append(request)
        assert request.headers["x-goog-api-key"] == KEY
        assert KEY not in str(request.url)
        if request.url.path.endswith("/media"):
            assert request.url.params["maxWidthPx"] == "480"
            return httpx.Response(
                200, json={"photoUri": "https://lh3.googleusercontent.com/fixture"}
            )
        return httpx.Response(200, json={"places": [value]})

    _, service, mcp, http = stack(handler)
    try:
        result = await mcp.search_places(PlaceTextSearchInput(query="coffee"))
        photo = result.places[0].photos[0]
        output = await mcp.get_place_photos(
            PlacePhotosInput(
                place_id=value["id"], photo_resource_names=(photo.resource_name,), max_width_px=480
            )
        )
        assert len(requests) == 2
        assert output.photos[0].source_uri == value["photos"][0]["googleMapsUri"]
        assert output.photos[0].author_attributions[0].display_name.text == "Photo author"
        assert KEY not in output.model_dump_json()
        assert photo.resource_name not in repr(service._photos._entries)
        assert output.photos[0].photo_uri not in repr(service._photos._entries)
        selections = PlaceSelections()
        token = selections.issue(
            "chat", (value["id"],), context=PlaceSearchContext(map_response(result), "coffee", None)
        )
        assert selections.context(token, "chat").result.search.places[0].photos == ()
        assert photo.resource_name not in repr(selections._contexts)
        assert result.places[0].photos  # sanitizing stored context doesn't mutate response
    finally:
        await http.aclose()


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        [],
        "bad",
        [None],
        [{"name": "invalid"}],
        [{"name": "places/ChIJplace_1/photos/fixture", "authorAttributions": "bad"}],
        [{"name": "places/ChIJplace_1/photos/fixture", "googleMapsUri": "javascript:alert(1)"}],
    ],
)
async def test_missing_or_malformed_photo_metadata_does_not_break_search(metadata):
    value = place()
    value["photos"] = metadata
    _, service, _, http = stack(lambda _: httpx.Response(200, json={"places": [value]}))
    try:
        result = await service.search_places(PlaceTextSearchInput(query="coffee"))
        assert result.result_count == 1 and result.places[0].photos == ()
        assert result.places[0].location is not None
    finally:
        await http.aclose()


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (404, "PLACES_NOT_FOUND"),
        (429, "PLACES_RATE_LIMITED"),
        (403, "PLACES_AUTHORIZATION_REQUIRED"),
        (500, "PLACES_UPSTREAM_ERROR"),
        (400, "PLACES_REQUEST_FAILED"),
    ],
)
async def test_photo_failure_does_not_mutate_or_invalidate_search(status, code):
    def handler(request):
        return httpx.Response(
            status if request.url.path.endswith("/media") else 200, json={"places": [place()]}
        )

    _, service, _, http = stack(handler, limits=PlacesClientLimits(max_retries=0))
    try:
        result = await service.search_places(PlaceTextSearchInput(query="coffee"))
        with pytest.raises(PlacesServiceError, match=code):
            await service.get_place_photos(
                PlacePhotosInput(
                    place_id=result.places[0].place_id,
                    photo_resource_names=(result.places[0].photos[0].resource_name,),
                )
            )
        assert result.result_count == 1 and result.places[0].location
    finally:
        await http.aclose()


async def test_photo_timeout_and_expired_names_are_safe_and_do_not_reach_provider_when_expired():
    now = NOW
    media_calls = 0

    def handler(request):
        nonlocal media_calls
        if request.url.path.endswith("/media"):
            media_calls += 1
            raise httpx.ReadTimeout("fixture provider details")
        return httpx.Response(200, json={"places": [place()]})

    _, service, _, http = stack(
        handler, clock=lambda: now, limits=PlacesClientLimits(max_retries=0)
    )
    try:
        result = await service.search_places(PlaceTextSearchInput(query="coffee"))
        request = PlacePhotosInput(
            place_id=result.places[0].place_id,
            photo_resource_names=(result.places[0].photos[0].resource_name,),
        )
        with pytest.raises(PlacesServiceError, match="PLACES_TIMEOUT"):
            await service.get_place_photos(request)
        now += timedelta(minutes=6)
        with pytest.raises(PlacesServiceError, match="PLACES_PHOTO_REFERENCE_EXPIRED"):
            await service.get_place_photos(request)
        assert media_calls == 1
    finally:
        await http.aclose()


async def test_photo_url_cannot_expose_server_credential():
    def handler(request):
        return httpx.Response(
            200,
            json={"photoUri": f"https://example.test/?key={KEY}"}
            if request.url.path.endswith("/media")
            else {"places": [place()]},
        )

    _, service, _, http = stack(handler)
    try:
        result = await service.search_places(PlaceTextSearchInput(query="coffee"))
        with pytest.raises(PlacesServiceError, match="PLACES_MALFORMED_RESPONSE") as exc:
            await service.get_place_photos(
                PlacePhotosInput(
                    place_id=result.places[0].place_id,
                    photo_resource_names=(result.places[0].photos[0].resource_name,),
                )
            )
        assert KEY not in str(exc.value)
    finally:
        await http.aclose()


def test_all_24_marker_assets_are_valid_independent_vectors():
    names = [
        "home",
        "chicken-restaurant",
        "burger-restaurant",
        "pizza-restaurant",
        "coffee-shop",
        "restaurant",
        "pharmacy",
        "hospital",
        "petrol-station",
        "shopping-mall",
        "hotel",
        "bank-atm",
        "university",
        "park",
        "supermarket",
        "cinema",
        "gym",
        "pet-care",
        "library",
        "ev-charging",
        "auto-service",
        "taxi-stand",
        "metro-station",
        "bus-stop",
    ]
    directory = Path(__file__).parents[2] / "frontend/public/markers"
    assert {p.stem for p in directory.glob("*.svg")} == set(names)
    for name in names:
        path = directory / f"{name}.svg"
        root = ET.fromstring(path.read_text())
        assert root.attrib["viewBox"] == "0 0 64 80"
        assert path.stat().st_size < 5000
        for node in root.iter():
            assert node.tag.split("}")[-1] not in {"image", "script", "foreignObject", "text"}
            assert not any(key.lower().startswith("on") or "href" in key for key in node.attrib)
    assert (directory / "README.md").exists()


async def test_photo_display_endpoint_requires_observed_names_and_returns_no_store():
    from app.config import Settings
    from app.main import create_app

    token = "fixture-local-token-for-photo-tests-123456"
    requests = []

    def handler(request):
        requests.append(request.url.path)
        return httpx.Response(
            200,
            json={"photoUri": "https://example.test/photo"}
            if request.url.path.endswith("/media")
            else {"places": [place()]},
        )

    _, service, _, provider = stack(handler)
    app = create_app(Settings(_env_file=None, local_api_token=token), places_service=service)
    try:
        observed = await service.search_places(PlaceTextSearchInput(query="coffee"))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            headers = {"Authorization": f"Bearer {token}"}
            invalid = await http.post(
                "/api/v1/places/photos", headers=headers, json={"place_id": place()["id"]}
            )
            assert invalid.status_code == 400 and len(requests) == 1
            response = await http.post(
                "/api/v1/places/photos",
                headers=headers,
                json={
                    "place_id": place()["id"],
                    "photo_resource_names": [observed.places[0].photos[0].resource_name],
                },
            )
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert KEY not in response.text
    finally:
        await provider.aclose()
