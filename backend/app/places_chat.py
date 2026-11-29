"""Pure presentation and intent helpers; no provider access or credential state."""

import math
import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlencode

from app.integrations.google.places.schemas import Place, PlaceCoordinate, PlaceMapResponse


@dataclass(frozen=True)
class PlaceSearchContext:
    result: PlaceMapResponse
    query: str
    origin: PlaceCoordinate | None = None
    origin_source: Literal["device", "selected_place"] = "device"
    seen_place_ids: tuple[str, ...] = ()


def distance_meters(origin: PlaceCoordinate, destination: PlaceCoordinate) -> float:
    lat1, lat2 = math.radians(origin.latitude), math.radians(destination.latitude)
    dlat = lat2 - lat1
    dlon = math.radians(destination.longitude - origin.longitude)
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6_371_008.8 * 2 * math.asin(math.sqrt(min(1, max(0, value))))


def directions_url(place: Place) -> str:
    # Do not put the user's precise origin in an external URL. Google Maps
    # obtains its own origin when the user chooses to navigate.
    destination = (
        f"{place.location.latitude},{place.location.longitude}"
        if place.location
        else place.formatted_address.text
        if place.formatted_address
        else place.display_name.text
        if place.display_name
        else place.place_id
    )
    return "https://www.google.com/maps/dir/?" + urlencode(
        {
            "api": "1",
            "destination": destination,
            "destination_place_id": place.place_id,
        }
    )


def explicit_locality(message: str) -> str | None:
    match = re.search(r"\b(?:in|near|around|close to)\s+([^?!\n]{2,160})", message, re.IGNORECASE)
    if not match:
        return None
    value = match.group(1).strip(" .,;")
    if re.match(
        r"(?:me|here|my\b|where i am|(?:the )?same\b|this\b|that\b|(?:the )?selected\b)",
        value,
        re.IGNORECASE,
    ):
        return None
    return value


def followup_kind(message: str) -> str | None:
    text = message.casefold()
    if re.search(r"\b(directions?|route|driving|walking|travel time)\b", text):
        return "directions"
    if re.search(r"\b(which|what)\b.*\b(closest|nearest)\b", text):
        return "closest"
    if re.search(r"\b(review|reviews)\b", text) and not re.search(r"\b(photo|photos)\b", text):
        return "reviews"
    if re.search(r"\b(photo|photos)\b", text):
        return "photos"
    if re.search(
        r"\b(?:other|another)\s+branch|\bshow (?:me )?more\b|\b(?:the )?same (?:location|area)\b|\bonly.*open now\b",
        text,
    ):
        return "search"
    if re.search(r"\b(hours|open|opening)\b", text):
        return "hours"
    if re.search(r"\b(details?|phone|website)\b", text):
        return "details"
    return None


def order_results(
    result: PlaceMapResponse, origin: PlaceCoordinate | None, query: str
) -> PlaceMapResponse:
    # Preserve provider popularity/relevance ordering. Distances are explicitly
    # straight-line measurements among returned results, not routing estimates.
    if origin is None or re.search(
        r"\b(best|rated|rating|popular|popularity|relevance)\b", query, re.IGNORECASE
    ):
        return result
    places = tuple(
        sorted(
            result.search.places,
            key=lambda p: distance_meters(origin, p.location) if p.location else math.inf,
        )
    )
    positions = {p.place_id: i for i, p in enumerate(places)}
    return result.model_copy(
        update={
            "search": result.search.model_copy(update={"places": places}),
            "markers": tuple(sorted(result.markers, key=lambda m: positions[m.place_id])),
            "selected_place_id": places[0].place_id if places else None,
        }
    )
