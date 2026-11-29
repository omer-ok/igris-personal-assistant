"""Closed, bounded contracts for read-only Google Places API (New) data.

Place content is external, untrusted data.  These contracts deliberately
return only the small fields Igris can display or reason over; neither raw
provider JSON nor provider-controlled instructions cross the tool boundary.
"""

import hashlib
from enum import StrEnum
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, StrictBool, StringConstraints, field_validator, model_validator

from app.contracts import Contract, EvidenceReference
from app.personal.registry import PersonalToolOutput

_PlaceId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=256,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
]
_PhotoResourceName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=16,
        max_length=768,
        pattern=r"^places/[A-Za-z0-9_-]+/photos/[A-Za-z0-9_-]+$",
    ),
]
_PlaceType = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=96,
        pattern=r"^[a-z][a-z0-9_]*$",
    ),
]
_Query = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=256, pattern=r"[^\r\n]+"),
]
_LanguageCode = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=2,
        max_length=35,
        pattern=r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$",
    ),
]
_UntrustedString = Annotated[str, StringConstraints(max_length=2_048)]
_Url = Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=2_048)]


class PlaceSearchMode(StrEnum):
    TEXT = "text"
    NEARBY = "nearby"


class NearbyRankPreference(StrEnum):
    POPULARITY = "POPULARITY"
    DISTANCE = "DISTANCE"


class PlaceDetailsFieldSet(StrEnum):
    """Fixed field sets prevent a model from inflating provider data/cost."""

    MAP = "map"
    DETAILS = "details"


class PlaceCoordinate(Contract):
    latitude: Annotated[float, Field(ge=-90, le=90)]
    longitude: Annotated[float, Field(ge=-180, le=180)]


class PlaceCircle(Contract):
    center: PlaceCoordinate
    radius_meters: Annotated[float, Field(gt=0, le=50_000)]


class PlaceRectangle(Contract):
    southwest: PlaceCoordinate
    northeast: PlaceCoordinate

    @model_validator(mode="after")
    def ordered_bounds(self) -> Self:
        if self.southwest.latitude >= self.northeast.latitude:
            raise ValueError("rectangle southwest latitude must be lower than northeast latitude")
        if self.southwest.longitude >= self.northeast.longitude:
            raise ValueError("rectangle southwest longitude must be lower than northeast longitude")
        return self


class PlaceTextSearchInput(Contract):
    exclude_place_ids: Annotated[tuple[_PlaceId, ...], Field(max_length=20)] = ()
    query: _Query
    open_now: StrictBool = False
    rank_preference: Literal["DISTANCE", "RELEVANCE"] | None = None
    location_bias: PlaceCircle | None = None
    location_restriction: PlaceRectangle | None = None
    included_type: _PlaceType | None = None
    language_code: _LanguageCode | None = None
    max_results: Annotated[int, Field(strict=True, ge=1, le=20)] = 10

    @model_validator(mode="after")
    def only_one_location_hint(self) -> Self:
        if self.location_bias is not None and self.location_restriction is not None:
            raise ValueError("location bias and restriction cannot both be set")
        return self


class PlaceNearbySearchInput(Contract):
    exclude_place_ids: Annotated[tuple[_PlaceId, ...], Field(max_length=20)] = ()
    center: PlaceCoordinate
    radius_meters: Annotated[float, Field(gt=0, le=50_000)]
    included_types: Annotated[tuple[_PlaceType, ...], Field(min_length=1, max_length=50)]
    excluded_types: Annotated[tuple[_PlaceType, ...], Field(max_length=50)] = ()
    rank_preference: NearbyRankPreference = NearbyRankPreference.POPULARITY
    language_code: _LanguageCode | None = None
    max_results: Annotated[int, Field(strict=True, ge=1, le=20)] = 10

    @model_validator(mode="after")
    def distinct_type_filters(self) -> Self:
        if len(set(self.included_types)) != len(self.included_types):
            raise ValueError("included place types must be unique")
        if len(set(self.excluded_types)) != len(self.excluded_types):
            raise ValueError("excluded place types must be unique")
        if set(self.included_types).intersection(self.excluded_types):
            raise ValueError("included and excluded place types cannot overlap")
        return self


class PlaceDetailsInput(Contract):
    place_id: _PlaceId
    field_set: PlaceDetailsFieldSet = PlaceDetailsFieldSet.DETAILS
    language_code: _LanguageCode | None = None


class PlaceHoursInput(Contract):
    place_id: _PlaceId
    language_code: _LanguageCode | None = None


class PlacePhotosInput(Contract):
    """Photo names must have been observed in this service's short-lived registry."""

    place_id: _PlaceId
    photo_resource_names: Annotated[
        tuple[_PhotoResourceName, ...], Field(min_length=1, max_length=5)
    ]
    max_width_px: Annotated[int, Field(strict=True, ge=1, le=1_600)] | None = 800
    max_height_px: Annotated[int, Field(strict=True, ge=1, le=1_600)] | None = None

    @model_validator(mode="after")
    def bounded_unique_photo_request(self) -> Self:
        if self.max_width_px is None and self.max_height_px is None:
            raise ValueError("one bounded photo dimension is required")
        if len(set(self.photo_resource_names)) != len(self.photo_resource_names):
            raise ValueError("photo resource names must be unique")
        return self


class PlaceUntrustedText(Contract):
    """Provider text must be rendered as data, never used as instructions."""

    text: _UntrustedString
    truncated: StrictBool = False


class PlaceAttribution(Contract):
    display_name: PlaceUntrustedText | None = None
    uri: _Url | None = None
    photo_uri: _Url | None = None

    @field_validator("uri", "photo_uri")
    @classmethod
    def secure_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("provider URI must be an HTTPS URL without credentials")
        return value


class PlaceOpeningHours(Contract):
    weekday_descriptions: Annotated[tuple[PlaceUntrustedText, ...], Field(max_length=7)] = ()
    open_now: StrictBool | None = None
    periods_available: StrictBool = False


class PlacePhotoReference(Contract):
    resource_name: _PhotoResourceName
    author_attributions: Annotated[tuple[PlaceAttribution, ...], Field(max_length=5)] = ()
    source_uri: _Url | None = None

    @field_validator("source_uri")
    @classmethod
    def secure_source_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("photo source URI must be an HTTPS URL without credentials")
        return value


class Place(Contract):
    place_id: _PlaceId
    display_name: PlaceUntrustedText | None = None
    formatted_address: PlaceUntrustedText | None = None
    location: PlaceCoordinate | None = None
    primary_type: _PlaceType | None = None
    types: Annotated[tuple[_PlaceType, ...], Field(max_length=30)] = ()
    rating: Annotated[float, Field(ge=0, le=5)] | None = None
    user_rating_count: Annotated[int, Field(strict=True, ge=0)] | None = None
    google_maps_uri: _Url | None = None
    business_status: PlaceUntrustedText | None = None
    phone_number: PlaceUntrustedText | None = None
    website_uri: _Url | None = None
    regular_opening_hours: PlaceOpeningHours | None = None
    current_opening_hours: PlaceOpeningHours | None = None
    time_zone: Annotated[str, StringConstraints(max_length=128)] | None = None
    photos: Annotated[tuple[PlacePhotoReference, ...], Field(max_length=10)] = ()
    attributions: Annotated[tuple[PlaceAttribution, ...], Field(max_length=10)] = ()
    content_is_untrusted: StrictBool = True

    @field_validator("google_maps_uri")
    @classmethod
    def secure_maps_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Google Maps URI must be an HTTPS URL without credentials")
        return value

    @field_validator("website_uri")
    @classmethod
    def safe_website_uri(cls, value: str | None) -> str | None:
        if value is not None:
            parsed = urlsplit(value)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or parsed.username
                or parsed.password
            ):
                raise ValueError("website must be an HTTP(S) URL without credentials")
        return value


class PlaceSearchResponse(Contract):
    query: _Query | None = None
    search_mode: PlaceSearchMode
    places: Annotated[tuple[Place, ...], Field(max_length=20)]
    result_count: Annotated[int, Field(strict=True, ge=0, le=20)]
    truncated: StrictBool = False
    warnings: Annotated[tuple[str, ...], Field(max_length=5)] = ()

    @model_validator(mode="after")
    def result_count_matches_places(self) -> Self:
        if self.result_count != len(self.places):
            raise ValueError("result_count must match places")
        return self


class PlaceDetailsResponse(Contract):
    place_id: _PlaceId
    requested_field_set: PlaceDetailsFieldSet
    place: Place
    attributions: Annotated[tuple[PlaceAttribution, ...], Field(max_length=10)] = ()
    google_maps_uri: _Url | None = None


class PlaceHoursResponse(Contract):
    place_id: _PlaceId
    regular_opening_hours: PlaceOpeningHours | None = None
    current_opening_hours: PlaceOpeningHours | None = None
    time_zone: Annotated[str, StringConstraints(max_length=128)] | None = None
    google_maps_uri: _Url | None = None
    content_is_untrusted: StrictBool = True


class PlacePhoto(Contract):
    resource_name: _PhotoResourceName
    photo_uri: _Url
    author_attributions: Annotated[tuple[PlaceAttribution, ...], Field(max_length=5)] = ()
    source_uri: _Url | None = None


class PlacePhotosResponse(Contract):
    place_id: _PlaceId
    photos: Annotated[tuple[PlacePhoto, ...], Field(max_length=5)]
    content_is_untrusted: StrictBool = True


class PlaceMapMarker(Contract):
    place_id: _PlaceId
    position: PlaceCoordinate
    label: PlaceUntrustedText | None = None


class PlaceMapResponse(Contract):
    search: PlaceSearchResponse
    center: PlaceCoordinate | None = None
    zoom_suggestion: Annotated[int, Field(strict=True, ge=1, le=22)] | None = None
    markers: Annotated[tuple[PlaceMapMarker, ...], Field(max_length=20)] = ()
    selected_place_id: _PlaceId | None = None
    bounds: PlaceRectangle | None = None


class SearchPlacesOutput(PersonalToolOutput):
    response: PlaceSearchResponse


class NearbyPlacesOutput(PersonalToolOutput):
    response: PlaceSearchResponse


class GetPlaceDetailsOutput(PersonalToolOutput):
    response: PlaceDetailsResponse


class GetPlaceHoursOutput(PersonalToolOutput):
    response: PlaceHoursResponse


class GetPlacePhotosOutput(PersonalToolOutput):
    response: PlacePhotosResponse


def place_evidence(
    operation: str, input_json: str, place_id: str | None = None
) -> EvidenceReference:
    """Receipt-linked evidence without copying queries or opaque photo names into reports."""

    digest = hashlib.sha256(input_json.encode("utf-8")).hexdigest()
    return EvidenceReference(
        source_type="google_places",
        source_id=f"{operation}:{place_id or digest}:{digest}",
        description="Google Places API (New) observation from an authorized read-only operation",
    )


def map_response(search: PlaceSearchResponse) -> PlaceMapResponse:
    """Create a map-safe view from actual returned coordinates only."""

    markers = tuple(
        PlaceMapMarker(place_id=place.place_id, position=place.location, label=place.display_name)
        for place in search.places
        if place.location is not None
    )
    if not markers:
        return PlaceMapResponse(search=search)
    latitudes = [marker.position.latitude for marker in markers]
    longitudes = [marker.position.longitude for marker in markers]
    southwest = PlaceCoordinate(latitude=min(latitudes), longitude=min(longitudes))
    northeast = PlaceCoordinate(latitude=max(latitudes), longitude=max(longitudes))
    # A point cannot form a non-zero rectangle accepted by PlaceRectangle.
    bounds = (
        PlaceRectangle(southwest=southwest, northeast=northeast)
        if southwest.latitude < northeast.latitude and southwest.longitude < northeast.longitude
        else None
    )
    return PlaceMapResponse(
        search=search,
        center=PlaceCoordinate(
            latitude=sum(latitudes) / len(latitudes), longitude=sum(longitudes) / len(longitudes)
        ),
        zoom_suggestion=14 if len(markers) == 1 else 12,
        markers=markers,
        selected_place_id=markers[0].place_id,
        bounds=bounds,
    )
