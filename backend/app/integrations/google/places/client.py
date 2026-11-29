"""Async, fixed-host client for the Google Places API (New).

The API key stays in an HTTP header local to this module.  Provider payloads
are reduced to typed observations before they can reach MCP, agent tools, logs,
or frontend endpoints.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import Field, SecretStr, ValidationError

from app.contracts import Contract
from app.integrations.google.places.schemas import (
    Place,
    PlaceAttribution,
    PlaceCircle,
    PlaceCoordinate,
    PlaceDetailsFieldSet,
    PlaceDetailsInput,
    PlaceDetailsResponse,
    PlaceHoursInput,
    PlaceHoursResponse,
    PlaceNearbySearchInput,
    PlaceOpeningHours,
    PlacePhotoReference,
    PlaceSearchMode,
    PlaceSearchResponse,
    PlaceTextSearchInput,
    PlaceUntrustedText,
)

PLACES_API_ORIGIN = "https://places.googleapis.com/v1"
SEARCH_FIELD_MASK = (
    "places.id,places.displayName,places.formattedAddress,places.location,places.primaryType,"
    "places.types,places.rating,places.userRatingCount,places.googleMapsUri,"
    "places.businessStatus,places.photos,places.attributions"
)
DETAILS_FIELD_MASK = (
    "id,displayName,formattedAddress,location,primaryType,types,rating,userRatingCount,"
    "googleMapsUri,businessStatus,regularOpeningHours,currentOpeningHours,timeZone,photos,attributions,nationalPhoneNumber,websiteUri"
)
MAP_DETAILS_FIELD_MASK = (
    "id,displayName,formattedAddress,location,primaryType,rating,userRatingCount,"
    "googleMapsUri,photos,attributions"
)
HOURS_FIELD_MASK = "id,displayName,regularOpeningHours,currentOpeningHours,timeZone,googleMapsUri"
_MAX_TEXT_CHARS = 1_024
_MAX_ADDRESS_CHARS = 1_024
_MAX_RESPONSE_SERIALIZED_BYTES = 56_000
Sleep = Callable[[float], Awaitable[None]]


class PlacesClientLimits(Contract):
    request_timeout_seconds: float = Field(default=10, gt=0, le=60)
    max_response_bytes: int = Field(default=524_288, strict=True, ge=4_096, le=2_000_000)
    max_concurrency: int = Field(default=2, strict=True, ge=1, le=10)
    max_retries: int = Field(default=2, strict=True, ge=0, le=3)
    retry_base_seconds: float = Field(default=1, gt=0, le=10)
    retry_max_seconds: float = Field(default=8, gt=0, le=60)


class PlacesApiError(Exception):
    """Closed error codes only; no upstream text or credential leaks."""

    def __init__(
        self, code: str, *, retryable: bool = False, provider_status: int | None = None
    ) -> None:
        self.code = code
        self.retryable = retryable
        self.provider_status = provider_status
        super().__init__(code)


class PlacesHttpLogRedactionFilter(logging.Filter):
    """Redact fixed Places URLs too: resource IDs can be personal location data."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 2:
            return True
        target = args[1]
        try:
            parsed = urlsplit(str(target))
        except ValueError:
            return True
        if parsed.scheme == "https" and parsed.netloc == "places.googleapis.com":
            record.args = (*args[:1], f"{PLACES_API_ORIGIN}/[redacted]", *args[2:])
        return True


class PlacesApiClient:
    """Read-only Places API (New) client with fixed methods, paths and masks."""

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        limits: PlacesClientLimits | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if not callable(sleep):
            raise TypeError("sleep must be an async callable")
        self._api_key = api_key
        self.limits = limits or PlacesClientLimits()
        self._client = http_client or httpx.AsyncClient(follow_redirects=False)
        self._owns_client = http_client is None
        self._sleep = sleep
        self._semaphore = asyncio.Semaphore(self.limits.max_concurrency)
        logger = logging.getLogger("httpx")
        if not any(isinstance(item, PlacesHttpLogRedactionFilter) for item in logger.filters):
            logger.addFilter(PlacesHttpLogRedactionFilter())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def search_text(self, request: PlaceTextSearchInput) -> PlaceSearchResponse:
        body: dict[str, object] = {
            "textQuery": request.query,
            "maxResultCount": request.max_results,
        }
        if request.open_now:
            body["openNow"] = True
        if request.rank_preference is not None:
            body["rankPreference"] = request.rank_preference
        if request.location_bias is not None:
            body["locationBias"] = _circle(request.location_bias)
        if request.location_restriction is not None:
            body["locationRestriction"] = _rectangle(request.location_restriction)
        if request.included_type is not None:
            body["includedType"] = request.included_type
        if request.language_code is not None:
            body["languageCode"] = request.language_code
        payload = await self._request_json(
            "POST", "/places:searchText", body=body, field_mask=SEARCH_FIELD_MASK
        )
        return self._search_response(
            payload,
            mode=PlaceSearchMode.TEXT,
            query=request.query,
            limit=request.max_results,
            exclude_place_ids=request.exclude_place_ids,
        )

    async def search_nearby(self, request: PlaceNearbySearchInput) -> PlaceSearchResponse:
        body: dict[str, object] = {
            "locationRestriction": {
                "circle": _circle(
                    PlaceCircle(center=request.center, radius_meters=request.radius_meters)
                )["circle"]
            },
            "includedTypes": list(request.included_types),
            "excludedTypes": list(request.excluded_types),
            "rankPreference": request.rank_preference.value,
            "maxResultCount": request.max_results,
        }
        if request.language_code is not None:
            body["languageCode"] = request.language_code
        payload = await self._request_json(
            "POST", "/places:searchNearby", body=body, field_mask=SEARCH_FIELD_MASK
        )
        return self._search_response(
            payload,
            mode=PlaceSearchMode.NEARBY,
            query=None,
            limit=request.max_results,
            exclude_place_ids=request.exclude_place_ids,
        )

    async def get_details(self, request: PlaceDetailsInput) -> PlaceDetailsResponse:
        field_mask = (
            DETAILS_FIELD_MASK
            if request.field_set == PlaceDetailsFieldSet.DETAILS
            else MAP_DETAILS_FIELD_MASK
        )
        params = {"languageCode": request.language_code} if request.language_code else None
        payload = await self._request_json(
            "GET", f"/places/{request.place_id}", params=params, field_mask=field_mask
        )
        place = _parse_place(payload)
        if place.place_id != request.place_id:
            raise PlacesApiError("PLACES_MALFORMED_RESPONSE")
        return PlaceDetailsResponse(
            place_id=request.place_id,
            requested_field_set=request.field_set,
            place=place,
            attributions=place.attributions,
            google_maps_uri=place.google_maps_uri,
        )

    async def get_hours(self, request: PlaceHoursInput) -> PlaceHoursResponse:
        params = {"languageCode": request.language_code} if request.language_code else None
        payload = await self._request_json(
            "GET", f"/places/{request.place_id}", params=params, field_mask=HOURS_FIELD_MASK
        )
        place = _parse_place(payload)
        if place.place_id != request.place_id:
            raise PlacesApiError("PLACES_MALFORMED_RESPONSE")
        return PlaceHoursResponse(
            place_id=place.place_id,
            regular_opening_hours=place.regular_opening_hours,
            current_opening_hours=place.current_opening_hours,
            time_zone=place.time_zone,
            google_maps_uri=place.google_maps_uri,
        )

    async def get_photo_uri(
        self, *, resource_name: str, max_width_px: int | None, max_height_px: int | None
    ) -> str:
        params: dict[str, object] = {"skipHttpRedirect": "true"}
        if max_width_px is not None:
            params["maxWidthPx"] = max_width_px
        if max_height_px is not None:
            params["maxHeightPx"] = max_height_px
        payload = await self._request_json("GET", f"/{resource_name}/media", params=params)
        uri = payload.get("photoUri")
        if not isinstance(uri, str) or (
            self._api_key
            and self._api_key.get_secret_value()
            and self._api_key.get_secret_value() in uri
        ):
            raise PlacesApiError("PLACES_MALFORMED_RESPONSE")
        try:
            # Validate as a safe transport URI without retaining raw response extras.
            return str(PlaceAttribution(photo_uri=uri).photo_uri)
        except ValidationError:
            raise PlacesApiError("PLACES_MALFORMED_RESPONSE") from None

    async def get_photo_references(self, place_id: str) -> tuple[PlacePhotoReference, ...]:
        """Refresh only photo metadata for an explicit later photo request."""
        payload = await self._request_json(
            "GET", f"/places/{place_id}", field_mask="id,photos,googleMapsUri"
        )
        if payload.get("id") != place_id:
            raise PlacesApiError("PLACES_MALFORMED_RESPONSE")
        return _photos(payload.get("photos"), payload.get("googleMapsUri"))

    def _search_response(
        self,
        payload: dict[str, Any],
        *,
        mode: PlaceSearchMode,
        query: str | None,
        limit: int,
        exclude_place_ids: tuple[str, ...] = (),
    ) -> PlaceSearchResponse:
        raw_places = payload.get("places", [])
        if not isinstance(raw_places, list) or len(raw_places) > limit:
            raise PlacesApiError("PLACES_MALFORMED_RESPONSE")
        places = tuple(
            place
            for item in raw_places
            if (place := _parse_place(item)).place_id not in exclude_place_ids
        )
        # Preserve real results that fit within the tool/receipt budget. Google
        # photo attribution can make an otherwise modest result page exceed it.
        # Report the omitted tail explicitly instead of failing the whole search.
        for count in range(len(places), -1, -1):
            if places and count == 0:
                break
            truncated = count < len(places)
            response = PlaceSearchResponse(
                query=query,
                search_mode=mode,
                places=places[:count],
                result_count=count,
                truncated=truncated,
                warnings=("Additional places were omitted to fit the response limit.",)
                if truncated
                else (),
            )
            if len(response.model_dump_json().encode("utf-8")) <= _MAX_RESPONSE_SERIALIZED_BYTES:
                return response
        raise PlacesApiError("PLACES_RESPONSE_TOO_LARGE")

    async def _request_json(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        body: dict[str, object] | None = None,
        params: dict[str, object] | None = None,
        field_mask: str | None = None,
    ) -> dict[str, Any]:
        api_key = self._api_key.get_secret_value() if self._api_key is not None else ""
        if len(api_key.strip()) < 16:
            raise PlacesApiError("PLACES_NOT_CONFIGURED")
        if not path.startswith("/") or "?" in path or "#" in path:
            raise PlacesApiError("PLACES_MALFORMED_REQUEST")
        if field_mask is not None and ("*" in field_mask or not field_mask.strip()):
            raise PlacesApiError("PLACES_MALFORMED_REQUEST")
        for attempt in range(self.limits.max_retries + 1):
            try:
                status, payload, headers = await self._request_once(
                    api_key, method, path, body, params, field_mask
                )
            except PlacesApiError as exc:
                if not exc.retryable or attempt >= self.limits.max_retries:
                    raise
                await self._sleep(self._backoff_seconds(attempt, None))
                continue
            if 200 <= status < 300:
                if not isinstance(payload, dict):
                    raise PlacesApiError("PLACES_MALFORMED_RESPONSE")
                return payload
            retryable = status in {429, 500, 502, 503, 504}
            if retryable and attempt < self.limits.max_retries:
                await self._sleep(self._backoff_seconds(attempt, headers.get("retry-after")))
                continue
            if status in {401, 403}:
                raise PlacesApiError("PLACES_AUTHORIZATION_REQUIRED", provider_status=status)
            if status == 404:
                raise PlacesApiError("PLACES_NOT_FOUND", provider_status=status)
            if status == 429:
                raise PlacesApiError("PLACES_RATE_LIMITED", provider_status=status)
            if retryable:
                raise PlacesApiError("PLACES_UPSTREAM_ERROR", provider_status=status)
            raise PlacesApiError("PLACES_REQUEST_FAILED", provider_status=status)
        raise PlacesApiError("PLACES_UPSTREAM_ERROR")

    async def _request_once(
        self,
        api_key: str,
        method: Literal["GET", "POST"],
        path: str,
        body: dict[str, object] | None,
        params: dict[str, object] | None,
        field_mask: str | None,
    ) -> tuple[int, object, dict[str, str]]:
        try:
            async with self._semaphore:
                async with asyncio.timeout(self.limits.request_timeout_seconds):
                    headers = {"X-Goog-Api-Key": api_key, "Accept": "application/json"}
                    if field_mask is not None:
                        headers["X-Goog-FieldMask"] = field_mask
                    if method == "POST":
                        headers["Content-Type"] = "application/json"
                    async with self._client.stream(
                        method,
                        f"{PLACES_API_ORIGIN}{path}",
                        params=params,
                        json=body,
                        headers=headers,
                    ) as response:
                        length = response.headers.get("content-length")
                        if length is not None:
                            try:
                                if int(length) > self.limits.max_response_bytes:
                                    raise PlacesApiError("PLACES_RESPONSE_TOO_LARGE")
                            except ValueError:
                                raise PlacesApiError("PLACES_MALFORMED_RESPONSE") from None
                        chunks: list[bytes] = []
                        size = 0
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > self.limits.max_response_bytes:
                                raise PlacesApiError("PLACES_RESPONSE_TOO_LARGE")
                            chunks.append(chunk)
                        try:
                            payload: object = json.loads(b"".join(chunks))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            raise PlacesApiError("PLACES_MALFORMED_RESPONSE") from None
                        return response.status_code, payload, dict(response.headers)
        except asyncio.CancelledError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            raise PlacesApiError("PLACES_TIMEOUT", retryable=True) from None
        except httpx.HTTPError:
            raise PlacesApiError("PLACES_NETWORK_ERROR", retryable=True) from None

    def _backoff_seconds(self, attempt: int, retry_after: str | None) -> float:
        if retry_after is not None:
            try:
                seconds = float(retry_after)
                if 0 <= seconds <= self.limits.retry_max_seconds:
                    return seconds
            except ValueError:
                pass
        return min(self.limits.retry_base_seconds * (2**attempt), self.limits.retry_max_seconds)


def _circle(circle: PlaceCircle) -> dict[str, object]:
    return {
        "circle": {
            "center": {"latitude": circle.center.latitude, "longitude": circle.center.longitude},
            "radius": circle.radius_meters,
        }
    }


def _rectangle(rectangle) -> dict[str, object]:
    return {
        "rectangle": {
            "low": {
                "latitude": rectangle.southwest.latitude,
                "longitude": rectangle.southwest.longitude,
            },
            "high": {
                "latitude": rectangle.northeast.latitude,
                "longitude": rectangle.northeast.longitude,
            },
        }
    }


def _parse_place(raw: object) -> Place:
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
        raise PlacesApiError("PLACES_MALFORMED_RESPONSE")
    try:
        maps_uri = raw.get("googleMapsUri")
        place = Place(
            place_id=raw["id"],
            display_name=_text(raw.get("displayName"), _MAX_TEXT_CHARS),
            formatted_address=_text(raw.get("formattedAddress"), _MAX_ADDRESS_CHARS),
            location=_coordinate(raw.get("location")),
            primary_type=_optional_type(raw.get("primaryType")),
            types=_types(raw.get("types")),
            rating=_optional_rating(raw.get("rating")),
            user_rating_count=_optional_count(raw.get("userRatingCount")),
            google_maps_uri=maps_uri if isinstance(maps_uri, str) else None,
            business_status=_text(raw.get("businessStatus"), _MAX_TEXT_CHARS),
            phone_number=_text(raw.get("nationalPhoneNumber"), 100),
            website_uri=raw.get("websiteUri") if isinstance(raw.get("websiteUri"), str) else None,
            regular_opening_hours=_hours(raw.get("regularOpeningHours")),
            current_opening_hours=_hours(raw.get("currentOpeningHours")),
            time_zone=raw.get("timeZone") if isinstance(raw.get("timeZone"), str) else None,
            photos=_photos(raw.get("photos"), maps_uri if isinstance(maps_uri, str) else None),
            attributions=_attributions(raw.get("attributions")),
        )
    except (TypeError, ValueError, ValidationError):
        raise PlacesApiError("PLACES_MALFORMED_RESPONSE") from None
    return place


def _text(raw: object, limit: int) -> PlaceUntrustedText | None:
    if raw is None:
        return None
    value = raw.get("text") if isinstance(raw, dict) else raw
    if not isinstance(value, str):
        raise TypeError("invalid text")
    return PlaceUntrustedText(text=value[:limit], truncated=len(value) > limit)


def _coordinate(raw: object) -> PlaceCoordinate | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError("invalid coordinate")
    return PlaceCoordinate(latitude=raw["latitude"], longitude=raw["longitude"])


def _optional_type(raw: object) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError("invalid place type")
    return raw


def _types(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or len(raw) > 30 or not all(isinstance(item, str) for item in raw):
        raise ValueError("invalid place types")
    return tuple(raw)


def _optional_rating(raw: object) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError("invalid rating")
    return float(raw)


def _optional_count(raw: object) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError("invalid rating count")
    return raw


def _hours(raw: object) -> PlaceOpeningHours | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError("invalid opening hours")
    descriptions = raw.get("weekdayDescriptions", [])
    if (
        not isinstance(descriptions, list)
        or len(descriptions) > 7
        or not all(isinstance(item, str) for item in descriptions)
    ):
        raise ValueError("invalid weekday descriptions")
    open_now = raw.get("openNow")
    if open_now is not None and not isinstance(open_now, bool):
        raise ValueError("invalid open now")
    return PlaceOpeningHours(
        weekday_descriptions=tuple(
            PlaceUntrustedText(text=item[:_MAX_TEXT_CHARS], truncated=len(item) > _MAX_TEXT_CHARS)
            for item in descriptions
        ),
        open_now=open_now,
        periods_available=isinstance(raw.get("periods"), list),
    )


def _attributions(raw: object) -> tuple[PlaceAttribution, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or len(raw) > 10:
        raise ValueError("invalid attributions")
    output: list[PlaceAttribution] = []
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("invalid attribution")
        output.append(
            PlaceAttribution(
                display_name=_text(item.get("displayName"), _MAX_TEXT_CHARS),
                uri=item.get("uri") if isinstance(item.get("uri"), str) else None,
                photo_uri=item.get("photoUri") if isinstance(item.get("photoUri"), str) else None,
            )
        )
    return tuple(output)


def _photos(raw: object, source_uri: str | None) -> tuple[PlacePhotoReference, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        return ()
    output: list[PlacePhotoReference] = []
    for item in raw[:10]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        try:
            photo = PlacePhotoReference(
                resource_name=item["name"],
                author_attributions=_attributions(item.get("authorAttributions")),
                source_uri=item.get("googleMapsUri") or source_uri,
            )
        except (ValueError, TypeError):
            # Never display a photo with malformed attribution. Optional photo
            # metadata must not discard valid search results or map coordinates.
            continue
        output.append(photo)
    return tuple(output)
