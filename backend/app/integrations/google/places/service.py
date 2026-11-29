"""Trusted server service for read-only Places operations.

Unlike Gmail and Calendar, Places uses a restricted server API key rather than
OAuth. The key and raw client remain private to this service.  The tiny
in-memory photo registry is an authorization freshness guard: it keeps digests
and attribution metadata, never reusable photo names, media URLs or images.
"""

import asyncio
import hashlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from threading import Lock

from app.integrations.google.places.client import PlacesApiClient, PlacesApiError
from app.integrations.google.places.schemas import (
    PlaceAttribution,
    PlaceDetailsInput,
    PlaceDetailsResponse,
    PlaceHoursInput,
    PlaceHoursResponse,
    PlaceNearbySearchInput,
    PlacePhoto,
    PlacePhotoReference,
    PlacePhotosInput,
    PlacePhotosResponse,
    PlaceSearchResponse,
    PlaceTextSearchInput,
)
from app.runtime import system_utc_clock

Clock = Callable[[], datetime]


class PlacesServiceError(Exception):
    """Closed error which can safely cross the local MCP boundary."""

    def __init__(self, code: str, *, provider_status: int | None = None) -> None:
        self.code = code
        self.provider_status = provider_status
        super().__init__(code)


class _PhotoReferenceRegistry:
    """Short-lived evidence that a photo name came from a current API response."""

    def __init__(self, *, clock: Clock, ttl: timedelta = timedelta(minutes=5)) -> None:
        self._clock = clock
        self._ttl = ttl
        self._entries: dict[
            bytes, tuple[str, tuple[PlaceAttribution, ...], str | None, datetime]
        ] = {}
        self._lock = Lock()

    def register(self, response: PlaceSearchResponse | PlaceDetailsResponse) -> None:
        places = response.places if isinstance(response, PlaceSearchResponse) else (response.place,)
        now = self._now()
        expires = now + self._ttl
        with self._lock:
            self._remove_expired(now)
            for place in places:
                for photo in place.photos:
                    # Keep a one-way authorization digest, never a reusable photo name/URI.
                    digest = hashlib.sha256(photo.resource_name.encode()).digest()
                    self._entries[digest] = (
                        place.place_id,
                        photo.author_attributions,
                        photo.source_uri,
                        expires,
                    )
            while len(self._entries) > 4096:
                del self._entries[next(iter(self._entries))]

    def resolve(self, *, place_id: str, names: tuple[str, ...]) -> tuple[PlacePhotoReference, ...]:
        now = self._now()
        with self._lock:
            self._remove_expired(now)
            references: list[PlacePhotoReference] = []
            for name in names:
                entry = self._entries.get(hashlib.sha256(name.encode()).digest())
                if entry is None or entry[0] != place_id:
                    raise PlacesServiceError("PLACES_PHOTO_REFERENCE_EXPIRED")
                references.append(
                    PlacePhotoReference(
                        resource_name=name, author_attributions=entry[1], source_uri=entry[2]
                    )
                )
            return tuple(references)

    def _now(self) -> datetime:
        current = self._clock()
        if current.tzinfo is None or current.utcoffset() is None:
            raise PlacesServiceError("PLACES_CLOCK_ERROR")
        return current.astimezone(UTC)

    def _remove_expired(self, now: datetime) -> None:
        for name, (_, _, _, expires) in tuple(self._entries.items()):
            if expires <= now:
                del self._entries[name]


class PlacesService:
    """Server-owned read service with no mutation endpoint and no raw outputs."""

    def __init__(self, *, client: PlacesApiClient, clock: Clock = system_utc_clock) -> None:
        if not isinstance(client, PlacesApiClient) or not callable(clock):
            raise TypeError("Places service requires a trusted client and clock")
        self._client = client
        self._photos = _PhotoReferenceRegistry(clock=clock)

    async def search_places(self, request: PlaceTextSearchInput) -> PlaceSearchResponse:
        try:
            response = await self._client.search_text(request)
            self._photos.register(response)
            return response
        except PlacesServiceError:
            raise
        except PlacesApiError as exc:
            raise PlacesServiceError(exc.code, provider_status=exc.provider_status) from None

    async def nearby_places(self, request: PlaceNearbySearchInput) -> PlaceSearchResponse:
        try:
            response = await self._client.search_nearby(request)
            self._photos.register(response)
            return response
        except PlacesServiceError:
            raise
        except PlacesApiError as exc:
            raise PlacesServiceError(exc.code, provider_status=exc.provider_status) from None

    async def get_place_details(self, request: PlaceDetailsInput) -> PlaceDetailsResponse:
        try:
            response = await self._client.get_details(request)
            self._photos.register(response)
            return response
        except PlacesServiceError:
            raise
        except PlacesApiError as exc:
            raise PlacesServiceError(exc.code, provider_status=exc.provider_status) from None

    async def get_place_hours(self, request: PlaceHoursInput) -> PlaceHoursResponse:
        try:
            return await self._client.get_hours(request)
        except PlacesApiError as exc:
            raise PlacesServiceError(exc.code, provider_status=exc.provider_status) from None

    async def get_place_photos(self, request: PlacePhotosInput) -> PlacePhotosResponse:
        try:
            references = (
                self._photos.resolve(place_id=request.place_id, names=request.photo_resource_names)
                if request.photo_resource_names
                else (await self._client.get_photo_references(request.place_id))[:3]
            )
            photo_uris = await asyncio.gather(
                *(
                    self._client.get_photo_uri(
                        resource_name=reference.resource_name,
                        max_width_px=request.max_width_px,
                        max_height_px=request.max_height_px,
                    )
                    for reference in references
                )
            )
            photos = tuple(
                PlacePhoto(
                    resource_name=reference.resource_name,
                    photo_uri=uri,
                    author_attributions=reference.author_attributions,
                    source_uri=reference.source_uri,
                )
                for reference, uri in zip(references, photo_uris, strict=True)
            )
        except PlacesApiError as exc:
            raise PlacesServiceError(exc.code, provider_status=exc.provider_status) from None
        return PlacePhotosResponse(place_id=request.place_id, photos=photos)
