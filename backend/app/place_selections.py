"""Ephemeral capabilities for selecting places from an accepted search.

These random bearer capabilities are never model inputs or persisted.  An ID
is usable only with the capability returned for the accepted search that
observed it, and only in that conversation, until its short expiry.
"""

import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from threading import Lock

from app.integrations.google.places.schemas import PlaceCoordinate
from app.places_chat import PlaceSearchContext


class PlaceSelections:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = Lock()
        self._entries: OrderedDict[
            str, tuple[str, frozenset[str], dict[str, tuple[float, float]], dict[str, str], float]
        ] = OrderedDict()
        self._contexts: dict[str, PlaceSearchContext] = {}

    def issue(
        self,
        conversation_id: str,
        place_ids: tuple[str, ...],
        coordinates: Mapping[str, PlaceCoordinate] | None = None,
        names: Mapping[str, str] | None = None,
        context: PlaceSearchContext | None = None,
    ) -> str | None:
        if not place_ids:
            return None
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            self._expire(now)
            while len(self._entries) >= 256:
                removed, _ = self._entries.popitem(last=False)
                self._contexts.pop(removed, None)
            places = frozenset(place_ids)
            observed = {
                place_id: (coordinate.latitude, coordinate.longitude)
                for place_id, coordinate in (coordinates or {}).items()
                if place_id in places
            }
            labels = {
                place_id: name for place_id, name in (names or {}).items() if place_id in places
            }
            self._entries[token] = (conversation_id, places, observed, labels, now + 300)
            if context is not None:
                # Follow-ups retain place identity, never reusable Google photo names.
                result = context.result.model_copy(deep=True)
                result = result.model_copy(
                    update={
                        "search": result.search.model_copy(
                            update={
                                "places": tuple(
                                    place.model_copy(update={"photos": ()})
                                    for place in result.search.places
                                )
                            }
                        )
                    }
                )
                self._contexts[token] = PlaceSearchContext(
                    result,
                    context.query,
                    context.origin,
                    context.origin_source,
                    context.seen_place_ids,
                )
        return token

    def context(self, token: str, conversation_id: str) -> PlaceSearchContext | None:
        with self._lock:
            self._expire(self._clock())
            entry = self._entries.get(token)
            if entry is None or entry[0] != conversation_id:
                return None
            context = self._contexts.get(token)
            if context is None:
                return None
            return PlaceSearchContext(
                context.result.model_copy(deep=True),
                context.query,
                context.origin.model_copy(deep=True) if context.origin else None,
                context.origin_source,
                context.seen_place_ids,
            )

    def revoke_conversation(self, conversation_id: str) -> None:
        """Called only after a matching location capability has been revoked."""
        with self._lock:
            for token, entry in tuple(self._entries.items()):
                if entry[0] == conversation_id:
                    del self._entries[token]
                    self._contexts.pop(token, None)

    def permits(self, token: str, conversation_id: str, place_id: str) -> bool:
        now = self._clock()
        with self._lock:
            self._expire(now)
            entry = self._entries.get(token)
            return entry is not None and entry[0] == conversation_id and place_id in entry[1]

    def coordinate(self, token: str, conversation_id: str, place_id: str) -> PlaceCoordinate | None:
        """Resolve only an observed, unexpired coordinate from the same conversation."""
        now = self._clock()
        with self._lock:
            self._expire(now)
            entry = self._entries.get(token)
            if entry is None or entry[0] != conversation_id or place_id not in entry[1]:
                return None
            coordinate = entry[2].get(place_id)
            if coordinate is None:
                return None
            return PlaceCoordinate(latitude=coordinate[0], longitude=coordinate[1])

    def matches_anchor(self, token: str, conversation_id: str, place_id: str, anchor: str) -> bool:
        """Avoid applying a selected place to a different explicitly named anchor."""
        anchor_words = re.findall(r"[a-z0-9]+", anchor.casefold())
        if anchor_words in (["this", "place"], ["that", "place"], ["the", "selected", "place"]):
            return self.permits(token, conversation_id, place_id)
        with self._lock:
            self._expire(self._clock())
            entry = self._entries.get(token)
            if entry is None or entry[0] != conversation_id or place_id not in entry[1]:
                return False
            name_words = re.findall(r"[a-z0-9]+", entry[3].get(place_id, "").casefold())
            return bool(name_words) and anchor_words[: len(name_words)] == name_words

    def _expire(self, now: float) -> None:
        for token, (_, _, _, _, expiry) in tuple(self._entries.items()):
            if expiry <= now:
                del self._entries[token]
                self._contexts.pop(token, None)
