"""Ephemeral authority for reusing an explicitly approved device location.

The browser receives only a random bearer capability. Precise coordinates stay
in this process, are bound to one conversation, and disappear on revocation,
bounded eviction, or backend restart. This is session state, not persistent
memory and not a source of permission for a model.
"""

import secrets
from collections import OrderedDict
from threading import Lock

from app.integrations.google.places.schemas import PlaceCoordinate


class LocationCapabilities:
    """Bounded in-memory store for user-approved device coordinates."""

    def __init__(self, *, max_entries: int = 256) -> None:
        if type(max_entries) is not int or not 1 <= max_entries <= 4096:
            raise ValueError("invalid location capability limit")
        self._max_entries = max_entries
        self._lock = Lock()
        self._entries: OrderedDict[str, tuple[str, tuple[float, float]]] = OrderedDict()

    def issue(
        self,
        conversation_id: str,
        coordinate: PlaceCoordinate,
        *,
        replace_token: str | None = None,
    ) -> str:
        """Create a fresh token and optionally revoke the token it replaces."""

        if not isinstance(conversation_id, str) or not conversation_id:
            raise ValueError("conversation ID is required")
        coordinate = PlaceCoordinate.model_validate(coordinate)
        token = secrets.token_urlsafe(32)
        with self._lock:
            if replace_token is not None:
                existing = self._entries.get(replace_token)
                if existing is not None and existing[0] == conversation_id:
                    del self._entries[replace_token]
            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
            self._entries[token] = (
                conversation_id,
                (coordinate.latitude, coordinate.longitude),
            )
        return token

    def resolve(self, token: str, conversation_id: str) -> PlaceCoordinate | None:
        """Resolve only a token issued for this exact conversation."""

        with self._lock:
            entry = self._entries.get(token)
            if entry is None or entry[0] != conversation_id:
                return None
            self._entries.move_to_end(token)
            latitude, longitude = entry[1]
        return PlaceCoordinate(latitude=latitude, longitude=longitude)

    def revoke(self, token: str, conversation_id: str) -> bool:
        """Delete one capability without revealing whether another conversation owns it."""

        with self._lock:
            entry = self._entries.get(token)
            if entry is None or entry[0] != conversation_id:
                return False
            del self._entries[token]
            return True
