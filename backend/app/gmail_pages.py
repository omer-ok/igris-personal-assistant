"""Bounded, private Gmail pagination bound to the authenticated conversation."""

import time
from collections import OrderedDict
from threading import Lock

from app.integrations.google.gmail.schemas import GmailFetchMessagesInput


class GmailPages:
    def __init__(self, *, ttl_seconds: float, max_entries: int, clock=time.monotonic):
        self._ttl = ttl_seconds
        self._max = max_entries
        self._clock = clock
        self._entries = OrderedDict()
        self._lock = Lock()

    def save(
        self,
        session: str,
        conversation: str,
        request: GmailFetchMessagesInput,
        next_page: str | None,
    ) -> None:
        with self._lock:
            key = (session, conversation)
            self._entries.pop(key, None)
            if next_page:
                while len(self._entries) >= self._max:
                    self._entries.popitem(last=False)
                self._entries[key] = (
                    request.model_copy(update={"page_token": next_page}),
                    self._clock() + self._ttl,
                )

    def get(self, session: str, conversation: str) -> GmailFetchMessagesInput | None:
        with self._lock:
            key = (session, conversation)
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry[1] <= self._clock():
                del self._entries[key]
                return None
            return entry[0].model_copy(deep=True)
