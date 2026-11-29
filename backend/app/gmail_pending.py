"""One-time Gmail requests bound to an actual OAuth callback and browser session."""

import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class Pending:
    session: str = field(repr=False)
    request: object = field(repr=False)
    expires: float
    state: str | None = field(default=None, repr=False)
    ready: bool = False


class GmailPending:
    def __init__(self, *, ttl: float, capacity: int, clock=time.monotonic):
        self._ttl, self._capacity, self._clock = ttl, capacity, clock
        self._entries = OrderedDict()
        self._lock = Lock()

    def create(self, session: str, request: object) -> str:
        with self._lock:
            self._expire()
            # One pending navigation per browser session prevents older tabs
            # from resuming against a newly selected account.
            for key, entry in tuple(self._entries.items()):
                if entry.session == session:
                    del self._entries[key]
            while len(self._entries) >= self._capacity:
                self._entries.popitem(last=False)
            key = secrets.token_urlsafe(32)
            self._entries[key] = Pending(session, request, self._clock() + self._ttl)
            return key

    def bind(self, session: str, state: str) -> None:
        with self._lock:
            self._expire()
            for entry in self._entries.values():
                if entry.session == session:
                    entry.state, entry.ready = state, False

    def complete(self, session: str, state: str | None, granted: bool) -> None:
        with self._lock:
            self._expire()
            for key, entry in tuple(self._entries.items()):
                if entry.session == session and entry.state == state:
                    if granted:
                        entry.ready = True
                    else:
                        del self._entries[key]

    def claim(self, session: str, key: str) -> object | None:
        with self._lock:
            self._expire()
            entry = self._entries.get(key)
            if entry is None or entry.session != session or not entry.ready:
                return None
            return self._entries.pop(key).request

    def _expire(self):
        for key, entry in tuple(self._entries.items()):
            if entry.expires <= self._clock():
                del self._entries[key]

    def clear_session(self, session: str) -> None:
        with self._lock:
            for key, entry in tuple(self._entries.items()):
                if entry.session == session:
                    del self._entries[key]
