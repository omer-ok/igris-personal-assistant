"""Injectable, memory-only OAuth credential storage.

Credentials are deliberately private runtime values rather than Pydantic
models or API responses.  This store is erased on process restart and is
designed to be replaced by a future secure store without changing OAuth or
Google-service callers.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol


@dataclass(frozen=True, slots=True)
class OAuthCredential:
    """A private credential which never has a token-bearing representation."""

    credential_id: str
    browser_session_id: str
    granted_scopes: frozenset[str]
    expires_at: datetime
    generation: int
    access_token: str = field(repr=False)
    refresh_token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.expires_at.tzinfo is None or self.expires_at.utcoffset() is None:
            raise ValueError("credential expiry must be timezone-aware")
        object.__setattr__(self, "expires_at", self.expires_at.astimezone(UTC))


class TokenStore(Protocol):
    """Private storage protocol; raw credentials must not cross HTTP/LLM APIs."""

    async def session_generation(self, browser_session_id: str) -> int: ...

    async def put(self, credential: OAuthCredential, *, expected_generation: int) -> bool: ...

    async def replace(self, credential: OAuthCredential, *, expected_generation: int) -> bool: ...

    async def get(self, credential_id: str) -> OAuthCredential | None: ...

    async def find_for_scopes(
        self, browser_session_id: str, required_scopes: frozenset[str]
    ) -> OAuthCredential | None: ...

    async def remove(self, credential_id: str) -> OAuthCredential | None: ...

    async def clear_session(self, browser_session_id: str) -> tuple[OAuthCredential, ...]: ...


class InMemoryTokenStore:
    """Concurrency-safe, non-persistent credentials for one backend process."""

    def __init__(self) -> None:
        self._credentials: dict[str, OAuthCredential] = {}
        self._generations: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def session_generation(self, browser_session_id: str) -> int:
        async with self._lock:
            return self._generations.get(browser_session_id, 0)

    async def put(self, credential: OAuthCredential, *, expected_generation: int) -> bool:
        async with self._lock:
            if self._generations.get(credential.browser_session_id, 0) != expected_generation:
                return False
            # Credential ids come from the server, not a caller.  A collision
            # must fail closed rather than replace another concurrent callback.
            if credential.credential_id in self._credentials:
                return False
            self._credentials[credential.credential_id] = credential
            return True

    async def replace(self, credential: OAuthCredential, *, expected_generation: int) -> bool:
        async with self._lock:
            existing = self._credentials.get(credential.credential_id)
            if (
                existing is None
                or existing.browser_session_id != credential.browser_session_id
                or self._generations.get(credential.browser_session_id, 0) != expected_generation
            ):
                return False
            self._credentials[credential.credential_id] = credential
            return True

    async def get(self, credential_id: str) -> OAuthCredential | None:
        async with self._lock:
            return self._credentials.get(credential_id)

    async def find_for_scopes(
        self, browser_session_id: str, required_scopes: frozenset[str]
    ) -> OAuthCredential | None:
        async with self._lock:
            candidates = [
                credential
                for credential in self._credentials.values()
                if credential.browser_session_id == browser_session_id
                and required_scopes <= credential.granted_scopes
            ]
            if not candidates:
                return None
            # Prefer the credential with the longest useful lifetime.  The id
            # makes ties deterministic without inspecting tokens.
            return max(candidates, key=lambda item: (item.expires_at, item.credential_id))

    async def remove(self, credential_id: str) -> OAuthCredential | None:
        async with self._lock:
            return self._credentials.pop(credential_id, None)

    async def clear_session(self, browser_session_id: str) -> tuple[OAuthCredential, ...]:
        async with self._lock:
            self._generations[browser_session_id] = self._generations.get(browser_session_id, 0) + 1
            removed = tuple(
                credential
                for credential_id, credential in tuple(self._credentials.items())
                if credential.browser_session_id == browser_session_id
                and self._credentials.pop(credential_id, None) is not None
            )
            return removed
