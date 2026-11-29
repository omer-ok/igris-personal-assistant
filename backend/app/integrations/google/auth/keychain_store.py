"""Private, injectable Gmail credential persistence. No plaintext fallback."""

import asyncio
import hashlib
import json
import os
import platform
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

KEYCHAIN_SERVICE = "com.igris.gmail.oauth.v1"
KEYCHAIN_ACCOUNT = "local-profile"
T = TypeVar("T")


class CredentialStorageError(Exception):
    def __init__(self, code: str = "gmail_storage_unavailable") -> None:
        self.code = code
        super().__init__(code)


class SavedGmailCredential(BaseModel):
    """Only refresh credentials and verified ownership; never an access token."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1] = 1
    account: str = Field(min_length=3, max_length=320, repr=False)
    owner: str = Field(pattern=r"^[a-f0-9]{64}$", repr=False)
    refresh_token: SecretStr = Field(min_length=1, max_length=8192, repr=False)
    scopes: frozenset[str] = Field(min_length=1, max_length=16)
    revision: str = Field(default_factory=lambda: secrets.token_hex(16), pattern=r"^[a-f0-9]{32}$")


class GmailCredentialStore(Protocol):
    async def get_credentials(self) -> SavedGmailCredential | None: ...

    async def save_credentials(
        self, credential: SavedGmailCredential, *, expected_revision: str | None
    ) -> None: ...

    async def delete_credentials(self, *, account: str, expected_revision: str) -> None: ...


def session_owner(session: str) -> str:
    return hashlib.sha256(session.encode()).hexdigest()


class MacOSKeychainStore:
    """One active local profile per OAuth client, atomically stored in Keychain.

    The native backend is explicitly selected and checked. An OS advisory lock
    serializes compare-and-write across backend processes. The lock file contains
    no data; all credential/account/binding fields live inside the Keychain item.
    """

    def __init__(self, *, client_id: str, namespace: str = KEYCHAIN_SERVICE) -> None:
        self.service = f"{namespace}.{hashlib.sha256(client_id.encode()).hexdigest()[:24]}"

    def _backend(self):
        try:
            if platform.system() != "Darwin":
                raise CredentialStorageError()
            from keyring.backends.macOS import Keyring

            backend = Keyring()
            if type(backend) is not Keyring or backend.priority <= 0:
                raise CredentialStorageError()
            return backend
        except Exception:  # noqa: BLE001 - native initialization must fail closed
            raise CredentialStorageError() from None

    def _locked(self, operation: Callable) -> T:
        try:
            import fcntl

            directory = Path.home() / "Library" / "Caches" / "Igris"
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = directory / f"{hashlib.sha256(self.service.encode()).hexdigest()}.lock"
            descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                return operation(self._backend())
            finally:
                os.close(descriptor)
        except CredentialStorageError:
            raise
        except Exception:  # noqa: BLE001 - sanitize OS/backend errors
            # Native exceptions can include account identifiers or OS details.
            raise CredentialStorageError() from None

    async def _run(self, operation: Callable) -> T:
        task = asyncio.create_task(asyncio.to_thread(self._locked, operation))
        # Cancellation cannot stop native Keychain I/O. Keep the owning OAuth
        # lock until the worker settles, so disconnect cannot race a late write.
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
            except CredentialStorageError:
                break
        if cancelled:
            task.exception()  # retrieve any worker error without logging it
            raise asyncio.CancelledError
        return task.result()

    def _read(self, backend) -> SavedGmailCredential | None:
        raw = backend.get_password(self.service, KEYCHAIN_ACCOUNT)
        if raw is None:
            return None
        try:
            if len(raw) > 24000:
                raise ValueError
            return SavedGmailCredential.model_validate_json(raw)
        except (ValueError, ValidationError):
            raise CredentialStorageError("gmail_storage_invalid") from None

    async def get_credentials(self) -> SavedGmailCredential | None:
        return await self._run(self._read)

    async def has_credentials(self) -> bool:
        return await self.get_credentials() is not None

    async def save_credentials(
        self, credential: SavedGmailCredential, *, expected_revision: str | None
    ) -> None:
        def save(backend):
            current = self._read(backend)
            if (current.revision if current else None) != expected_revision:
                raise CredentialStorageError("gmail_storage_changed")
            if current and current.owner != credential.owner:
                raise CredentialStorageError("gmail_account_session_mismatch")
            payload = credential.model_dump(mode="json")
            payload["refresh_token"] = credential.refresh_token.get_secret_value()
            backend.set_password(self.service, KEYCHAIN_ACCOUNT, json.dumps(payload))

        await self._run(save)

    async def delete_credentials(self, *, account: str, expected_revision: str) -> None:
        def delete(backend):
            current = self._read(backend)
            if current is None:
                return
            if current.account != account or current.revision != expected_revision:
                raise CredentialStorageError("gmail_storage_changed")
            backend.delete_password(self.service, KEYCHAIN_ACCOUNT)

        await self._run(delete)
