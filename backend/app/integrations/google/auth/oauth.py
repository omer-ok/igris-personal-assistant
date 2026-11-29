"""Google's OAuth 2.0 web-server flow, isolated from agent execution.

Access tokens stay in memory. Production Gmail refresh credentials use an
injected native Keychain store; other integrations retain their memory store.
"""

import asyncio
import base64
import hashlib
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr

from app.config import Settings
from app.integrations.google.auth.keychain_store import (
    CredentialStorageError,
    GmailCredentialStore,
    MacOSKeychainStore,
    SavedGmailCredential,
    session_owner,
)
from app.integrations.google.auth.scopes import (
    KNOWN_SCOPES,
    ScopeGroup,
    fully_granted_groups,
    normalize_scope_groups,
    scopes_for_groups,
)
from app.integrations.google.auth.token_store import InMemoryTokenStore, OAuthCredential, TokenStore
from app.runtime import Clock, system_utc_clock

GOOGLE_AUTHORIZATION_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_REVOCATION_URL = "https://oauth2.googleapis.com/revoke"
DEFAULT_SCOPE_GROUPS = frozenset({ScopeGroup.IDENTITY})
_REFRESH_EARLY_SECONDS = 60
_MAX_ACCESS_TOKEN_LIFETIME_SECONDS = 86_400


class OAuthCallbackStatus(StrEnum):
    CONNECTED = "connected"
    PARTIAL_CONSENT = "partial_consent"
    DENIED = "denied"
    FAILED = "failed"


class OAuthCallbackResult(BaseModel):
    """Safe callback result. It intentionally contains no credential or scope URL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: OAuthCallbackStatus
    requested_scope_groups: tuple[ScopeGroup, ...]
    granted_scope_groups: tuple[ScopeGroup, ...]
    missing_scope_groups: tuple[ScopeGroup, ...]


class DisconnectResult(BaseModel):
    """Safe outcome: clearing local credentials is never contingent on Google I/O."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    credentials_cleared: int
    revocation_attempts: int
    revocation_failures: int


class OAuthOperationError(Exception):
    """An intentionally low-detail error suitable for a sanitized HTTP mapping."""

    def __init__(self, code: str, *, status_code: int = 400) -> None:
        self.code = code
        self.status_code = status_code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class AuthorizationRequest:
    """The only browser-directed value is the Google authorization URL."""

    authorization_url: str


@dataclass(frozen=True, slots=True)
class _AuthorizationState:
    browser_session_id: str
    requested_groups: frozenset[ScopeGroup]
    requested_scopes: frozenset[str]
    code_verifier: str
    expires_at: datetime
    token_generation: int
    gmail_generation: int = 0


class AuthorizationStateStore(Protocol):
    async def create(self, record: _AuthorizationState) -> str: ...

    async def consume(
        self, *, browser_session_id: str, state: str, now: datetime
    ) -> _AuthorizationState | None: ...

    async def clear_session(
        self, browser_session_id: str, *, scope_group: ScopeGroup | None = None
    ) -> None: ...


class InMemoryAuthorizationStateStore:
    """One-time, session-bound authorization states with atomic consumption."""

    def __init__(self) -> None:
        self._states: dict[str, _AuthorizationState] = {}
        self._lock = asyncio.Lock()

    async def create(self, record: _AuthorizationState) -> str:
        # 256 bits of randomness, URL-safe, with retry-on-collision fail-closed
        # behavior.  States are independent so parallel authorizations survive.
        async with self._lock:
            for _ in range(3):
                state = secrets.token_urlsafe(32)
                if state not in self._states:
                    self._states[state] = record
                    return state
        raise OAuthOperationError("authorization_unavailable", status_code=503)

    async def consume(
        self, *, browser_session_id: str, state: str, now: datetime
    ) -> _AuthorizationState | None:
        async with self._lock:
            record = self._states.get(state)
            if record is None:
                return None
            # A state is tied to its HttpOnly browser session cookie.  Do not
            # consume it for a mismatched cookie, which avoids attacker-driven
            # invalidation of a legitimate pending authorization.
            if not secrets.compare_digest(record.browser_session_id, browser_session_id):
                return None
            del self._states[state]
            if record.expires_at <= now:
                # Only disclose expiry after the state and browser session
                # match. Unknown or cross-session states stay indistinguishable.
                raise OAuthOperationError("authorization_state_expired")
            return record

    async def clear_session(
        self, browser_session_id: str, *, scope_group: ScopeGroup | None = None
    ) -> None:
        async with self._lock:
            for state, record in tuple(self._states.items()):
                if secrets.compare_digest(record.browser_session_id, browser_session_id) and (
                    scope_group is None or scope_group in record.requested_groups
                ):
                    del self._states[state]


@dataclass(frozen=True, slots=True, repr=False)
class _TokenResponse:
    access_token: str
    refresh_token: str | None
    granted_scopes: frozenset[str]
    expires_at: datetime


class GoogleOAuthService:
    """Server-side OAuth lifecycle with injectable clock, HTTP, and stores."""

    def __init__(
        self,
        *,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
        state_ttl_seconds: int = 600,
        http_timeout_seconds: float = 10,
        token_store: TokenStore | None = None,
        state_store: AuthorizationStateStore | None = None,
        clock: Clock = system_utc_clock,
        http_client: httpx.AsyncClient | None = None,
        gmail_store: GmailCredentialStore | None = None,
    ) -> None:
        if not client_id.strip() or not client_secret.strip():
            raise ValueError("Google OAuth client configuration is required")
        if state_ttl_seconds < 60:
            raise ValueError("OAuth state lifetime must be at least one minute")
        if http_timeout_seconds <= 0:
            raise ValueError("OAuth HTTP timeout must be positive")
        self._client_id = client_id
        self._client_secret = client_secret
        self._redirect_uri = _validated_redirect_uri(redirect_uri)
        self._state_ttl = timedelta(seconds=state_ttl_seconds)
        self._http_timeout_seconds = http_timeout_seconds
        self._token_store = token_store or InMemoryTokenStore()
        self._state_store = state_store or InMemoryAuthorizationStateStore()
        self._clock = clock
        self._http_client = http_client or httpx.AsyncClient(follow_redirects=False)
        self._owns_http_client = http_client is None
        self._refresh_locks: dict[str, asyncio.Lock] = {}
        self._refresh_locks_guard = asyncio.Lock()
        self._gmail_store = gmail_store
        self._gmail_lock = asyncio.Lock()
        self._gmail_generation = 0
        self._gmail_cached: tuple[str, _TokenResponse] | None = None
        self.gmail_storage_status = "not_initialized" if gmail_store else "memory_only"

    @classmethod
    def from_settings(cls, settings: Settings) -> "GoogleOAuthService":
        if not settings.google_oauth_configured:
            raise ValueError("Google OAuth is not configured")
        assert settings.google_oauth_client_id is not None
        assert settings.google_oauth_client_secret is not None
        return cls(
            client_id=settings.google_oauth_client_id,
            client_secret=settings.google_oauth_client_secret.get_secret_value(),
            redirect_uri=settings.google_oauth_redirect_uri,
            state_ttl_seconds=settings.google_oauth_state_ttl_seconds,
            http_timeout_seconds=settings.google_oauth_http_timeout_seconds,
            gmail_store=MacOSKeychainStore(client_id=settings.google_oauth_client_id),
        )

    async def aclose(self) -> None:
        if self._owns_http_client:
            await self._http_client.aclose()

    @property
    def gmail_persistence_enabled(self) -> bool:
        return self._gmail_store is not None

    async def initialize_gmail(self) -> None:
        """Startup restoration never prevents other integrations from starting."""
        if self._gmail_store is None:
            return
        try:
            await self._persistent_gmail_access(None)
        except OAuthOperationError as exc:
            self.gmail_storage_status = exc.code

    async def _saved_gmail(self) -> SavedGmailCredential | None:
        assert self._gmail_store is not None
        try:
            return await self._gmail_store.get_credentials()
        except CredentialStorageError as exc:
            self._gmail_cached = None
            raise OAuthOperationError(exc.code, status_code=503) from None

    async def _save_gmail(self, saved: SavedGmailCredential, previous: str | None) -> None:
        assert self._gmail_store is not None
        try:
            await self._gmail_store.save_credentials(saved, expected_revision=previous)
        except CredentialStorageError as exc:
            self._gmail_cached = None
            raise OAuthOperationError(exc.code, status_code=503) from None

    async def _delete_gmail(self, saved: SavedGmailCredential) -> None:
        assert self._gmail_store is not None
        self._gmail_cached = None
        try:
            await self._gmail_store.delete_credentials(
                account=saved.account, expected_revision=saved.revision
            )
        except CredentialStorageError as exc:
            raise OAuthOperationError(exc.code, status_code=503) from None

    async def _persistent_gmail_access(self, session: str | None) -> str:
        async with self._gmail_lock:
            saved = await self._saved_gmail()
            if saved is None or (session is not None and saved.owner != session_owner(session)):
                raise OAuthOperationError("reauthorization_required", status_code=401)
            gmail_scopes = scopes_for_groups((ScopeGroup.GMAIL,))
            if not gmail_scopes <= saved.scopes or not saved.scopes <= KNOWN_SCOPES:
                raise OAuthOperationError("reauthorization_required", status_code=401)
            cached = self._gmail_cached
            if (
                cached
                and cached[0] == saved.revision
                and cached[1].expires_at > self._now() + timedelta(seconds=_REFRESH_EARLY_SECONDS)
            ):
                return cached[1].access_token
            try:
                token = await self._refresh_token(
                    saved.refresh_token.get_secret_value(), saved.scopes
                )
            except OAuthOperationError as exc:
                if exc.code == "invalid_grant":
                    await self._delete_gmail(saved)
                    raise OAuthOperationError("reauthorization_required", status_code=401) from None
                raise
            if not gmail_scopes <= token.granted_scopes:
                await self._delete_gmail(saved)
                raise OAuthOperationError("reauthorization_required", status_code=401)
            account = await self._gmail_account(token.access_token)
            if account is None:
                raise OAuthOperationError("oauth_network_failure", status_code=503)
            if account != saved.account:
                self._gmail_cached = None
                raise OAuthOperationError("gmail_identity_mismatch", status_code=401)
            replacement = SavedGmailCredential(
                account=account,
                owner=saved.owner,
                refresh_token=SecretStr(
                    token.refresh_token or saved.refresh_token.get_secret_value()
                ),
                scopes=token.granted_scopes,
            )
            await self._save_gmail(replacement, saved.revision)
            self._gmail_cached = (replacement.revision, token)
            self.gmail_storage_status = "connected"
            return token.access_token

    async def _persist_gmail_callback(
        self, session: str, token: _TokenResponse, generation: int
    ) -> None:
        async with self._gmail_lock:
            if generation != self._gmail_generation:
                raise OAuthOperationError("authorization_no_longer_valid")
            saved = await self._saved_gmail()
            if saved and saved.owner != session_owner(session):
                raise OAuthOperationError("gmail_account_session_mismatch", status_code=409)
            account = await self._gmail_account(token.access_token)
            if account is None:
                raise OAuthOperationError("gmail_identity_unavailable", status_code=503)
            refresh = token.refresh_token
            if (
                not refresh
                and saved
                and saved.account == account
                and token.granted_scopes <= saved.scopes
            ):
                # A matching stored mailbox alone does not prove its old
                # refresh token is still valid. Verify before claiming durable
                # reconnection when Google omitted a replacement.
                try:
                    checked = await self._refresh_token(
                        saved.refresh_token.get_secret_value(), saved.scopes
                    )
                except OAuthOperationError as exc:
                    if exc.code == "invalid_grant":
                        await self._delete_gmail(saved)
                        raise OAuthOperationError(
                            "gmail_refresh_token_missing", status_code=401
                        ) from None
                    raise
                if not token.granted_scopes <= checked.granted_scopes:
                    raise OAuthOperationError("gmail_refresh_token_missing", status_code=401)
                if await self._gmail_account(checked.access_token) != account:
                    raise OAuthOperationError("gmail_identity_unavailable", status_code=503)
                refresh = checked.refresh_token or saved.refresh_token.get_secret_value()
            if not refresh:
                raise OAuthOperationError("gmail_refresh_token_missing", status_code=401)
            replacement = SavedGmailCredential(
                account=account,
                owner=session_owner(session),
                refresh_token=SecretStr(refresh),
                scopes=token.granted_scopes,
            )
            await self._save_gmail(replacement, saved.revision if saved else None)
            self._gmail_cached = (replacement.revision, token)
            self.gmail_storage_status = "connected"

    async def disconnect_gmail(self, *, browser_session_id: str) -> DisconnectResult:
        """Delete only the verified local Gmail profile; leave other products alone."""
        _validate_browser_session_id(browser_session_id)
        if self._gmail_store is None:
            raise OAuthOperationError("gmail_storage_unavailable", status_code=503)
        async with self._gmail_lock:
            saved = await self._saved_gmail()
            if saved and saved.owner != session_owner(browser_session_id):
                raise OAuthOperationError("gmail_account_session_mismatch", status_code=403)
            self._gmail_generation += 1
            self._gmail_cached = None
            await self._state_store.clear_session(browser_session_id, scope_group=ScopeGroup.GMAIL)
            if saved:
                await self._delete_gmail(saved)
            self.gmail_storage_status = "disconnected"
            # Do not revoke the combined Google grant: that could also revoke
            # Calendar/Docs consent. Local Gmail removal is complete here.
            return DisconnectResult(
                credentials_cleared=int(saved is not None),
                revocation_attempts=0,
                revocation_failures=0,
            )

    @staticmethod
    def new_browser_session_id() -> str:
        return secrets.token_urlsafe(32)

    async def begin_authorization(
        self,
        *,
        browser_session_id: str,
        scope_groups: Iterable[ScopeGroup] = DEFAULT_SCOPE_GROUPS,
    ) -> AuthorizationRequest:
        """Create a session-bound state and authorization URL for trusted groups."""

        _validate_browser_session_id(browser_session_id)
        groups = normalize_scope_groups(scope_groups)
        now = self._now()
        verifier = secrets.token_urlsafe(64)
        code_challenge = _pkce_challenge(verifier)
        generation = await self._token_store.session_generation(browser_session_id)
        state = await self._state_store.create(
            _AuthorizationState(
                browser_session_id=browser_session_id,
                requested_groups=groups,
                requested_scopes=scopes_for_groups(groups),
                code_verifier=verifier,
                expires_at=now + self._state_ttl,
                token_generation=generation,
                gmail_generation=self._gmail_generation,
            )
        )
        query = urlencode(
            {
                "client_id": self._client_id,
                "redirect_uri": self._redirect_uri,
                "response_type": "code",
                "scope": " ".join(sorted(scopes_for_groups(groups))),
                "state": state,
                "access_type": "offline",
                "include_granted_scopes": "true",
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
                **(
                    {"prompt": "consent"}
                    if self._gmail_store is not None and ScopeGroup.GMAIL in groups
                    else {}
                ),
            }
        )
        return AuthorizationRequest(authorization_url=f"{GOOGLE_AUTHORIZATION_URL}?{query}")

    async def handle_callback(
        self,
        *,
        browser_session_id: str,
        callback_uri: str,
        state: str | None,
        code: str | None,
        authorization_error: str | None,
    ) -> OAuthCallbackResult:
        """Consume one state, then safely handle consent or exchange its code."""

        _validate_browser_session_id(browser_session_id)
        try:
            validated_callback = _validated_redirect_uri(callback_uri)
        except ValueError:
            raise OAuthOperationError("invalid_callback_origin") from None
        if validated_callback != self._redirect_uri:
            raise OAuthOperationError("invalid_callback_origin")
        if not state or len(state) > 512:
            raise OAuthOperationError("invalid_authorization_state")
        record = await self._state_store.consume(
            browser_session_id=browser_session_id, state=state, now=self._now()
        )
        if record is None:
            raise OAuthOperationError("invalid_authorization_state")

        requested_groups = _sorted_groups(record.requested_groups)
        if authorization_error:
            if authorization_error == "access_denied":
                return OAuthCallbackResult(
                    status=OAuthCallbackStatus.DENIED,
                    requested_scope_groups=requested_groups,
                    granted_scope_groups=(),
                    missing_scope_groups=requested_groups,
                )
            raise OAuthOperationError("authorization_failed")
        if not code or len(code) > 4096:
            raise OAuthOperationError("invalid_authorization_callback")

        token = await self._exchange_code(code=code, code_verifier=record.code_verifier)
        if self._gmail_store is not None and ScopeGroup.GMAIL in record.requested_groups:
            if scopes_for_groups((ScopeGroup.GMAIL,)) <= token.granted_scopes:
                await self._persist_gmail_callback(
                    browser_session_id, token, record.gmail_generation
                )
            granted_groups = fully_granted_groups(token.granted_scopes)
            missing_groups = record.requested_groups - granted_groups
            return OAuthCallbackResult(
                status=OAuthCallbackStatus.CONNECTED
                if not missing_groups
                else OAuthCallbackStatus.PARTIAL_CONSENT,
                requested_scope_groups=requested_groups,
                granted_scope_groups=_sorted_groups(granted_groups),
                missing_scope_groups=_sorted_groups(missing_groups),
            )
        refresh_token = token.refresh_token
        if refresh_token is None and ScopeGroup.GMAIL in record.requested_groups:
            refresh_token = await self._preserved_gmail_refresh_token(browser_session_id, token)
        credential = OAuthCredential(
            credential_id=secrets.token_urlsafe(24),
            browser_session_id=browser_session_id,
            access_token=token.access_token,
            refresh_token=refresh_token,
            granted_scopes=token.granted_scopes,
            expires_at=token.expires_at,
            generation=record.token_generation,
        )
        if not await self._token_store.put(credential, expected_generation=record.token_generation):
            # Disconnect during code exchange invalidates the outstanding state.
            raise OAuthOperationError("authorization_no_longer_valid")

        granted_groups = fully_granted_groups(token.granted_scopes)
        missing_groups = record.requested_groups - granted_groups
        return OAuthCallbackResult(
            status=(
                OAuthCallbackStatus.CONNECTED
                if not missing_groups
                else OAuthCallbackStatus.PARTIAL_CONSENT
            ),
            requested_scope_groups=requested_groups,
            granted_scope_groups=_sorted_groups(granted_groups),
            missing_scope_groups=_sorted_groups(missing_groups),
        )

    async def _preserved_gmail_refresh_token(
        self, session: str, token: _TokenResponse
    ) -> str | None:
        """Reuse only a grant proven to cover this mailbox and actual new scopes."""
        gmail_scopes = scopes_for_groups((ScopeGroup.GMAIL,))
        if not gmail_scopes <= token.granted_scopes:
            return None
        previous = await self._token_store.find_for_scopes(session, token.granted_scopes)
        if previous is None or not previous.refresh_token:
            return None
        try:
            previous_access = await self.get_access_token(
                browser_session_id=session,
                required_scope_groups=fully_granted_groups(token.granted_scopes),
            )
            old_account = await self._gmail_account(previous_access)
            new_account = await self._gmail_account(token.access_token)
            if old_account is None or old_account != new_account:
                return None
            current = await self._token_store.get(previous.credential_id)
            return (
                current.refresh_token
                if current is not None and token.granted_scopes <= current.granted_scopes
                else None
            )
        except OAuthOperationError:
            # Retain the new access grant; a temporary identity-check failure
            # must not combine unverified accounts or discard the old token.
            return None

    async def _gmail_account(self, access_token: str) -> str | None:
        try:
            async with asyncio.timeout(self._http_timeout_seconds):
                async with self._http_client.stream(
                    "GET",
                    "https://gmail.googleapis.com/gmail/v1/users/me/profile",
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Accept": "application/json",
                    },
                    params={"fields": "emailAddress"},
                ) as response:
                    if response.status_code != 200:
                        return None
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        body.extend(chunk)
                        if len(body) > 4096:
                            return None
            import json

            payload = json.loads(body)
            address = payload.get("emailAddress") if isinstance(payload, dict) else None
            if not isinstance(address, str) or not 3 <= len(address) <= 320 or "@" not in address:
                return None
            return address.casefold()
        except (TimeoutError, httpx.HTTPError, ValueError):
            return None

    async def get_access_token(
        self,
        *,
        browser_session_id: str,
        required_scope_groups: Iterable[ScopeGroup],
    ) -> str:
        """Return a credential only to a future trusted server integration.

        The method is intentionally not used by FastAPI responses, agents, or
        LLM prompts. Scope coverage is checked from actual grants first.
        """

        _validate_browser_session_id(browser_session_id)
        required_scopes = scopes_for_groups(required_scope_groups)
        gmail_scopes = scopes_for_groups((ScopeGroup.GMAIL,))
        if self._gmail_store is not None and gmail_scopes <= required_scopes:
            if required_scopes != gmail_scopes:
                # Gmail must never bypass durable ownership checks through a
                # combined in-memory grant belonging to another integration.
                raise OAuthOperationError("reauthorization_required", status_code=401)
            return await self._persistent_gmail_access(browser_session_id)
        credential = await self._token_store.find_for_scopes(browser_session_id, required_scopes)
        if credential is None:
            raise OAuthOperationError("reauthorization_required", status_code=401)
        if credential.expires_at > self._now() + timedelta(seconds=_REFRESH_EARLY_SECONDS):
            return credential.access_token

        lock = await self._refresh_lock(credential.credential_id)
        async with lock:
            current = await self._token_store.get(credential.credential_id)
            if current is None or current.browser_session_id != browser_session_id:
                raise OAuthOperationError("reauthorization_required", status_code=401)
            if current.expires_at > self._now() + timedelta(seconds=_REFRESH_EARLY_SECONDS):
                return current.access_token
            if not current.refresh_token:
                await self._token_store.remove(current.credential_id)
                raise OAuthOperationError("reauthorization_required", status_code=401)
            try:
                refreshed = await self._refresh_token(current.refresh_token, current.granted_scopes)
            except OAuthOperationError as exc:
                if exc.code == "invalid_grant":
                    await self._token_store.remove(current.credential_id)
                    raise OAuthOperationError("reauthorization_required", status_code=401) from None
                raise
            replacement = OAuthCredential(
                credential_id=current.credential_id,
                browser_session_id=current.browser_session_id,
                access_token=refreshed.access_token,
                refresh_token=refreshed.refresh_token or current.refresh_token,
                granted_scopes=refreshed.granted_scopes,
                expires_at=refreshed.expires_at,
                generation=current.generation,
            )
            if not required_scopes <= replacement.granted_scopes:
                # A refresh response that narrowed scopes must never return an
                # access token for a no-longer-authorized future integration.
                await self._token_store.remove(current.credential_id)
                raise OAuthOperationError("reauthorization_required", status_code=401)
            if not await self._token_store.replace(
                replacement, expected_generation=current.generation
            ):
                raise OAuthOperationError("reauthorization_required", status_code=401)
            return replacement.access_token

    async def invalidate_access_token(
        self,
        *,
        browser_session_id: str,
        required_scope_groups: Iterable[ScopeGroup],
    ) -> None:
        """Drop an in-memory credential after an upstream invalid-token signal.

        This is intentionally a server-only recovery operation. It receives
        named scope groups, never a raw token, and returns no credential data.
        A subsequent integration call must re-authorize rather than repeatedly
        presenting a known-invalid token to Google.
        """

        _validate_browser_session_id(browser_session_id)
        groups = tuple(required_scope_groups)
        if self._gmail_store is not None and groups == (ScopeGroup.GMAIL,):
            async with self._gmail_lock:
                saved = await self._saved_gmail()
                if saved and saved.owner == session_owner(browser_session_id):
                    # A rejected access token is not proof the refresh grant
                    # was revoked. The next preflight attempts a refresh.
                    self._gmail_cached = None
            return
        credential = await self._token_store.find_for_scopes(
            browser_session_id, scopes_for_groups(groups)
        )
        if credential is not None:
            await self._token_store.remove(credential.credential_id)

    async def disconnect(self, *, browser_session_id: str) -> DisconnectResult:
        """Invalidate local credentials first, then make best-effort revocations."""

        _validate_browser_session_id(browser_session_id)
        persistent_cleared = 0
        if self._gmail_store is not None:
            result = await self.disconnect_gmail(browser_session_id=browser_session_id)
            persistent_cleared = result.credentials_cleared
        credentials = await self._token_store.clear_session(browser_session_id)
        await self._state_store.clear_session(browser_session_id)
        tokens = {credential.refresh_token or credential.access_token for credential in credentials}
        failures = 0
        for token in tokens:
            try:
                await self._revoke_token(token)
            except OAuthOperationError:
                # The local deletion is already complete and is the security
                # property promised to a disconnecting user.
                failures += 1
        return DisconnectResult(
            credentials_cleared=len(credentials) + persistent_cleared,
            revocation_attempts=len(tokens),
            revocation_failures=failures,
        )

    async def _refresh_lock(self, credential_id: str) -> asyncio.Lock:
        async with self._refresh_locks_guard:
            return self._refresh_locks.setdefault(credential_id, asyncio.Lock())

    async def _exchange_code(self, *, code: str, code_verifier: str) -> _TokenResponse:
        status, payload = await self._post_form(
            GOOGLE_TOKEN_URL,
            {
                "code": code,
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "redirect_uri": self._redirect_uri,
                "grant_type": "authorization_code",
                "code_verifier": code_verifier,
            },
        )
        if status >= 400:
            raise OAuthOperationError(_oauth_error_code(payload, fallback="token_exchange_failed"))
        return self._parse_token_response(payload, fallback_scopes=None)

    async def _refresh_token(
        self, refresh_token: str, existing_scopes: frozenset[str]
    ) -> _TokenResponse:
        status, payload = await self._post_form(
            GOOGLE_TOKEN_URL,
            {
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
        )
        if status >= 400:
            raise OAuthOperationError(_oauth_error_code(payload, fallback="token_refresh_failed"))
        # OAuth refresh responses may omit scope. In that case preserve the
        # previously recorded, actually granted scope set—not the request.
        return self._parse_token_response(payload, fallback_scopes=existing_scopes)

    async def _revoke_token(self, token: str) -> None:
        status, _ = await self._post_form(
            GOOGLE_REVOCATION_URL, {"token": token}, require_json=False
        )
        if status >= 400:
            raise OAuthOperationError("revocation_failed", status_code=503)

    async def _post_form(
        self, url: str, form: dict[str, str], *, require_json: bool = True
    ) -> tuple[int, dict[str, Any]]:
        try:
            async with asyncio.timeout(self._http_timeout_seconds):
                response = await self._http_client.post(
                    url,
                    data=form,
                    headers={"Accept": "application/json"},
                )
        except TimeoutError as exc:
            raise OAuthOperationError("oauth_network_timeout", status_code=503) from exc
        except httpx.HTTPError as exc:
            raise OAuthOperationError("oauth_network_failure", status_code=503) from exc
        if not require_json:
            return response.status_code, {}
        try:
            payload = response.json()
        except ValueError as exc:
            raise OAuthOperationError("oauth_protocol_failure", status_code=503) from exc
        if not isinstance(payload, dict):
            raise OAuthOperationError("oauth_protocol_failure", status_code=503)
        return response.status_code, payload

    def _parse_token_response(
        self, payload: dict[str, Any], *, fallback_scopes: frozenset[str] | None
    ) -> _TokenResponse:
        access_token = payload.get("access_token")
        refresh_token = payload.get("refresh_token")
        token_type = payload.get("token_type")
        expires_in = payload.get("expires_in")
        scope_text = payload.get("scope")
        if (
            not isinstance(access_token, str)
            or not access_token
            or len(access_token) > 8192
            or token_type != "Bearer"
            or isinstance(expires_in, bool)
            or not isinstance(expires_in, int)
            or not 0 < expires_in <= _MAX_ACCESS_TOKEN_LIFETIME_SECONDS
        ):
            raise OAuthOperationError("oauth_protocol_failure", status_code=503)
        if refresh_token is not None and (
            not isinstance(refresh_token, str) or not refresh_token or len(refresh_token) > 8192
        ):
            raise OAuthOperationError("oauth_protocol_failure", status_code=503)
        if scope_text is None:
            if fallback_scopes is None:
                # Never infer callback grants from requested scopes.
                raise OAuthOperationError("scope_not_confirmed")
            granted_scopes = fallback_scopes
        elif not isinstance(scope_text, str) or not scope_text.strip():
            raise OAuthOperationError("oauth_protocol_failure", status_code=503)
        else:
            granted_scopes = frozenset(scope_text.split())
            if not granted_scopes <= KNOWN_SCOPES:
                raise OAuthOperationError("unexpected_granted_scope")
        return _TokenResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            granted_scopes=granted_scopes,
            expires_at=self._now() + timedelta(seconds=expires_in),
        )

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("OAuth clock must return a timezone-aware datetime")
        return now.astimezone(UTC)


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _validated_redirect_uri(value: str) -> str:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("OAuth redirect URI is invalid") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path != "/api/v1/integrations/google/callback"
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("OAuth redirect URI is invalid")
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("non-local OAuth callbacks must use HTTPS")
    # urlsplit normalizes the hostname separately. Preserve only a canonical,
    # query-free URI so the callback comparison cannot be weakened by syntax.
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None else f"{host}:{port}"
    return f"{parsed.scheme}://{netloc}{parsed.path}"


def _validate_browser_session_id(browser_session_id: str) -> None:
    if not isinstance(browser_session_id, str) or not 32 <= len(browser_session_id) <= 256:
        raise OAuthOperationError("invalid_browser_session")


def _oauth_error_code(payload: dict[str, Any], *, fallback: str) -> str:
    # OAuth servers may include descriptions, URIs, or nested information. Do
    # not propagate any of that untrusted content into logs or HTTP responses.
    value = payload.get("error")
    if value == "invalid_grant":
        return "invalid_grant"
    if isinstance(value, str) and value in {"invalid_client", "unauthorized_client"}:
        return "oauth_client_configuration_error"
    return fallback


def _sorted_groups(groups: Iterable[ScopeGroup]) -> tuple[ScopeGroup, ...]:
    return tuple(sorted(groups, key=str))
