"""Deterministic OAuth lifecycle tests; no Google account or network is used."""

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.config import Settings
from app.integrations.google.auth.oauth import (
    GOOGLE_REVOCATION_URL,
    GoogleOAuthService,
    OAuthCallbackStatus,
    OAuthOperationError,
)
from app.integrations.google.auth.scopes import SCOPE_GROUPS, ScopeGroup
from app.integrations.google.auth.token_store import InMemoryTokenStore
from app.main import GOOGLE_OAUTH_SESSION_COOKIE, OAuthAccessLogRedactionFilter, create_app

FIXED_NOW = datetime(2026, 11, 19, 9, 0, tzinfo=UTC)
CALLBACK_URI = "http://localhost:8000/api/v1/integrations/google/callback"
CLIENT_ID = "test-client-id.apps.googleusercontent.com"
CLIENT_SECRET = "test-client-secret-not-real"
ACCESS_TOKEN = "test-access-token-should-never-cross-http"
REFRESH_TOKEN = "test-refresh-token-should-never-cross-http"


class MutableClock:
    def __init__(self, current: datetime = FIXED_NOW) -> None:
        self.current = current

    def __call__(self) -> datetime:
        return self.current


def scope_text(*groups: ScopeGroup) -> str:
    return " ".join(sorted(scope for group in groups for scope in SCOPE_GROUPS[group]))


def token_payload(
    *,
    access_token: str = ACCESS_TOKEN,
    refresh_token: str | None = REFRESH_TOKEN,
    scopes: str | None = None,
    expires_in: int = 3600,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "access_token": access_token,
        "token_type": "Bearer",
        "expires_in": expires_in,
    }
    if refresh_token is not None:
        payload["refresh_token"] = refresh_token
    if scopes is not None:
        payload["scope"] = scopes
    return payload


def form(request: httpx.Request) -> dict[str, list[str]]:
    return parse_qs(request.content.decode("utf-8"), keep_blank_values=True)


def query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query, keep_blank_values=True)


def make_service(
    handler: Callable[[httpx.Request], httpx.Response] | Callable[[httpx.Request], object],
    *,
    clock: MutableClock | None = None,
    token_store: InMemoryTokenStore | None = None,
) -> tuple[GoogleOAuthService, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return (
        GoogleOAuthService(
            client_id=CLIENT_ID,
            client_secret=CLIENT_SECRET,
            redirect_uri=CALLBACK_URI,
            clock=clock or MutableClock(),
            token_store=token_store,
            http_client=client,
        ),
        client,
    )


async def begin_and_callback(
    service: GoogleOAuthService,
    *,
    session_id: str,
    scope_groups: tuple[ScopeGroup, ...],
    code: str = "valid-authorization-code",
):
    authorization = await service.begin_authorization(
        browser_session_id=session_id, scope_groups=scope_groups
    )
    return await service.handle_callback(
        browser_session_id=session_id,
        callback_uri=CALLBACK_URI,
        state=query(authorization.authorization_url)["state"][0],
        code=code,
        authorization_error=None,
    )


async def test_authorization_url_uses_pkce_secure_distinct_state_and_exact_scopes():
    service, client = make_service(lambda _: httpx.Response(500))
    try:
        session_id = service.new_browser_session_id()
        first = await service.begin_authorization(
            browser_session_id=session_id,
            scope_groups=(
                ScopeGroup.IDENTITY,
                ScopeGroup.CALENDAR_LIST,
                ScopeGroup.CALENDAR_EVENTS,
                ScopeGroup.CALENDAR_FREE_BUSY,
            ),
        )
        second = await service.begin_authorization(
            browser_session_id=session_id,
            scope_groups=(
                ScopeGroup.IDENTITY,
                ScopeGroup.CALENDAR_LIST,
                ScopeGroup.CALENDAR_EVENTS,
                ScopeGroup.CALENDAR_FREE_BUSY,
            ),
        )
        first_query = query(first.authorization_url)
        second_query = query(second.authorization_url)
        assert urlsplit(first.authorization_url).scheme == "https"
        assert first_query["client_id"] == [CLIENT_ID]
        assert first_query["redirect_uri"] == [CALLBACK_URI]
        assert first_query["access_type"] == ["offline"]
        assert first_query["include_granted_scopes"] == ["true"]
        assert first_query["code_challenge_method"] == ["S256"]
        assert len(first_query["state"][0]) >= 43
        assert first_query["state"] != second_query["state"]
        assert CLIENT_SECRET not in first.authorization_url
        assert set(first_query["scope"][0].split()) == set(
            scope_text(
                ScopeGroup.IDENTITY,
                ScopeGroup.CALENDAR_LIST,
                ScopeGroup.CALENDAR_EVENTS,
                ScopeGroup.CALENDAR_FREE_BUSY,
            ).split()
        )
    finally:
        await client.aclose()


async def test_state_is_session_bound_one_time_and_expires():
    clock = MutableClock()
    service, client = make_service(lambda _: httpx.Response(500), clock=clock)
    try:
        session = service.new_browser_session_id()
        authorization = await service.begin_authorization(browser_session_id=session)
        state = query(authorization.authorization_url)["state"][0]
        with pytest.raises(OAuthOperationError, match="invalid_callback_origin"):
            await service.handle_callback(
                browser_session_id=session,
                callback_uri="https://evil.example/api/v1/integrations/google/callback",
                state=state,
                code="code",
                authorization_error=None,
            )
        # Origin rejection must not consume the valid state.
        with pytest.raises(OAuthOperationError, match="invalid_authorization_state"):
            await service.handle_callback(
                browser_session_id=service.new_browser_session_id(),
                callback_uri=CALLBACK_URI,
                state=state,
                code="code",
                authorization_error=None,
            )
        clock.current += timedelta(minutes=11)
        with pytest.raises(OAuthOperationError, match="authorization_state_expired"):
            await service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=state,
                code="code",
                authorization_error=None,
            )
        # The expired state was consumed; it cannot be replayed.
        with pytest.raises(OAuthOperationError, match="invalid_authorization_state"):
            await service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=state,
                code="code",
                authorization_error=None,
            )
    finally:
        await client.aclose()


async def test_successful_callback_tracks_actual_grants_and_never_returns_tokens():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=token_payload(scopes=scope_text(ScopeGroup.IDENTITY)))

    store = InMemoryTokenStore()
    service, client = make_service(handler, token_store=store)
    try:
        session = service.new_browser_session_id()
        result = await begin_and_callback(
            service, session_id=session, scope_groups=(ScopeGroup.IDENTITY,)
        )
        assert result.status == OAuthCallbackStatus.CONNECTED
        assert result.granted_scope_groups == (ScopeGroup.IDENTITY,)
        assert form(requests[0])["grant_type"] == ["authorization_code"]
        assert form(requests[0])["redirect_uri"] == [CALLBACK_URI]
        assert "code_verifier" in form(requests[0])
        assert ACCESS_TOKEN not in result.model_dump_json()
        assert REFRESH_TOKEN not in result.model_dump_json()
        credential = await store.find_for_scopes(
            session, frozenset(SCOPE_GROUPS[ScopeGroup.IDENTITY])
        )
        assert credential is not None
        assert ACCESS_TOKEN not in repr(credential)
        assert REFRESH_TOKEN not in repr(credential)
    finally:
        await client.aclose()


async def test_denial_malformed_callback_and_token_exchange_errors_are_sanitized():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "invalid_grant",
                "error_description": "private token and authorization-code details",
            },
        )

    service, client = make_service(handler)
    try:
        session = service.new_browser_session_id()
        authorization = await service.begin_authorization(browser_session_id=session)
        denied = await service.handle_callback(
            browser_session_id=session,
            callback_uri=CALLBACK_URI,
            state=query(authorization.authorization_url)["state"][0],
            code=None,
            authorization_error="access_denied",
        )
        assert denied.status == OAuthCallbackStatus.DENIED
        assert denied.missing_scope_groups == (ScopeGroup.IDENTITY,)

        malformed = await service.begin_authorization(browser_session_id=session)
        with pytest.raises(OAuthOperationError, match="invalid_authorization_callback"):
            await service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=query(malformed.authorization_url)["state"][0],
                code=None,
                authorization_error=None,
            )

        bad_code = await service.begin_authorization(browser_session_id=session)
        with pytest.raises(OAuthOperationError) as error:
            await service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=query(bad_code.authorization_url)["state"][0],
                code="invalid-code",
                authorization_error=None,
            )
        assert error.value.code == "invalid_grant"
        assert "private" not in str(error.value)
    finally:
        await client.aclose()


async def test_scope_validation_partial_consent_incremental_grants_and_unknown_scopes():
    responses = iter(
        [
            httpx.Response(200, json=token_payload(scopes=scope_text(ScopeGroup.IDENTITY))),
            httpx.Response(
                200,
                json=token_payload(
                    access_token="incremental-access",
                    scopes=scope_text(ScopeGroup.IDENTITY, ScopeGroup.GMAIL),
                ),
            ),
            httpx.Response(
                200,
                json=token_payload(
                    scopes=f"{scope_text(ScopeGroup.IDENTITY)} https://example.invalid/unknown"
                ),
            ),
        ]
    )
    service, client = make_service(lambda _: next(responses))
    try:
        session = service.new_browser_session_id()
        partial = await begin_and_callback(
            service,
            session_id=session,
            scope_groups=(ScopeGroup.IDENTITY, ScopeGroup.GMAIL),
        )
        assert partial.status == OAuthCallbackStatus.PARTIAL_CONSENT
        assert partial.missing_scope_groups == (ScopeGroup.GMAIL,)

        incremental = await begin_and_callback(
            service,
            session_id=session,
            scope_groups=(ScopeGroup.GMAIL,),
            code="incremental-code",
        )
        assert incremental.status == OAuthCallbackStatus.CONNECTED
        assert ScopeGroup.GMAIL in incremental.granted_scope_groups
        assert (
            await service.get_access_token(
                browser_session_id=session, required_scope_groups=(ScopeGroup.GMAIL,)
            )
            == "incremental-access"
        )

        unexpected = await service.begin_authorization(browser_session_id=session)
        with pytest.raises(OAuthOperationError, match="unexpected_granted_scope"):
            await service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=query(unexpected.authorization_url)["state"][0],
                code="unknown-scope-code",
                authorization_error=None,
            )
    finally:
        await client.aclose()


async def test_refresh_is_single_flight_and_preserves_actual_scope_when_response_omits_it():
    clock = MutableClock()
    refresh_started = asyncio.Event()
    release_refresh = asyncio.Event()
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        values = form(request)
        if values["grant_type"] == ["authorization_code"]:
            return httpx.Response(
                200, json=token_payload(scopes=scope_text(ScopeGroup.IDENTITY), expires_in=1)
            )
        refresh_started.set()
        await release_refresh.wait()
        return httpx.Response(
            200,
            json=token_payload(
                access_token="refreshed-access-token",
                refresh_token=None,
                scopes=None,
                expires_in=3600,
            ),
        )

    service, client = make_service(handler, clock=clock)
    try:
        session = service.new_browser_session_id()
        await begin_and_callback(service, session_id=session, scope_groups=(ScopeGroup.IDENTITY,))
        first = asyncio.create_task(
            service.get_access_token(
                browser_session_id=session, required_scope_groups=(ScopeGroup.IDENTITY,)
            )
        )
        await refresh_started.wait()
        second = asyncio.create_task(
            service.get_access_token(
                browser_session_id=session, required_scope_groups=(ScopeGroup.IDENTITY,)
            )
        )
        release_refresh.set()
        assert await asyncio.gather(first, second) == ["refreshed-access-token"] * 2
        assert [form(request)["grant_type"][0] for request in requests].count("refresh_token") == 1
    finally:
        await client.aclose()


async def test_invalid_grant_disconnect_and_restart_require_reauthorization():
    clock = MutableClock()
    revocations: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        values = form(request)
        if request.url == httpx.URL(GOOGLE_REVOCATION_URL):
            revocations.append(request)
            return httpx.Response(200)
        if values["grant_type"] == ["authorization_code"]:
            return httpx.Response(
                200, json=token_payload(scopes=scope_text(ScopeGroup.IDENTITY), expires_in=1)
            )
        return httpx.Response(
            400, json={"error": "invalid_grant", "error_description": REFRESH_TOKEN}
        )

    store = InMemoryTokenStore()
    service, client = make_service(handler, clock=clock, token_store=store)
    try:
        session = service.new_browser_session_id()
        await begin_and_callback(service, session_id=session, scope_groups=(ScopeGroup.IDENTITY,))
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await service.get_access_token(
                browser_session_id=session, required_scope_groups=(ScopeGroup.IDENTITY,)
            )
        # Reconnect with a normal expiry, then disconnect clears before provider
        # revocation and exposes only safe counts.
        await begin_and_callback(
            service, session_id=session, scope_groups=(ScopeGroup.IDENTITY,), code="new-code"
        )
        result = await service.disconnect(browser_session_id=session)
        assert result.credentials_cleared == 1
        assert result.revocation_attempts == 1
        assert result.revocation_failures == 0
        assert form(revocations[0])["token"] == [REFRESH_TOKEN]
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await service.get_access_token(
                browser_session_id=session, required_scope_groups=(ScopeGroup.IDENTITY,)
            )

        # A fresh in-memory store models a backend restart: no credentials persist.
        restarted, restarted_client = make_service(
            lambda _: httpx.Response(500), token_store=InMemoryTokenStore()
        )
        try:
            with pytest.raises(OAuthOperationError, match="reauthorization_required"):
                await restarted.get_access_token(
                    browser_session_id=session, required_scope_groups=(ScopeGroup.IDENTITY,)
                )
        finally:
            await restarted_client.aclose()
    finally:
        await client.aclose()


async def test_concurrent_authorizations_do_not_overwrite_and_disconnect_invalidates_pending_callback():
    exchange_started = asyncio.Event()
    allow_exchange = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        values = form(request)
        if values["grant_type"] == ["authorization_code"] and values["code"] == ["blocked"]:
            exchange_started.set()
            await allow_exchange.wait()
        return httpx.Response(200, json=token_payload(scopes=scope_text(ScopeGroup.IDENTITY)))

    service, client = make_service(handler)
    try:
        session = service.new_browser_session_id()
        first = await service.begin_authorization(browser_session_id=session)
        second = await service.begin_authorization(browser_session_id=session)
        first_callback = asyncio.create_task(
            service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=query(first.authorization_url)["state"][0],
                code="blocked",
                authorization_error=None,
            )
        )
        await exchange_started.wait()
        assert (await service.disconnect(browser_session_id=session)).credentials_cleared == 0
        allow_exchange.set()
        with pytest.raises(OAuthOperationError, match="authorization_no_longer_valid"):
            await first_callback
        with pytest.raises(OAuthOperationError, match="invalid_authorization_state"):
            await service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=query(second.authorization_url)["state"][0],
                code="other",
                authorization_error=None,
            )
    finally:
        await client.aclose()


async def test_concurrent_successful_callbacks_retain_separate_credentials():
    def handler(request: httpx.Request) -> httpx.Response:
        values = form(request)
        if request.url == httpx.URL(GOOGLE_REVOCATION_URL):
            return httpx.Response(200)
        code = values["code"][0]
        return httpx.Response(
            200,
            json=token_payload(
                access_token=f"access-{code}",
                refresh_token=f"refresh-{code}",
                scopes=scope_text(ScopeGroup.IDENTITY),
            ),
        )

    service, client = make_service(handler)
    try:
        session = service.new_browser_session_id()
        first = await service.begin_authorization(browser_session_id=session)
        second = await service.begin_authorization(browser_session_id=session)
        results = await asyncio.gather(
            service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=query(first.authorization_url)["state"][0],
                code="first",
                authorization_error=None,
            ),
            service.handle_callback(
                browser_session_id=session,
                callback_uri=CALLBACK_URI,
                state=query(second.authorization_url)["state"][0],
                code="second",
                authorization_error=None,
            ),
        )
        assert [result.status for result in results] == [
            OAuthCallbackStatus.CONNECTED,
            OAuthCallbackStatus.CONNECTED,
        ]
        # Independent ids and generation-aware writes retain both rather than
        # replacing the first callback's credential with the second's.
        assert (await service.disconnect(browser_session_id=session)).credentials_cleared == 2
    finally:
        await client.aclose()


async def test_disconnect_clears_memory_even_when_google_revocation_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url == httpx.URL(GOOGLE_REVOCATION_URL):
            return httpx.Response(500)
        return httpx.Response(200, json=token_payload(scopes=scope_text(ScopeGroup.IDENTITY)))

    service, client = make_service(handler)
    try:
        session = service.new_browser_session_id()
        await begin_and_callback(service, session_id=session, scope_groups=(ScopeGroup.IDENTITY,))
        result = await service.disconnect(browser_session_id=session)
        assert result.credentials_cleared == 1
        assert result.revocation_attempts == 1
        assert result.revocation_failures == 1
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await service.get_access_token(
                browser_session_id=session, required_scope_groups=(ScopeGroup.IDENTITY,)
            )
    finally:
        await client.aclose()


async def test_callback_origin_and_backend_http_responses_do_not_leak_credentials(caplog):
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=token_payload(scopes=scope_text(ScopeGroup.IDENTITY)))

    service, service_client = make_service(handler)
    settings = Settings(
        local_api_token="x" * 32,
        google_oauth_client_id=CLIENT_ID,
        google_oauth_client_secret=CLIENT_SECRET,
        google_oauth_redirect_uri=CALLBACK_URI,
    )
    app = create_app(settings, google_oauth_service=service)
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost:8000",
                follow_redirects=False,
            ) as client,
        ):
            authorization = await client.get("/api/v1/integrations/google/authorize")
            assert authorization.status_code == 302
            assert GOOGLE_OAUTH_SESSION_COOKIE in authorization.headers["set-cookie"]
            values = query(authorization.headers["location"])
            response = await client.get(
                "/api/v1/integrations/google/callback",
                params={"state": values["state"][0], "code": "test-code"},
            )
            assert response.status_code == 200
            assert response.json()["status"] == "connected"
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["referrer-policy"] == "no-referrer"
            assert ACCESS_TOKEN not in response.text
            assert REFRESH_TOKEN not in response.text
            success_logs = [
                record
                for record in caplog.records
                if record.message == "oauth_authorization_completed"
            ]
            assert len(success_logs) == 1
            assert success_logs[0].safe_metadata == {
                "stage": "callback",
                "status": "connected",
                "requested_groups": 1,
                "granted_groups": 1,
            }
            assert ACCESS_TOKEN not in caplog.text and REFRESH_TOKEN not in caplog.text

            browser_authorization = await client.get("/api/v1/integrations/google/gmail/authorize")
            browser_values = query(browser_authorization.headers["location"])
            browser_callback = await client.get(
                "/api/v1/integrations/google/callback",
                params={"state": browser_values["state"][0], "code": "test-browser-code"},
                headers={"Accept": "text/html"},
            )
            assert browser_callback.status_code == 303
            assert (
                browser_callback.headers["location"]
                == "http://localhost:3000/?google_authorization=partial_consent&oauth_error=OAUTH_SCOPE_INSUFFICIENT"
            )
            assert "test-browser-code" not in browser_callback.headers["location"]

            invalid = await client.get(
                "/api/v1/integrations/google/callback",
                params={"state": "wrong-state", "code": "private-code"},
            )
            assert invalid.status_code == 400
            assert invalid.json()["status"] == "failed"
            assert invalid.json()["code"] == "OAUTH_STATE_MISMATCH"
            assert "private-code" not in invalid.text

            invalid_browser = await client.get(
                "/api/v1/integrations/google/callback",
                params={"state": "wrong-state", "code": "private-code"},
                headers={"Accept": "text/html"},
            )
            assert invalid_browser.status_code == 303
            assert invalid_browser.headers["location"] == (
                "http://localhost:3000/?google_authorization=failed&oauth_error=OAUTH_STATE_MISMATCH"
            )
            assert "private-code" not in invalid_browser.headers["location"]

            disconnected = await client.post(
                "/api/v1/integrations/google/disconnect",
                headers={"Origin": "http://localhost:3000"},
            )
            assert disconnected.status_code == 200
            assert disconnected.json()["credentials_cleared"] == 2
            assert "max-age=0" in disconnected.headers["set-cookie"].lower()
            forbidden = await client.post("/api/v1/integrations/google/disconnect")
            assert forbidden.status_code == 403
    finally:
        await service_client.aclose()


async def test_fixed_gmail_authorization_route_requests_only_the_read_scope():
    service, service_client = make_service(lambda _: httpx.Response(500))
    settings = Settings(
        local_api_token="x" * 32,
        google_oauth_client_id=CLIENT_ID,
        google_oauth_client_secret=CLIENT_SECRET,
        google_oauth_redirect_uri=CALLBACK_URI,
    )
    app = create_app(settings, google_oauth_service=service)
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost:8000",
                follow_redirects=False,
            ) as client,
        ):
            # A caller-supplied scope query is ignored because only the fixed,
            # trusted server route selects the Gmail scope group.
            response = await client.get(
                "/api/v1/integrations/google/gmail/authorize",
                params={"scope": "https://example.invalid/escalate"},
            )
            assert response.status_code == 302
            values = query(response.headers["location"])
            assert set(values["scope"][0].split()) == set(scope_text(ScopeGroup.GMAIL).split())
            assert GOOGLE_OAUTH_SESSION_COOKIE in response.headers["set-cookie"]
            cookie = response.headers["set-cookie"].lower()
            assert "httponly" in cookie and "samesite=lax" in cookie and "path=/api/v1" in cookie
            assert "max-age" not in cookie  # Session lifetime is independent of CSRF state TTL.
    finally:
        await service_client.aclose()


async def test_authorization_rejects_backend_origin_different_from_callback_before_state():
    service, service_client = make_service(lambda _: httpx.Response(500))
    app = create_app(Settings(local_api_token="x" * 32), google_oauth_service=service)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost:8001"
        ) as client:
            response = await client.get("/api/v1/integrations/google/gmail/authorize")
            assert response.status_code == 400
            assert response.json()["code"] == "OAUTH_REDIRECT_MISMATCH"
            assert "set-cookie" not in response.headers
            browser = await client.get(
                "/api/v1/integrations/google/gmail/authorize", headers={"Accept": "text/html"}
            )
            assert browser.status_code == 303
            assert browser.headers["location"].endswith(
                "?google_authorization=failed&oauth_error=OAUTH_REDIRECT_MISMATCH"
            )
    finally:
        await service_client.aclose()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("invalid_client", "OAUTH_INVALID_CLIENT"),
        ("unauthorized_client", "OAUTH_INVALID_CLIENT"),
        ("invalid_grant", "OAUTH_INVALID_GRANT"),
        ("provider_unavailable", "OAUTH_TOKEN_EXCHANGE_FAILED"),
        ({"private": "untrusted"}, "OAUTH_TOKEN_EXCHANGE_FAILED"),
    ],
)
async def test_callback_provider_failures_return_only_closed_safe_codes(error, expected):
    service, service_client = make_service(
        lambda _: httpx.Response(400, json={"error": error, "error_description": "sensitive"})
    )
    app = create_app(Settings(local_api_token="x" * 32), google_oauth_service=service)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost:8000"
        ) as client:
            authorization = await client.get("/api/v1/integrations/google/gmail/authorize")
            state = query(authorization.headers["location"])["state"][0]
            result = await client.get(
                "/api/v1/integrations/google/callback", params={"state": state, "code": "private"}
            )
            assert result.status_code == 400
            assert result.json()["code"] == expected
            assert "private" not in result.text and "sensitive" not in result.text
            assert CLIENT_SECRET not in result.text and ACCESS_TOKEN not in result.text
    finally:
        await service_client.aclose()


async def test_callback_missing_session_denial_and_expiry_are_distinct():
    clock = MutableClock()
    service, service_client = make_service(lambda _: httpx.Response(500), clock=clock)
    app = create_app(Settings(local_api_token="x" * 32), google_oauth_service=service)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost:8000"
        ) as client:
            missing = await client.get("/api/v1/integrations/google/callback")
            assert missing.json()["code"] == "OAUTH_SESSION_MISSING"
            auth = await client.get("/api/v1/integrations/google/gmail/authorize")
            state = query(auth.headers["location"])["state"][0]
            mismatch = await client.get(
                "http://localhost:8001/api/v1/integrations/google/callback",
                params={"state": state, "code": "private"},
            )
            assert mismatch.json()["code"] == "OAUTH_REDIRECT_MISMATCH"
            # Rejecting a wrong callback must not consume the original state.
            denied = await client.get(
                "/api/v1/integrations/google/callback",
                params={"state": state, "error": "access_denied"},
            )
            assert denied.json()["code"] == "GOOGLE_ACCESS_DENIED"
            auth = await client.get("/api/v1/integrations/google/gmail/authorize")
            state = query(auth.headers["location"])["state"][0]
            clock.current += timedelta(minutes=11)
            expired = await client.get(
                "/api/v1/integrations/google/callback", params={"state": state, "code": "private"}
            )
            assert expired.json()["code"] == "OAUTH_STATE_EXPIRED"
    finally:
        await service_client.aclose()


async def test_fixed_calendar_authorization_route_requests_only_calendar_read_scopes():
    service, service_client = make_service(lambda _: httpx.Response(500))
    settings = Settings(
        local_api_token="x" * 32,
        google_oauth_client_id=CLIENT_ID,
        google_oauth_client_secret=CLIENT_SECRET,
        google_oauth_redirect_uri=CALLBACK_URI,
    )
    app = create_app(settings, google_oauth_service=service)
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost:8000",
                follow_redirects=False,
            ) as client,
        ):
            # A browser cannot add a write scope to this fixed trusted route.
            response = await client.get(
                "/api/v1/integrations/google/calendar/authorize",
                params={"scope": "https://www.googleapis.com/auth/calendar.events"},
            )
            assert response.status_code == 302
            values = query(response.headers["location"])
            assert set(values["scope"][0].split()) == set(
                scope_text(
                    ScopeGroup.CALENDAR_LIST,
                    ScopeGroup.CALENDAR_EVENTS,
                    ScopeGroup.CALENDAR_FREE_BUSY,
                ).split()
            )
            assert "https://www.googleapis.com/auth/calendar.events" not in set(
                values["scope"][0].split()
            )
            assert GOOGLE_OAUTH_SESSION_COOKIE in response.headers["set-cookie"]
    finally:
        await service_client.aclose()


async def test_fixed_documents_authorization_route_requests_only_docs_and_metadata_scopes():
    service, service_client = make_service(lambda _: httpx.Response(500))
    settings = Settings(
        local_api_token="x" * 32,
        google_oauth_client_id=CLIENT_ID,
        google_oauth_client_secret=CLIENT_SECRET,
        google_oauth_redirect_uri=CALLBACK_URI,
    )
    app = create_app(settings, google_oauth_service=service)
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost:8000",
                follow_redirects=False,
            ) as client,
        ):
            response = await client.get(
                "/api/v1/integrations/google/documents/authorize",
                params={"scope": "https://www.googleapis.com/auth/drive.readonly"},
            )
            assert response.status_code == 302
            values = query(response.headers["location"])
            requested = set(values["scope"][0].split())
            assert requested == set(
                scope_text(ScopeGroup.DOCUMENTS, ScopeGroup.DRIVE_METADATA).split()
            )
            assert "https://www.googleapis.com/auth/drive.readonly" not in requested
            assert GOOGLE_OAUTH_SESSION_COOKIE in response.headers["set-cookie"]
    finally:
        await service_client.aclose()


def test_oauth_configuration_is_paired_local_only_and_runtime_scope_groups_are_closed():
    with pytest.raises(ValidationError):
        Settings(google_oauth_client_id=CLIENT_ID)
    with pytest.raises(ValidationError):
        Settings(
            google_oauth_client_id=CLIENT_ID,
            google_oauth_client_secret=CLIENT_SECRET,
            google_oauth_redirect_uri="http://evil.example/api/v1/integrations/google/callback",
        )
    with pytest.raises(TypeError, match="trusted server"):
        # A raw deserialized value cannot become a scope authority.
        from app.integrations.google.auth.scopes import normalize_scope_groups

        normalize_scope_groups(["gmail"])  # type: ignore[list-item]
    assert (
        "https://www.googleapis.com/auth/calendar.calendarlist.readonly"
        in SCOPE_GROUPS[ScopeGroup.CALENDAR_LIST]
    )


def test_oauth_callback_access_log_redacts_code_and_state():
    code = "authorization-code-that-must-not-appear-in-logs"
    state = "csrf-state-that-must-not-appear-in-logs"
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=(
            "127.0.0.1",
            "GET",
            f"/api/v1/integrations/google/callback?code={code}&state={state}",
            "1.1",
            200,
        ),
        exc_info=None,
    )
    assert OAuthAccessLogRedactionFilter().filter(record)
    assert code not in record.getMessage()
    assert state not in record.getMessage()
    assert "?redacted" in record.getMessage()
