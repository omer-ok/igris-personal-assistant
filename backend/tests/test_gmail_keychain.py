"""Deterministic persistence tests; no real credentials or Keychain access."""

import asyncio
from datetime import timedelta

import httpx
import pytest
from pydantic import SecretStr
from test_google_oauth import (
    CALLBACK_URI,
    CLIENT_ID,
    CLIENT_SECRET,
    MutableClock,
    begin_and_callback,
    form,
    query,
    scope_text,
    token_payload,
)

from app.config import Settings
from app.integrations.google.auth.keychain_store import (
    CredentialStorageError,
    MacOSKeychainStore,
    SavedGmailCredential,
    session_owner,
)
from app.integrations.google.auth.oauth import GoogleOAuthService, OAuthOperationError
from app.integrations.google.auth.scopes import ScopeGroup
from app.main import GOOGLE_OAUTH_SESSION_COOKIE, create_app

SESSION = "s" * 43
OTHER = "o" * 43


class FakeStore:
    def __init__(self):
        self.value = None
        self.error = False
        self.writes = 0

    async def get_credentials(self):
        if self.error:
            raise CredentialStorageError()
        return self.value

    async def save_credentials(self, value, *, expected_revision):
        if self.error:
            raise CredentialStorageError()
        assert (self.value.revision if self.value else None) == expected_revision
        self.value = value
        self.writes += 1

    async def delete_credentials(self, *, account, expected_revision):
        if self.error:
            raise CredentialStorageError()
        assert self.value.account == account and self.value.revision == expected_revision
        self.value = None


class Provider:
    account = "first@example.test"
    refresh = "fixture-refresh"
    invalid = False
    refreshes = 0
    scopes = scope_text(ScopeGroup.GMAIL)

    def __call__(self, request):
        if request.method == "GET":
            assert request.url.path == "/gmail/v1/users/me/profile"
            return httpx.Response(200, json={"emailAddress": self.account})
        if form(request)["grant_type"] == ["refresh_token"]:
            self.refreshes += 1
            if self.invalid:
                return httpx.Response(400, json={"error": "invalid_grant"})
        return httpx.Response(
            200, json=token_payload(refresh_token=self.refresh, scopes=self.scopes)
        )


def service(store, provider, clock=None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    return GoogleOAuthService(
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        redirect_uri=CALLBACK_URI,
        clock=clock or MutableClock(),
        http_client=http,
        gmail_store=store,
    ), http


async def connect(oauth, session=SESSION):
    return await begin_and_callback(oauth, session_id=session, scope_groups=(ScopeGroup.GMAIL,))


async def access(oauth, session=SESSION):
    return await oauth.get_access_token(
        browser_session_id=session, required_scope_groups=(ScopeGroup.GMAIL,)
    )


async def test_initial_connection_restart_refresh_rotation_and_preservation():
    store, provider, clock = FakeStore(), Provider(), MutableClock()
    first, http = service(store, provider, clock)
    async with http:
        assert (await connect(first)).status.value == "connected"
        assert store.value.account == provider.account
        assert store.value.owner == session_owner(SESSION)
        assert "fixture-refresh" not in repr(store.value)
        assert "access_token" not in SavedGmailCredential.model_fields
    del first
    second, http = service(store, provider, clock)
    async with http:
        provider.refresh = None
        await second.initialize_gmail()
        assert second.gmail_storage_status == "connected"
        assert provider.refreshes == 1
        assert await access(second)
        assert store.value.refresh_token.get_secret_value() == "fixture-refresh"
        clock.current += timedelta(hours=2)
        provider.refresh = "fixture-rotated"
        await asyncio.gather(*(access(second) for _ in range(12)))
        assert provider.refreshes == 2
        assert store.value.refresh_token.get_secret_value() == "fixture-rotated"
        assert store.writes == 3


async def test_same_mailbox_reauthorization_without_refresh_and_other_mailbox():
    store, provider = FakeStore(), Provider()
    oauth, http = service(store, provider)
    async with http:
        await connect(oauth)
        provider.refresh = None
        await connect(oauth)
        assert store.value.refresh_token.get_secret_value() == "fixture-refresh"
        provider.account = "second@example.test"
        with pytest.raises(OAuthOperationError, match="gmail_refresh_token_missing"):
            await connect(oauth)
        assert store.value.account == "first@example.test"
        provider.refresh = "different-refresh"
        await connect(oauth)
        assert store.value.account == "second@example.test"
        assert store.value.refresh_token.get_secret_value() == "different-refresh"


async def test_other_session_cannot_restore_replace_or_disconnect_account():
    store, provider = FakeStore(), Provider()
    oauth, http = service(store, provider)
    async with http:
        await connect(oauth)
        original = store.value
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await access(oauth, OTHER)
        with pytest.raises(OAuthOperationError, match="gmail_account_session_mismatch"):
            await connect(oauth, OTHER)
        with pytest.raises(OAuthOperationError, match="gmail_account_session_mismatch"):
            await oauth.disconnect_gmail(browser_session_id=OTHER)
        assert store.value == original


async def test_missing_refresh_never_claims_persistence():
    store, provider = FakeStore(), Provider()
    provider.refresh = None
    oauth, http = service(store, provider)
    async with http:
        with pytest.raises(OAuthOperationError, match="gmail_refresh_token_missing"):
            await connect(oauth)
        assert store.value is None


async def test_reauthorization_does_not_preserve_revoked_stored_refresh_token():
    store, provider = FakeStore(), Provider()
    oauth, http = service(store, provider)
    async with http:
        await connect(oauth)
        provider.refresh = None
        provider.invalid = True
        with pytest.raises(OAuthOperationError, match="gmail_refresh_token_missing"):
            await connect(oauth)
        assert store.value is None


async def test_gmail_disconnect_preserves_pending_calendar_authorization():
    store, provider = FakeStore(), Provider()
    oauth, http = service(store, provider)
    async with http:
        await connect(oauth)
        calendar = await oauth.begin_authorization(
            browser_session_id=SESSION, scope_groups=(ScopeGroup.CALENDAR_EVENTS,)
        )
        await oauth.disconnect_gmail(browser_session_id=SESSION)
        provider.scopes = scope_text(ScopeGroup.CALENDAR_EVENTS)
        result = await oauth.handle_callback(
            browser_session_id=SESSION,
            callback_uri=CALLBACK_URI,
            state=query(calendar.authorization_url)["state"][0],
            code="fixture",
            authorization_error=None,
        )
        assert result.status.value == "connected"
        assert await oauth.get_access_token(
            browser_session_id=SESSION, required_scope_groups=(ScopeGroup.CALENDAR_EVENTS,)
        )
        assert store.value is None


async def test_storage_failure_no_fallback_and_startup_stays_usable():
    store, provider = FakeStore(), Provider()
    store.error = True
    oauth, http = service(store, provider)
    async with http:
        await oauth.initialize_gmail()
        assert oauth.gmail_storage_status == "gmail_storage_unavailable"
        with pytest.raises(OAuthOperationError, match="gmail_storage_unavailable"):
            await connect(oauth)
        with pytest.raises(OAuthOperationError, match="gmail_storage_unavailable"):
            await access(oauth)
        assert store.value is None
        app = create_app(Settings(), google_oauth_service=oauth)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost"
            ) as browser,
        ):
            assert (await browser.get("/api/v1/health")).status_code == 200


async def test_revoked_grant_deleted_and_disconnect_prevents_late_callback():
    store, provider, clock = FakeStore(), Provider(), MutableClock()
    oauth, http = service(store, provider, clock)
    async with http:
        await connect(oauth)
        authorization = await oauth.begin_authorization(
            browser_session_id=SESSION, scope_groups=(ScopeGroup.GMAIL,)
        )
        await oauth.disconnect_gmail(browser_session_id=SESSION)
        assert store.value is None
        with pytest.raises(OAuthOperationError):
            await oauth.handle_callback(
                browser_session_id=SESSION,
                callback_uri=CALLBACK_URI,
                state=query(authorization.authorization_url)["state"][0],
                code="fixture",
                authorization_error=None,
            )
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await access(oauth)
        await connect(oauth)
        provider.invalid = True
        clock.current += timedelta(hours=2)
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await access(oauth)
        assert store.value is None


async def test_startup_detects_changed_mailbox_and_missing_scope():
    store, provider = FakeStore(), Provider()
    oauth, http = service(store, provider)
    async with http:
        await connect(oauth)
    provider.account = "unexpected@example.test"
    restarted, http = service(store, provider)
    async with http:
        await restarted.initialize_gmail()
        assert restarted.gmail_storage_status == "gmail_identity_mismatch"
        with pytest.raises(OAuthOperationError, match="gmail_identity_mismatch"):
            await access(restarted)
        provider.account = "first@example.test"
        provider.scopes = scope_text(ScopeGroup.IDENTITY)
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await access(restarted)
        assert store.value is None


async def test_persistent_cookie_disconnect_routes_and_pending_invalidation():
    store, provider = FakeStore(), Provider()
    oauth, http = service(store, provider)
    settings = Settings(local_api_token=SecretStr("fixture-local-token-01234567890123456789"))
    app = create_app(settings, google_oauth_service=oauth)
    headers = {
        "Authorization": "Bearer fixture-local-token-01234567890123456789",
        "Origin": settings.frontend_origin,
    }
    async with (
        http,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers=headers,
        ) as browser,
    ):
        pending = await browser.post(
            "/api/v1/integrations/google/gmail/pending", json={"message": "Find emails"}
        )
        auth = await browser.get("/api/v1/integrations/google/gmail/authorize")
        callback = await browser.get(
            "/api/v1/integrations/google/callback",
            params={"state": query(auth.headers["location"])["state"][0], "code": "fixture"},
            headers={"Accept": "text/html"},
        )
        assert callback.status_code == 303
        cookie = callback.headers["set-cookie"]
        assert "Max-Age=31536000" in cookie and "HttpOnly" in cookie and "SameSite=lax" in cookie
        assert "fixture-refresh" not in callback.text + str(callback.headers)
        # Another product must not downgrade the persistent cookie to session-only.
        other = await browser.get("/api/v1/integrations/google/calendar/authorize")
        assert "set-cookie" not in other.headers
        route = "/api/v1/integrations/google/gmail/disconnect"
        assert (
            await browser.post(route, headers={"Origin": "https://untrusted.test"})
        ).status_code == 403
        assert (await browser.post(route)).json() == {"status": "disconnected"}
        assert store.value is None
        assert (
            await browser.post("/api/v1/integrations/google/gmail/resume", json=pending.json())
        ).status_code == 409
        assert browser.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)


async def test_native_adapter_rejects_non_macos_without_fallback(monkeypatch):
    monkeypatch.setattr(
        "app.integrations.google.auth.keychain_store.platform.system", lambda: "Linux"
    )
    store = MacOSKeychainStore(client_id="fixture")
    with pytest.raises(CredentialStorageError):
        await store.get_credentials()


async def test_native_adapter_cas_and_no_access_token_serialization(monkeypatch):
    class Backend:
        value = None

        def get_password(self, *_):
            return self.value

        def set_password(self, _, __, value):
            self.value = value

        def delete_password(self, *_):
            self.value = None

    backend = Backend()
    store = MacOSKeychainStore(client_id="fixture")
    monkeypatch.setattr(store, "_backend", lambda: backend)
    value = SavedGmailCredential(
        account="fixture@example.test",
        owner=session_owner(SESSION),
        refresh_token=SecretStr("private-fixture"),
        scopes=frozenset({scope_text(ScopeGroup.GMAIL)}),
    )
    await store.save_credentials(value, expected_revision=None)
    assert await store.has_credentials()
    assert "access_token" not in backend.value
    with pytest.raises(CredentialStorageError, match="gmail_storage_changed"):
        await store.save_credentials(value, expected_revision=None)
    with pytest.raises(CredentialStorageError, match="gmail_storage_changed"):
        await store.delete_credentials(
            account="other@example.test", expected_revision=value.revision
        )
    assert await store.get_credentials() == value
    await store.delete_credentials(account=value.account, expected_revision=value.revision)
    assert not await store.has_credentials()


async def test_disconnect_waits_for_inflight_refresh_then_removes_all_gmail_state():
    store, provider, clock = FakeStore(), Provider(), MutableClock()
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed(request):
        if request.method == "POST" and form(request)["grant_type"] == ["refresh_token"]:
            entered.set()
            await release.wait()
        return provider(request)

    oauth, http = service(store, delayed, clock)
    async with http:
        await connect(oauth)
        clock.current += timedelta(hours=2)
        refresh = asyncio.create_task(access(oauth))
        await entered.wait()
        disconnect = asyncio.create_task(oauth.disconnect_gmail(browser_session_id=SESSION))
        release.set()
        await asyncio.gather(refresh, disconnect)
        assert store.value is None and oauth._gmail_cached is None
        with pytest.raises(OAuthOperationError, match="reauthorization_required"):
            await access(oauth)


async def test_failed_refresh_persistence_does_not_release_access_token():
    store, provider, clock = FakeStore(), Provider(), MutableClock()
    oauth, http = service(store, provider, clock)
    async with http:
        await connect(oauth)
        clock.current += timedelta(hours=2)
        original_save = store.save_credentials

        async def failed_save(*args, **kwargs):
            raise CredentialStorageError()

        store.save_credentials = failed_save
        with pytest.raises(OAuthOperationError, match="gmail_storage_unavailable"):
            await access(oauth)
        assert oauth._gmail_cached is None
        store.save_credentials = original_save
        assert await access(oauth)


async def test_cancelled_native_write_settles_before_caller_releases_lock(monkeypatch):
    import threading

    entered, release = threading.Event(), threading.Event()
    store = MacOSKeychainStore(client_id="fixture")
    finished = []

    def worker(operation):
        entered.set()
        release.wait(timeout=5)
        finished.append(True)

    monkeypatch.setattr(store, "_locked", worker)
    task = asyncio.create_task(store.get_credentials())
    await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished == [True]


async def test_restore_timeout_does_not_delete_valid_refresh_grant():
    store, provider = FakeStore(), Provider()
    oauth, http = service(store, provider)
    async with http:
        await connect(oauth)
    original = store.value

    def timeout(_):
        raise httpx.ReadTimeout("private diagnostics must not escape")

    restarted, http = service(store, timeout)
    async with http:
        await restarted.initialize_gmail()
        assert restarted.gmail_storage_status == "oauth_network_failure"
        assert store.value == original


async def test_partial_consent_not_persisted_and_calendar_does_not_enter_keychain():
    store, provider = FakeStore(), Provider()
    provider.scopes = scope_text(ScopeGroup.CALENDAR_EVENTS)
    oauth, http = service(store, provider)
    async with http:
        assert (await connect(oauth)).status.value == "partial_consent"
        assert store.value is None
        store.error = True
        await begin_and_callback(
            oauth, session_id=SESSION, scope_groups=(ScopeGroup.CALENDAR_EVENTS,)
        )
        assert await oauth.get_access_token(
            browser_session_id=SESSION, required_scope_groups=(ScopeGroup.CALENDAR_EVENTS,)
        )


async def test_restored_connection_supports_existing_gmail_mcp_reads():
    from test_gmail_integration import raw_message

    from app.integrations.google.gmail.client import GmailApiClient
    from app.integrations.google.gmail.mcp_client import GmailMCPClient
    from app.integrations.google.gmail.schemas import (
        GmailListMessagesInput,
        GmailMessageInput,
        GmailSearchMessagesInput,
        GmailThreadInput,
    )
    from app.integrations.google.gmail.service import GmailService

    store, provider = FakeStore(), Provider()
    first, http = service(store, provider)
    async with http:
        await connect(first)
    restarted, auth_http = service(store, provider)
    queries = []

    def mailbox(request):
        if request.url.path.endswith("/messages"):
            queries.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "messages": [{"id": "message1", "threadId": "thread1"}],
                    "nextPageToken": "fixture-page",
                },
            )
        if "/threads/" in request.url.path:
            return httpx.Response(200, json={"id": "thread1", "messages": [raw_message()]})
        return httpx.Response(200, json=raw_message())

    async with auth_http, httpx.AsyncClient(transport=httpx.MockTransport(mailbox)) as mail_http:
        await restarted.initialize_gmail()
        client = GmailMCPClient(
            GmailService(
                oauth=restarted,
                browser_session_id=SESSION,
                client=GmailApiClient(http_client=mail_http),
            )
        )
        found = await client.search_messages(
            GmailSearchMessagesInput(query='from:"Fixture Sender"')
        )
        assert found.messages[0].message_id == "message1"
        await client.list_messages(GmailListMessagesInput(max_results=5))
        await client.search_messages(
            GmailSearchMessagesInput(
                query='from:"Fixture Sender"', page_token=found.next_page_token
            )
        )
        message = await client.get_message(GmailMessageInput(message_id="message1"))
        thread = await client.get_thread(GmailThreadInput(thread_id="thread1"))
        assert message.body_text.text == "Safe email body"
        assert thread.messages[0].message_id == "message1"
        assert queries[1]["maxResults"] == "5"
        assert queries[2]["q"] == queries[0]["q"] and queries[2]["pageToken"] == "fixture-page"
        assert provider.refreshes == 1
