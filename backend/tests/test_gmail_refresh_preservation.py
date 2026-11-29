"""Never splice refresh tokens between unverified Gmail accounts."""

from datetime import timedelta

import httpx
import pytest
from test_google_oauth import (
    MutableClock,
    begin_and_callback,
    form,
    make_service,
    scope_text,
    token_payload,
)

from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.auth.token_store import InMemoryTokenStore


@pytest.mark.parametrize("same_account", [True, False])
async def test_reauthorization_without_refresh_preserves_only_verified_same_mailbox(same_account):
    clock = MutableClock()
    store = InMemoryTokenStore()
    exchanges = 0

    def handler(request):
        nonlocal exchanges
        if request.method == "GET":
            account = (
                "first@example.test"
                if request.headers["authorization"] == "Bearer first" or same_account
                else "second@example.test"
            )
            return httpx.Response(200, json={"emailAddress": account})
        if form(request)["grant_type"] == ["refresh_token"]:
            return httpx.Response(
                200,
                json=token_payload(
                    access_token="refreshed",
                    refresh_token=None,
                    scopes=scope_text(ScopeGroup.GMAIL),
                ),
            )
        exchanges += 1
        return httpx.Response(
            200,
            json=token_payload(
                access_token="first" if exchanges == 1 else "second",
                refresh_token="existing-refresh" if exchanges == 1 else None,
                scopes=scope_text(ScopeGroup.GMAIL),
            ),
        )

    service, http = make_service(handler, clock=clock, token_store=store)
    async with http:
        session = "s" * 43
        await begin_and_callback(service, session_id=session, scope_groups=(ScopeGroup.GMAIL,))
        clock.current += timedelta(seconds=1)
        await begin_and_callback(service, session_id=session, scope_groups=(ScopeGroup.GMAIL,))
        latest = await store.find_for_scopes(
            session, frozenset({"https://www.googleapis.com/auth/gmail.readonly"})
        )
        assert latest.access_token == "second"
        assert latest.refresh_token == ("existing-refresh" if same_account else None)
        if same_account:
            clock.current += timedelta(hours=2)
            assert (
                await service.get_access_token(
                    browser_session_id=session, required_scope_groups=(ScopeGroup.GMAIL,)
                )
                == "refreshed"
            )
