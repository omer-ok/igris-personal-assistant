"""Gmail authentication is server policy, independent of phrasing or model output."""

from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr
from test_google_oauth import make_service, query, scope_text, token_payload

from app.agent_runtime import (
    ChatExecutionService,
    _run_requires_google_authorization,
)
from app.config import Settings
from app.gmail_pending import GmailPending
from app.integrations.google.auth.oauth import OAuthOperationError
from app.integrations.google.auth.scopes import ScopeGroup
from app.main import create_app


@pytest.mark.parametrize(
    "objective",
    [
        "Find the email from Nazi Omer",
        "Fetch my latest five emails",
        "Find emails from my university graduation team",
        "Find emails sent to a recruiter",
        "Find unread emails",
        "Find emails with attachments",
        "Read this email thread",
        "Search emails subject application",
        "Show more emails",
        "Read email attachment metadata",
        "Find emails after 2026-01-01",
        "Find emails containing graduation",
    ],
)
@pytest.mark.parametrize("session", [None, "s" * 43])
async def test_all_gmail_intents_connect_before_any_model_or_mailbox_call(objective, session):
    class Missing:
        async def get_access_token(self, **kwargs):
            assert kwargs["required_scope_groups"] == (ScopeGroup.GMAIL,)
            raise OAuthOperationError("reauthorization_required")

    def forbidden():
        pytest.fail("Model must not run before authentication")

    service = ChatExecutionService(
        settings=Settings(),
        oauth_service=Missing(),
        places_service=None,
        supervisor_settings_factory=forbidden,
    )
    result = await service.execute(objective=objective, browser_session_id=session)
    assert result.error.code == "GMAIL_AUTHORIZATION_REQUIRED"
    assert result.authorization_actions[0].label == "Connect Gmail"
    assert result.authorization_actions[0].url == "/api/v1/integrations/google/gmail/authorize"


@pytest.mark.parametrize(
    "code,connect",
    [
        ("invalid_grant", True),
        ("reauthorization_required", True),
        ("oauth_network_timeout", False),
        ("oauth_network_failure", False),
        ("token_refresh_failed", False),
    ],
)
async def test_preflight_distinguishes_reconnect_from_transient_errors(code, connect):
    class Failed:
        async def get_access_token(self, **_):
            raise OAuthOperationError(code)

    service = ChatExecutionService(settings=Settings(), oauth_service=Failed(), places_service=None)
    result = await service.execute(objective="Search my emails", browser_session_id="s" * 43)
    assert bool(result.authorization_actions) is connect


def test_private_receipt_auth_error_survives_missing_model_report():
    run = SimpleNamespace(
        authorized_receipts=(
            SimpleNamespace(
                metadata=SimpleNamespace(
                    failure=SimpleNamespace(code="GMAIL_AUTHORIZATION_REQUIRED")
                )
            ),
        ),
        personal_reports=(),
    )
    assert _run_requires_google_authorization(run)
    run.authorized_receipts[0].metadata.failure.code = "GMAIL_RATE_LIMITED"
    assert not _run_requires_google_authorization(run)


@pytest.mark.parametrize(
    "tool,args",
    [
        ("gmail_search_messages", {"query": "from:fixture"}),
        ("gmail_list_messages", {}),
        ("gmail_get_message", {"message_id": "message1"}),
        ("gmail_get_message_metadata", {"message_id": "message1"}),
        ("gmail_get_thread", {"thread_id": "thread1"}),
        ("gmail_list_labels", {}),
        ("gmail_list_attachment_metadata", {"message_id": "message1"}),
    ],
)
async def test_every_mcp_entry_preserves_auth_error_and_prevents_provider_call(tool, args):
    from test_gmail_integration import FakeOAuth, stack

    from app.integrations.google.gmail.mcp_client import GmailMCPError
    from app.integrations.google.gmail.schemas import GmailMessagePage

    class Missing(FakeOAuth):
        async def get_access_token(self, **_):
            raise OAuthOperationError("reauthorization_required")

    _, _, client, _, http = stack(
        lambda _: pytest.fail("Mailbox must not be accessed"), oauth=Missing()
    )
    try:
        with pytest.raises(GmailMCPError, match="^GMAIL_AUTHORIZATION_REQUIRED$"):
            await client._call(tool, args, GmailMessagePage)
    finally:
        await http.aclose()


def test_pending_requires_callback_session_expiry_and_single_claim():
    now = [0]
    store = GmailPending(ttl=60, capacity=2, clock=lambda: now[0])
    key = store.create("session", "original request")
    store.bind("session", "state")
    assert store.claim("session", key) is None
    store.complete("session", "forged", True)
    assert store.claim("session", key) is None
    store.complete("session", "state", True)
    assert store.claim("different", key) is None
    assert store.claim("session", key) == "original request"
    assert store.claim("session", key) is None
    key = store.create("session", "expired")
    store.bind("session", "state")
    store.complete("session", "state", True)
    now[0] = 61
    assert store.claim("session", key) is None


async def test_http_oauth_callback_resumes_original_request_once(monkeypatch):
    from test_gmail_integration import raw_message
    from test_session_location_and_gmail_fetch import NOW, planner, specialist

    from app.integrations.google.gmail.client import GmailApiClient

    prompt = "igris get and email from nazi omer"
    oauth, google_http = make_service(
        lambda _: httpx.Response(200, json=token_payload(scopes=scope_text(ScopeGroup.GMAIL)))
    )
    calls = []

    models = iter((planner(prompt), specialist("gmail_fetch_messages")))
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))

    def mailbox(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/messages"):
            assert request.url.params["q"] == 'from:"nazi omer"'
            return httpx.Response(
                200, json={"messages": [{"id": "message1", "threadId": "thread1"}]}
            )
        raw = raw_message(attachment_count=1)
        raw["payload"]["parts"][1]["body"]["attachmentId"] = "a" * 404
        return httpx.Response(200, json=raw)

    gmail_http = httpx.AsyncClient(transport=httpx.MockTransport(mailbox))
    monkeypatch.setattr(
        "app.agent_runtime.GmailApiClient", lambda: GmailApiClient(http_client=gmail_http)
    )

    settings = Settings(local_api_token=SecretStr("local-fixture-token-0123456789012345"))
    executor = ChatExecutionService(
        settings=settings, oauth_service=oauth, places_service=None, clock=lambda: NOW
    )
    app = create_app(settings, google_oauth_service=oauth, chat_executor=executor)
    async with (
        google_http,
        gmail_http,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"Authorization": "Bearer local-fixture-token-0123456789012345"},
        ) as browser,
    ):
        pending = await browser.post(
            "/api/v1/integrations/google/gmail/pending", json={"message": prompt}
        )
        assert pending.status_code == 200
        resume = "/api/v1/integrations/google/gmail/resume"
        assert (await browser.post(resume, json=pending.json())).status_code == 409
        assert calls == []
        authorization = await browser.get("/api/v1/integrations/google/gmail/authorize")
        state = query(authorization.headers["location"])["state"][0]
        callback = await browser.get(
            "/api/v1/integrations/google/callback", params={"state": state, "code": "fixture"}
        )
        assert callback.status_code == 200
        result = await browser.post(
            resume, json=pending.json(), headers={"Accept": "text/event-stream"}
        )
        assert result.status_code == 200 and '"status":"completed"' in result.text.replace(" ", "")
        assert "event: result" in result.text
        assert "Safe email body" in result.text
        assert len(calls) == 2
        assert (await browser.post(resume, json=pending.json())).status_code == 409
        assert len(calls) == 2


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("insufficientPermissions", "GMAIL_AUTHORIZATION_REQUIRED"),
        ("domainPolicy", "GMAIL_REQUEST_FAILED"),
        ("rateLimitExceeded", "GMAIL_RATE_LIMITED"),
    ],
)
async def test_google_forbidden_reason_distinguishes_consent_and_service_failures(reason, expected):
    from test_gmail_integration import stack

    from app.integrations.google.gmail.schemas import GmailListMessagesInput
    from app.integrations.google.gmail.service import GmailServiceError

    _, service, _, _, http = stack(
        lambda _: httpx.Response(403, json={"error": {"errors": [{"reason": reason}]}})
    )
    try:
        with pytest.raises(GmailServiceError, match=f"^{expected}$"):
            await service.list_messages(GmailListMessagesInput())
    finally:
        await http.aclose()
