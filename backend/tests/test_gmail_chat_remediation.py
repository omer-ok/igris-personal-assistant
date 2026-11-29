"""Consecutive Gmail operations through real local MCP with fake Google HTTP."""

from datetime import timedelta

import httpx
import pytest
from test_gmail_integration import raw_message
from test_google_oauth import (
    MutableClock,
    begin_and_callback,
    make_service,
    scope_text,
    token_payload,
)
from test_session_location_and_gmail_fetch import NOW, SESSION, OAuth, gmail_context

from app.activity import activity_sink, activity_task
from app.agent_runtime import _gmail_fetch_request
from app.config import Settings
from app.gmail_pages import GmailPages
from app.integrations.google.auth.oauth import OAuthOperationError
from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.gmail.client import GmailApiClient
from app.integrations.google.gmail.mcp_client import GmailMCPClient
from app.integrations.google.gmail.schemas import (
    GmailFetchMessagesInput,
    GmailFetchMessagesOutput,
    GmailListMessagesInput,
)
from app.integrations.google.gmail.service import GmailService, GmailServiceError
from app.personal.gmail import GmailOperation, GmailWorkspaceCapture, gmail_tool_specs
from app.personal.registry import PersonalToolRegistry


async def allowed(*_):
    return True


@pytest.mark.asyncio
async def test_consecutive_chat_requests_and_next_page_keep_authorized_query(monkeypatch):
    from test_session_location_and_gmail_fetch import planner, specialist

    from app.agent_runtime import ChatExecutionService

    objectives = [
        "Fetch my latest five emails",
        "Find emails from university graduation team",
        "Show more emails",
    ]
    models = iter(
        model
        for objective in objectives
        for model in (planner(objective), specialist("gmail_fetch_messages"))
    )
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))
    queries = []

    def provider(request):
        if request.url.path.endswith("/messages"):
            queries.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "messages": [{"id": "message1", "threadId": "thread1"}],
                    "nextPageToken": "cursor",
                },
            )
        return httpx.Response(200, json=raw_message())

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        monkeypatch.setattr(
            "app.agent_runtime.GmailApiClient", lambda: GmailApiClient(http_client=http)
        )
        runtime = ChatExecutionService(
            settings=Settings(), oauth_service=OAuth(), places_service=None, clock=lambda: NOW
        )
        conversation = None
        for objective in objectives:
            result = await runtime.execute(
                objective=objective, browser_session_id=SESSION, conversation_id=conversation
            )
            assert result.status.value == "completed", result.error
            assert result.email.messages[0].body_text == "Safe email body"
            conversation = result.conversation_id
        assert queries[0]["maxResults"] == "5"
        assert queries[1]["q"] == 'from:"university graduation team"'
        assert queries[2]["q"] == queries[1]["q"]
        assert queries[2]["pageToken"] == "cursor"


@pytest.mark.asyncio
async def test_one_consent_two_fresh_mcp_clients_and_automatic_refresh():
    calls = []
    clock = MutableClock()

    def tokens(request):
        calls.append(request)
        return httpx.Response(200, json=token_payload(scopes=scope_text(ScopeGroup.GMAIL)))

    oauth, auth_http = make_service(tokens, clock=clock)
    async with auth_http:
        await begin_and_callback(oauth, session_id=SESSION, scope_groups=(ScopeGroup.GMAIL,))
        for attempt in range(3):
            if attempt == 2:
                clock.current += timedelta(hours=2)
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"messages": []}))
            ) as gmail_http:
                client = GmailMCPClient(
                    GmailService(
                        oauth=oauth,
                        browser_session_id=SESSION,
                        client=GmailApiClient(http_client=gmail_http),
                    )
                )
                assert (await client.list_messages(GmailListMessagesInput())).messages == ()
    assert len(calls) == 2  # One code exchange and one refresh, no second consent.


@pytest.mark.parametrize(
    "code,expected",
    [
        ("oauth_network_timeout", "GMAIL_TIMEOUT"),
        ("oauth_network_failure", "GMAIL_UPSTREAM_ERROR"),
        ("reauthorization_required", "GMAIL_AUTHORIZATION_REQUIRED"),
    ],
)
async def test_refresh_errors_do_not_fabricate_revoked_consent(code, expected):
    class FailureOAuth(OAuth):
        async def get_access_token(self, **kwargs):
            raise OAuthOperationError(code)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: pytest.fail("HTTP forbidden"))
    ) as http:
        service = GmailService(
            oauth=FailureOAuth(),
            browser_session_id=SESSION,
            client=GmailApiClient(http_client=http),
        )
        with pytest.raises(GmailServiceError, match=expected):
            await service.list_messages(GmailListMessagesInput())


def test_pages_cannot_cross_sessions_or_conversations_and_expire():
    now = [0]
    pages = GmailPages(ttl_seconds=60, max_entries=1, clock=lambda: now[0])
    request = GmailFetchMessagesInput(query='from:"Fixture Sender"')
    pages.save("session", "conversation", request, "private-cursor")
    assert pages.get("other", "conversation") is None
    assert pages.get("session", "other") is None
    page = pages.get("session", "conversation")
    assert page.query == request.query and page.page_token == "private-cursor"
    now[0] = 61
    assert pages.get("session", "conversation") is None


@pytest.mark.asyncio
async def test_batch_pagination_thread_and_real_activity_without_body_in_receipts():
    requests, events = [], []

    def provider(request):
        requests.append(request)
        if request.url.path.endswith("/messages"):
            return httpx.Response(
                200,
                json={
                    "messages": [{"id": "message1", "threadId": "thread1"}],
                    "nextPageToken": "next",
                },
            )
        if "/threads/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "id": "thread1",
                    "messages": [raw_message(), raw_message(message_id="message2")],
                },
            )
        return httpx.Response(200, json=raw_message())

    sink_token = activity_sink.set(events.append)
    task_token = activity_task.set("task")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
            capture = GmailWorkspaceCapture()
            client = GmailMCPClient(
                GmailService(
                    oauth=OAuth(),
                    browser_session_id=SESSION,
                    client=GmailApiClient(http_client=http),
                ),
                clock=lambda: NOW,
            )
            specs = gmail_tool_specs(
                client,
                operations=(GmailOperation.FETCH_MESSAGES,),
                fetch_request=GmailFetchMessagesInput(
                    query="subject:fixture", page_token="previous", include_threads=True
                ),
                workspace_capture=capture,
            )
            bound = PersonalToolRegistry(specs).bind(
                gmail_context(), lambda: NOW, tool_input_authorizer=allowed
            )
            output = GmailFetchMessagesOutput.model_validate_json(await bound.tools[0].ainvoke({}))
            assert len(output.messages) == 2
            assert requests[0].url.params["pageToken"] == "previous"
            assert capture.next_page_token == "next"
            assert "Safe email body" not in bound.receipts[0].output_json
            assert {event.tool_name for event in events} >= {
                "gmail_search_messages",
                "gmail_get_message",
                "gmail_get_thread",
            }
            assert all(event.timestamp == NOW for event in events)
    finally:
        activity_sink.reset(sink_token)
        activity_task.reset(task_token)


def test_configurable_result_count_and_generic_sender_subject_search():
    settings = Settings(gmail_default_results=7, gmail_max_results=12)
    assert _gmail_fetch_request("Fetch emails", gmail_context(), settings).max_results == 7
    assert _gmail_fetch_request("Fetch 19 emails", gmail_context(), settings).max_results == 12
    assert (
        _gmail_fetch_request("Find emails from university graduation team", gmail_context()).query
        == 'from:"university graduation team"'
    )
    assert (
        'subject:"application"'
        in _gmail_fetch_request("Find emails subject application", gmail_context()).query
    )
