"""Structural fixtures for the live 404-character attachment-ID failure."""

import base64
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError
from test_gmail_integration import encoded, raw_message, stack
from test_session_location_and_gmail_fetch import NOW, SESSION, OAuth, planner, specialist

from app.agent_runtime import ChatExecutionService, _gmail_fetch_request
from app.config import Settings
from app.integrations.google.gmail.client import GmailApiClient, GmailApiError, _parse_message
from app.integrations.google.gmail.mcp_client import GmailMCPError
from app.integrations.google.gmail.schemas import (
    GmailAttachmentInput,
    GmailMessage,
    GmailMessageInput,
)


def message(part):
    return {"id": "message1", "threadId": "thread1", "payload": part}


@pytest.mark.parametrize(
    "part,expected",
    [
        ({"mimeType": "text/plain", "body": {"data": encoded("Plain content")}}, "Plain content"),
        (
            {
                "mimeType": "text/html",
                "body": {"data": encoded("<p>HTML content</p><script>bad()</script>")},
            },
            "HTML content",
        ),
        (
            {
                "mimeType": "multipart/alternative",
                "parts": [
                    {"mimeType": "text/plain", "body": {"data": encoded("Preferred plain")}},
                    {"mimeType": "text/html", "body": {"data": encoded("<p>HTML fallback</p>")}},
                ],
            },
            "Preferred plain",
        ),
        (
            {
                "mimeType": "multipart/mixed",
                "parts": [
                    {
                        "mimeType": "multipart/alternative",
                        "parts": [
                            {"mimeType": "text/plain", "body": {"data": encoded("Nested content")}}
                        ],
                    }
                ],
            },
            "Nested content",
        ),
        (
            {
                "mimeType": "application/pdf",
                "filename": "fixture.pdf",
                "body": {"attachmentId": "a" * 404},
            },
            None,
        ),
        ({"mimeType": "text/plain", "body": {}}, None),
        ({"body": {"data": encoded("Default MIME type")}}, "Default MIME type"),
        ({"mimeType": "text/plain", "body": {"data": ""}}, ""),
        (
            {
                "mimeType": "multipart/alternative",
                "parts": [
                    {"mimeType": "text/plain", "body": {"data": ""}},
                    {"mimeType": "text/html", "body": {"data": encoded("<p>Useful HTML</p>")}},
                ],
            },
            "Useful HTML",
        ),
    ],
)
async def test_valid_mime_shapes_roundtrip_through_actual_mcp(part, expected):
    _, _, client, _, http = stack(lambda _: httpx.Response(200, json=message(part)))
    async with http:
        result = await client.get_message(GmailMessageInput(message_id="message1"))
        assert (result.body_text.text.strip() if result.body_text else None) == expected
        assert GmailMessage.model_validate_json(result.model_dump_json()) == result
        assert "<script>" not in (result.body_html.text if result.body_html else "")


async def test_live_shape_long_attachment_id_retained_without_download():
    raw = raw_message(attachment_count=1)
    raw["payload"]["parts"][1]["body"]["attachmentId"] = "a" * 404
    calls = []

    def provider(request):
        calls.append(request.url.path)
        return httpx.Response(200, json=raw)

    _, _, client, _, http = stack(provider)
    async with http:
        result = await client.get_message(GmailMessageInput(message_id="message1"))
        assert result.body_text.text == "Safe email body"
        assert result.attachments[0].attachment_id == "a" * 404
        assert len(calls) == 1
    assert GmailAttachmentInput(message_id="message1", attachment_id="a" * 404)
    with pytest.raises(ValidationError):
        GmailAttachmentInput(message_id="message1", attachment_id="a" * 4097)


async def test_external_text_body_is_resolved_but_named_text_attachment_is_not():
    raw = message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                {"mimeType": "text/plain", "body": {"attachmentId": "b" * 404}},
                {
                    "mimeType": "text/plain",
                    "filename": "private.txt",
                    "body": {"attachmentId": "a" * 404},
                },
            ],
        }
    )
    paths = []
    content = b"External body content"

    def provider(request):
        paths.append(request.url.path)
        if "/attachments/" in request.url.path:
            assert request.url.path.endswith("b" * 404)
            return httpx.Response(
                200,
                json={
                    "size": len(content),
                    "data": base64.urlsafe_b64encode(content).decode().rstrip("="),
                },
            )
        return httpx.Response(200, json=raw)

    _, _, client, _, http = stack(provider)
    async with http:
        result = await client.get_message(GmailMessageInput(message_id="message1"))
        assert result.body_text.text == content.decode()
        assert len(result.attachments) == 1 and result.attachments[0].filename.text == "private.txt"
        assert len(paths) == 2


async def test_thread_keeps_readable_messages_and_identifies_failed_member():
    from app.integrations.google.gmail.schemas import GmailThreadInput

    raw = {
        "id": "thread1",
        "messages": [raw_message(), {"id": "message2", "threadId": "thread1", "payload": []}],
    }
    _, _, client, _, http = stack(lambda _: httpx.Response(200, json=raw))
    async with http:
        result = await client.get_thread(GmailThreadInput(thread_id="thread1"))
        assert len(result.messages) == 1
        assert result.failures[0].message_id == "message2"
        assert result.failures[0].code == "GMAIL_MALFORMED_RESPONSE"


async def test_attachment_metadata_does_not_fetch_external_body():
    raw = message({"mimeType": "text/plain", "body": {"attachmentId": "b" * 404}})
    requests = []

    def provider(request):
        requests.append(request.url.path)
        assert "/attachments/" not in request.url.path
        return httpx.Response(200, json=raw)

    _, _, client, _, http = stack(provider)
    async with http:
        result = await client.list_attachment_metadata(GmailMessageInput(message_id="message1"))
        assert result.attachments == ()
        assert len(requests) == 1


def test_charset_and_malformed_data_diagnostics_do_not_log_content(caplog):
    raw = message(
        {
            "mimeType": "text/plain",
            "headers": [{"name": "Content-Type", "value": "text/plain; charset=iso-8859-1"}],
            "body": {"data": base64.urlsafe_b64encode("café".encode("latin-1")).decode()},
        }
    )
    assert _parse_message(raw, include_body=True).body_text.text == "café"
    invalid = raw_message(body="PRIVATE_BODY", filename="PRIVATE_FILENAME", attachment_count=1)
    invalid["payload"]["parts"][1]["body"]["attachmentId"] = "a" * 4097
    with pytest.raises(GmailApiError, match="GMAIL_MALFORMED_RESPONSE"):
        _parse_message(invalid, include_body=True)
    assert "PRIVATE_BODY" not in caplog.text and "PRIVATE_FILENAME" not in caplog.text
    event = next(
        record for record in caplog.records if record.message == "gmail_message_parse_failed"
    )
    assert event.safe_metadata["field"] == "payload.parts.body.attachmentId"


@pytest.mark.parametrize(
    "raw",
    [
        {"id": "message1", "threadId": "thread1", "payload": []},
        message({"mimeType": "text/plain", "body": {"data": "%%%"}}),
        message({"mimeType": "text/plain", "body": {"data": 12}}),
        message({"mimeType": "multipart/mixed", "parts": [False]}),
    ],
)
async def test_invalid_messages_remain_typed_failures(raw):
    _, _, client, _, http = stack(lambda _: httpx.Response(200, json=raw))
    async with http:
        with pytest.raises(GmailMCPError, match="GMAIL_MALFORMED_RESPONSE"):
            await client.get_message(GmailMessageInput(message_id="message1"))


@pytest.mark.parametrize("all_failed", [False, True])
async def test_original_prompt_workflow_partial_results_or_precise_failure(monkeypatch, all_failed):
    prompt = "igris get and email from nazi omer"
    query = _gmail_fetch_request(prompt, SimpleNamespace(), Settings()).query
    assert query == 'from:"nazi omer"'
    models = iter((planner(prompt), specialist("gmail_fetch_messages")))
    monkeypatch.setattr("app.agent_runtime.create_openai_model", lambda _: next(models))

    def provider(request):
        if request.url.path.endswith("/messages"):
            assert request.url.params["q"] == query
            return httpx.Response(
                200,
                json={
                    "messages": [
                        {"id": "message1", "threadId": "thread1"},
                        {"id": "message2", "threadId": "thread2"},
                    ]
                },
            )
        if request.url.path.endswith("message2") or all_failed:
            identifier = "message2" if request.url.path.endswith("message2") else "message1"
            return httpx.Response(
                200, json={"id": identifier, "threadId": "thread2", "payload": []}
            )
        return httpx.Response(200, json=raw_message())

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        monkeypatch.setattr(
            "app.agent_runtime.GmailApiClient", lambda: GmailApiClient(http_client=http)
        )
        runtime = ChatExecutionService(
            settings=Settings(), oauth_service=OAuth(), places_service=None, clock=lambda: NOW
        )
        result = await runtime.execute(objective=prompt, browser_session_id=SESSION)
        if all_failed:
            assert result.status.value == "failed"
            assert result.error.code == "GMAIL_MALFORMED_RESPONSE"
            assert "could not parse" in result.message
            assert result.email is None
        else:
            assert result.status.value == "completed", result.error
            assert (
                len(result.email.messages) == 1
                and result.email.messages[0].body_text == "Safe email body"
            )
            assert result.email.failures[0].message_id == "message2"
            assert "could not be retrieved" in result.message
