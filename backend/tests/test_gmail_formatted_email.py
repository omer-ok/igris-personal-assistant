"""Exercise untrusted Gmail HTML through the actual bounded parser."""

import base64

import httpx
import pytest

from app.email_workspace import EmailSelections, _message
from app.integrations.google.gmail.client import GmailApiClient, GmailApiError, _parse_message
from app.integrations.google.gmail.schemas import GmailAttachmentInput


def encoded(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def test_nested_alternative_keeps_safe_formatting_without_active_content():
    html = (
        '<p onclick="alert(1)">Hello <strong>there</strong>'
        '<img src="https://tracker.invalid/pixel"><a href="javascript:alert(1)">click</a>'
        "<script>alert(1)</script><style>body{display:none}</style>"
        "<svg><script>alert(2)</script></svg></p>"
    )
    result = _parse_message(
        {
            "id": "message1",
            "threadId": "thread1",
            "payload": {
                "mimeType": "multipart/alternative",
                "parts": [
                    {"mimeType": "text/plain", "body": {"data": encoded("Hello there")}},
                    {"mimeType": "text/html", "body": {"data": encoded(html)}},
                ],
            },
        },
        include_body=True,
    )
    assert result.body_text and result.body_text.text == "Hello there"
    assert result.body_html
    output = result.body_html.text
    assert "<p>" in output and "<strong>there</strong>" in output
    assert all(
        value not in output
        for value in ("onclick", "script", "alert", "style", "src=", "href=", "svg")
    )
    assert _message(result).body_html == output


def test_html_entities_are_escaped_in_formatted_projection():
    result = _parse_message(
        {
            "id": "m1",
            "threadId": "t1",
            "payload": {
                "mimeType": "text/html",
                "body": {"data": encoded("<p>&lt;script&gt;hello&lt;/script&gt;</p>")},
            },
        },
        include_body=True,
    )
    assert result.body_html and "&lt;script&gt;hello&lt;/script&gt;" in result.body_html.text
    assert "<script>" not in result.body_html.text


def test_text_part_uses_declared_charset():
    body = base64.urlsafe_b64encode("Café".encode("iso-8859-1")).decode().rstrip("=")
    result = _parse_message(
        {
            "id": "m1",
            "threadId": "t1",
            "payload": {
                "mimeType": "text/plain",
                "headers": [{"name": "Content-Type", "value": "text/plain; charset=iso-8859-1"}],
                "body": {"data": body},
            },
        },
        include_body=True,
    )
    assert result.body_text and result.body_text.text == "Café"


@pytest.mark.asyncio
async def test_attachment_download_validates_size_and_base64_without_leaking_content():
    content = b"sample attachment"
    responses = iter(
        [
            {"data": base64.urlsafe_b64encode(content).decode().rstrip("="), "size": len(content)},
            {"data": "%%%", "size": 3},
            {"data": "", "size": 256001},
            {"data": base64.urlsafe_b64encode(content).decode(), "size": 1},
        ]
    )
    paths = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, json=next(responses))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GmailApiClient(http_client=http)
        request = GmailAttachmentInput(message_id="m1", attachment_id="a1")
        assert await client.get_attachment_bytes("fixture-token", request) == content
        for code in (
            "GMAIL_MALFORMED_RESPONSE",
            "GMAIL_RESPONSE_TOO_LARGE",
            "GMAIL_MALFORMED_RESPONSE",
        ):
            with pytest.raises(GmailApiError, match=code):
                await client.get_attachment_bytes("fixture-token", request)
    assert paths == ["/gmail/v1/users/me/messages/m1/attachments/a1"] * 4


def test_attachment_capability_is_limited_to_observed_message_and_session():
    now = [100.0]
    selections = EmailSelections(clock=lambda: now[0])
    token = selections.issue("session", "conversation", ("m1",), {"m1": ("a1",), "m2": ("a2",)})
    assert token
    assert selections.permits_attachment(token, "session", "conversation", "m1", "a1")
    assert not selections.permits_attachment(token, "other", "conversation", "m1", "a1")
    assert not selections.permits_attachment(token, "session", "other", "m1", "a1")
    assert not selections.permits_attachment(token, "session", "conversation", "m1", "other")
    assert not selections.permits_attachment(token, "session", "conversation", "m2", "a2")
    now[0] += 301
    assert not selections.permits_attachment(token, "session", "conversation", "m1", "a1")
