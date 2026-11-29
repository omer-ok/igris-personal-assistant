"""Bounded Gmail presentation and ephemeral selection capabilities.

Only verified private receipts may be projected. Email text remains untrusted
and is never stored by the selection capability registry.
"""

import secrets
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from threading import Lock
from typing import Any, Protocol

from pydantic import Field

from app.contracts import Contract
from app.integrations.google.gmail.schemas import (
    GmailFetchMessagesOutput,
    GmailGetMessageMetadataOutput,
    GmailGetMessageOutput,
    GmailGetThreadOutput,
    GmailListMessagesOutput,
    GmailMessage,
    GmailMessageMetadata,
    GmailRecentMessagesOutput,
    GmailRetrievalFailure,
    GmailSearchMessagesOutput,
    gmail_messages_digest,
)
from app.receipt_projection import authorized_observations


class EmailAttachment(Contract):
    attachment_id: str | None = None
    filename: str
    mime_type: str
    size_bytes: int | None = None


class EmailMessage(Contract):
    message_id: str
    thread_id: str
    sender: str | None = None
    subject: str | None = None
    recipients: str | None = None
    date: str | None = None
    snippet: str | None = None
    body_text: str | None = None
    body_html: str | None = None
    body_truncated: bool = False
    labels: tuple[str, ...] | None = None
    attachments: tuple[EmailAttachment, ...] | None = None


class EmailWorkspaceResult(Contract):
    messages: tuple[EmailMessage, ...] = Field(max_length=50)
    has_more: bool = False
    failures: tuple[GmailRetrievalFailure, ...] = Field(default=(), max_length=50)


def _message(value: GmailMessageMetadata) -> EmailMessage:
    headers = {header.name.casefold(): header.value.text for header in value.headers}
    body = getattr(value, "body_text", None)
    attachments = getattr(value, "attachments", None)
    return EmailMessage(
        message_id=value.message_id,
        thread_id=value.thread_id,
        sender=headers.get("from"),
        subject=headers.get("subject"),
        recipients=headers.get("to"),
        date=headers.get("date"),
        snippet=value.snippet.text if value.snippet is not None else None,
        body_text=body.text if body is not None else None,
        body_html=value.body_html.text if getattr(value, "body_html", None) is not None else None,
        body_truncated=bool(getattr(value, "body_truncated", False) or (body and body.truncated)),
        labels=value.label_ids if value.label_ids else None,
        attachments=(
            tuple(
                EmailAttachment(
                    attachment_id=attachment.attachment_id,
                    filename=attachment.filename.text,
                    mime_type=attachment.mime_type,
                    size_bytes=attachment.size_bytes,
                )
                for attachment in attachments
            )
            if attachments is not None
            else None
        ),
    )


_OUTPUTS: dict[str, type[Contract]] = {
    "gmail_recent_message_metadata": GmailRecentMessagesOutput,
    "gmail_search_messages": GmailSearchMessagesOutput,
    "gmail_list_messages": GmailListMessagesOutput,
    "gmail_get_message": GmailGetMessageOutput,
    "gmail_get_message_metadata": GmailGetMessageMetadataOutput,
    "gmail_get_thread": GmailGetThreadOutput,
}


def verified_email_from_run(run: Any) -> EmailWorkspaceResult | None:
    """Project validated output from live, scope-authorized tool receipts."""

    for receipt in reversed(tuple(authorized_observations(run))):
        schema = _OUTPUTS.get(receipt.metadata.tool_name)
        if schema is None or not receipt.output_json:
            continue
        try:
            output = schema.model_validate_json(receipt.output_json)
            if output.evidence != receipt.evidence:
                continue
            if isinstance(output, GmailRecentMessagesOutput):
                return EmailWorkspaceResult(
                    messages=tuple(
                        EmailMessage(
                            message_id=item.message_id,
                            thread_id=item.thread_id,
                            sender=item.sender.text if item.sender else None,
                            subject=item.subject.text if item.subject else None,
                        )
                        for item in output.messages
                    ),
                    has_more=output.has_more,
                )
            if isinstance(output, (GmailSearchMessagesOutput, GmailListMessagesOutput)):
                return EmailWorkspaceResult(
                    messages=tuple(
                        EmailMessage(message_id=item.message_id, thread_id=item.thread_id)
                        for item in output.page.messages
                    ),
                    has_more=output.page.next_page_token is not None,
                )
            if isinstance(output, (GmailGetMessageOutput, GmailGetMessageMetadataOutput)):
                return EmailWorkspaceResult(messages=(_message(output.message),))
            if isinstance(output, GmailGetThreadOutput):
                return EmailWorkspaceResult(
                    messages=tuple(_message(item) for item in output.thread.messages),
                    has_more=output.thread.messages_truncated,
                    failures=output.thread.failures,
                )
        except (TypeError, ValueError, AttributeError):
            continue
    return None


class GmailCaptureResolver(Protocol):
    def resolve(self, digest: str) -> tuple[GmailMessage, ...] | None: ...


def verified_captured_email_from_run(
    run: Any, capture: GmailCaptureResolver
) -> EmailWorkspaceResult | None:
    """Join a private capture only to its successful, authorized receipt digest."""

    for receipt in reversed(tuple(authorized_observations(run))):
        if (
            receipt.metadata.tool_name
            not in {
                "gmail_fetch_messages",
                "gmail_get_message",
            }
            or not receipt.output_json
        ):
            continue
        try:
            output = GmailFetchMessagesOutput.model_validate_json(receipt.output_json)
            if output.evidence != receipt.evidence:
                continue
            messages = capture.resolve(output.capture_sha256)
            if messages is None or gmail_messages_digest(messages) != output.capture_sha256:
                continue
            references = tuple((item.message_id, item.thread_id) for item in output.messages)
            if references != tuple((item.message_id, item.thread_id) for item in messages):
                continue
            return EmailWorkspaceResult(
                messages=tuple(_message(item) for item in messages),
                has_more=output.has_more,
                failures=output.failures,
            )
        except (TypeError, ValueError, AttributeError):
            continue
    return None


class EmailSelections:
    """Short-lived, session/conversation-bound authority for returned IDs only."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = Lock()
        self._entries: OrderedDict[
            str, tuple[str, str, frozenset[str], dict[str, frozenset[str]], float]
        ] = OrderedDict()

    def issue(
        self,
        session: str,
        conversation: str,
        message_ids: tuple[str, ...],
        attachments: Mapping[str, tuple[str, ...]] | None = None,
    ) -> str | None:
        if not message_ids:
            return None
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            self._expire(now)
            while len(self._entries) >= 256:
                self._entries.popitem(last=False)
            allowed_messages = frozenset(message_ids)
            observed_attachments = {
                message_id: frozenset(ids)
                for message_id, ids in (attachments or {}).items()
                if message_id in allowed_messages
            }
            self._entries[token] = (
                session,
                conversation,
                allowed_messages,
                observed_attachments,
                now + 300,
            )
        return token

    def permits(self, token: str, session: str, conversation: str, message_id: str) -> bool:
        now = self._clock()
        with self._lock:
            self._expire(now)
            entry = self._entries.get(token)
            return (
                entry is not None
                and entry[0] == session
                and entry[1] == conversation
                and message_id in entry[2]
            )

    def permits_attachment(
        self, token: str, session: str, conversation: str, message_id: str, attachment_id: str
    ) -> bool:
        now = self._clock()
        with self._lock:
            self._expire(now)
            entry = self._entries.get(token)
            return (
                entry is not None
                and entry[0] == session
                and entry[1] == conversation
                and message_id in entry[2]
                and attachment_id in entry[3].get(message_id, frozenset())
            )

    def _expire(self, now: float) -> None:
        for token, (_, _, _, _, expiry) in tuple(self._entries.items()):
            if expiry <= now:
                del self._entries[token]
