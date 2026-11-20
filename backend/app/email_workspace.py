"""Bounded Gmail presentation and ephemeral selection capabilities.

Only verified private receipts may be projected. Email text remains untrusted
and is never stored by the selection capability registry.
"""

import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from threading import Lock
from typing import Any

from pydantic import Field

from app.contracts import Contract, EvaluationOutcome, TaskStatus, ToolExecutionStatus
from app.evaluator.core import EvidenceProvenance
from app.integrations.google.gmail.schemas import (
    GmailGetMessageMetadataOutput,
    GmailGetMessageOutput,
    GmailGetThreadOutput,
    GmailListMessagesOutput,
    GmailMessageMetadata,
    GmailRecentMessagesOutput,
    GmailSearchMessagesOutput,
)


class EmailAttachment(Contract):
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
    body_truncated: bool = False
    labels: tuple[str, ...] | None = None
    attachments: tuple[EmailAttachment, ...] | None = None


class EmailWorkspaceResult(Contract):
    messages: tuple[EmailMessage, ...] = Field(max_length=50)
    has_more: bool = False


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
        body_truncated=bool(getattr(value, "body_truncated", False) or (body and body.truncated)),
        labels=value.label_ids if value.label_ids else None,
        attachments=(
            tuple(
                EmailAttachment(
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
    """Expose only values observed by a succeeded, independently verified receipt."""

    if run.response.status != TaskStatus.COMPLETED:
        return None
    for attempt in reversed(tuple(getattr(run, "attempts", ()))):
        details = getattr(attempt, "evaluation_details", None)
        evaluation = getattr(attempt, "evaluation", None)
        if details is None or getattr(evaluation, "outcome", None) != EvaluationOutcome.ACCEPTED:
            continue
        verified = {
            (assessment.execution_id, assessment.reference.model_dump_json())
            for assessment in details.evidence
            if assessment.provenance == EvidenceProvenance.VERIFIED
        }
        for receipt in reversed(details.private_receipts):
            schema = _OUTPUTS.get(receipt.metadata.tool_name)
            if (
                schema is None
                or receipt.metadata.status != ToolExecutionStatus.SUCCEEDED
                or not receipt.output_json
                or not receipt.evidence
                or not all(
                    (receipt.metadata.execution_id, item.model_dump_json()) in verified
                    for item in receipt.evidence
                )
            ):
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
                    )
            except (TypeError, ValueError, AttributeError):
                continue
    return None


class EmailSelections:
    """Short-lived, session/conversation-bound authority for returned IDs only."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = Lock()
        self._entries: OrderedDict[str, tuple[str, str, frozenset[str], float]] = OrderedDict()

    def issue(self, session: str, conversation: str, message_ids: tuple[str, ...]) -> str | None:
        if not message_ids:
            return None
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            self._expire(now)
            while len(self._entries) >= 256:
                self._entries.popitem(last=False)
            self._entries[token] = (session, conversation, frozenset(message_ids), now + 300)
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

    def _expire(self, now: float) -> None:
        for token, (_, _, _, expiry) in tuple(self._entries.items()):
            if expiry <= now:
                del self._entries[token]
