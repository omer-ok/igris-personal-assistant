"""Async, bounded Gmail REST client.

The fixed Google API origin and read-only GET methods prevent URL or operation
selection by a model. Access tokens exist only in method-local request headers
and are never placed in schemas, exceptions, logs, or return values.
"""

import asyncio
import base64
import json
import logging
import re
from collections.abc import Awaitable, Callable
from email.message import Message
from html import escape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import Field

from app.contracts import Contract
from app.integrations.google.gmail.schemas import (
    GmailAttachmentInput,
    GmailAttachmentMetadata,
    GmailAttachmentMetadataList,
    GmailHeader,
    GmailLabel,
    GmailLabelList,
    GmailListMessagesInput,
    GmailMessage,
    GmailMessageInput,
    GmailMessageMetadata,
    GmailMessagePage,
    GmailMessageReference,
    GmailRetrievalFailure,
    GmailSearchMessagesInput,
    GmailThread,
    GmailThreadInput,
    GmailUntrustedText,
)

GMAIL_API_ORIGIN = "https://gmail.googleapis.com/gmail/v1/users/me"
_HEADER_NAMES = ("From", "To", "Cc", "Subject", "Date", "Message-ID")
_CANONICAL_HEADER_NAMES = {name.lower(): name for name in _HEADER_NAMES}
# Gmail-derived values can reach the generic Personal Tool Registry only after
# these tighter bounds. They leave room for the registry's private receipt and
# wrapper contracts below its 64 KiB output cap.
_MAX_TEXT_BODY_BYTES = 4_096
_MAX_MIME_PARTS = 200
_MAX_MIME_DEPTH = 12
_MAX_HEADER_VALUE_CHARS = 256
_MAX_FILENAME_CHARS = 128
_MAX_LABEL_NAME_CHARS = 64
_MAX_LABEL_IDS = 20
_MAX_ATTACHMENTS = 10
_MAX_LABELS = 50
_MAX_THREAD_SERIALIZED_BYTES = 48_000
_MAX_ATTACHMENT_DOWNLOAD_BYTES = 256_000
_MIME_TYPE_PATTERN = re.compile(r"[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+")

Sleep = Callable[[float], Awaitable[None]]


class GmailClientLimits(Contract):
    """Bound remote response, retry, and per-user concurrency costs."""

    request_timeout_seconds: float = Field(default=10, gt=0, le=60)
    max_response_bytes: int = Field(default=524_288, strict=True, ge=4_096, le=2_000_000)
    max_concurrency: int = Field(default=2, strict=True, ge=1, le=10)
    max_retries: int = Field(default=2, strict=True, ge=0, le=3)
    retry_base_seconds: float = Field(default=1, gt=0, le=10)
    retry_max_seconds: float = Field(default=8, gt=0, le=60)


class GmailApiError(Exception):
    """A safe failure code; upstream bodies, headers, and tokens never escape."""

    def __init__(
        self, code: str, *, retryable: bool = False, field_path: str | None = None
    ) -> None:
        self.code = code
        self.retryable = retryable
        self.field_path = field_path
        super().__init__(code)


class GmailHttpLogRedactionFilter(logging.Filter):
    """Remove Gmail resource paths and queries from httpx access logs.

    Gmail message, thread and attachment IDs, search terms and page tokens can
    reveal mailbox data. Keep only the fixed origin, method and status.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 2:
            return True
        target = args[1]
        try:
            parsed = urlsplit(str(target))
        except ValueError:
            return True
        if parsed.scheme == "https" and parsed.netloc == "gmail.googleapis.com":
            record.args = (*args[:1], f"{parsed.scheme}://{parsed.netloc}/[redacted]", *args[2:])
        return True


class _HTMLTextExtractor(HTMLParser):
    """Small conservative HTML-to-text conversion; scripts/styles are omitted."""

    def __init__(self, max_chars: int) -> None:
        super().__init__(convert_charrefs=True)
        self._max_chars = max_chars
        self._parts: list[str] = []
        self._suppressed_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._suppressed_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._suppressed_depth:
            self._suppressed_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._suppressed_depth or len("".join(self._parts)) >= self._max_chars:
            return
        remaining = self._max_chars - len("".join(self._parts))
        self._parts.append(data[:remaining])

    @property
    def text(self) -> str:
        return "".join(self._parts)


class _SafeEmailHTML(HTMLParser):
    """Allow a small formatting-only subset; discard all attributes and active content."""

    _allowed = frozenset(
        {
            "p",
            "br",
            "div",
            "span",
            "b",
            "strong",
            "i",
            "em",
            "u",
            "s",
            "blockquote",
            "ul",
            "ol",
            "li",
            "h1",
            "h2",
            "h3",
            "h4",
            "pre",
            "code",
            "table",
            "thead",
            "tbody",
            "tr",
            "th",
            "td",
            "hr",
        }
    )
    _suppressed = frozenset(
        {
            "script",
            "style",
            "noscript",
            "iframe",
            "object",
            "embed",
            "svg",
            "math",
            "template",
            "form",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.suppressed: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self.suppressed:
            if tag in self._suppressed:
                self.suppressed.append(tag)
        elif tag in self._suppressed:
            self.suppressed.append(tag)
        elif tag in self._allowed:
            self.parts.append(f"<{tag}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self.suppressed and tag.lower() in {"br", "hr"}:
            self.parts.append(f"<{tag.lower()}>")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.suppressed:
            if tag == self.suppressed[-1]:
                self.suppressed.pop()
        elif tag in self._allowed and tag not in {"br", "hr"}:
            self.parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if not self.suppressed:
            self.parts.append(escape(data))


class GmailApiClient:
    """Typed Gmail read client; attachment bytes stay server-side until authorized."""

    def __init__(
        self,
        *,
        limits: GmailClientLimits | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if not callable(sleep):
            raise TypeError("sleep must be an async callable")
        self.limits = limits or GmailClientLimits()
        self._client = http_client or httpx.AsyncClient(follow_redirects=False)
        self._owns_client = http_client is None
        self._sleep = sleep
        self._semaphore = asyncio.Semaphore(self.limits.max_concurrency)
        logger = logging.getLogger("httpx")
        if not any(isinstance(item, GmailHttpLogRedactionFilter) for item in logger.filters):
            logger.addFilter(GmailHttpLogRedactionFilter())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def search_messages(
        self, access_token: str, request: GmailSearchMessagesInput
    ) -> GmailMessagePage:
        return await self._list_messages(
            access_token,
            query=request.query,
            page_token=request.page_token,
            max_results=request.max_results,
            label_ids=request.label_ids,
            include_spam_trash=request.include_spam_trash,
        )

    async def list_messages(
        self, access_token: str, request: GmailListMessagesInput
    ) -> GmailMessagePage:
        return await self._list_messages(
            access_token,
            query=None,
            page_token=request.page_token,
            max_results=request.max_results,
            label_ids=request.label_ids,
            include_spam_trash=request.include_spam_trash,
        )

    async def get_message_metadata(
        self, access_token: str, request: GmailMessageInput
    ) -> GmailMessageMetadata:
        payload = await self._get_json(
            access_token,
            f"/messages/{_quote_identifier(request.message_id)}",
            {
                "format": "metadata",
                "metadataHeaders": list(_HEADER_NAMES),
            },
        )
        message = _parse_message(payload, include_body=False)
        if message.message_id != request.message_id:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        return message

    async def get_message(self, access_token: str, request: GmailMessageInput) -> GmailMessage:
        payload = await self._get_json(
            access_token,
            f"/messages/{_quote_identifier(request.message_id)}",
            {"format": "full"},
        )
        incomplete = await self._resolve_external_bodies(access_token, payload, request.message_id)
        message = _parse_message(payload, include_body=True)
        if message.message_id != request.message_id:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        return message.model_copy(update={"body_truncated": True}) if incomplete else message

    async def _resolve_external_bodies(self, token: str, payload: dict, message_id: str) -> bool:
        # Only provider-observed text body references within the exact requested
        # message may be read. Named/disposition attachments remain explicit downloads.
        if not isinstance(payload, dict) or payload.get("id") != message_id:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="id")
        stack = [(payload.get("payload"), 0)]
        count = fetched = 0
        incomplete = False
        while stack:
            part, depth = stack.pop()
            count += 1
            if count > _MAX_MIME_PARTS or depth > _MAX_MIME_DEPTH:
                return True
            if not isinstance(part, dict):
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="payload.parts")
            mime = _part_mime_type(part)
            body = part.get("body", {})
            if not isinstance(body, dict):
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="payload.body")
            attachment = body.get("attachmentId")
            filename = part.get("filename", "")
            if _is_attachment_part(part, attachment, filename):
                continue
            if mime in {"text/plain", "text/html"} and attachment and not body.get("data"):
                attachment = _required_identifier(
                    attachment, maximum=4096, field_path="payload.body.attachmentId"
                )
                if fetched >= 8:
                    incomplete = True
                    continue
                fetched += 1
                try:
                    content = await self.get_attachment_bytes(
                        token, GmailAttachmentInput(message_id=message_id, attachment_id=attachment)
                    )
                except GmailApiError as exc:
                    if exc.code != "GMAIL_RESPONSE_TOO_LARGE":
                        raise
                    incomplete = True
                    continue
                part["body"] = {
                    "data": base64.urlsafe_b64encode(content).decode("ascii"),
                    "size": len(content),
                }
            children = part.get("parts", [])
            if not isinstance(children, list):
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="payload.parts")
            stack.extend((child, depth + 1) for child in reversed(children))
        return incomplete

    async def get_thread(self, access_token: str, request: GmailThreadInput) -> GmailThread:
        payload = await self._get_json(
            access_token,
            f"/threads/{_quote_identifier(request.thread_id)}",
            {"format": "full"},
        )
        if not isinstance(payload, dict):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        thread_id = _required_identifier(payload.get("id"))
        if thread_id != request.thread_id:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        truncated = len(raw_messages) > 25
        messages: list[GmailMessage] = []
        failures = []
        for raw_message in raw_messages[:25]:
            identifier = _required_identifier(
                raw_message.get("id") if isinstance(raw_message, dict) else None
            )
            if raw_message.get("threadId") != thread_id:
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="threadId")
            try:
                incomplete = await self._resolve_external_bodies(
                    access_token, raw_message, identifier
                )
                message = _parse_message(raw_message, include_body=True)
            except GmailApiError as exc:
                if exc.code not in {
                    "GMAIL_MALFORMED_RESPONSE",
                    "GMAIL_RESPONSE_TOO_LARGE",
                    "GMAIL_NOT_FOUND",
                }:
                    raise
                failures.append(GmailRetrievalFailure(message_id=identifier, code=exc.code))
                continue
            if incomplete:
                message = message.model_copy(update={"body_truncated": True})
            if message.thread_id != thread_id:
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
            candidate = GmailThread(
                thread_id=thread_id,
                messages=(*messages, message),
                messages_truncated=truncated,
                failures=tuple(failures),
            )
            # A small per-field bound does not sufficiently bound a long
            # thread. Stop before it could exceed the Personal Tool Registry's
            # output limit and say so explicitly rather than fail late.
            if len(candidate.model_dump_json().encode("utf-8")) > _MAX_THREAD_SERIALIZED_BYTES:
                truncated = True
                break
            messages.append(message)
        if failures and not messages:
            raise GmailApiError(failures[0].code)
        return GmailThread(
            thread_id=thread_id,
            messages=tuple(messages),
            messages_truncated=truncated,
            failures=tuple(failures),
        )

    async def list_labels(self, access_token: str) -> GmailLabelList:
        payload = await self._get_json(
            access_token,
            "/labels",
            {"fields": "labels(id,name,type,messagesTotal,threadsTotal)"},
        )
        if not isinstance(payload, dict):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        raw_labels = payload.get("labels", [])
        if not isinstance(raw_labels, list):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        labels_truncated = len(raw_labels) > _MAX_LABELS
        labels: list[GmailLabel] = []
        for raw_label in raw_labels[:_MAX_LABELS]:
            if not isinstance(raw_label, dict):
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
            label_id = _required_identifier(raw_label.get("id"))
            name = _untrusted_text(raw_label.get("name"), _MAX_LABEL_NAME_CHARS)
            label_type = raw_label.get("type")
            if label_type is not None and (
                not isinstance(label_type, str) or not label_type.strip() or len(label_type) > 32
            ):
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
            labels.append(
                GmailLabel(
                    label_id=label_id,
                    name=name,
                    label_type=label_type,
                    messages_total=_nonnegative_int_or_none(raw_label.get("messagesTotal")),
                    threads_total=_nonnegative_int_or_none(raw_label.get("threadsTotal")),
                )
            )
        return GmailLabelList(labels=tuple(labels), labels_truncated=labels_truncated)

    async def list_attachment_metadata(
        self, access_token: str, request: GmailMessageInput
    ) -> GmailAttachmentMetadataList:
        # Gmail attachment content is deliberately never requested through
        # users.messages.attachments.get. The parent message's MIME structure
        # already contains the allowed metadata.
        payload = await self._get_json(
            access_token, f"/messages/{_quote_identifier(request.message_id)}", {"format": "full"}
        )
        message = _parse_message(payload, include_body=True)
        if message.message_id != request.message_id:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="id")
        return GmailAttachmentMetadataList(
            message_id=message.message_id,
            attachments=message.attachments,
            attachments_truncated=message.attachments_truncated,
        )

    async def get_attachment_bytes(self, access_token: str, request: GmailAttachmentInput) -> bytes:
        """Fetch bounded attachment bytes for an independently authorized caller."""
        payload = await self._get_json(
            access_token,
            f"/messages/{_quote_identifier(request.message_id)}/attachments/{_quote_identifier(request.attachment_id)}",
            {},
        )
        data = payload.get("data")
        size = payload.get("size")
        if type(size) is not int or size < 0 or not isinstance(data, str):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        if (
            size > _MAX_ATTACHMENT_DOWNLOAD_BYTES
            or len(data) > ((_MAX_ATTACHMENT_DOWNLOAD_BYTES + 2) // 3) * 4
        ):
            raise GmailApiError("GMAIL_RESPONSE_TOO_LARGE")
        try:
            content = base64.b64decode(
                (data + "=" * (-len(data) % 4)).encode("ascii"), altchars=b"-_", validate=True
            )
        except (UnicodeEncodeError, ValueError):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE") from None
        if len(content) != size:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        return content

    async def _list_messages(
        self,
        access_token: str,
        *,
        query: str | None,
        page_token: str | None,
        max_results: int,
        label_ids: tuple[str, ...],
        include_spam_trash: bool,
    ) -> GmailMessagePage:
        params: dict[str, object] = {
            "maxResults": max_results,
            "includeSpamTrash": str(include_spam_trash).lower(),
            "fields": "messages(id,threadId),nextPageToken,resultSizeEstimate",
        }
        if query is not None:
            params["q"] = query
        if page_token is not None:
            params["pageToken"] = page_token
        if label_ids:
            params["labelIds"] = list(label_ids)
        payload = await self._get_json(access_token, "/messages", params)
        if not isinstance(payload, dict):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        raw_messages = payload.get("messages", [])
        if not isinstance(raw_messages, list) or len(raw_messages) > max_results:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        messages: list[GmailMessageReference] = []
        for raw_message in raw_messages:
            if not isinstance(raw_message, dict):
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
            messages.append(
                GmailMessageReference(
                    message_id=_required_identifier(raw_message.get("id")),
                    thread_id=_required_identifier(raw_message.get("threadId")),
                )
            )
        next_page_token = payload.get("nextPageToken")
        if next_page_token is not None and (
            not isinstance(next_page_token, str)
            or not next_page_token.strip()
            or len(next_page_token) > 1024
        ):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        return GmailMessagePage(
            messages=tuple(messages),
            next_page_token=next_page_token,
            result_size_estimate=_nonnegative_int_or_none(payload.get("resultSizeEstimate")),
        )

    async def _get_json(
        self, access_token: str, path: str, params: dict[str, object]
    ) -> dict[str, Any]:
        if not isinstance(access_token, str) or not access_token or len(access_token) > 8192:
            raise GmailApiError("GMAIL_AUTHORIZATION_REQUIRED")
        for attempt in range(self.limits.max_retries + 1):
            try:
                status, payload, headers = await self._get_once(access_token, path, params)
            except GmailApiError as exc:
                if not exc.retryable or attempt >= self.limits.max_retries:
                    raise
                await self._sleep(self._backoff_seconds(attempt, None))
                continue
            if 200 <= status < 300:
                if not isinstance(payload, dict):
                    raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
                return payload
            retryable = status in {429, 500, 502, 503, 504} or (
                status == 403
                and _error_reason(payload) in {"rateLimitExceeded", "userRateLimitExceeded"}
            )
            if retryable and attempt < self.limits.max_retries:
                await self._sleep(self._backoff_seconds(attempt, headers.get("retry-after")))
                continue
            if status == 401:
                raise GmailApiError("GMAIL_AUTHORIZATION_REQUIRED")
            if status == 403 and _error_reason(payload) == "insufficientPermissions":
                raise GmailApiError("GMAIL_AUTHORIZATION_REQUIRED")
            if status == 404:
                raise GmailApiError("GMAIL_NOT_FOUND")
            if retryable:
                raise GmailApiError(
                    "GMAIL_RATE_LIMITED" if status in {403, 429} else "GMAIL_UPSTREAM_ERROR"
                )
            raise GmailApiError("GMAIL_REQUEST_FAILED")
        raise GmailApiError("GMAIL_UPSTREAM_ERROR")

    async def _get_once(
        self, access_token: str, path: str, params: dict[str, object]
    ) -> tuple[int, object, dict[str, str]]:
        try:
            async with self._semaphore:
                async with asyncio.timeout(self.limits.request_timeout_seconds):
                    async with self._client.stream(
                        "GET",
                        f"{GMAIL_API_ORIGIN}{path}",
                        params=params,
                        headers={
                            "Authorization": f"Bearer {access_token}",
                            "Accept": "application/json",
                        },
                    ) as response:
                        content_length = response.headers.get("content-length")
                        if content_length is not None:
                            try:
                                if int(content_length) > self.limits.max_response_bytes:
                                    raise GmailApiError("GMAIL_RESPONSE_TOO_LARGE")
                            except ValueError:
                                raise GmailApiError("GMAIL_MALFORMED_RESPONSE") from None
                        chunks: list[bytes] = []
                        size = 0
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > self.limits.max_response_bytes:
                                raise GmailApiError("GMAIL_RESPONSE_TOO_LARGE")
                            chunks.append(chunk)
                        raw = b"".join(chunks)
                        headers = {key.lower(): value for key, value in response.headers.items()}
                        status = response.status_code
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise GmailApiError("GMAIL_TIMEOUT", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise GmailApiError("GMAIL_NETWORK_ERROR", retryable=True) from exc
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            # Error bodies are not trusted data and Gmail is allowed to send a
            # blank or non-JSON 401. Preserve the HTTP status so credential
            # invalidation still happens; successful responses require JSON.
            if not 200 <= status < 300:
                payload = {}
            else:
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE") from None
        return status, payload, headers

    def _backoff_seconds(self, attempt: int, retry_after: str | None) -> float:
        if retry_after is not None:
            try:
                parsed = float(retry_after)
            except ValueError:
                parsed = 0
            if parsed > 0:
                return min(parsed, self.limits.retry_max_seconds)
        return min(self.limits.retry_base_seconds * (2**attempt), self.limits.retry_max_seconds)


def _quote_identifier(value: str) -> str:
    return quote(value, safe="")


def _required_identifier(
    value: object, *, maximum: int = 256, field_path: str = "identifier"
) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > maximum
        or any(
            not character.isascii() or not (character.isalnum() or character in "_-")
            for character in value
        )
    ):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path=field_path)
    return value


def _nonnegative_int_or_none(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    try:
        parsed = int(value)
    except ValueError:
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE") from None
    if parsed < 0:
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    return parsed


def _untrusted_text(value: object, max_chars: int) -> GmailUntrustedText:
    if not isinstance(value, str):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    return GmailUntrustedText(text=value[:max_chars], truncated=len(value) > max_chars)


def _error_reason(payload: object) -> str | None:
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    errors = error.get("errors")
    if not isinstance(errors, list):
        return None
    for item in errors:
        if isinstance(item, dict) and isinstance(item.get("reason"), str):
            return item["reason"]
    return None


def _parse_message(payload: object, *, include_body: bool) -> GmailMessage | GmailMessageMetadata:
    try:
        return _parse_message_value(payload, include_body=include_body)
    except GmailApiError as exc:
        logging.getLogger("igris.gmail").warning(
            "gmail_message_parse_failed",
            extra={
                "safe_metadata": {
                    "stage": "message_parse",
                    "field": exc.field_path or "message_structure",
                    "code": exc.code,
                }
            },
        )
        raise
    except ValueError:
        logging.getLogger("igris.gmail").warning(
            "gmail_message_parse_failed",
            extra={
                "safe_metadata": {
                    "stage": "model_validation",
                    "code": "GMAIL_MALFORMED_RESPONSE",
                }
            },
        )
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="message_model") from None


def _parse_message_value(
    payload: object, *, include_body: bool
) -> GmailMessage | GmailMessageMetadata:
    if not isinstance(payload, dict):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    message_id = _required_identifier(payload.get("id"))
    thread_id = _required_identifier(payload.get("threadId"))
    raw_labels = payload.get("labelIds", [])
    if not isinstance(raw_labels, list):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    label_ids_truncated = len(raw_labels) > _MAX_LABEL_IDS
    label_ids = tuple(_required_identifier(label) for label in raw_labels[:_MAX_LABEL_IDS])
    snippet = payload.get("snippet")
    if snippet is not None:
        snippet = _untrusted_text(snippet, _MAX_HEADER_VALUE_CHARS)
    raw_part = payload.get("payload")
    if not isinstance(raw_part, dict):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    headers = _parse_headers(raw_part.get("headers", []))
    base = {
        "message_id": message_id,
        "thread_id": thread_id,
        "label_ids": label_ids,
        "label_ids_truncated": label_ids_truncated,
        "headers": headers,
        "snippet": snippet,
        "internal_date_ms": _nonnegative_int_or_none(payload.get("internalDate")),
        "size_estimate": _nonnegative_int_or_none(payload.get("sizeEstimate")),
    }
    if not include_body:
        return GmailMessageMetadata(**base)
    body_text, body_html, body_truncated, attachments, attachments_truncated = _extract_mime(
        raw_part
    )
    return GmailMessage(
        **base,
        body_text=body_text,
        body_html=body_html,
        body_truncated=body_truncated,
        attachments=attachments,
        attachments_truncated=attachments_truncated,
    )


def _parse_headers(raw_headers: object) -> tuple[GmailHeader, ...]:
    if not isinstance(raw_headers, list):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    headers: list[GmailHeader] = []
    seen: set[str] = set()
    for raw_header in raw_headers:
        if not isinstance(raw_header, dict):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        name = raw_header.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        normalized_name = name.lower()
        if normalized_name not in _CANONICAL_HEADER_NAMES or normalized_name in seen:
            continue
        seen.add(normalized_name)
        headers.append(
            GmailHeader(
                name=_CANONICAL_HEADER_NAMES[normalized_name],
                value=_untrusted_text(raw_header.get("value"), _MAX_HEADER_VALUE_CHARS),
            )
        )
    return tuple(headers)


def _extract_mime(
    root: dict[str, Any],
) -> tuple[
    GmailUntrustedText | None,
    GmailUntrustedText | None,
    bool,
    tuple[GmailAttachmentMetadata, ...],
    bool,
]:
    plain_bodies: list[GmailUntrustedText] = []
    html_bodies: list[GmailUntrustedText] = []
    formatted_html: list[GmailUntrustedText] = []
    attachments: list[GmailAttachmentMetadata] = []
    stack: list[tuple[dict[str, Any], int]] = [(root, 0)]
    seen_parts = 0
    body_truncated = False
    attachments_truncated = False
    while stack:
        part, depth = stack.pop()
        seen_parts += 1
        if seen_parts > _MAX_MIME_PARTS or depth > _MAX_MIME_DEPTH:
            body_truncated = True
            break
        mime_type = _part_mime_type(part)
        body = part.get("body", {})
        if not isinstance(body, dict):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        attachment_id = body.get("attachmentId")
        filename = part.get("filename", "")
        if not isinstance(filename, str):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        if _is_attachment_part(part, attachment_id, filename):
            if attachment_id is not None and not isinstance(attachment_id, str):
                raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
            if len(attachments) < _MAX_ATTACHMENTS:
                attachments.append(
                    GmailAttachmentMetadata(
                        attachment_id=(
                            _required_identifier(
                                attachment_id,
                                maximum=4096,
                                field_path="payload.parts.body.attachmentId",
                            )
                            if attachment_id is not None
                            else None
                        ),
                        filename=_untrusted_text(filename, _MAX_FILENAME_CHARS),
                        mime_type=_validated_mime_type(mime_type),
                        size_bytes=_nonnegative_int_or_none(body.get("size")),
                    )
                )
            else:
                attachments_truncated = True
            # Never inspect or decode attachment bytes, even where Gmail has
            # inlined a small text attachment in the message MIME response.
            # Do not descend into a multipart attachment container either.
            continue
        data = body.get("data")
        if data is not None and not isinstance(data, str):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="payload.body.data")
        if isinstance(data, str) and mime_type.lower() in {"text/plain", "text/html"}:
            decoded, truncated, formatted = _decode_text_part(data, mime_type, _part_charset(part))
            body_truncated = body_truncated or truncated
            if mime_type.lower() == "text/plain":
                plain_bodies.append(decoded)
            else:
                html_bodies.append(decoded)
                if formatted is not None:
                    formatted_html.append(formatted)
                    body_truncated = body_truncated or formatted.truncated
        elif data is not None and not isinstance(data, str):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        child_parts = part.get("parts", [])
        if not isinstance(child_parts, list):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        if any(not isinstance(child, dict) for child in child_parts):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        stack.extend((child, depth + 1) for child in reversed(child_parts))
    if any(part.text.strip() for part in plain_bodies):
        selected = _combine_text(plain_bodies)
    elif html_bodies:
        selected = _combine_text(html_bodies)
    elif plain_bodies:
        selected = _combine_text(plain_bodies)
    else:
        selected = None
    selected_html = _combine_text(formatted_html) if formatted_html else None
    return (
        selected,
        selected_html,
        body_truncated
        or (selected.truncated if selected else False)
        or (selected_html.truncated if selected_html else False),
        tuple(attachments),
        attachments_truncated,
    )


def _is_attachment_part(part: dict[str, Any], attachment_id: object, filename: str) -> bool:
    if filename or (
        attachment_id is not None and _part_mime_type(part) not in {"text/plain", "text/html"}
    ):
        return True
    raw_headers = part.get("headers", [])
    if not isinstance(raw_headers, list):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    for raw_header in raw_headers:
        if not isinstance(raw_header, dict):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        name = raw_header.get("name")
        value = raw_header.get("value")
        if not isinstance(name, str) or not isinstance(value, str):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        if name.lower() == "content-disposition" and "attachment" in value.lower():
            return True
    return False


def _part_mime_type(part: dict[str, Any]) -> str:
    value = part.get("mimeType")
    if value is None or value == "":
        headers = part.get("headers", [])
        if not isinstance(headers, list):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="payload.headers")
        for header in headers:
            if (
                isinstance(header, dict)
                and str(header.get("name", "")).lower() == "content-type"
                and isinstance(header.get("value"), str)
            ):
                message = Message()
                message["content-type"] = header["value"][:1024]
                return message.get_content_type().lower()
        return "text/plain"
    if not isinstance(value, str):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="payload.mimeType")
    return _validated_mime_type(value).lower()


def _validated_mime_type(value: str) -> str:
    if len(value) > 256 or _MIME_TYPE_PATTERN.fullmatch(value) is None:
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    return value


def _part_charset(part: dict[str, Any]) -> str:
    headers = part.get("headers", [])
    if not isinstance(headers, list):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
    for header in headers:
        if not isinstance(header, dict):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        name, value = header.get("name"), header.get("value")
        if not isinstance(name, str) or not isinstance(value, str):
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE")
        if name.casefold() == "content-type":
            message = Message()
            message["content-type"] = value[:1024]
            return message.get_content_charset("utf-8") or "utf-8"
    return "utf-8"


def _decode_text_part(
    data: str, mime_type: str, charset: str = "utf-8"
) -> tuple[GmailUntrustedText, bool, GmailUntrustedText | None]:
    maximum_encoded = ((_MAX_TEXT_BODY_BYTES + 2) // 3) * 4 + 4
    oversized = len(data) > maximum_encoded
    if oversized:
        data = data[: (_MAX_TEXT_BODY_BYTES // 3) * 4]
    padded = data + "=" * (-len(data) % 4)
    try:
        decoded = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
    except (UnicodeEncodeError, ValueError):
        raise GmailApiError("GMAIL_MALFORMED_RESPONSE", field_path="payload.body.data") from None
    if len(decoded) > _MAX_TEXT_BODY_BYTES:
        decoded = decoded[:_MAX_TEXT_BODY_BYTES]
        truncated = True
    else:
        truncated = oversized
    try:
        text = decoded.decode(charset, errors="replace")
    except LookupError:
        text = decoded.decode("utf-8", errors="replace")
    formatted = None
    if mime_type.lower() == "text/html":
        parser = _HTMLTextExtractor(_MAX_TEXT_BODY_BYTES)
        safe_html = _SafeEmailHTML()
        try:
            parser.feed(text)
            parser.close()
            safe_html.feed(text)
            safe_html.close()
        except Exception:  # noqa: BLE001 - malformed email HTML is untrusted data
            raise GmailApiError("GMAIL_MALFORMED_RESPONSE") from None
        text = parser.text
        html_text = "".join(safe_html.parts)
        formatted = GmailUntrustedText(
            text=html_text[:_MAX_TEXT_BODY_BYTES],
            truncated=truncated or len(html_text) > _MAX_TEXT_BODY_BYTES,
        )
    return GmailUntrustedText(text=text, truncated=truncated), truncated, formatted


def _combine_text(parts: list[GmailUntrustedText]) -> GmailUntrustedText:
    combined = "\n".join(part.text for part in parts)
    truncated = any(part.truncated for part in parts) or len(combined) > _MAX_TEXT_BODY_BYTES
    return GmailUntrustedText(text=combined[:_MAX_TEXT_BODY_BYTES], truncated=truncated)
