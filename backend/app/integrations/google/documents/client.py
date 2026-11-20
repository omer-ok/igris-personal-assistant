"""Async, bounded Google Docs and Drive metadata read client.

The public methods are a closed set of GET-only operations. OAuth tokens exist
only in method-local headers; document responses are parsed to typed, bounded
contracts before they reach MCP or an agent-facing registry.
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import Field, ValidationError

from app.contracts import Contract
from app.integrations.google.documents.schemas import (
    GOOGLE_DOC_MIME_TYPE,
    DocumentContent,
    DocumentContentResult,
    DocumentPage,
    DocumentParagraph,
    DocumentTable,
    DocumentTableCell,
    DocumentTableRow,
    DocumentTextRun,
    DocumentUnsupportedBlock,
    DocumentUntrustedText,
    GetDocumentContentInput,
    GetDocumentInput,
    GetDocumentMetadataInput,
    GetDocumentRevisionInput,
    GoogleDocument,
    GoogleDocumentMetadata,
    GoogleDocumentRevision,
    ListDocumentsInput,
    SearchDocumentsInput,
)

DRIVE_API_ORIGIN = "https://www.googleapis.com/drive/v3"
DOCS_API_ORIGIN = "https://docs.googleapis.com/v1"
_MAX_DOCUMENTS = 20
_MAX_BLOCKS = 100
_MAX_RUNS = 40
_MAX_RUN_CHARS = 512
_MAX_TABLE_ROWS = 20
_MAX_TABLE_CELLS = 10
_MAX_CELL_PARAGRAPHS = 10
_MAX_CONTENT_SERIALIZED_BYTES = 48_000
_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,256}")
_REVISION_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,512}")
_PAGE_TOKEN_PATTERN = re.compile(r"[^\r\n]{1,1024}")
_ERROR_CODE_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

Sleep = Callable[[float], Awaitable[None]]


class DocumentClientLimits(Contract):
    """Bounds response bytes, timeout, retry, and concurrent upstream reads."""

    request_timeout_seconds: float = Field(default=10, gt=0, le=60)
    max_response_bytes: int = Field(default=524_288, strict=True, ge=4_096, le=2_000_000)
    max_concurrency: int = Field(default=2, strict=True, ge=1, le=10)
    max_retries: int = Field(default=2, strict=True, ge=0, le=3)
    retry_base_seconds: float = Field(default=1, gt=0, le=10)
    retry_max_seconds: float = Field(default=8, gt=0, le=60)


class DocumentApiError(Exception):
    """Closed, non-sensitive failure from the Document API boundary."""

    def __init__(self, code: str, *, retryable: bool = False) -> None:
        self.code = code
        self.retryable = retryable
        super().__init__(code)


class DocumentHttpLogRedactionFilter(logging.Filter):
    """Redact Drive/Docs resource identifiers and query text from httpx logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 2:
            return True
        try:
            parsed = urlsplit(str(args[1]))
        except ValueError:
            return True
        if parsed.scheme == "https" and (
            (parsed.netloc == "www.googleapis.com" and parsed.path.startswith("/drive/v3/"))
            or (parsed.netloc == "docs.googleapis.com" and parsed.path.startswith("/v1/documents"))
        ):
            record.args = (*args[:1], f"{parsed.scheme}://{parsed.netloc}/[redacted]", *args[2:])
        return True


class DocumentApiClient:
    """Read-only Docs/Drive API client with no download or mutation surface."""

    def __init__(
        self,
        *,
        limits: DocumentClientLimits | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if not callable(sleep):
            raise TypeError("sleep must be an async callable")
        self.limits = limits or DocumentClientLimits()
        self._client = http_client or httpx.AsyncClient(follow_redirects=False)
        self._owns_client = http_client is None
        self._sleep = sleep
        self._semaphore = asyncio.Semaphore(self.limits.max_concurrency)
        logger = logging.getLogger("httpx")
        if not any(isinstance(item, DocumentHttpLogRedactionFilter) for item in logger.filters):
            logger.addFilter(DocumentHttpLogRedactionFilter())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def search_documents(
        self, access_token: str, request: SearchDocumentsInput
    ) -> DocumentPage:
        return await self._list_documents(access_token, request, query=request.query)

    async def list_documents(self, access_token: str, request: ListDocumentsInput) -> DocumentPage:
        return await self._list_documents(access_token, request, query=None)

    async def get_document_metadata(
        self, access_token: str, request: GetDocumentMetadataInput
    ) -> GoogleDocumentMetadata:
        payload = await self._request_json(
            access_token,
            DRIVE_API_ORIGIN,
            f"/files/{_quote_identifier(request.document_id)}",
            {"fields": _metadata_fields()},
        )
        metadata = _parse_metadata(payload)
        if metadata.document_id != request.document_id:
            raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
        return metadata

    async def get_document(self, access_token: str, request: GetDocumentInput) -> GoogleDocument:
        return _parse_document(
            await self._document_payload(access_token, request.document_id), request.document_id
        )

    async def get_document_content(
        self, access_token: str, request: GetDocumentContentInput
    ) -> DocumentContentResult:
        document = _parse_document(
            await self._document_payload(access_token, request.document_id), request.document_id
        )
        return DocumentContentResult(
            document_id=document.document_id,
            revision_id=document.revision_id,
            content=document.content,
        )

    async def get_document_revision(
        self, access_token: str, request: GetDocumentRevisionInput
    ) -> GoogleDocumentRevision:
        payload = await self._request_json(
            access_token,
            DRIVE_API_ORIGIN,
            (
                f"/files/{_quote_identifier(request.document_id)}/revisions/"
                f"{_quote_revision_identifier(request.revision_id)}"
            ),
            {"fields": "id,modifiedTime,keepForever,originalFilename"},
        )
        return _parse_revision(payload, request.document_id, request.revision_id)

    async def _list_documents(
        self,
        access_token: str,
        request: ListDocumentsInput | SearchDocumentsInput,
        *,
        query: str | None,
    ) -> DocumentPage:
        clauses = [f"mimeType = '{GOOGLE_DOC_MIME_TYPE}'", "trashed = false"]
        if query is not None:
            clauses.append(f"name contains '{_drive_literal(query)}'")
        payload = await self._request_json(
            access_token,
            DRIVE_API_ORIGIN,
            "/files",
            {
                "q": " and ".join(clauses),
                "corpora": "user",
                "pageSize": request.max_results,
                "pageToken": request.page_token,
                "orderBy": "modifiedTime desc",
                "fields": f"files({_metadata_fields()}),nextPageToken,incompleteSearch",
            },
        )
        raw_files = _required_list(payload, "files")
        if len(raw_files) > request.max_results:
            raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
        documents: list[GoogleDocumentMetadata] = []
        truncated = False
        for raw in raw_files:
            metadata = _parse_metadata(raw)
            candidate = DocumentPage(
                documents=(*documents, metadata),
                next_page_token=_page_token(payload.get("nextPageToken")),
                incomplete_search=_strict_bool(payload.get("incompleteSearch"), default=False),
                documents_truncated=False,
            )
            if len(candidate.model_dump_json().encode("utf-8")) > _MAX_CONTENT_SERIALIZED_BYTES:
                truncated = True
                break
            documents.append(metadata)
        return DocumentPage(
            documents=tuple(documents),
            next_page_token=_page_token(payload.get("nextPageToken")),
            incomplete_search=_strict_bool(payload.get("incompleteSearch"), default=False),
            documents_truncated=truncated,
        )

    async def _document_payload(self, access_token: str, document_id: str) -> dict[str, Any]:
        return await self._request_json(
            access_token,
            DOCS_API_ORIGIN,
            f"/documents/{_quote_identifier(document_id)}",
            # Do not request comments, suggestions, embedded object data, or
            # document tabs. The legacy body is the primary tab; callers are
            # told explicitly when an unsupported structural element is omitted.
            {"includeTabsContent": "false"},
        )

    async def _request_json(
        self,
        access_token: str,
        origin: str,
        path: str,
        params: dict[str, object],
    ) -> dict[str, Any]:
        if origin not in {DRIVE_API_ORIGIN, DOCS_API_ORIGIN}:
            raise DocumentApiError("DOCUMENT_REQUEST_FAILED")
        if not isinstance(access_token, str) or not access_token or len(access_token) > 8_192:
            raise DocumentApiError("DOCUMENT_AUTHORIZATION_REQUIRED")
        for attempt in range(self.limits.max_retries + 1):
            try:
                status, payload, headers = await self._request_once(
                    access_token, origin, path, params
                )
            except DocumentApiError as exc:
                if not exc.retryable or attempt >= self.limits.max_retries:
                    raise
                await self._sleep(self._backoff_seconds(attempt, None))
                continue
            if 200 <= status < 300:
                if not isinstance(payload, dict):
                    raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
                return payload
            retryable = status in {429, 500, 502, 503, 504} or (
                status == 403
                and _error_reason(payload) in {"rateLimitExceeded", "userRateLimitExceeded"}
            )
            if retryable and attempt < self.limits.max_retries:
                await self._sleep(self._backoff_seconds(attempt, headers.get("retry-after")))
                continue
            if status == 401:
                raise DocumentApiError("DOCUMENT_AUTHORIZATION_REQUIRED")
            if status == 404:
                raise DocumentApiError("DOCUMENT_NOT_FOUND")
            if retryable:
                raise DocumentApiError(
                    "DOCUMENT_RATE_LIMITED" if status in {403, 429} else "DOCUMENT_UPSTREAM_ERROR"
                )
            raise DocumentApiError("DOCUMENT_REQUEST_FAILED")
        raise DocumentApiError("DOCUMENT_UPSTREAM_ERROR")

    async def _request_once(
        self,
        access_token: str,
        origin: str,
        path: str,
        params: dict[str, object],
    ) -> tuple[int, object, dict[str, str]]:
        try:
            async with self._semaphore:
                async with asyncio.timeout(self.limits.request_timeout_seconds):
                    async with self._client.stream(
                        "GET",
                        f"{origin}{path}",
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
                                    raise DocumentApiError("DOCUMENT_RESPONSE_TOO_LARGE")
                            except ValueError:
                                raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE") from None
                        chunks: list[bytes] = []
                        size = 0
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > self.limits.max_response_bytes:
                                raise DocumentApiError("DOCUMENT_RESPONSE_TOO_LARGE")
                            chunks.append(chunk)
                        raw = b"".join(chunks)
                        status = response.status_code
                        headers = {key.lower(): value for key, value in response.headers.items()}
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise DocumentApiError("DOCUMENT_TIMEOUT", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise DocumentApiError("DOCUMENT_NETWORK_ERROR", retryable=True) from exc
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if not 200 <= status < 300:
                payload = {}
            else:
                raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE") from None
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


def _metadata_fields() -> str:
    return "id,name,mimeType,createdTime,modifiedTime,headRevisionId,version"


def _quote_identifier(value: str) -> str:
    return quote(value, safe="")


def _quote_revision_identifier(value: str) -> str:
    return quote(value, safe="")


def _drive_literal(value: str) -> str:
    # Drive query values use backslash escaping for apostrophes and backslashes;
    # the surrounding query grammar remains entirely server-owned.
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _required_document_id(value: object) -> str:
    if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    return value


def _required_revision_id(value: object) -> str:
    if not isinstance(value, str) or _REVISION_PATTERN.fullmatch(value) is None:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    return value


def _required_list(payload: dict[str, Any], name: str) -> list[object]:
    value = payload.get(name, [])
    if not isinstance(value, list):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    return value


def _page_token(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _PAGE_TOKEN_PATTERN.fullmatch(value) is None:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    return value


def _strict_bool(value: object, *, default: bool) -> bool:
    if value is None:
        return default
    if type(value) is not bool:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    return value


def _untrusted(value: object, maximum: int) -> DocumentUntrustedText:
    if not isinstance(value, str):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    return DocumentUntrustedText(text=value[:maximum], truncated=len(value) > maximum)


def _optional_untrusted(value: object, maximum: int) -> DocumentUntrustedText | None:
    return None if value is None else _untrusted(value, maximum)


def _parse_metadata(payload: object) -> GoogleDocumentMetadata:
    if not isinstance(payload, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    mime_type = payload.get("mimeType")
    if mime_type != GOOGLE_DOC_MIME_TYPE:
        raise DocumentApiError("DOCUMENT_NOT_A_GOOGLE_DOC")
    try:
        return GoogleDocumentMetadata(
            document_id=_required_document_id(payload.get("id")),
            name=_untrusted(payload.get("name"), 512),
            created_time=payload.get("createdTime"),
            modified_time=payload.get("modifiedTime"),
            head_revision_id=(
                _required_revision_id(payload["headRevisionId"])
                if payload.get("headRevisionId") is not None
                else None
            ),
            version=_strict_positive_int_or_none(payload.get("version")),
        )
    except ValidationError:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE") from None


def _parse_revision(payload: object, document_id: str, revision_id: str) -> GoogleDocumentRevision:
    if not isinstance(payload, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    if _required_revision_id(payload.get("id")) != revision_id:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    try:
        return GoogleDocumentRevision(
            document_id=document_id,
            revision_id=revision_id,
            modified_time=payload.get("modifiedTime"),
            keep_forever=_strict_bool(payload.get("keepForever"), default=False),
            original_filename=_optional_untrusted(payload.get("originalFilename"), 512),
        )
    except ValidationError:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE") from None


def _strict_positive_int_or_none(value: object) -> int | None:
    if value is None:
        return None
    # Drive's JSON representation for its int64 ``version`` can be a string.
    # Accept only canonical ASCII digits, never a coercible float/bool.
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    return value


def _parse_document(payload: object, document_id: str) -> GoogleDocument:
    if (
        not isinstance(payload, dict)
        or _required_document_id(payload.get("documentId")) != document_id
    ):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    body = payload.get("body")
    if not isinstance(body, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    raw_blocks = _required_list(body, "content")
    try:
        return GoogleDocument(
            document_id=document_id,
            title=_untrusted(payload.get("title"), 512),
            revision_id=(
                _required_revision_id(payload["revisionId"])
                if payload.get("revisionId") is not None
                else None
            ),
            content=_parse_content(raw_blocks),
        )
    except ValidationError:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE") from None


def _parse_content(raw_blocks: list[object]) -> DocumentContent:
    blocks: list[DocumentParagraph | DocumentTable | DocumentUnsupportedBlock] = []
    truncated = len(raw_blocks) > _MAX_BLOCKS
    for raw_block in raw_blocks[:_MAX_BLOCKS]:
        block = _parse_block(raw_block)
        candidate = DocumentContent(blocks=(*blocks, block), content_truncated=False)
        if len(candidate.model_dump_json().encode("utf-8")) > _MAX_CONTENT_SERIALIZED_BYTES:
            truncated = True
            break
        blocks.append(block)
    return DocumentContent(blocks=tuple(blocks), content_truncated=truncated)


def _parse_block(value: object) -> DocumentParagraph | DocumentTable | DocumentUnsupportedBlock:
    if not isinstance(value, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    possible = [
        name for name in ("paragraph", "table", "sectionBreak", "tableOfContents") if name in value
    ]
    if len(possible) != 1:
        return DocumentUnsupportedBlock(block_type="unknown")
    kind = possible[0]
    if kind == "paragraph":
        return _parse_paragraph(value["paragraph"])
    if kind == "table":
        return _parse_table(value["table"])
    return DocumentUnsupportedBlock(
        block_type="section_break" if kind == "sectionBreak" else "table_of_contents"
    )


def _parse_paragraph(value: object) -> DocumentParagraph:
    if not isinstance(value, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    elements = value.get("elements", [])
    if not isinstance(elements, list):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    runs: list[DocumentTextRun] = []
    truncated = len(elements) > _MAX_RUNS
    for element in elements[:_MAX_RUNS]:
        if not isinstance(element, dict):
            raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
        text_run = element.get("textRun")
        if text_run is None:
            truncated = True
            continue
        if not isinstance(text_run, dict):
            raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
        style = text_run.get("textStyle", {})
        if not isinstance(style, dict):
            raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
        runs.append(
            DocumentTextRun(
                text=_untrusted(text_run.get("content"), _MAX_RUN_CHARS),
                bold=_strict_bool(style.get("bold"), default=False),
                italic=_strict_bool(style.get("italic"), default=False),
                underline=_strict_bool(style.get("underline"), default=False),
            )
        )
    paragraph_style = value.get("paragraphStyle", {})
    if not isinstance(paragraph_style, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    named_style = _optional_untrusted(paragraph_style.get("namedStyleType"), 128)
    bullet = value.get("bullet")
    if bullet is not None and not isinstance(bullet, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    nesting_level = None
    if bullet is not None and bullet.get("nestingLevel") is not None:
        raw_nesting = bullet["nestingLevel"]
        if type(raw_nesting) is not int or not 0 <= raw_nesting <= 8:
            raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
        nesting_level = raw_nesting
    try:
        return DocumentParagraph(
            runs=tuple(runs),
            named_style=named_style,
            is_list_item=bullet is not None,
            nesting_level=nesting_level,
            content_truncated=truncated,
        )
    except ValidationError:
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE") from None


def _parse_table(value: object) -> DocumentTable:
    if not isinstance(value, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    raw_rows = value.get("tableRows", [])
    if not isinstance(raw_rows, list):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    rows: list[DocumentTableRow] = []
    for raw_row in raw_rows[:_MAX_TABLE_ROWS]:
        if not isinstance(raw_row, dict) or not isinstance(raw_row.get("tableCells", []), list):
            raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
        raw_cells = raw_row.get("tableCells", [])
        cells = tuple(_parse_table_cell(item) for item in raw_cells[:_MAX_TABLE_CELLS])
        rows.append(
            DocumentTableRow(cells=cells, cells_truncated=len(raw_cells) > _MAX_TABLE_CELLS)
        )
    return DocumentTable(rows=tuple(rows), rows_truncated=len(raw_rows) > _MAX_TABLE_ROWS)


def _parse_table_cell(value: object) -> DocumentTableCell:
    if not isinstance(value, dict):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    content = value.get("content", [])
    if not isinstance(content, list):
        raise DocumentApiError("DOCUMENT_MALFORMED_RESPONSE")
    paragraphs: list[DocumentParagraph] = []
    truncated = len(content) > _MAX_CELL_PARAGRAPHS
    for block in content[:_MAX_CELL_PARAGRAPHS]:
        parsed = _parse_block(block)
        if isinstance(parsed, DocumentParagraph):
            paragraphs.append(parsed)
        else:
            # Nested tables/unsupported elements are intentionally omitted and
            # explicitly represented as truncation rather than flattened.
            truncated = True
    return DocumentTableCell(paragraphs=tuple(paragraphs), content_truncated=truncated)


def _error_reason(payload: object) -> str | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("error"), dict):
        return None
    errors = payload["error"].get("errors")
    if not isinstance(errors, list):
        return None
    for item in errors:
        if isinstance(item, dict) and isinstance(item.get("reason"), str):
            return item["reason"]
    return None
