"""Closed, bounded contracts for read-only Google Docs observations.

All strings returned by Google are explicitly untrusted content. These models
preserve useful document structure without returning arbitrary provider JSON or
silently treating omitted content as complete.
"""

import hashlib
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, StrictBool, StringConstraints

from app.contracts import Contract, EvidenceReference
from app.personal.registry import PersonalToolOutput

GOOGLE_DOC_MIME_TYPE = "application/vnd.google-apps.document"

_DocumentIdentifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=256,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
]
_RevisionIdentifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=512,
        pattern=r"^[A-Za-z0-9._-]+$",
    ),
]
_PageToken = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1024, pattern=r"[^\r\n]+"),
]
_SearchQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=256, pattern=r"[^\r\n]+"),
]
_UntrustedString = Annotated[str, StringConstraints(max_length=2_048)]


class DocumentPageInput(Contract):
    """Bounded pagination for Drive metadata queries."""

    page_token: _PageToken | None = None
    max_results: Annotated[int, Field(strict=True, ge=1, le=20)] = 10


class SearchDocumentsInput(DocumentPageInput):
    """Search document titles only; provider query syntax is never exposed."""

    query: _SearchQuery


class ListDocumentsInput(DocumentPageInput):
    """List accessible Google Docs documents only."""


class DocumentIdInput(Contract):
    document_id: _DocumentIdentifier


class GetDocumentInput(DocumentIdInput):
    """Retrieve a Google Docs document body and supported structure."""


class GetDocumentMetadataInput(DocumentIdInput):
    """Retrieve Drive metadata only, never binary content."""


class GetDocumentContentInput(DocumentIdInput):
    """Extract supported text, table, list, and paragraph structures."""


class GetDocumentRevisionInput(DocumentIdInput):
    revision_id: _RevisionIdentifier


class DocumentUntrustedText(Contract):
    """Text supplied by a document; never executable authority."""

    text: _UntrustedString
    truncated: StrictBool = False


class DocumentTextRun(Contract):
    """A bounded text span retaining non-executable formatting hints."""

    text: DocumentUntrustedText
    bold: StrictBool = False
    italic: StrictBool = False
    underline: StrictBool = False


class DocumentParagraph(Contract):
    kind: Literal["paragraph"] = "paragraph"
    runs: Annotated[tuple[DocumentTextRun, ...], Field(max_length=40)]
    named_style: DocumentUntrustedText | None = None
    is_list_item: StrictBool = False
    nesting_level: Annotated[int, Field(strict=True, ge=0, le=8)] | None = None
    content_truncated: StrictBool = False


class DocumentTableCell(Contract):
    paragraphs: Annotated[tuple[DocumentParagraph, ...], Field(max_length=10)]
    content_truncated: StrictBool = False


class DocumentTableRow(Contract):
    cells: Annotated[tuple[DocumentTableCell, ...], Field(max_length=10)]
    cells_truncated: StrictBool = False


class DocumentTable(Contract):
    kind: Literal["table"] = "table"
    rows: Annotated[tuple[DocumentTableRow, ...], Field(max_length=20)]
    rows_truncated: StrictBool = False


class DocumentUnsupportedBlock(Contract):
    """A recognized but intentionally non-extracted Docs structural element."""

    kind: Literal["unsupported"] = "unsupported"
    block_type: Literal["section_break", "table_of_contents", "unknown"]


DocumentBlock = Annotated[
    DocumentParagraph | DocumentTable | DocumentUnsupportedBlock,
    Field(discriminator="kind"),
]


class DocumentContent(Contract):
    blocks: Annotated[tuple[DocumentBlock, ...], Field(max_length=100)]
    content_truncated: StrictBool = False
    content_is_untrusted: StrictBool = True


class GoogleDocumentMetadata(Contract):
    """Drive metadata for an actual Google Docs file, never another MIME type."""

    document_id: _DocumentIdentifier
    name: DocumentUntrustedText
    mime_type: Literal[GOOGLE_DOC_MIME_TYPE] = GOOGLE_DOC_MIME_TYPE
    created_time: AwareDatetime | None = None
    modified_time: AwareDatetime | None = None
    head_revision_id: _RevisionIdentifier | None = None
    version: Annotated[int, Field(strict=True, ge=1)] | None = None
    content_is_untrusted: StrictBool = True


class GoogleDocument(Contract):
    """Docs API observation with a document-scoped opaque revision ID."""

    document_id: _DocumentIdentifier
    title: DocumentUntrustedText
    revision_id: _RevisionIdentifier | None = None
    content: DocumentContent
    content_is_untrusted: StrictBool = True


class DocumentContentResult(Contract):
    """Content observation retaining its source document and Docs revision."""

    document_id: _DocumentIdentifier
    revision_id: _RevisionIdentifier | None = None
    content: DocumentContent


class GoogleDocumentRevision(Contract):
    """Drive revision metadata only; this phase never downloads revision content."""

    document_id: _DocumentIdentifier
    revision_id: _RevisionIdentifier
    modified_time: AwareDatetime | None = None
    keep_forever: StrictBool = False
    original_filename: DocumentUntrustedText | None = None
    content_is_untrusted: StrictBool = True


class DocumentPage(Contract):
    documents: Annotated[tuple[GoogleDocumentMetadata, ...], Field(max_length=20)]
    next_page_token: _PageToken | None = None
    incomplete_search: StrictBool = False
    documents_truncated: StrictBool = False


class SearchDocumentsOutput(PersonalToolOutput):
    page: DocumentPage


class ListDocumentsOutput(PersonalToolOutput):
    page: DocumentPage


class GetDocumentOutput(PersonalToolOutput):
    document: GoogleDocument


class GetDocumentMetadataOutput(PersonalToolOutput):
    metadata: GoogleDocumentMetadata


class GetDocumentContentOutput(PersonalToolOutput):
    result: DocumentContentResult


class GetDocumentRevisionOutput(PersonalToolOutput):
    revision: GoogleDocumentRevision


def document_evidence(document_id: str, revision_id: str | None = None) -> EvidenceReference:
    """Preserve source document and revision provenance for independent checks."""

    return EvidenceReference(
        source_type="google_document",
        source_id=document_id,
        description=(
            f"Google Docs document observation at revision {revision_id}"
            if revision_id is not None
            else "Google Docs document observation"
        ),
    )


def revision_evidence(document_id: str, revision_id: str) -> EvidenceReference:
    return EvidenceReference(
        source_type="google_document_revision",
        source_id=f"{document_id}:{revision_id}",
        description="Google Drive revision metadata observation",
    )


def document_page_evidence(operation: str, input_json: str) -> EvidenceReference:
    """Tie a listing to a receipt without copying private search text into reports."""

    return EvidenceReference(
        source_type="google_document_page",
        source_id=f"{operation}:{hashlib.sha256(input_json.encode('utf-8')).hexdigest()}",
        description="Google Drive metadata page returned by an authorized read-only operation",
    )
