"""Typed Personal-Agent-facing client for the dedicated Documents MCP server."""

import asyncio
from typing import Any, TypeVar

from mcp import Client
from pydantic import BaseModel, ValidationError

from app.integrations.google.documents.schemas import (
    DocumentContentResult,
    DocumentPage,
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
from app.integrations.google.documents.service import DocumentService
from app.mcp_servers.documents import build_documents_mcp_server

ResultT = TypeVar("ResultT", bound=BaseModel)
_SAFE_TOOL_ERRORS = frozenset(
    {
        "INVALID_INPUT",
        "DOCUMENT_AUTHORIZATION_REQUIRED",
        "DOCUMENT_NOT_FOUND",
        "DOCUMENT_NOT_A_GOOGLE_DOC",
        "DOCUMENT_RATE_LIMITED",
        "DOCUMENT_UPSTREAM_ERROR",
        "DOCUMENT_TIMEOUT",
        "DOCUMENT_NETWORK_ERROR",
        "DOCUMENT_RESPONSE_TOO_LARGE",
        "DOCUMENT_MALFORMED_RESPONSE",
        "DOCUMENT_REQUEST_FAILED",
    }
)


class DocumentMCPError(Exception):
    """Sanitized Documents MCP error with no provider response details."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class DocumentMCPClient:
    """Narrow typed client for a single trusted Documents service session."""

    def __init__(self, service: DocumentService, *, timeout_seconds: float = 15) -> None:
        if not isinstance(service, DocumentService):
            raise TypeError("Documents MCP client requires a trusted DocumentService")
        if not 0 < timeout_seconds <= 60:
            raise ValueError("invalid Documents MCP timeout")
        self._server = build_documents_mcp_server(service)
        self._timeout_seconds = timeout_seconds

    async def search_documents(self, request: SearchDocumentsInput) -> DocumentPage:
        return await self._call("search_documents", request.model_dump(mode="json"), DocumentPage)

    async def list_documents(self, request: ListDocumentsInput) -> DocumentPage:
        return await self._call("list_documents", request.model_dump(mode="json"), DocumentPage)

    async def get_document(self, request: GetDocumentInput) -> GoogleDocument:
        return await self._call("get_document", request.model_dump(mode="json"), GoogleDocument)

    async def get_document_metadata(
        self, request: GetDocumentMetadataInput
    ) -> GoogleDocumentMetadata:
        return await self._call(
            "get_document_metadata", request.model_dump(mode="json"), GoogleDocumentMetadata
        )

    async def get_document_content(self, request: GetDocumentContentInput) -> DocumentContentResult:
        return await self._call(
            "get_document_content", request.model_dump(mode="json"), DocumentContentResult
        )

    async def get_document_revision(
        self, request: GetDocumentRevisionInput
    ) -> GoogleDocumentRevision:
        return await self._call(
            "get_document_revision", request.model_dump(mode="json"), GoogleDocumentRevision
        )

    async def tool_names(self) -> tuple[str, ...]:
        """Protocol discovery for deterministic diagnostics and integration tests."""

        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    tools = await client.list_tools()
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            raise DocumentMCPError("DOCUMENT_MCP_TIMEOUT") from None
        except Exception:  # noqa: BLE001 - protocol details must not escape
            raise DocumentMCPError("DOCUMENT_MCP_UNAVAILABLE") from None
        return tuple(tool.name for tool in tools.tools)

    async def _call(
        self, name: str, arguments: dict[str, Any], result_type: type[ResultT]
    ) -> ResultT:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    result = await client.call_tool(name, arguments)
            if result.is_error:
                raise DocumentMCPError(_safe_tool_error(result))
            return result_type.model_validate(result.structured_content)
        except asyncio.CancelledError:
            raise
        except DocumentMCPError:
            raise
        except TimeoutError:
            raise DocumentMCPError("DOCUMENT_MCP_TIMEOUT") from None
        except (ValidationError, TypeError, ValueError):
            raise DocumentMCPError("DOCUMENT_MCP_INVALID_RESPONSE") from None
        except Exception:  # noqa: BLE001 - MCP internals must not escape
            raise DocumentMCPError("DOCUMENT_MCP_UNAVAILABLE") from None


def _safe_tool_error(result: object) -> str:
    content = getattr(result, "content", ())
    if isinstance(content, list):
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip() in _SAFE_TOOL_ERRORS:
                return text.strip()
    return "DOCUMENT_TOOL_FAILED"
