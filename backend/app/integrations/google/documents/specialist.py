"""Trusted composition of selected Google Documents tools for one task."""

from collections.abc import Iterable

import httpx

from app.integrations.google.documents.client import DocumentApiClient, DocumentClientLimits
from app.integrations.google.documents.mcp_client import DocumentMCPClient
from app.integrations.google.documents.service import DocumentCredentialProvider, DocumentService
from app.personal.documents import DocumentOperation, document_tool_specs
from app.personal.registry import PersonalToolRegistry


class DocumentPersonalToolset:
    """Owns a Documents HTTP client behind a narrow selected-tool registry."""

    def __init__(self, *, registry: PersonalToolRegistry, api_client: DocumentApiClient) -> None:
        self.registry = registry
        self._api_client = api_client

    async def aclose(self) -> None:
        await self._api_client.aclose()


def build_document_personal_toolset(
    *,
    oauth: DocumentCredentialProvider,
    browser_session_id: str,
    operations: Iterable[DocumentOperation],
    client_limits: DocumentClientLimits | None = None,
    http_client: httpx.AsyncClient | None = None,
    max_calls: int = 20,
    max_concurrency: int = 4,
) -> DocumentPersonalToolset:
    """Create only the trusted-server-selected read-only Documents tools.

    The resulting registry joins a shared workflow budget when its caller
    binds it. This composition root never grants permissions or exposes a
    session/token through a model-facing type.
    """

    api_client = DocumentApiClient(limits=client_limits, http_client=http_client)
    service = DocumentService(
        oauth=oauth,
        browser_session_id=browser_session_id,
        client=api_client,
    )
    return DocumentPersonalToolset(
        registry=PersonalToolRegistry(
            document_tool_specs(DocumentMCPClient(service), operations=operations),
            max_calls=max_calls,
            max_concurrency=max_concurrency,
        ),
        api_client=api_client,
    )
