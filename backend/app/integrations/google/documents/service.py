"""Server-bound Google Docs operations with narrow per-operation OAuth checks."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from typing import Protocol, TypeVar

from app.integrations.google.auth.oauth import OAuthOperationError
from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.documents.client import DocumentApiClient, DocumentApiError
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


class DocumentCredentialProvider(Protocol):
    """Private server OAuth interface; token-bearing values never cross it."""

    async def get_access_token(
        self, *, browser_session_id: str, required_scope_groups: Iterable[ScopeGroup]
    ) -> str: ...

    async def invalidate_access_token(
        self, *, browser_session_id: str, required_scope_groups: Iterable[ScopeGroup]
    ) -> None: ...


class DocumentServiceError(Exception):
    """Closed safe code which may cross the local MCP boundary."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


ResultT = TypeVar("ResultT")


class DocumentService:
    """Read-only documents service bound to one trusted browser session.

    Drive metadata scope is used only for discovery, metadata, and revisions;
    document body reads use ``documents.readonly``. Neither the browser session
    nor OAuth client/token is represented in MCP or agent contracts.
    """

    def __init__(
        self,
        *,
        oauth: DocumentCredentialProvider,
        browser_session_id: str,
        client: DocumentApiClient,
    ) -> None:
        if not isinstance(browser_session_id, str) or not 32 <= len(browser_session_id) <= 256:
            raise ValueError("a trusted browser session is required")
        self._oauth = oauth
        self._browser_session_id = browser_session_id
        self._client = client

    async def search_documents(self, request: SearchDocumentsInput) -> DocumentPage:
        return await self._with_credential(
            ScopeGroup.DRIVE_METADATA, lambda token: self._client.search_documents(token, request)
        )

    async def list_documents(self, request: ListDocumentsInput) -> DocumentPage:
        return await self._with_credential(
            ScopeGroup.DRIVE_METADATA, lambda token: self._client.list_documents(token, request)
        )

    async def get_document_metadata(
        self, request: GetDocumentMetadataInput
    ) -> GoogleDocumentMetadata:
        return await self._with_credential(
            ScopeGroup.DRIVE_METADATA,
            lambda token: self._client.get_document_metadata(token, request),
        )

    async def get_document(self, request: GetDocumentInput) -> GoogleDocument:
        return await self._with_credential(
            ScopeGroup.DOCUMENTS, lambda token: self._client.get_document(token, request)
        )

    async def get_document_content(self, request: GetDocumentContentInput) -> DocumentContentResult:
        return await self._with_credential(
            ScopeGroup.DOCUMENTS, lambda token: self._client.get_document_content(token, request)
        )

    async def get_document_revision(
        self, request: GetDocumentRevisionInput
    ) -> GoogleDocumentRevision:
        return await self._with_credential(
            ScopeGroup.DRIVE_METADATA,
            lambda token: self._client.get_document_revision(token, request),
        )

    async def _with_credential(
        self,
        group: ScopeGroup,
        operation: Callable[[str], Awaitable[ResultT]],
    ) -> ResultT:
        try:
            token = await self._oauth.get_access_token(
                browser_session_id=self._browser_session_id,
                required_scope_groups=(group,),
            )
        except OAuthOperationError:
            raise DocumentServiceError("DOCUMENT_AUTHORIZATION_REQUIRED") from None
        try:
            return await operation(token)
        except DocumentApiError as exc:
            if exc.code == "DOCUMENT_AUTHORIZATION_REQUIRED":
                await self._invalidate_after_authorization_failure(group)
            raise DocumentServiceError(exc.code) from None

    async def _invalidate_after_authorization_failure(self, group: ScopeGroup) -> None:
        try:
            await self._oauth.invalidate_access_token(
                browser_session_id=self._browser_session_id,
                required_scope_groups=(group,),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - recovery must not leak OAuth internals
            return
