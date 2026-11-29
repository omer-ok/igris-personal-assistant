"""Server-bound Gmail operations that acquire OAuth credentials privately."""

import asyncio
import secrets
from collections.abc import Iterable
from typing import Protocol

from app.integrations.google.auth.oauth import OAuthOperationError
from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.gmail.client import GmailApiClient, GmailApiError
from app.integrations.google.gmail.schemas import (
    GmailAttachmentInput,
    GmailAttachmentMetadataList,
    GmailLabelList,
    GmailListMessagesInput,
    GmailMessage,
    GmailMessageInput,
    GmailMessageMetadata,
    GmailMessagePage,
    GmailSearchMessagesInput,
    GmailThread,
    GmailThreadInput,
)


class GmailCredentialProvider(Protocol):
    """Private OAuth interface; no token-bearing type crosses this boundary."""

    async def get_access_token(
        self, *, browser_session_id: str, required_scope_groups: Iterable[ScopeGroup]
    ) -> str: ...

    async def invalidate_access_token(
        self, *, browser_session_id: str, required_scope_groups: Iterable[ScopeGroup]
    ) -> None: ...


class GmailServiceError(Exception):
    """Safe operational code for MCP and registry adapters."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class GmailService:
    """Read-only Gmail service bound to a trusted browser session.

    The browser session ID is supplied at application composition time. It is
    not represented in a Personal Agent tool schema, MCP argument, runtime
    context, report, receipt, model prompt, or HTTP response.
    """

    def __init__(
        self,
        *,
        oauth: GmailCredentialProvider,
        browser_session_id: str,
        client: GmailApiClient,
    ) -> None:
        if not isinstance(browser_session_id, str) or not 32 <= len(browser_session_id) <= 256:
            raise ValueError("a trusted browser session is required")
        self._oauth = oauth
        self._browser_session_id = browser_session_id
        self._client = client

    def is_bound_to_session(self, browser_session_id: str) -> bool:
        """Check session ownership without exposing the service's private session ID."""
        return (
            isinstance(browser_session_id, str)
            and browser_session_id.isascii()
            and self._browser_session_id.isascii()
            and secrets.compare_digest(self._browser_session_id, browser_session_id)
        )

    async def search_messages(self, request: GmailSearchMessagesInput) -> GmailMessagePage:
        return await self._with_credential(
            lambda token: self._client.search_messages(token, request)
        )

    async def list_messages(self, request: GmailListMessagesInput) -> GmailMessagePage:
        return await self._with_credential(lambda token: self._client.list_messages(token, request))

    async def get_message_metadata(self, request: GmailMessageInput) -> GmailMessageMetadata:
        return await self._with_credential(
            lambda token: self._client.get_message_metadata(token, request)
        )

    async def get_message(self, request: GmailMessageInput) -> GmailMessage:
        return await self._with_credential(lambda token: self._client.get_message(token, request))

    async def get_thread(self, request: GmailThreadInput) -> GmailThread:
        return await self._with_credential(lambda token: self._client.get_thread(token, request))

    async def list_labels(self) -> GmailLabelList:
        return await self._with_credential(lambda token: self._client.list_labels(token))

    async def list_attachment_metadata(
        self, request: GmailMessageInput
    ) -> GmailAttachmentMetadataList:
        return await self._with_credential(
            lambda token: self._client.list_attachment_metadata(token, request)
        )

    async def get_attachment_bytes(self, request: GmailAttachmentInput) -> bytes:
        """Fetch bytes only for a caller that has independently authorized the exact attachment."""
        return await self._with_credential(
            lambda token: self._client.get_attachment_bytes(token, request)
        )

    async def _with_credential(self, operation):
        try:
            token = await self._oauth.get_access_token(
                browser_session_id=self._browser_session_id,
                required_scope_groups=(ScopeGroup.GMAIL,),
            )
        except OAuthOperationError as exc:
            # A transient refresh failure does not revoke the user's consent.
            code = (
                "GMAIL_AUTHORIZATION_REQUIRED"
                if exc.code
                in {"reauthorization_required", "invalid_grant", "invalid_browser_session"}
                else "GMAIL_TIMEOUT"
                if exc.code == "oauth_network_timeout"
                else "GMAIL_UPSTREAM_ERROR"
            )
            raise GmailServiceError(code) from None
        try:
            return await operation(token)
        except GmailApiError as exc:
            if exc.code == "GMAIL_AUTHORIZATION_REQUIRED":
                await self._invalidate_after_authorization_failure()
            raise GmailServiceError(exc.code) from None

    async def _invalidate_after_authorization_failure(self) -> None:
        try:
            await self._oauth.invalidate_access_token(
                browser_session_id=self._browser_session_id,
                required_scope_groups=(ScopeGroup.GMAIL,),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - recovery must not leak OAuth internals
            return
