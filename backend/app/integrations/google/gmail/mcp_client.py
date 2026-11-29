"""Typed Personal-Agent-facing client for the dedicated Gmail MCP server."""

import asyncio
from typing import Any, TypeVar

from mcp import Client
from pydantic import BaseModel, ValidationError

from app.activity import emit_tool_event
from app.integrations.google.gmail.schemas import (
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
from app.integrations.google.gmail.service import GmailService
from app.mcp_servers.gmail import build_gmail_mcp_server
from app.runtime import Clock, system_utc_clock

ResultT = TypeVar("ResultT", bound=BaseModel)
_SAFE_TOOL_ERRORS = frozenset(
    {
        "INVALID_INPUT",
        "GMAIL_AUTHORIZATION_REQUIRED",
        "GMAIL_NOT_FOUND",
        "GMAIL_RATE_LIMITED",
        "GMAIL_UPSTREAM_ERROR",
        "GMAIL_TIMEOUT",
        "GMAIL_NETWORK_ERROR",
        "GMAIL_RESPONSE_TOO_LARGE",
        "GMAIL_MALFORMED_RESPONSE",
        "GMAIL_REQUEST_FAILED",
    }
)


class GmailMCPError(Exception):
    """Sanitized MCP error; provider and email data never escape in messages."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class GmailMCPClient:
    """One narrow client per trusted Gmail service/session.

    The Personal Agent sees only methods below. It cannot access the backing
    MCP server object, the Gmail service, browser session, or OAuth service.
    """

    def __init__(
        self, service: GmailService, *, timeout_seconds: float = 15, clock: Clock = system_utc_clock
    ) -> None:
        if not isinstance(service, GmailService):
            raise TypeError("Gmail MCP client requires a trusted GmailService")
        if not 0 < timeout_seconds <= 60:
            raise ValueError("invalid Gmail MCP timeout")
        self._server = build_gmail_mcp_server(service)
        self._timeout_seconds = timeout_seconds
        self._clock = clock

    async def search_messages(self, request: GmailSearchMessagesInput) -> GmailMessagePage:
        return await self._call(
            "gmail_search_messages", request.model_dump(mode="json"), GmailMessagePage
        )

    async def list_messages(self, request: GmailListMessagesInput) -> GmailMessagePage:
        return await self._call(
            "gmail_list_messages", request.model_dump(mode="json"), GmailMessagePage
        )

    async def get_message(self, request: GmailMessageInput) -> GmailMessage:
        return await self._call("gmail_get_message", request.model_dump(mode="json"), GmailMessage)

    async def get_message_metadata(self, request: GmailMessageInput) -> GmailMessageMetadata:
        return await self._call(
            "gmail_get_message_metadata", request.model_dump(mode="json"), GmailMessageMetadata
        )

    async def get_thread(self, request: GmailThreadInput) -> GmailThread:
        return await self._call("gmail_get_thread", request.model_dump(mode="json"), GmailThread)

    async def list_labels(self) -> GmailLabelList:
        return await self._call("gmail_list_labels", {}, GmailLabelList)

    async def list_attachment_metadata(
        self, request: GmailMessageInput
    ) -> GmailAttachmentMetadataList:
        return await self._call(
            "gmail_list_attachment_metadata",
            request.model_dump(mode="json"),
            GmailAttachmentMetadataList,
        )

    async def tool_names(self) -> tuple[str, ...]:
        """Protocol-level discovery used by integration tests and diagnostics only."""

        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    tools = await client.list_tools()
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            raise GmailMCPError("GMAIL_MCP_TIMEOUT") from None
        except Exception:  # noqa: BLE001 - protocol diagnostics must not leak
            raise GmailMCPError("GMAIL_MCP_UNAVAILABLE") from None
        return tuple(tool.name for tool in tools.tools)

    async def _call(
        self, name: str, arguments: dict[str, Any], result_type: type[ResultT]
    ) -> ResultT:
        status = "failed"
        emit_tool_event(name, "started", self._clock())
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    result = await client.call_tool(name, arguments)
            if result.is_error:
                raise GmailMCPError(_safe_tool_error(result, tool_name=name))
            parsed = result_type.model_validate(result.structured_content)
            status = "succeeded"
            return parsed
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except GmailMCPError:
            raise
        except TimeoutError:
            raise GmailMCPError("GMAIL_MCP_TIMEOUT") from None
        except (ValidationError, TypeError, ValueError):
            raise GmailMCPError("GMAIL_MCP_INVALID_RESPONSE") from None
        except Exception:  # noqa: BLE001 - do not expose MCP protocol details
            raise GmailMCPError("GMAIL_MCP_UNAVAILABLE") from None
        finally:
            emit_tool_event(name, status, self._clock())


def _safe_tool_error(result: object, *, tool_name: str) -> str:
    """Preserve only closed, non-sensitive server error codes from MCP text."""

    content = getattr(result, "content", ())
    if isinstance(content, list):
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                value = text.strip()
                # MCP SDK v2 wraps ToolError with the exact tool name. Accept
                # only that fixed prefix and a known closed code; never return
                # arbitrary provider/server text to the model or caller.
                prefix = f"Error executing tool {tool_name}: "
                code = value.removeprefix(prefix)
                if code in _SAFE_TOOL_ERRORS and (value == code or value == prefix + code):
                    return code
    return "GMAIL_TOOL_FAILED"
