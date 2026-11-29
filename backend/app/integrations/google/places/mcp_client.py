"""Typed Personal-Agent-facing client for the dedicated Places MCP server."""

import asyncio
from typing import Any, TypeVar

from mcp import Client
from pydantic import BaseModel, ValidationError

from app.integrations.google.places.schemas import (
    PlaceDetailsInput,
    PlaceDetailsResponse,
    PlaceHoursInput,
    PlaceHoursResponse,
    PlaceNearbySearchInput,
    PlacePhotosInput,
    PlacePhotosResponse,
    PlaceSearchResponse,
    PlaceTextSearchInput,
)
from app.integrations.google.places.service import PlacesService
from app.mcp_servers.places import build_places_mcp_server

ResultT = TypeVar("ResultT", bound=BaseModel)
_SAFE_TOOL_ERRORS = frozenset(
    {
        "INVALID_INPUT",
        "PLACES_NOT_CONFIGURED",
        "PLACES_AUTHORIZATION_REQUIRED",
        "PLACES_NOT_FOUND",
        "PLACES_RATE_LIMITED",
        "PLACES_UPSTREAM_ERROR",
        "PLACES_TIMEOUT",
        "PLACES_NETWORK_ERROR",
        "PLACES_RESPONSE_TOO_LARGE",
        "PLACES_MALFORMED_RESPONSE",
        "PLACES_MALFORMED_REQUEST",
        "PLACES_REQUEST_FAILED",
        "PLACES_PHOTO_REFERENCE_EXPIRED",
        "PLACES_CLOCK_ERROR",
    }
)


class PlacesMCPError(Exception):
    """Sanitized MCP failure with no provider text, URLs, or key material."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class PlacesMCPClient:
    """Narrow client. The agent cannot discover the server API key or raw client."""

    def __init__(self, service: PlacesService, *, timeout_seconds: float = 15) -> None:
        if not isinstance(service, PlacesService):
            raise TypeError("Places MCP client requires a trusted PlacesService")
        if not 0 < timeout_seconds <= 60:
            raise ValueError("invalid Places MCP timeout")
        self._server = build_places_mcp_server(service)
        self._timeout_seconds = timeout_seconds

    async def search_places(self, request: PlaceTextSearchInput) -> PlaceSearchResponse:
        return await self._call(
            "search_places", request.model_dump(mode="json"), PlaceSearchResponse
        )

    async def nearby_places(self, request: PlaceNearbySearchInput) -> PlaceSearchResponse:
        return await self._call(
            "nearby_places", request.model_dump(mode="json"), PlaceSearchResponse
        )

    async def get_place_details(self, request: PlaceDetailsInput) -> PlaceDetailsResponse:
        return await self._call(
            "get_place_details", request.model_dump(mode="json"), PlaceDetailsResponse
        )

    async def get_place_hours(self, request: PlaceHoursInput) -> PlaceHoursResponse:
        return await self._call(
            "get_place_hours", request.model_dump(mode="json"), PlaceHoursResponse
        )

    async def get_place_photos(self, request: PlacePhotosInput) -> PlacePhotosResponse:
        return await self._call(
            "get_place_photos", request.model_dump(mode="json"), PlacePhotosResponse
        )

    async def tool_names(self) -> tuple[str, ...]:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    tools = await client.list_tools()
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            raise PlacesMCPError("PLACES_MCP_TIMEOUT") from None
        except Exception:  # noqa: BLE001 - MCP internals must not cross this boundary
            raise PlacesMCPError("PLACES_MCP_UNAVAILABLE") from None
        return tuple(tool.name for tool in tools.tools)

    async def _call(
        self, name: str, arguments: dict[str, Any], result_type: type[ResultT]
    ) -> ResultT:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with Client(self._server) as client:
                    result = await client.call_tool(name, arguments)
            if result.is_error:
                raise PlacesMCPError(_safe_tool_error(result))
            return result_type.model_validate(result.structured_content)
        except asyncio.CancelledError:
            raise
        except PlacesMCPError:
            raise
        except TimeoutError:
            raise PlacesMCPError("PLACES_MCP_TIMEOUT") from None
        except (ValidationError, TypeError, ValueError):
            raise PlacesMCPError("PLACES_MCP_INVALID_RESPONSE") from None
        except Exception:  # noqa: BLE001 - MCP protocol details are untrusted
            raise PlacesMCPError("PLACES_MCP_UNAVAILABLE") from None


def _safe_tool_error(result: object) -> str:
    content = getattr(result, "content", ())
    if isinstance(content, list):
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                candidate = text.strip()
                for name in (
                    "search_places",
                    "nearby_places",
                    "get_place_details",
                    "get_place_hours",
                    "get_place_photos",
                ):
                    candidate = candidate.removeprefix(f"Error executing tool {name}: ")
                if candidate in _SAFE_TOOL_ERRORS:
                    return candidate
    return "PLACES_TOOL_FAILED"
