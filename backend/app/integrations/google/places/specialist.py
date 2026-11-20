"""Trusted composition of narrow Places tools for one Personal Agent task."""

from collections.abc import Iterable

import httpx
from pydantic import SecretStr

from app.integrations.google.places.client import PlacesApiClient, PlacesClientLimits
from app.integrations.google.places.mcp_client import PlacesMCPClient
from app.integrations.google.places.service import PlacesService
from app.personal.places import PlacesOperation, places_tool_specs
from app.personal.registry import PersonalToolRegistry
from app.runtime import RuntimeContext


class PlacesPersonalToolset:
    """Owns a Places HTTP client behind the Personal Agent's limited registry."""

    def __init__(self, *, registry: PersonalToolRegistry, api_client: PlacesApiClient) -> None:
        self.registry = registry
        self._api_client = api_client

    async def aclose(self) -> None:
        await self._api_client.aclose()


def build_places_personal_toolset(
    *,
    api_key: SecretStr | None,
    operations: Iterable[PlacesOperation],
    runtime_context: RuntimeContext,
    client_limits: PlacesClientLimits | None = None,
    http_client: httpx.AsyncClient | None = None,
    max_calls: int = 20,
    max_concurrency: int = 4,
) -> PlacesPersonalToolset:
    """Create only trusted-server-selected Places tools; API keys stay private."""

    if not isinstance(runtime_context, RuntimeContext):
        raise TypeError("Places tools require a trusted RuntimeContext")
    api_client = PlacesApiClient(api_key=api_key, limits=client_limits, http_client=http_client)
    service = PlacesService(client=api_client)
    return PlacesPersonalToolset(
        registry=PersonalToolRegistry(
            places_tool_specs(
                PlacesMCPClient(service), operations=operations, runtime_context=runtime_context
            ),
            max_calls=max_calls,
            max_concurrency=max_concurrency,
        ),
        api_client=api_client,
    )
