"""Service-level workflow concurrency through real local orchestration."""

import asyncio
from datetime import UTC, datetime

import httpx
import pytest
from pydantic import SecretStr
from test_selected_place_workflow import ScriptedModel, planner, structured, tool_call

from app.agent_runtime import ChatExecutionService
from app.config import Settings
from app.contracts import TaskStatus
from app.integrations.google.places.client import PlacesApiClient
from app.integrations.google.places.service import PlacesService


@pytest.mark.asyncio
async def test_concurrent_chat_workflows_share_limit_and_release_after_cancellation(monkeypatch):
    objective = "Find coffee shops in Karachi"
    supervisor_settings, specialist_settings = object(), object()

    def create_model(settings):
        if settings is supervisor_settings:
            return planner(objective)
        assert settings is specialist_settings
        return ScriptedModel(
            responses=[
                tool_call("search_places", {}),
                structured({"summary": "Search complete."}),
            ]
        )

    monkeypatch.setattr("app.agent_runtime.create_openai_model", create_model)
    entered_two, entered_three, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    running = 0
    maximum = 0
    count = 0

    async def provider(request):
        nonlocal running, maximum, count
        running += 1
        count += 1
        maximum = max(maximum, running)
        if count == 2:
            entered_two.set()
        if count == 3:
            entered_three.set()
        try:
            await release.wait()
            return httpx.Response(
                200,
                json={
                    "places": [
                        {
                            "id": "fixture-place",
                            "displayName": {"text": "Fixture Cafe"},
                            "location": {"latitude": 24.86, "longitude": 67.0},
                        }
                    ]
                },
            )
        finally:
            running -= 1

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        service = ChatExecutionService(
            settings=Settings(),
            oauth_service=None,
            places_service=PlacesService(
                client=PlacesApiClient(
                    api_key=SecretStr("fixture-key-not-a-real-secret"),
                    http_client=http,
                )
            ),
            clock=lambda: datetime(2026, 11, 20, tzinfo=UTC),
            supervisor_settings_factory=lambda: supervisor_settings,
            specialist_settings_factory=lambda: specialist_settings,
        )
        tasks = [
            asyncio.create_task(
                service.execute(
                    objective=objective,
                    browser_session_id=None,
                )
            )
            for _ in range(3)
        ]
        try:
            await asyncio.wait_for(entered_two.wait(), 3)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(entered_three.wait(), 0.1)
            assert maximum == 2
            tasks[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[0]
            await asyncio.wait_for(entered_three.wait(), 3)
            assert maximum == 2
            release.set()
            results = await asyncio.wait_for(asyncio.gather(*tasks[1:]), 3)
            assert all(result.status == TaskStatus.COMPLETED for result in results)
        finally:
            release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
