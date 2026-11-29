import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.agent_runtime import ChatEvidence, ChatExecution, ChatHistoryTurn
from app.config import Settings
from app.contracts import TaskStatus
from app.integrations.google.places.schemas import PlaceCoordinate
from app.location_capabilities import LocationCapabilities
from app.main import create_app

TOKEN = "test-only-token-0123456789abcdef"


class CapturingChatExecutor:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.download_calls: list[dict[str, str]] = []

    async def execute(
        self,
        *,
        objective: str,
        browser_session_id: str | None,
        conversation_id: str | None = None,
        history: tuple[ChatHistoryTurn, ...] = (),
        location=None,
        location_capability_token: str | None = None,
        location_hint: str | None = None,
        selected_place_id: str | None = None,
        place_selection_token: str | None = None,
        selected_email_id: str | None = None,
        email_selection_token: str | None = None,
    ) -> ChatExecution:
        self.calls.append(
            {
                "objective": objective,
                "browser_session_id": browser_session_id,
                "conversation_id": conversation_id,
                "history": history,
                "location": location,
                "location_capability_token": location_capability_token,
                "location_hint": location_hint,
            }
        )
        return ChatExecution(
            task_id="task-1",
            conversation_id="conversation-1",
            status=TaskStatus.COMPLETED,
            message="Verified task complete.",
            evidence=(
                ChatEvidence(
                    source_type="fixture", source_id="source-1", description="Fixture evidence"
                ),
            ),
            tools=({"tool_name": "fixture_read", "status": "succeeded"},),
        )

    async def download_email_attachment(self, **kwargs) -> bytes:
        self.download_calls.append(kwargs)
        return b"fixture attachment"


@pytest.fixture
async def client():
    executor = CapturingChatExecutor()
    app = create_app(Settings(local_api_token=TOKEN), chat_executor=executor)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client, executor


async def test_health(client):
    client, _ = client
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_chat_requires_authentication_and_projects_only_safe_workflow_data(client):
    client, executor = client
    for authorization in (None, "Bearer wrong", "Basic wrong"):
        headers = {"Authorization": authorization} if authorization else {}
        response = await client.post("/api/v1/chat", headers=headers, json={"message": "hello"})
        assert response.status_code == 401

    response = await client.post(
        "/api/v1/chat", headers={"Authorization": f"Bearer {TOKEN}"}, json={"message": "hello"}
    )
    assert response.status_code == 200
    assert response.json() == {
        "task_id": "task-1",
        "conversation_id": "conversation-1",
        "status": "completed",
        "message": "Verified task complete.",
        "progress": None,
        "evidence": [
            {"source_type": "fixture", "source_id": "source-1", "description": "Fixture evidence"}
        ],
        "tools": [{"tool_name": "fixture_read", "status": "succeeded"}],
        "error": None,
        "authorization_actions": [],
        "location_request": None,
        "location_context": None,
        "location_capability_token": None,
        "places": None,
        "place_details": None,
        "place_hours": None,
        "place_photos": None,
        "directions_url": None,
        "place_selection_token": None,
        "email": None,
        "email_selection_token": None,
    }
    assert executor.calls == [
        {
            "objective": "hello",
            "browser_session_id": None,
            "conversation_id": None,
            "history": (),
            "location": None,
            "location_capability_token": None,
            "location_hint": None,
        }
    ]


async def test_chat_forwards_only_the_google_http_only_session_to_trusted_executor(client):
    client, executor = client
    session = "s" * 32
    response = await client.post(
        "/api/v1/chat",
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Cookie": f"igris_google_oauth_session={session}; unrelated=private",
        },
        json={"message": "hello"},
    )
    assert response.status_code == 200
    assert executor.calls == [
        {
            "objective": "hello",
            "browser_session_id": session,
            "conversation_id": None,
            "history": (),
            "location": None,
            "location_capability_token": None,
            "location_hint": None,
        }
    ]


async def test_chat_forwards_bounded_ephemeral_context_without_exposing_private_fields(client):
    client, executor = client
    response = await client.post(
        "/api/v1/chat",
        headers={"Authorization": f"Bearer {TOKEN}"},
        json={
            "message": "Find nearby cafes",
            "conversation_id": "conversation-42",
            "history": [{"role": "user", "content": "Hello"}],
            "location": {"latitude": 24.86, "longitude": 67.0},
            "location_hint": "Karachi",
        },
    )
    assert response.status_code == 200
    assert executor.calls == [
        {
            "objective": "Find nearby cafes",
            "browser_session_id": None,
            "conversation_id": "conversation-42",
            "history": (ChatHistoryTurn(role="user", content="Hello"),),
            "location": PlaceCoordinate(latitude=24.86, longitude=67.0),
            "location_capability_token": None,
            "location_hint": "Karachi",
        }
    ]


async def test_chat_fails_closed_when_token_missing_or_short():
    for token in (None, "short"):
        app = create_app(Settings(local_api_token=token))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/chat", json={"message": "hello"})
        assert response.status_code == 503


async def test_chat_input_is_bounded_and_validation_does_not_echo_content(client):
    client, _ = client
    headers = {"Authorization": f"Bearer {TOKEN}"}
    for payload in (
        {"message": "   "},
        {"message": "private" * 600},
        {"message": "hi", "extra": "private"},
    ):
        response = await client.post("/api/v1/chat", headers=headers, json=payload)
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid request"}
        assert "private" not in response.text
    response = await client.post("/api/v1/chat", headers=headers, content=b"x" * 16385)
    assert response.status_code == 413

    async def chunks():
        yield b"x" * 9000
        yield b"x" * 9000

    response = await client.post("/api/v1/chat", headers=headers, content=chunks())
    assert response.status_code == 413


async def test_location_capability_revoke_is_authenticated_and_returns_no_coordinate():
    locations = LocationCapabilities()
    token = locations.issue("conversation-42", PlaceCoordinate(latitude=24.86, longitude=67.0))
    app = create_app(
        Settings(local_api_token=TOKEN),
        chat_executor=CapturingChatExecutor(),
        location_capabilities=locations,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        denied = await client.post(
            "/api/v1/location/revoke",
            json={
                "conversation_id": "conversation-42",
                "location_capability_token": token,
            },
        )
        assert denied.status_code == 401
        response = await client.post(
            "/api/v1/location/revoke",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={
                "conversation_id": "conversation-42",
                "location_capability_token": token,
            },
        )
    assert response.status_code == 200
    assert response.json() == {"revoked": True}
    assert "latitude" not in response.text and "longitude" not in response.text
    assert locations.resolve(token, "conversation-42") is None


async def test_attachment_download_requires_local_and_google_sessions(client):
    client, executor = client
    payload = {
        "conversation_id": "conversation-42",
        "email_selection_token": "x" * 43,
        "message_id": "message_1",
        "attachment_id": "attachment_1",
    }
    missing_google = await client.post(
        "/api/v1/email/attachment",
        headers={"Authorization": f"Bearer {TOKEN}"},
        json=payload,
    )
    assert missing_google.status_code == 401
    response = await client.post(
        "/api/v1/email/attachment",
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Cookie": f"igris_google_oauth_session={'s' * 32}",
        },
        json=payload,
    )
    assert response.status_code == 200
    assert response.content == b"fixture attachment"
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert executor.download_calls == [
        {
            "browser_session_id": "s" * 32,
            "conversation_id": "conversation-42",
            "email_selection_token": "x" * 43,
            "message_id": "message_1",
            "attachment_id": "attachment_1",
        }
    ]


async def test_cors_only_allows_configured_origin(client):
    client, _ = client
    for origin, status in (("http://localhost:3000", 200), ("https://evil.example", 400)):
        response = await client.options(
            "/api/v1/chat",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert response.status_code == status
        if status == 200:
            assert response.headers["access-control-allow-origin"] == origin
        else:
            assert "access-control-allow-origin" not in response.headers


def test_settings_validate_origin_and_log_level():
    assert (
        Settings(frontend_origin="http://localhost:3000").frontend_origin == "http://localhost:3000"
    )
    for origin in ("*", "http://localhost:3000/path", "https://user:pass@example.com", "invalid"):
        with pytest.raises(ValidationError):
            Settings(frontend_origin=origin)
    with pytest.raises(ValidationError):
        Settings(log_level="NOPE")


def test_settings_validate_timezone_and_oauth_environment(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_TIMEZONE=Asia/Karachi\nGOOGLE_OAUTH_ENVIRONMENT=development\n", encoding="utf-8"
    )
    settings = Settings(_env_file=env_file)
    assert settings.app_timezone == "Asia/Karachi"
    assert settings.google_oauth_environment == "development"
    for field, value in (("app_timezone", "not/a-zone"), ("google_oauth_environment", "staging")):
        with pytest.raises(ValidationError):
            Settings(**{field: value})


def test_settings_disable_places_when_browser_and_server_keys_are_reused():
    shared = "a" * 32
    settings = Settings(
        GOOGLE_MAPS_SERVER_API_KEY=shared,
        NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=shared,
    )
    assert settings.google_maps_configured is False
    assert settings.google_maps_keys_are_distinct is False
    distinct = Settings(
        GOOGLE_MAPS_SERVER_API_KEY="a" * 32,
        NEXT_PUBLIC_GOOGLE_MAPS_API_KEY="b" * 32,
    )
    assert distinct.google_maps_configured is True
    assert distinct.google_maps_keys_are_distinct is True
