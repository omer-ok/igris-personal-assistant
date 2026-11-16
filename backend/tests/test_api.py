import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app

TOKEN = "test-only-token-0123456789abcdef"


@pytest.fixture
async def client():
    app = create_app(Settings(local_api_token=TOKEN))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


async def test_health(client):
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_chat_requires_authentication_and_returns_placeholder(client):
    for authorization in (None, "Bearer wrong", "Basic wrong"):
        headers = {"Authorization": authorization} if authorization else {}
        response = await client.post("/api/v1/chat", headers=headers, json={"message": "hello"})
        assert response.status_code == 401

    response = await client.post(
        "/api/v1/chat", headers={"Authorization": f"Bearer {TOKEN}"}, json={"message": "hello"}
    )
    assert response.status_code == 200
    assert response.json() == {"status": "unavailable", "message": "The assistant is not available yet."}


async def test_chat_fails_closed_when_token_missing_or_short():
    for token in (None, "short"):
        app = create_app(Settings(local_api_token=token))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/chat", json={"message": "hello"})
        assert response.status_code == 503


async def test_chat_input_is_bounded_and_validation_does_not_echo_content(client):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    for payload in ({"message": "   "}, {"message": "private" * 600}, {"message": "hi", "extra": "private"}):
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


async def test_cors_only_allows_configured_origin(client):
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
    assert Settings(frontend_origin="http://localhost:3000").frontend_origin == "http://localhost:3000"
    for origin in ("*", "http://localhost:3000/path", "https://user:pass@example.com", "invalid"):
        with pytest.raises(ValidationError):
            Settings(frontend_origin=origin)
    with pytest.raises(ValidationError):
        Settings(log_level="NOPE")
