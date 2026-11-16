"""Local-only HTTP foundation; agent orchestration is introduced in Milestone 1."""

import hmac
import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings, get_settings

MAX_REQUEST_BYTES = 16_384


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        })


def configure_logging(level: str) -> None:
    logger = logging.getLogger("igris")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)


class BodyLimitMiddleware:
    """Bound complete request bodies, including requests without Content-Length."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        body_parts: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            part = message.get("body", b"")
            size += len(part)
            if size > self.max_bytes:
                response = JSONResponse({"detail": "Request body too large"}, status_code=413)
                await response(scope, receive, send)
                return
            body_parts.append(part)
            if not message.get("more_body", False):
                break
        body = b"".join(body_parts)
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class ChatResponse(BaseModel):
    status: Literal["unavailable"] = "unavailable"
    message: str = "The assistant is not available yet."


def require_local_token(request: Request) -> None:
    settings: Settings = request.app.state.settings
    secret = settings.local_api_token.get_secret_value() if settings.local_api_token else ""
    if len(secret) < 32:
        raise HTTPException(status_code=503, detail="Chat is not configured")
    authorization = request.headers.get("authorization", "")
    scheme, _, provided = authorization.partition(" ")
    # Compare bytes to handle arbitrary Unicode tokens safely.
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        provided.encode("utf-8"), secret.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "Bearer"})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("igris")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info("application_started")
        yield
        logger.info("application_stopped")

    app = FastAPI(title="Igris API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
        # Pydantic errors may otherwise echo user-provided private content.
        return JSONResponse(status_code=422, content={"detail": "Invalid request"})

    @app.get("/api/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.post("/api/v1/chat", response_model=ChatResponse, dependencies=[Depends(require_local_token)])
    async def chat(_: ChatRequest) -> ChatResponse:
        return ChatResponse()

    return app


app = create_app()
