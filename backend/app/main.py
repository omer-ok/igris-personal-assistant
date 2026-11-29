"""Local-only HTTP foundation; agent orchestration is introduced in Milestone 1."""

import asyncio
import hmac
import json
import logging
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.activity import ActivityEvent, activity_sink
from app.agent_runtime import (
    ChatAuthorizationAction,
    ChatEvidence,
    ChatExecution,
    ChatExecutionService,
    ChatHistoryTurn,
    ChatLocationContext,
    ChatLocationRequest,
    select_capabilities,
)
from app.config import Settings, get_settings
from app.contracts import FailureInfo, TaskStatus
from app.email_workspace import EmailWorkspaceResult
from app.gmail_pending import GmailPending
from app.integrations.google.auth.oauth import (
    DEFAULT_SCOPE_GROUPS,
    DisconnectResult,
    GoogleOAuthService,
    OAuthCallbackResult,
    OAuthOperationError,
)
from app.integrations.google.auth.scopes import ScopeGroup
from app.integrations.google.places.client import PlacesApiClient
from app.integrations.google.places.schemas import (
    PlaceCoordinate,
    PlaceDetailsInput,
    PlaceDetailsResponse,
    PlaceHoursInput,
    PlaceHoursResponse,
    PlaceMapResponse,
    PlacePhotosInput,
    PlacePhotosResponse,
    PlaceTextSearchInput,
    map_response,
)
from app.integrations.google.places.service import PlacesService, PlacesServiceError
from app.location_capabilities import LocationCapabilities
from app.personal.registry import RegistryToolError

MAX_REQUEST_BYTES = 16_384
GOOGLE_OAUTH_SESSION_COOKIE = "igris_google_oauth_session"
GMAIL_COOKIE_MAX_AGE = 365 * 24 * 60 * 60
# The browser hands the HttpOnly session only to local API routes.  The Next
# BFF needs it on ``/api/v1/chat`` to forward the session to FastAPI; it never
# becomes readable from browser JavaScript or part of a model/tool input.
GOOGLE_OAUTH_COOKIE_PATH = "/api/v1"
GOOGLE_OAUTH_CALLBACK_PATH = "/api/v1/integrations/google/callback"

# Fixed, non-sensitive diagnostics only. Provider descriptions, state, codes,
# cookies and credentials must never cross the response or logging boundary.
OAUTH_FAILURES: dict[str, tuple[str, str, str]] = {
    "gmail_storage_unavailable": (
        "GMAIL_STORAGE_UNAVAILABLE",
        "Gmail could not access macOS Keychain. Unlock the login Keychain and allow Igris access, then retry.",
        "storage",
    ),
    "gmail_storage_invalid": (
        "GMAIL_STORAGE_UNAVAILABLE",
        "The saved Gmail credential is invalid. Repair the Igris item in Keychain Access and reconnect.",
        "storage",
    ),
    "gmail_storage_changed": (
        "GMAIL_STORAGE_UNAVAILABLE",
        "Gmail storage changed. Retry with only one backend running.",
        "storage",
    ),
    "gmail_refresh_token_missing": (
        "GMAIL_REFRESH_TOKEN_MISSING",
        "Google did not provide offline Gmail access. Reconnect and grant consent; persistence was not established.",
        "storage",
    ),
    "gmail_account_session_mismatch": (
        "GMAIL_ACCOUNT_SESSION_MISMATCH",
        "Use the browser that connected Gmail to disconnect it first.",
        "session",
    ),
    "gmail_identity_unavailable": (
        "GMAIL_IDENTITY_UNAVAILABLE",
        "Gmail account identity could not be verified. Retry connecting.",
        "identity",
    ),
    "invalid_authorization_state": (
        "OAUTH_STATE_MISMATCH",
        "Authorization expired or did not match this browser. Please reconnect.",
        "state",
    ),
    "authorization_state_expired": (
        "OAUTH_STATE_EXPIRED",
        "Authorization took too long. Please reconnect.",
        "state",
    ),
    "invalid_callback_origin": (
        "OAUTH_REDIRECT_MISMATCH",
        "The authorization callback address does not match the configured redirect.",
        "callback",
    ),
    "oauth_client_configuration_error": (
        "OAUTH_INVALID_CLIENT",
        "Google rejected the configured OAuth client. Check the server configuration.",
        "token_exchange",
    ),
    "invalid_grant": (
        "OAUTH_INVALID_GRANT",
        "Google rejected the authorization grant. Please reconnect.",
        "token_exchange",
    ),
    "token_exchange_failed": (
        "OAUTH_TOKEN_EXCHANGE_FAILED",
        "Google authorization could not be completed. Please retry.",
        "token_exchange",
    ),
    "oauth_network_timeout": (
        "OAUTH_TOKEN_EXCHANGE_FAILED",
        "Google authorization timed out. Please retry.",
        "token_exchange",
    ),
    "oauth_network_failure": (
        "OAUTH_TOKEN_EXCHANGE_FAILED",
        "Google authorization is temporarily unavailable. Please retry.",
        "token_exchange",
    ),
    "oauth_protocol_failure": (
        "OAUTH_TOKEN_EXCHANGE_FAILED",
        "Google authorization returned an invalid response. Please retry.",
        "token_exchange",
    ),
    "scope_not_confirmed": (
        "OAUTH_SCOPE_INSUFFICIENT",
        "Google did not confirm the requested permissions. Please reconnect.",
        "scope",
    ),
}
OAUTH_CALLBACK_FAILED = (
    "OAUTH_CALLBACK_FAILED",
    "Google authorization could not be completed. Please retry.",
    "callback",
)
OAUTH_SESSION_MISSING = (
    "OAUTH_SESSION_MISSING",
    "The browser session is missing. Please reconnect from the dashboard.",
    "session",
)
OAUTH_ACCESS_DENIED = (
    "GOOGLE_ACCESS_DENIED",
    "Google authorization was denied. You can reconnect when ready.",
    "consent",
)
OAUTH_SCOPE_INSUFFICIENT = (
    "OAUTH_SCOPE_INSUFFICIENT",
    "Required permissions were not granted. Please reconnect.",
    "scope",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        # Only explicitly supplied primitive values can enter structured logs.
        # This excludes request content, coordinates, credentials, exceptions,
        # receipts, and upstream payloads by construction.
        metadata = getattr(record, "safe_metadata", None)
        if isinstance(metadata, dict) and all(
            isinstance(key, str) and isinstance(value, (str, int, float, bool, type(None)))
            for key, value in metadata.items()
        ):
            payload["metadata"] = metadata
        return json.dumps(payload)


class OAuthAccessLogRedactionFilter(logging.Filter):
    """Keep one-time authorization codes and state out of Uvicorn access logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 3 or not isinstance(args[2], str):
            return True
        target = args[2]
        try:
            parsed = urlsplit(target)
        except ValueError:
            return True
        if parsed.path == GOOGLE_OAUTH_CALLBACK_PATH and parsed.query:
            record.args = (*args[:2], f"{parsed.path}?redacted", *args[3:])
        return True


def configure_logging(level: str) -> None:
    logger = logging.getLogger("igris")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(item, OAuthAccessLogRedactionFilter) for item in access_logger.filters):
        access_logger.addFilter(OAuthAccessLogRedactionFilter())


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


class LocationCapabilityRevokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=8, max_length=128)
    ]
    location_capability_token: Annotated[
        str, StringConstraints(min_length=32, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    ]


class LocationCapabilityRevokeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    revoked: bool


class EmailAttachmentDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=8, max_length=128)
    ]
    email_selection_token: Annotated[
        str, StringConstraints(min_length=32, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    ]
    message_id: Annotated[
        str, StringConstraints(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_-]+$")
    ]
    attachment_id: Annotated[
        str, StringConstraints(min_length=1, max_length=4096, pattern=r"^[A-Za-z0-9_-]+$")
    ]


class DeviceLocation(PlaceCoordinate):
    accuracy_meters: float | None = Field(default=None, ge=0, le=100_000)
    captured_at: AwareDatetime | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    conversation_id: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=128)]
        | None
    ) = None
    history: tuple[ChatHistoryTurn, ...] = ()
    location: DeviceLocation | None = None
    location_capability_token: (
        Annotated[
            str, StringConstraints(min_length=32, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
        ]
        | None
    ) = None
    location_hint: (
        Annotated[
            str,
            StringConstraints(
                strip_whitespace=True, min_length=1, max_length=160, pattern=r"[^\r\n]+"
            ),
        ]
        | None
    ) = None
    selected_place_id: (
        Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_-]+$")]
        | None
    ) = None
    place_selection_token: (
        Annotated[
            str, StringConstraints(min_length=32, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
        ]
        | None
    ) = None
    selected_email_id: (
        Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_-]+$")]
        | None
    ) = None
    email_selection_token: (
        Annotated[
            str, StringConstraints(min_length=32, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def location_capability_requires_conversation(self) -> "ChatRequest":
        if self.location_capability_token is not None and self.conversation_id is None:
            raise ValueError("location capability requires a conversation")
        return self


class ChatExecutor(Protocol):
    async def execute(
        self,
        *,
        objective: str,
        browser_session_id: str | None,
        conversation_id: str | None = None,
        history: tuple[ChatHistoryTurn, ...] = (),
        location: PlaceCoordinate | None = None,
        location_capability_token: str | None = None,
        location_hint: str | None = None,
        selected_place_id: str | None = None,
        place_selection_token: str | None = None,
        selected_email_id: str | None = None,
        email_selection_token: str | None = None,
    ) -> ChatExecution: ...


class ChatToolStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str
    status: str


class ChatResponse(BaseModel):
    """A deliberately small projection of one completed server workflow."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    conversation_id: str
    status: TaskStatus
    message: str
    progress: dict[str, object] | None = None
    evidence: tuple[ChatEvidence, ...] = ()
    tools: tuple[ChatToolStatus, ...] = ()
    error: FailureInfo | None = None
    authorization_actions: tuple[ChatAuthorizationAction, ...] = ()
    location_request: ChatLocationRequest | None = None
    location_context: ChatLocationContext | None = None
    location_capability_token: str | None = None
    places: PlaceMapResponse | None = None
    place_details: PlaceDetailsResponse | None = None
    place_hours: PlaceHoursResponse | None = None
    place_photos: PlacePhotosResponse | None = None
    directions_url: str | None = None
    place_selection_token: str | None = None
    email: EmailWorkspaceResult | None = None
    email_selection_token: str | None = None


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
        raise HTTPException(
            status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "Bearer"}
        )


def create_app(
    settings: Settings | None = None,
    *,
    google_oauth_service: GoogleOAuthService | None = None,
    places_service: PlacesService | None = None,
    chat_executor: ChatExecutor | None = None,
    location_capabilities: LocationCapabilities | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("igris")
    oauth_service = google_oauth_service
    if oauth_service is None and settings.google_oauth_configured:
        oauth_service = GoogleOAuthService.from_settings(settings)
    places_client: PlacesApiClient | None = None
    if places_service is None and settings.google_maps_configured:
        places_client = PlacesApiClient(api_key=settings.google_maps_server_api_key)
        places_service = PlacesService(client=places_client)
    locations = location_capabilities or LocationCapabilities()
    gmail_pending = GmailPending(
        ttl=settings.google_oauth_state_ttl_seconds, capacity=settings.gmail_pagination_max_entries
    )
    execution_service: ChatExecutor = chat_executor or ChatExecutionService(
        settings=settings,
        oauth_service=oauth_service,
        places_service=places_service,
        location_capabilities=locations,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info("application_started")
        restore = asyncio.create_task(oauth_service.initialize_gmail()) if oauth_service else None
        try:
            yield
        finally:
            if restore is not None:
                restore.cancel()
                try:
                    await restore
                except asyncio.CancelledError:
                    pass
            if oauth_service is not None:
                await oauth_service.aclose()
            if places_client is not None:
                await places_client.aclose()
            logger.info("application_stopped")

    app = FastAPI(title="Igris API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.google_oauth_service = oauth_service
    app.state.places_service = places_service
    app.state.chat_executor = execution_service
    app.state.location_capabilities = locations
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

    @app.get(
        "/api/v1/ready", response_model=HealthResponse, dependencies=[Depends(require_local_token)]
    )
    async def ready() -> HealthResponse:
        """Probe local proxy authentication without invoking an agent."""
        return HealthResponse()

    @app.post(
        "/api/v1/location/revoke",
        response_model=LocationCapabilityRevokeResponse,
        dependencies=[Depends(require_local_token)],
    )
    async def revoke_location(
        request: Request, input_value: LocationCapabilityRevokeRequest
    ) -> LocationCapabilityRevokeResponse:
        """Forget one in-memory device location without returning coordinates."""

        locations: LocationCapabilities = request.app.state.location_capabilities
        revoked = locations.revoke(
            input_value.location_capability_token, input_value.conversation_id
        )
        executor = request.app.state.chat_executor
        if revoked and isinstance(executor, ChatExecutionService):
            executor.forget_place_context(input_value.conversation_id)
        return LocationCapabilityRevokeResponse(revoked=revoked)

    @app.post(
        "/api/v1/email/attachment",
        dependencies=[Depends(require_local_token)],
    )
    async def download_email_attachment(
        request: Request, input_value: EmailAttachmentDownloadRequest
    ) -> Response:
        """Return one explicitly selected, bounded attachment as an opaque download."""

        browser_session_id = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        download = getattr(request.app.state.chat_executor, "download_email_attachment", None)
        if browser_session_id is None:
            raise HTTPException(status_code=401, detail="Google session is required")
        if not callable(download):
            raise HTTPException(status_code=503, detail="Attachment service is unavailable")
        try:
            content = await download(
                browser_session_id=browser_session_id,
                conversation_id=input_value.conversation_id,
                email_selection_token=input_value.email_selection_token,
                message_id=input_value.message_id,
                attachment_id=input_value.attachment_id,
            )
        except asyncio.CancelledError:
            raise
        except RegistryToolError as exc:
            status = 403 if exc.code in {"SCOPE_DENIED", "RECEIPT_INVALID"} else 503
            raise HTTPException(
                status_code=status, detail="Attachment download was not authorized"
            ) from None
        except Exception:  # noqa: BLE001 - provider and OAuth details stay private
            raise HTTPException(
                status_code=503, detail="Attachment download is unavailable"
            ) from None
        return Response(
            content=content,
            media_type="application/octet-stream",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'attachment; filename="gmail-attachment"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.post(
        "/api/v1/chat", response_model=ChatResponse, dependencies=[Depends(require_local_token)]
    )
    async def chat(request: Request, input_value: ChatRequest) -> ChatResponse:
        """Run the authorized workflow without exposing private internals."""

        executor: ChatExecutor = request.app.state.chat_executor
        try:
            result = await executor.execute(
                objective=input_value.message,
                browser_session_id=request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE),
                conversation_id=input_value.conversation_id,
                history=input_value.history,
                location=PlaceCoordinate(
                    latitude=input_value.location.latitude, longitude=input_value.location.longitude
                )
                if input_value.location
                else None,
                location_capability_token=input_value.location_capability_token,
                location_hint=input_value.location_hint,
                selected_place_id=input_value.selected_place_id,
                place_selection_token=input_value.place_selection_token,
                selected_email_id=input_value.selected_email_id,
                email_selection_token=input_value.email_selection_token,
            )
            return ChatResponse.model_validate(result.model_dump(mode="python"))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - executor/provider internals must stay private
            return ChatResponse(
                task_id="unavailable",
                conversation_id="unavailable",
                status=TaskStatus.FAILED,
                message="The supervised task could not be completed.",
                error=FailureInfo(
                    code="WORKFLOW_UNAVAILABLE",
                    message="The supervised task could not be completed.",
                ),
            )

    @app.post(
        "/api/v1/chat/stream",
        response_class=EventSourceResponse,
        dependencies=[Depends(require_local_token)],
    )
    async def chat_stream(request: Request, input_value: ChatRequest):
        """Stream observed activity followed by one authoritative chat result.

        Each POST is one run. Disconnecting cancels it; clients must explicitly
        retry rather than automatically replay a request after interruption.
        """
        queue: asyncio.Queue[ActivityEvent] = asyncio.Queue(maxsize=128)

        def publish(item: ActivityEvent) -> None:
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:
                # Intermediate observability must never block execution; the
                # authoritative final result is carried separately.
                pass

        async def run() -> ChatResponse:
            marker = activity_sink.set(publish)
            try:
                return await chat(request, input_value)
            finally:
                activity_sink.reset(marker)

        task = asyncio.create_task(run())
        waiter: asyncio.Task[ActivityEvent] | None = None
        had_activity = False
        try:
            while not task.done():
                waiter = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait((task, waiter), return_when=asyncio.FIRST_COMPLETED)
                if waiter in done:
                    item = waiter.result()
                    had_activity = True
                    yield ServerSentEvent(
                        event="activity", data=item.model_dump(mode="json"), id=item.event_id
                    )
                else:
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)
                waiter = None
            while not queue.empty():
                item = queue.get_nowait()
                had_activity = True
                yield ServerSentEvent(
                    event="activity", data=item.model_dump(mode="json"), id=item.event_id
                )
            result = await task
            if had_activity:
                final_status = {
                    TaskStatus.COMPLETED: "completed",
                    TaskStatus.NEEDS_APPROVAL: "needs_approval",
                    TaskStatus.NEEDS_REVISION: "needs_revision",
                }.get(result.status, "failed")
                terminal = ActivityEvent(
                    task_id=result.task_id,
                    event_id=uuid4().hex,
                    stage="workflow",
                    status=final_status,
                    timestamp=datetime.now(UTC),
                )
                yield ServerSentEvent(
                    event="activity", data=terminal.model_dump(mode="json"), id=terminal.event_id
                )
            yield ServerSentEvent(event="result", data=result.model_dump(mode="json"))
        finally:
            if waiter is not None:
                waiter.cancel()
            if not task.done():
                task.cancel()
            await asyncio.gather(
                *(item for item in (waiter, task) if item is not None), return_exceptions=True
            )

    def configured_places_service(request: Request) -> PlacesService:
        service: PlacesService | None = request.app.state.places_service
        if service is None:
            raise HTTPException(status_code=503, detail="Places service is not configured")
        return service

    def places_http_error(exc: PlacesServiceError, *, operation: str) -> HTTPException:
        # Provider diagnostics can contain query/location/key details. Keep the
        # public error deliberately closed and map only useful HTTP semantics.
        if exc.code == "PLACES_NOT_FOUND":
            status, detail = 404, "Place was not found"
        elif exc.code == "PLACES_RATE_LIMITED":
            status, detail = 429, "Places service is temporarily limited"
        elif exc.code in {"PLACES_NOT_CONFIGURED", "PLACES_AUTHORIZATION_REQUIRED"}:
            status, detail = 503, "Places service is unavailable"
        elif exc.code in {"PLACES_TIMEOUT", "PLACES_NETWORK_ERROR", "PLACES_UPSTREAM_ERROR"}:
            status, detail = 503, "Places service is temporarily unavailable"
        else:
            status, detail = 502, "Places service returned an invalid response"
        logger.warning(
            "places_operation_failed",
            extra={
                "safe_metadata": {
                    "operation": operation,
                    "failure_code": exc.code,
                    "provider_status": exc.provider_status,
                    "http_status": status,
                }
            },
        )
        return HTTPException(status_code=status, detail=detail)

    async def run_places_operation(operation: str, callback):
        started = asyncio.get_running_loop().time()
        try:
            result = await callback()
        except PlacesServiceError as exc:
            raise places_http_error(exc, operation=operation) from None
        logger.info(
            "places_operation_completed",
            extra={
                "safe_metadata": {
                    "operation": operation,
                    "duration_ms": round((asyncio.get_running_loop().time() - started) * 1000),
                }
            },
        )
        return result

    @app.post(
        "/api/v1/places/search",
        response_model=PlaceMapResponse,
        dependencies=[Depends(require_local_token)],
    )
    async def search_places(
        request: Request, input_value: PlaceTextSearchInput
    ) -> PlaceMapResponse:
        response = await run_places_operation(
            "search", lambda: configured_places_service(request).search_places(input_value)
        )
        return map_response(response)

    @app.post(
        "/api/v1/places/details",
        response_model=PlaceDetailsResponse,
        dependencies=[Depends(require_local_token)],
    )
    async def place_details(
        request: Request, input_value: PlaceDetailsInput
    ) -> PlaceDetailsResponse:
        return await run_places_operation(
            "details", lambda: configured_places_service(request).get_place_details(input_value)
        )

    @app.post(
        "/api/v1/places/hours",
        response_model=PlaceHoursResponse,
        dependencies=[Depends(require_local_token)],
    )
    async def place_hours(request: Request, input_value: PlaceHoursInput) -> PlaceHoursResponse:
        return await run_places_operation(
            "hours", lambda: configured_places_service(request).get_place_hours(input_value)
        )

    @app.post(
        "/api/v1/places/photos",
        response_model=PlacePhotosResponse,
        dependencies=[Depends(require_local_token)],
    )
    async def place_photos(
        request: Request, input_value: PlacePhotosInput, response: Response
    ) -> PlacePhotosResponse:
        response.headers["Cache-Control"] = "no-store"
        # This lazy display endpoint accepts only names from the current search.
        # Metadata refresh by place ID is reserved for the authorized agent tool.
        if not input_value.photo_resource_names:
            raise HTTPException(status_code=400, detail="Current photo references are required")
        return await run_places_operation(
            "photos", lambda: configured_places_service(request).get_place_photos(input_value)
        )

    def configured_google_oauth_service(request: Request) -> GoogleOAuthService:
        service: GoogleOAuthService | None = request.app.state.google_oauth_service
        if service is None:
            raise HTTPException(status_code=503, detail="Google OAuth is not configured")
        return service

    def reject_wrong_authorization_origin(request: Request) -> Response | None:
        """Do not create state in a process different from the callback target.

        The in-memory state store belongs to one backend. If the authorization
        request is sent to another local host or port, Google will return to the
        configured callback and the state cannot exist in that process.
        """

        callback = urlsplit(settings.google_oauth_redirect_uri)
        if request.url.scheme == callback.scheme and request.url.netloc == callback.netloc:
            return None
        safe_code, safe_message, _ = OAUTH_FAILURES["invalid_callback_origin"]
        logger.warning(
            "oauth_authorization_failed",
            extra={"safe_metadata": {"stage": "authorization", "failure_code": safe_code}},
        )
        if "text/html" in request.headers.get("accept", "").lower():
            return RedirectResponse(
                f"{settings.frontend_origin}/?google_authorization=failed&oauth_error={safe_code}",
                status_code=303,
                headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
            )
        return JSONResponse(
            {"status": "failed", "code": safe_code, "message": safe_message},
            status_code=400,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/v1/integrations/google/authorize")
    async def begin_google_authorization(request: Request) -> Response:
        """Start the identity-only connection flow.

        Future trusted Google-service code selects additional named scope
        groups server-side.  This endpoint intentionally accepts no arbitrary
        scope query parameter from a browser or model.
        """

        rejected = reject_wrong_authorization_origin(request)
        if rejected is not None:
            return rejected
        service = configured_google_oauth_service(request)
        browser_session_id = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        if browser_session_id is None:
            browser_session_id = service.new_browser_session_id()
        authorization = await service.begin_authorization(
            browser_session_id=browser_session_id,
            scope_groups=DEFAULT_SCOPE_GROUPS,
        )
        response = RedirectResponse(authorization.authorization_url, status_code=302)
        if not request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE):
            response.set_cookie(
                GOOGLE_OAUTH_SESSION_COOKIE,
                browser_session_id,
                httponly=True,
                secure=settings.google_oauth_redirect_uri.startswith("https://"),
                samesite="lax",
                path=GOOGLE_OAUTH_COOKIE_PATH,
            )
        return response

    @app.post(
        "/api/v1/integrations/google/gmail/pending", dependencies=[Depends(require_local_token)]
    )
    async def prepare_gmail_resume(request: Request, input_value: ChatRequest) -> Response:
        if len(input_value.history) > 6:
            raise HTTPException(400, "Too much conversation history")
        selection = select_capabilities(input_value.message, history=input_value.history)
        gmail_request = selection.gmail or bool(
            input_value.selected_email_id and input_value.email_selection_token
        )
        if not gmail_request or selection.calendar or selection.documents or selection.places:
            raise HTTPException(400, "Only a Gmail request can be resumed here")
        service = configured_google_oauth_service(request)
        session = (
            request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE) or service.new_browser_session_id()
        )
        if not 32 <= len(session) <= 256:
            raise HTTPException(400, "Invalid session")
        key = gmail_pending.create(session, input_value)
        response = JSONResponse({"resume_id": key}, headers={"Cache-Control": "no-store"})
        if not request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE):
            response.set_cookie(
                GOOGLE_OAUTH_SESSION_COOKIE,
                session,
                httponly=True,
                secure=settings.google_oauth_redirect_uri.startswith("https://"),
                samesite="lax",
                path=GOOGLE_OAUTH_COOKIE_PATH,
            )
        return response

    class GmailResumeRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        resume_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{43}$")]

    @app.post(
        "/api/v1/integrations/google/gmail/resume", dependencies=[Depends(require_local_token)]
    )
    async def resume_gmail_request(request: Request, input_value: GmailResumeRequest) -> Response:
        session = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        pending = gmail_pending.claim(session or "", input_value.resume_id)
        if not isinstance(pending, ChatRequest):
            return JSONResponse({"code": "GMAIL_RESUME_UNAVAILABLE"}, status_code=409)
        # Claim before execution: a duplicate callback/tab cannot repeat work.
        # chat() applies the same trusted auth gate, scope and workflow budgets.
        if "text/event-stream" in request.headers.get("accept", ""):

            async def encoded_events():
                # FastAPI serializes yielded events for decorated endpoints;
                # an explicitly returned streaming response needs wire bytes.
                async with aclosing(chat_stream(request, pending)) as events:
                    async for event in events:
                        yield (f"event: {event.event}\ndata: {json.dumps(event.data)}\n\n").encode()

            return EventSourceResponse(encoded_events())
        result = await chat(request, pending)
        return JSONResponse(result.model_dump(mode="json"), headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/integrations/google/gmail/authorize")
    async def begin_gmail_authorization(request: Request) -> Response:
        """Request only the Gmail read scope when trusted Gmail work needs it.

        This route has a fixed server-owned scope group. It accepts no scope
        string, permission, session ID, or model-generated authorization claim.
        """

        rejected = reject_wrong_authorization_origin(request)
        if rejected is not None:
            return rejected
        service = configured_google_oauth_service(request)
        browser_session_id = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        if browser_session_id is None:
            browser_session_id = service.new_browser_session_id()
        authorization = await service.begin_authorization(
            browser_session_id=browser_session_id,
            scope_groups=(ScopeGroup.GMAIL,),
        )
        gmail_pending.bind(
            browser_session_id,
            parse_qs(urlsplit(authorization.authorization_url).query)["state"][0],
        )
        response = RedirectResponse(authorization.authorization_url, status_code=302)
        if not request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE):
            response.set_cookie(
                GOOGLE_OAUTH_SESSION_COOKIE,
                browser_session_id,
                httponly=True,
                secure=settings.google_oauth_redirect_uri.startswith("https://"),
                samesite="lax",
                path=GOOGLE_OAUTH_COOKIE_PATH,
            )
        return response

    @app.get("/api/v1/integrations/google/calendar/authorize")
    async def begin_calendar_authorization(request: Request) -> Response:
        """Request only the three fixed Calendar read groups.

        Calendar discovery, event reads, and free/busy are deliberately
        separate groups internally so a service can reject partial consent for
        an operation. The browser cannot select or broaden a scope here.
        """

        rejected = reject_wrong_authorization_origin(request)
        if rejected is not None:
            return rejected
        service = configured_google_oauth_service(request)
        browser_session_id = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        if browser_session_id is None:
            browser_session_id = service.new_browser_session_id()
        authorization = await service.begin_authorization(
            browser_session_id=browser_session_id,
            scope_groups=(
                ScopeGroup.CALENDAR_LIST,
                ScopeGroup.CALENDAR_EVENTS,
                ScopeGroup.CALENDAR_FREE_BUSY,
            ),
        )
        response = RedirectResponse(authorization.authorization_url, status_code=302)
        if not request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE):
            response.set_cookie(
                GOOGLE_OAUTH_SESSION_COOKIE,
                browser_session_id,
                httponly=True,
                secure=settings.google_oauth_redirect_uri.startswith("https://"),
                samesite="lax",
                path=GOOGLE_OAUTH_COOKIE_PATH,
            )
        return response

    @app.get("/api/v1/integrations/google/documents/authorize")
    async def begin_documents_authorization(request: Request) -> Response:
        """Request only fixed Docs-content and Drive-metadata read scopes.

        The named groups remain distinct in runtime checks: a partial grant can
        permit document-body reads while denying Drive discovery/revisions (or
        the reverse). Query parameters cannot choose broader scopes.
        """

        rejected = reject_wrong_authorization_origin(request)
        if rejected is not None:
            return rejected
        service = configured_google_oauth_service(request)
        browser_session_id = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        if browser_session_id is None:
            browser_session_id = service.new_browser_session_id()
        authorization = await service.begin_authorization(
            browser_session_id=browser_session_id,
            scope_groups=(ScopeGroup.DOCUMENTS, ScopeGroup.DRIVE_METADATA),
        )
        response = RedirectResponse(authorization.authorization_url, status_code=302)
        if not request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE):
            response.set_cookie(
                GOOGLE_OAUTH_SESSION_COOKIE,
                browser_session_id,
                httponly=True,
                secure=settings.google_oauth_redirect_uri.startswith("https://"),
                samesite="lax",
                path=GOOGLE_OAUTH_COOKIE_PATH,
            )
        return response

    @app.get("/api/v1/integrations/google/callback", response_model=OAuthCallbackResult)
    async def complete_google_authorization(
        request: Request,
        response: Response,
        state: str | None = None,
        code: str | None = None,
        error: str | None = None,
    ) -> OAuthCallbackResult | JSONResponse | RedirectResponse:
        service = configured_google_oauth_service(request)
        is_browser = "text/html" in request.headers.get("accept", "").lower()

        def failure_response(
            failure: tuple[str, str, str], *, status_code: int, status: str = "failed"
        ) -> JSONResponse | RedirectResponse:
            safe_code, safe_message, stage = failure
            logger.warning(
                "oauth_authorization_failed",
                extra={"safe_metadata": {"stage": stage, "failure_code": safe_code}},
            )
            if is_browser:
                return RedirectResponse(
                    f"{settings.frontend_origin}/?google_authorization={status}&oauth_error={safe_code}",
                    status_code=303,
                    headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
                )
            return JSONResponse(
                {"status": status, "code": safe_code, "message": safe_message},
                status_code=status_code,
                headers={"Cache-Control": "no-store"},
            )

        browser_session_id = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        if browser_session_id is None:
            return failure_response(OAUTH_SESSION_MISSING, status_code=400)
        callback_uri = f"{request.url.scheme}://{request.url.netloc}{request.url.path}"
        try:
            result = await service.handle_callback(
                browser_session_id=browser_session_id,
                callback_uri=callback_uri,
                state=state,
                code=code,
                authorization_error=error,
            )
            gmail_pending.complete(
                browser_session_id,
                state,
                result.status.value == "connected"
                and ScopeGroup.GMAIL in result.granted_scope_groups,
            )
            if result.status.value == "denied":
                return failure_response(OAUTH_ACCESS_DENIED, status_code=403, status="denied")
            if result.status.value == "partial_consent":
                return failure_response(
                    OAUTH_SCOPE_INSUFFICIENT, status_code=403, status="partial_consent"
                )
            logger.info(
                "oauth_authorization_completed",
                extra={
                    "safe_metadata": {
                        "stage": "callback",
                        "status": "connected",
                        "requested_groups": len(result.requested_scope_groups),
                        "granted_groups": len(result.granted_scope_groups),
                    }
                },
            )
            # Interactive authorization returns to the local interface with a
            # fixed safe status only. API clients retain the typed response.
            if is_browser:
                response = RedirectResponse(
                    f"{settings.frontend_origin}/?google_authorization={result.status.value}",
                    status_code=303,
                    headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
                )
            if (
                ScopeGroup.GMAIL in result.requested_scope_groups
                and service.gmail_persistence_enabled
            ):
                response.set_cookie(
                    GOOGLE_OAUTH_SESSION_COOKIE,
                    browser_session_id,
                    httponly=True,
                    secure=settings.google_oauth_redirect_uri.startswith("https://"),
                    samesite="lax",
                    path=GOOGLE_OAUTH_COOKIE_PATH,
                    max_age=GMAIL_COOKIE_MAX_AGE,
                )
            response.headers["Cache-Control"] = "no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
            return response if is_browser else result
        except OAuthOperationError as exc:
            # Never pass provider error descriptions, authorization codes,
            # states, or token responses across the HTTP boundary.
            return failure_response(
                OAUTH_FAILURES.get(exc.code, OAUTH_CALLBACK_FAILED), status_code=exc.status_code
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - never expose provider or callback internals
            return failure_response(OAUTH_CALLBACK_FAILED, status_code=500)

    @app.post(
        "/api/v1/integrations/google/gmail/disconnect", dependencies=[Depends(require_local_token)]
    )
    async def disconnect_gmail(request: Request) -> Response:
        if request.headers.get("origin") != settings.frontend_origin:
            raise HTTPException(403, "Forbidden")
        session = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        if session is None:
            return JSONResponse({"code": "GMAIL_SESSION_REQUIRED"}, status_code=401)
        service = configured_google_oauth_service(request)
        gmail_pending.clear_session(session)
        try:
            await service.disconnect_gmail(browser_session_id=session)
        except OAuthOperationError as exc:
            code = (
                "GMAIL_ACCOUNT_SESSION_MISMATCH"
                if exc.code == "gmail_account_session_mismatch"
                else "GMAIL_STORAGE_UNAVAILABLE"
            )
            return JSONResponse({"code": code}, status_code=exc.status_code)
        return JSONResponse({"status": "disconnected"}, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/integrations/google/disconnect", response_model=DisconnectResult)
    async def disconnect_google(request: Request, response: Response) -> DisconnectResult:
        # A cross-site form must not be able to clear a connected local session.
        # The OAuth session cookie is HttpOnly and SameSite=Lax; exact Origin is
        # an additional check for this state-changing endpoint.
        if request.headers.get("origin") != settings.frontend_origin:
            raise HTTPException(status_code=403, detail="Forbidden")
        service = configured_google_oauth_service(request)
        browser_session_id = request.cookies.get(GOOGLE_OAUTH_SESSION_COOKIE)
        if browser_session_id is None:
            return DisconnectResult(
                credentials_cleared=0,
                revocation_attempts=0,
                revocation_failures=0,
            )
        result = await service.disconnect(browser_session_id=browser_session_id)
        gmail_pending.clear_session(browser_session_id)
        response.delete_cookie(GOOGLE_OAUTH_SESSION_COOKIE, path=GOOGLE_OAUTH_COOKIE_PATH)
        return result

    return app


app = create_app()
