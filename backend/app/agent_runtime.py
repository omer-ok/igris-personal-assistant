"""Production composition for one bounded, non-persistent Igris chat run.

This module is intentionally a composition root, not another orchestration
framework.  It wires the existing Supervisor, Personal Agent, MCP adapters,
frozen-scope workflow, and deterministic evaluator together for one HTTP
request.  Credentials, raw tool inputs, raw tool outputs, receipts, and model
reasoning remain private to this module and its existing boundaries.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field

from app.config import Settings
from app.contracts import (
    AgentTaskRequest,
    Contract,
    EvaluationOutcome,
    EvidenceReference,
    FailureInfo,
    TaskStatus,
    ToolExecutionStatus,
)
from app.email_workspace import EmailSelections, EmailWorkspaceResult, verified_email_from_run
from app.evaluator import ApprovedScope, Evaluator
from app.evaluator.core import EvaluationInput, EvidenceProvenance
from app.integrations.google.auth.oauth import GoogleOAuthService
from app.integrations.google.calendar.client import CalendarApiClient
from app.integrations.google.calendar.mcp_client import CalendarMCPClient
from app.integrations.google.calendar.schemas import (
    CalendarGetEventOutput,
    CalendarGetFreeBusyOutput,
    CalendarListEventsOutput,
    CalendarSearchEventsOutput,
)
from app.integrations.google.calendar.service import CalendarService
from app.integrations.google.documents.client import DocumentApiClient
from app.integrations.google.documents.mcp_client import DocumentMCPClient
from app.integrations.google.documents.schemas import (
    GetDocumentContentOutput,
    GetDocumentMetadataOutput,
    GetDocumentOutput,
    ListDocumentsOutput,
    SearchDocumentsOutput,
)
from app.integrations.google.documents.service import DocumentService
from app.integrations.google.gmail.client import GmailApiClient
from app.integrations.google.gmail.mcp_client import GmailMCPClient
from app.integrations.google.gmail.schemas import (
    GmailGetMessageMetadataOutput,
    GmailGetMessageOutput,
    GmailGetThreadOutput,
    GmailListMessagesOutput,
    GmailMessageInput,
    GmailRecentMessagesOutput,
    GmailSearchMessagesOutput,
)
from app.integrations.google.gmail.service import GmailService
from app.integrations.google.places.mcp_client import PlacesMCPClient
from app.integrations.google.places.schemas import (
    GetPlaceDetailsOutput,
    GetPlaceHoursOutput,
    NearbyPlacesOutput,
    PlaceCoordinate,
    PlaceMapResponse,
    PlaceNearbySearchInput,
    SearchPlacesOutput,
    map_response,
)
from app.integrations.google.places.service import PlacesService
from app.personal import PersonalAgent
from app.personal.calendar import CalendarOperation, calendar_tool_specs
from app.personal.documents import DocumentOperation, document_tool_specs
from app.personal.gmail import GmailOperation, gmail_tool_specs
from app.personal.places import PlacesOperation, places_tool_specs
from app.personal.registry import (
    PersonalToolRegistry,
    PersonalToolSpec,
    ToolObservation,
    ToolReceipt,
)
from app.place_selections import PlaceSelections
from app.runtime import (
    RuntimeContext,
    TrustedAccessContext,
    build_runtime_context,
    system_utc_clock,
)
from app.supervisor import (
    SpecialistModelSettings,
    Supervisor,
    create_openai_model,
    get_specialist_model_settings,
    get_supervisor_model_settings,
)
from app.supervisor.workflow import EvaluatedWorkflow

_WORDS = re.compile(r"[a-z0-9]{2,}")
_IDENTIFIER_FIELDS = frozenset(
    {
        "message_id",
        "thread_id",
        "calendar_id",
        "event_id",
        "document_id",
        "revision_id",
        "place_id",
    }
)
_QUERY_FIELDS = frozenset({"query", "q", "text_query"})
_SAFE_QUERY_OPERATORS = frozenset(
    {
        "after",
        "before",
        "category",
        "filename",
        "from",
        "has",
        "in",
        "is",
        "label",
        "larger",
        "newer",
        "older",
        "subject",
        "to",
    }
)
_CONSEQUENTIAL_TERMS = frozenset(
    {
        "archive",
        "cancel",
        "compose",
        "create",
        "delete",
        "draft",
        "mark",
        "modify",
        "reply",
        "schedule",
        "send",
        "update",
        "write",
    }
)


class ChatExecution(Contract):
    """Small, frontend-safe projection of a completed server workflow."""

    task_id: str
    conversation_id: str
    status: TaskStatus
    message: str
    progress: dict[str, Any] | None = None
    evidence: tuple[ChatEvidence, ...] = ()
    tools: tuple[dict[str, str], ...] = ()
    error: FailureInfo | None = None
    authorization_actions: tuple[ChatAuthorizationAction, ...] = ()
    location_request: ChatLocationRequest | None = None
    places: PlaceMapResponse | None = None
    place_selection_token: str | None = None
    email: EmailWorkspaceResult | None = None
    email_selection_token: str | None = None


class ChatEvidence(Contract):
    """Safe evidence projection without document/email content or extra fields."""

    source_type: str
    source_id: str
    description: str


class ChatAuthorizationAction(Contract):
    """A fixed, server-selected Google connection action for the local UI."""

    integration: Literal["gmail", "calendar", "documents"]
    label: str = Field(min_length=1, max_length=80)
    url: str = Field(
        min_length=1,
        max_length=160,
        pattern=r"^/api/v1/integrations/google/(gmail|calendar|documents)/authorize$",
    )


class ChatLocationRequest(Contract):
    """A browser may satisfy this only through an explicit user interaction."""

    message: str = Field(min_length=1, max_length=240)
    manual_location_supported: bool = True


class ChatHistoryTurn(Contract):
    """Small, browser-supplied ephemeral transcript; it is never persisted."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1_000)


class ChatRuntimeError(Exception):
    """Fixed public failures; never carry provider, credential, or user data."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class CapabilitySelection:
    gmail: bool = False
    calendar: bool = False
    documents: bool = False
    places: bool = False

    @property
    def requires_google_authorization(self) -> bool:
        return self.gmail or self.calendar or self.documents

    @property
    def requested_integrations(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, selected in (
                ("Gmail", self.gmail),
                ("Calendar", self.calendar),
                ("Documents", self.documents),
                ("Places", self.places),
            )
            if selected
        )

    @property
    def authorization_integrations(self) -> tuple[Literal["gmail", "calendar", "documents"], ...]:
        return tuple(
            name
            for name, selected in (
                ("gmail", self.gmail),
                ("calendar", self.calendar),
                ("documents", self.documents),
            )
            if selected
        )


ChatRoute = Literal[
    "conversation",
    "information",
    "specialist",
    "multi_step",
    "needs_location",
    "needs_approval",
]

_CASUAL_PHRASES = frozenset(
    {
        "hello",
        "hey",
        "hi",
        "how are you",
        "how is it going",
        "thanks",
        "thank you",
        "what can you do",
        "what do you do",
        "help",
    }
)
_LOCATION_TERMS = frozenset({"close", "closest", "near", "nearby", "around"})
_PLACE_TYPE_TERMS = {
    "cafe": "cafe",
    "cafes": "cafe",
    "coffee": "cafe",
    "pharmacy": "pharmacy",
    "pharmacies": "pharmacy",
    "restaurant": "restaurant",
    "restaurants": "restaurant",
    "mosque": "mosque",
    "mosques": "mosque",
    "masjid": "mosque",
}


def classify_chat_route(
    *,
    objective: str,
    selection: CapabilitySelection,
    location: PlaceCoordinate | None,
    location_hint: str | None,
) -> ChatRoute:
    """Choose a capability-free chat path before any model can plan or call tools.

    This is deliberately a closed, deterministic routing safeguard—not a
    greeting keyword shortcut. It establishes whether an external capability is
    even available to the Supervisor; the model only reasons within that
    server-selected path.
    """

    words = set(_WORDS.findall(objective.casefold()))
    normalized = " ".join(objective.casefold().split()).strip("?.! ")
    if _CONSEQUENTIAL_TERMS & words:
        return "needs_approval"
    if selection.places and words & _LOCATION_TERMS and location is None and not location_hint:
        return "needs_location"
    selected_count = sum(
        (selection.gmail, selection.calendar, selection.documents, selection.places)
    )
    if selected_count > 1:
        return "multi_step"
    if selected_count == 1:
        return "specialist"
    if normalized in _CASUAL_PHRASES or normalized.startswith(("hi ", "hello ", "hey ")):
        return "conversation"
    return "information"


def _authorization_actions(selection: CapabilitySelection) -> tuple[ChatAuthorizationAction, ...]:
    labels = {
        "gmail": "Connect Gmail",
        "calendar": "Connect Google Calendar",
        "documents": "Connect Google Documents",
    }
    return tuple(
        ChatAuthorizationAction(
            integration=integration,
            label=labels[integration],
            url=f"/api/v1/integrations/google/{integration}/authorize",
        )
        for integration in selection.authorization_integrations
    )


def _nearby_types(objective: str) -> tuple[str, ...] | None:
    # The named anchor is not a requested result category: "coffee near a
    # mosque" searches cafes, not cafes and mosques.
    subject = re.split(r"\b(?:near|around)\b", objective.casefold(), maxsplit=1)[0]
    words = set(_WORDS.findall(subject))
    values = tuple(sorted({_PLACE_TYPE_TERMS[word] for word in words & _PLACE_TYPE_TERMS.keys()}))
    return values or None


def _explicit_place_anchor(objective: str) -> str | None:
    """Recognize a user-written landmark/locality, never infer coordinates from it."""
    match = re.search(r"\b(?:near|around)\s+([^?!\n]{3,160})", objective, re.IGNORECASE)
    if match is None:
        return None
    anchor = match.group(1).strip(" .,;")
    words = _WORDS.findall(anchor.casefold())
    if len(words) < 2 or words[0] in {"me", "here", "my"}:
        return None
    return anchor


def _direct_conversation_reply(message: str) -> str:
    """Answer known casual prompts without a plan or dependency on a model."""

    normalized = " ".join(message.casefold().split()).strip("?.! ")
    if normalized in {"what can you do", "what do you do", "help"}:
        return (
            "I can help with read-only Gmail, Calendar, Google Documents, and Places tasks. "
            "I’ll ask you to connect a Google service only when a request needs it."
        )
    if normalized in {"how are you", "how is it going"}:
        return "I’m ready to help with your day—what would you like to look into?"
    if normalized in {"thanks", "thank you"}:
        return "You’re welcome. What should we work on next?"
    return "Hi! I’m Igris. I can help with your Gmail, Calendar, Documents, and Places tasks."


def select_capabilities(objective: str) -> CapabilitySelection:
    """Use a closed, deterministic allow-list to select read-only toolsets.

    A model cannot use this function to request a new capability.  Ambiguous
    requests receive no external toolset rather than broad credentials.
    """

    words = set(_WORDS.findall(objective.casefold()))
    return CapabilitySelection(
        gmail=bool(
            words
            & {"attachment", "attachments", "email", "emails", "gmail", "inbox", "mail", "unread"}
        ),
        calendar=bool(
            words
            & {
                "availability",
                "busy",
                "calendar",
                "event",
                "events",
                "meeting",
                "meetings",
                "schedule",
                "scheduling",
            }
        ),
        documents=bool(words & {"doc", "docs", "document", "documents", "drive"}),
        places=bool(
            words
            & {
                "cafe",
                "cafes",
                "map",
                "maps",
                "nearby",
                "mosque",
                "mosques",
                "masjid",
                "place",
                "places",
                "restaurant",
                "restaurants",
                "shop",
                "shops",
            }
        ),
    )


def _gmail_operations(objective: str) -> tuple[GmailOperation, ...]:
    words = set(_WORDS.findall(objective.casefold()))
    # This tool performs a bounded list plus metadata reads. Select it only
    # when the user's request explicitly authorizes the five newest messages;
    # a model cannot expand an arbitrary search into multiple mailbox reads.
    if (
        re.search(r"\b(?:five|5)\b", objective.casefold())
        and words & {"latest", "newest", "recent", "last"}
        and words & {"email", "emails", "mail", "message", "messages", "gmail"}
        and not words & {"unread", "from", "search", "thread", "attachments"}
    ):
        return (GmailOperation.RECENT_MESSAGE_METADATA,)
    if words & {"attachment", "attachments"}:
        return (GmailOperation.LIST_ATTACHMENT_METADATA,)
    if words & {"thread", "conversation"}:
        return (GmailOperation.GET_THREAD,)
    if words & {"label", "labels"}:
        return (GmailOperation.LIST_LABELS,)
    if words & {"metadata", "headers", "header"}:
        return (GmailOperation.GET_MESSAGE_METADATA,)
    if words & {"check", "show", "list"} and not words & {
        "from",
        "unread",
        "search",
        "find",
        "thread",
        "specific",
    }:
        return (GmailOperation.LIST_MESSAGES,)
    if words & {"message", "messages", "read", "retrieve"} and not (
        words & {"find", "search", "unread"}
    ):
        return (GmailOperation.GET_MESSAGE,)
    return (GmailOperation.SEARCH_MESSAGES,)


def _calendar_operations(objective: str) -> tuple[CalendarOperation, ...]:
    words = set(_WORDS.findall(objective.casefold()))
    if words & {"availability", "busy", "conflict", "free"}:
        return (CalendarOperation.GET_FREE_BUSY,)
    if words & {"event", "events", "meeting", "meetings", "upcoming"}:
        if words & {"detail", "details", "retrieve"}:
            return (CalendarOperation.GET_EVENT,)
        return (CalendarOperation.LIST_EVENTS,)
    return (CalendarOperation.LIST_CALENDARS,)


def _document_operations(objective: str) -> tuple[DocumentOperation, ...]:
    words = set(_WORDS.findall(objective.casefold()))
    if words & {"metadata", "revision", "revisions"}:
        return (DocumentOperation.GET_DOCUMENT_METADATA,)
    if words & {"content", "read", "retrieve"}:
        return (DocumentOperation.GET_DOCUMENT_CONTENT,)
    if words & {"list", "listing"}:
        return (DocumentOperation.LIST_DOCUMENTS,)
    return (DocumentOperation.SEARCH_DOCUMENTS,)


def _places_operations(
    objective: str, *, use_nearby_search: bool = False
) -> tuple[PlacesOperation, ...]:
    words = set(_WORDS.findall(objective.casefold()))
    if use_nearby_search:
        return (PlacesOperation.NEARBY_PLACES,)
    if words & {"hours", "open", "opening"}:
        return (PlacesOperation.GET_PLACE_HOURS,)
    if words & {"detail", "details"}:
        return (PlacesOperation.GET_PLACE_DETAILS,)
    if words & {"photo", "photos"}:
        return (PlacesOperation.GET_PLACE_PHOTOS,)
    # Nearby search needs a user-supplied location encoded as trusted typed
    # coordinates; free-form chat cannot establish that scope safely yet.
    return (PlacesOperation.SEARCH_PLACES,)


def _objective_words(objective: str) -> frozenset[str]:
    return frozenset(_WORDS.findall(objective.casefold()))


def _input_is_within_user_scope(
    *,
    objective: str,
    context: RuntimeContext,
    spec: PersonalToolSpec,
    value: Contract,
    trusted_nearby_request: PlaceNearbySearchInput | None = None,
) -> bool:
    """Apply a conservative exact-argument policy in addition to permissions.

    The frozen workflow already proves that a typed input was authorized before
    a handler starts.  This application policy also binds identifiers and query
    terms to the original user objective, rejects opaque pagination cursors,
    and prevents a model from widening mailbox/calendar searches.  It is kept
    intentionally restrictive until a future user-confirmed task UI can carry
    structured input parameters.
    """

    if not isinstance(value, spec.input_schema):
        return False
    # Browser coordinates become authority only after an explicit client-side
    # action.  The model's nearby arguments are discarded by the registry
    # normalizer; compare the final arguments to this server-owned snapshot.
    if isinstance(value, PlaceNearbySearchInput):
        return trusted_nearby_request is not None and value.model_dump(
            mode="json"
        ) == trusted_nearby_request.model_dump(mode="json")
    data = value.model_dump(mode="json")
    try:
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return False
    if len(encoded.encode("utf-8")) > 4_096:
        return False
    objective_words = _objective_words(objective)
    objective_lower = objective.casefold()
    for field, candidate in data.items():
        if field == "page_token" and candidate is not None:
            return False
        if field == "label_ids" and any(
            str(label).casefold() not in objective_lower for label in candidate
        ):
            return False
        if (
            field == "include_spam_trash"
            and candidate is True
            and not ({"spam", "trash"} & objective_words)
        ):
            return False
        if (
            field in _IDENTIFIER_FIELDS
            and candidate not in (None, "primary")
            and (not isinstance(candidate, str) or candidate.casefold() not in objective_lower)
        ):
            return False
        if field in _QUERY_FIELDS and isinstance(candidate, str):
            terms = set(_WORDS.findall(candidate.casefold())) - _SAFE_QUERY_OPERATORS
            if not terms or not terms <= objective_words:
                return False
        if field == "time_zone" and candidate not in (None, context.timezone):
            return False
        if field in {"time_min", "time_max"} and candidate is not None:
            # Calendar normalizers may introduce a server-clock-derived window.
            local_window = {
                context.timestamp_local.isoformat(),
                (context.timestamp_local + timedelta(days=7)).isoformat(),
            }
            if candidate not in local_window and str(candidate).casefold() not in objective_lower:
                return False
    return True


class ChatExecutionService:
    """Create and run exactly one local workflow without retaining user data."""

    def __init__(
        self,
        *,
        settings: Settings,
        oauth_service: GoogleOAuthService | None,
        places_service: PlacesService | None,
        clock: Callable[[], Any] = system_utc_clock,
        supervisor_settings_factory: Callable[[], Any] = get_supervisor_model_settings,
        specialist_settings_factory: Callable[
            [], SpecialistModelSettings
        ] = get_specialist_model_settings,
    ) -> None:
        self._settings = settings
        self._oauth = oauth_service
        self._places = places_service
        self._clock = clock
        self._supervisor_settings_factory = supervisor_settings_factory
        self._specialist_settings_factory = specialist_settings_factory
        self._place_selections = PlaceSelections()
        self._email_selections = EmailSelections()

    async def execute(
        self,
        *,
        objective: str,
        browser_session_id: str | None,
        conversation_id: str | None = None,
        history: tuple[ChatHistoryTurn, ...] = (),
        location: PlaceCoordinate | None = None,
        location_hint: str | None = None,
        selected_place_id: str | None = None,
        place_selection_token: str | None = None,
        selected_email_id: str | None = None,
        email_selection_token: str | None = None,
    ) -> ChatExecution:
        task_id = uuid4().hex
        conversation_id = conversation_id or uuid4().hex
        try:
            safe_history = tuple(ChatHistoryTurn.model_validate(item) for item in history)
            if len(safe_history) > 6:
                raise ValueError("too much history")
        except (TypeError, ValueError):
            return _failed_execution(
                task_id,
                conversation_id,
                "INVALID_CONVERSATION",
                "The conversation data is invalid.",
            )
        selection = select_capabilities(objective)
        if selected_email_id is not None or email_selection_token is not None:
            if (
                not selected_email_id
                or not email_selection_token
                or not browser_session_id
                or not self._email_selections.permits(
                    email_selection_token, browser_session_id, conversation_id, selected_email_id
                )
            ):
                return _failed_execution(
                    task_id,
                    conversation_id,
                    "EMAIL_SELECTION_INVALID",
                    "Select an email from your recent verified results before asking about it.",
                )
            selection = CapabilitySelection(gmail=True)
        if selected_place_id is not None or place_selection_token is not None:
            if (
                not selected_place_id
                or not place_selection_token
                or not self._place_selections.permits(
                    place_selection_token, conversation_id, selected_place_id
                )
            ):
                return _failed_execution(
                    task_id,
                    conversation_id,
                    "PLACE_SELECTION_INVALID",
                    "Select a place from your recent results before requesting its details.",
                )
            words = set(_WORDS.findall(objective.casefold()))
            if words & {"place", "hours", "open", "opening", "detail", "details"}:
                selection = CapabilitySelection(places=True)
        selected_coordinate = None
        if selected_place_id and place_selection_token and selection.places:
            selected_coordinate = self._place_selections.coordinate(
                place_selection_token, conversation_id, selected_place_id
            )
        words = set(_WORDS.findall(objective.casefold()))
        named_anchor = _explicit_place_anchor(objective) if selection.places else None
        if selected_place_id and place_selection_token and words & _LOCATION_TERMS:
            if named_anchor and not self._place_selections.matches_anchor(
                place_selection_token, conversation_id, selected_place_id, named_anchor
            ):
                return _failed_execution(
                    task_id,
                    conversation_id,
                    "PLACE_ANCHOR_MISMATCH",
                    "The named landmark differs from your selection. Select the matching place or start a new search.",
                )
            if selected_coordinate is None:
                return _failed_execution(
                    task_id,
                    conversation_id,
                    "PLACE_COORDINATES_UNAVAILABLE",
                    "The selected place has no verified coordinates. Select another result or enter a location.",
                )
        selected_nearby = selected_coordinate is not None and bool(words & _LOCATION_TERMS)
        # An accepted result's observed coordinates are authoritative for
        # selected-place nearby searches, including over client-provided data.
        effective_location = selected_coordinate if selected_nearby else location
        route = classify_chat_route(
            objective=objective,
            selection=selection,
            location=effective_location,
            location_hint=location_hint or named_anchor,
        )
        if route == "needs_approval":
            return ChatExecution(
                task_id=task_id,
                conversation_id=conversation_id,
                status=TaskStatus.NEEDS_APPROVAL,
                message=(
                    "This request includes a consequential action. It was not executed in the "
                    "read-only Milestone 1 workflow."
                ),
                error=FailureInfo(
                    code="HUMAN_APPROVAL_REQUIRED",
                    message="A consequential action requires explicit approval.",
                ),
            )
        if route == "needs_location":
            return ChatExecution(
                task_id=task_id,
                conversation_id=conversation_id,
                status=TaskStatus.FAILED,
                message="Choose ‘Use my location’ or enter a city or neighborhood before searching nearby places.",
                error=FailureInfo(
                    code="LOCATION_REQUIRED",
                    message="Nearby place search requires an explicit location choice.",
                ),
                location_request=ChatLocationRequest(
                    message="Share your location for this one nearby search, or enter a city or neighborhood instead."
                ),
            )

        nearby_request: PlaceNearbySearchInput | None = None
        effective_objective = objective
        if selected_email_id:
            effective_objective = f"{objective.strip()} (selected Gmail message ID: {selected_email_id})"
        if selected_place_id and selection.places:
            effective_objective = f"{objective.strip()} (selected place ID: {selected_place_id})"
        if selection.places and effective_location is not None:
            included_types = _nearby_types(objective)
            if included_types is None:
                return ChatExecution(
                    task_id=task_id,
                    conversation_id=conversation_id,
                    status=TaskStatus.FAILED,
                    message="Tell me what kind of nearby place you want, such as a cafe, restaurant, or pharmacy.",
                    error=FailureInfo(
                        code="PLACE_TYPE_REQUIRED",
                        message="Nearby search requires a supported place type.",
                    ),
                )
            nearby_request = PlaceNearbySearchInput(
                center=effective_location,
                radius_meters=2_000,
                included_types=included_types,
                max_results=10,
            )
        elif selection.places and location_hint:
            # A manually entered locality is task data for one text search,
            # not a persisted location or an authorization to broaden scope.
            effective_objective = f"{objective.strip()} near {location_hint.strip()}"

        if route == "conversation":
            return ChatExecution(
                task_id=task_id,
                conversation_id=conversation_id,
                status=TaskStatus.COMPLETED,
                message=_direct_conversation_reply(objective),
            )

        try:
            if route == "information":
                parent_context = self._context(task_id, conversation_id, ())
                try:
                    response = await Supervisor(
                        create_openai_model(self._supervisor_settings_factory()), clock=self._clock
                    ).respond_to_conversation(
                        message=objective,
                        context=parent_context,
                        history=tuple((turn.role, turn.content) for turn in safe_history),
                    )
                    message = response.message
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 - model/provider details are not user-facing
                    return _failed_execution(
                        task_id,
                        conversation_id,
                        "CONVERSATION_UNAVAILABLE",
                        "I’m unable to answer that general question right now. Please try again.",
                    )
                return ChatExecution(
                    task_id=task_id,
                    conversation_id=conversation_id,
                    status=TaskStatus.COMPLETED,
                    message=message,
                )
            if selection.requires_google_authorization and not browser_session_id:
                names = ", ".join(selection.requested_integrations)
                return ChatExecution(
                    task_id=task_id,
                    conversation_id=conversation_id,
                    status=TaskStatus.FAILED,
                    message=f"Connect {names} before I can complete this read-only request.",
                    error=FailureInfo(
                        code="GOOGLE_AUTHORIZATION_REQUIRED",
                        message="Google authorization is required for this request.",
                    ),
                    authorization_actions=_authorization_actions(selection),
                )
            if selection.requires_google_authorization and self._oauth is None:
                raise ChatRuntimeError(
                    "GOOGLE_NOT_CONFIGURED", "Google integration is not configured on this server."
                )
            if selection.places and self._places is None:
                raise ChatRuntimeError(
                    "PLACES_NOT_CONFIGURED", "Places integration is not configured on this server."
                )

            parent_context = self._context(task_id, conversation_id, ())
            specs, close_clients = self._build_specs(
                objective=effective_objective,
                selection=selection,
                context=parent_context,
                browser_session_id=browser_session_id,
                nearby_request=nearby_request,
                selected_email_id=selected_email_id,
            )
            try:
                permissions = tuple(spec.permission for spec in specs)
                parent_context = self._context(task_id, conversation_id, permissions)
                request = AgentTaskRequest(
                    conversation_id=conversation_id, objective=effective_objective
                )
                supervisor_model = create_openai_model(self._supervisor_settings_factory())
                if not specs:
                    run = await Supervisor(supervisor_model, clock=self._clock).run(
                        request, parent_context
                    )
                else:
                    registry = PersonalToolRegistry(specs)
                    tool_index = {spec.name: spec for spec in specs}

                    async def complete_personal_task(
                        _, observations: tuple[ToolObservation, ...]
                    ) -> bool:
                        return bool(observations) and all(
                            item.metadata.status == ToolExecutionStatus.SUCCEEDED
                            and item.output is not None
                            and item.output.evidence
                            for item in observations
                        )

                    async def approve_plan(candidate: AgentTaskRequest, plan) -> bool:
                        return (
                            candidate.objective == effective_objective
                            and plan.objective == effective_objective
                        )

                    async def authorize_input(
                        scope: ApprovedScope, spec: PersonalToolSpec, value: Contract
                    ) -> bool:
                        return (
                            scope.original_objective == effective_objective
                            and spec.name in tool_index
                            and tool_index[spec.name].permission == spec.permission
                            and spec.permission in scope.permissions
                            and (
                                selected_email_id is None
                                or not isinstance(value, GmailMessageInput)
                                or value.message_id == selected_email_id
                            )
                            and _input_is_within_user_scope(
                                objective=effective_objective,
                                context=parent_context,
                                spec=spec,
                                value=value,
                                trusted_nearby_request=nearby_request,
                            )
                        )

                    async def verify_evidence(
                        receipt: ToolReceipt, evidence: EvidenceReference
                    ) -> bool:
                        if receipt.metadata.status != ToolExecutionStatus.SUCCEEDED:
                            return False
                        if evidence not in receipt.evidence or receipt.output_json is None:
                            return False
                        try:
                            payload = json.loads(receipt.output_json)
                            observed = tuple(
                                EvidenceReference.model_validate(item)
                                for item in payload.get("evidence", [])
                            )
                        except (TypeError, ValueError):
                            return False
                        return evidence in observed

                    async def verify_completion(data: EvaluationInput) -> bool:
                        return (
                            data.report.status == TaskStatus.COMPLETED
                            and bool(data.receipts)
                            and all(
                                receipt.metadata.status == ToolExecutionStatus.SUCCEEDED
                                and bool(receipt.evidence)
                                for receipt in data.receipts
                            )
                        )

                    async def verify_receipt_scope(
                        data: EvaluationInput, receipt: ToolReceipt
                    ) -> bool:
                        spec = tool_index.get(receipt.metadata.tool_name)
                        if spec is None or receipt.required_permission != spec.permission:
                            return False
                        try:
                            raw = json.loads(receipt.input_json or "null")
                            value = spec.input_schema.model_validate(raw)
                        except (TypeError, ValueError):
                            return False
                        return await authorize_input(data.scope, spec, value)

                    evaluator = Evaluator(
                        evidence_verifier=verify_evidence,
                        completion_verifier=verify_completion,
                        tool_scope_verifier=verify_receipt_scope,
                    )
                    workflow = EvaluatedWorkflow(
                        evaluator,
                        approve_plan=approve_plan,
                        authorize_tool_input=authorize_input,
                    )
                    personal = PersonalAgent(
                        create_openai_model(self._specialist_settings_factory()),
                        registry,
                        completion_criterion=complete_personal_task,
                        clock=self._clock,
                    )
                    run = await Supervisor(
                        supervisor_model,
                        personal_agent=personal,
                        evaluated_workflow=workflow,
                        clock=self._clock,
                    ).run(request, parent_context)
                projected = _project_run(run)
                if (
                    projected.status == TaskStatus.COMPLETED
                    and projected.email is not None
                    and browser_session_id
                ):
                    token = self._email_selections.issue(
                        browser_session_id,
                        conversation_id,
                        tuple(message.message_id for message in projected.email.messages),
                    )
                    projected = projected.model_copy(update={"email_selection_token": token})
                if projected.status == TaskStatus.COMPLETED and projected.places is not None:
                    token = self._place_selections.issue(
                        conversation_id,
                        tuple(place.place_id for place in projected.places.search.places),
                        {
                            place.place_id: place.location
                            for place in projected.places.search.places
                            if place.location is not None
                        },
                        {
                            place.place_id: place.display_name.text
                            for place in projected.places.search.places
                            if place.display_name is not None
                        },
                    )
                    projected = projected.model_copy(update={"place_selection_token": token})
                if (
                    selection.requires_google_authorization
                    and projected.status == TaskStatus.FAILED
                    and _run_requires_google_authorization(run)
                ):
                    return projected.model_copy(
                        update={
                            "message": "Connect the required Google service before retrying this read-only request.",
                            "error": FailureInfo(
                                code="GOOGLE_AUTHORIZATION_REQUIRED",
                                message="Google authorization is required for this request.",
                            ),
                            "authorization_actions": _authorization_actions(selection),
                        }
                    )
                return projected
            finally:
                await _close_clients(close_clients)
        except asyncio.CancelledError:
            raise
        except ChatRuntimeError as exc:
            return _failed_execution(task_id, conversation_id, exc.code, exc.message)
        except Exception:  # noqa: BLE001 - providers and models stay private
            return _failed_execution(
                task_id,
                conversation_id,
                "WORKFLOW_UNAVAILABLE",
                "The supervised task could not be completed.",
            )

    def _context(self, task_id: str, conversation_id: str, permissions) -> RuntimeContext:
        return build_runtime_context(
            task_id=task_id,
            conversation_id=conversation_id,
            timezone=self._settings.app_timezone,
            clock=self._clock,
            trusted_access=TrustedAccessContext(permissions=tuple(permissions)),
        )

    def _build_specs(
        self,
        *,
        objective: str,
        selection: CapabilitySelection,
        context: RuntimeContext,
        browser_session_id: str | None,
        nearby_request: PlaceNearbySearchInput | None,
        selected_email_id: str | None = None,
    ) -> tuple[tuple[PersonalToolSpec, ...], tuple[Callable[[], Awaitable[None]], ...]]:
        specs: list[PersonalToolSpec] = []
        closers: list[Callable[[], Awaitable[None]]] = []
        if selection.gmail:
            assert self._oauth is not None and browser_session_id is not None
            client = GmailApiClient()
            closers.append(client.aclose)
            gmail_specs = gmail_tool_specs(
                    GmailMCPClient(
                        GmailService(
                            oauth=self._oauth, browser_session_id=browser_session_id, client=client
                        )
                    ),
                    operations=(GmailOperation.GET_MESSAGE,)
                    if selected_email_id
                    else _gmail_operations(objective),
                )
            if selected_email_id:
                gmail_specs = tuple(
                    replace(
                        spec,
                        input_normalizer=lambda _: GmailMessageInput(message_id=selected_email_id),
                    )
                    for spec in gmail_specs
                )
            specs.extend(gmail_specs)
        if selection.calendar:
            assert self._oauth is not None and browser_session_id is not None
            client = CalendarApiClient()
            closers.append(client.aclose)
            specs.extend(
                calendar_tool_specs(
                    CalendarMCPClient(
                        CalendarService(
                            oauth=self._oauth, browser_session_id=browser_session_id, client=client
                        )
                    ),
                    operations=_calendar_operations(objective),
                    runtime_context=context,
                )
            )
        if selection.documents:
            assert self._oauth is not None and browser_session_id is not None
            client = DocumentApiClient()
            closers.append(client.aclose)
            specs.extend(
                document_tool_specs(
                    DocumentMCPClient(
                        DocumentService(
                            oauth=self._oauth, browser_session_id=browser_session_id, client=client
                        )
                    ),
                    operations=_document_operations(objective),
                )
            )
        if selection.places:
            assert self._places is not None
            specs.extend(
                places_tool_specs(
                    PlacesMCPClient(self._places),
                    operations=_places_operations(
                        objective, use_nearby_search=nearby_request is not None
                    ),
                    runtime_context=context,
                    nearby_request=nearby_request,
                )
            )
        return tuple(specs), tuple(closers)


async def _close_clients(closers: tuple[Callable[[], Awaitable[None]], ...]) -> None:
    for close in reversed(closers):
        try:
            await close()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001,S110 - cleanup cannot change a workflow result
            pass


def _failed_execution(task_id: str, conversation_id: str, code: str, message: str) -> ChatExecution:
    return ChatExecution(
        task_id=task_id,
        conversation_id=conversation_id,
        status=TaskStatus.FAILED,
        message=message,
        error=FailureInfo(code=code, message=message),
    )


def _run_requires_google_authorization(run: Any) -> bool:
    """Recognize only fixed OAuth failures recorded by a trusted tool receipt."""

    required = {
        "GMAIL_AUTHORIZATION_REQUIRED",
        "CALENDAR_AUTHORIZATION_REQUIRED",
        "DOCUMENT_AUTHORIZATION_REQUIRED",
        "GOOGLE_AUTHORIZATION_REQUIRED",
    }
    for report in getattr(run, "personal_reports", ()):
        for metadata in getattr(report, "tool_metadata", ()):
            failure = getattr(metadata, "failure", None)
            if failure is not None and getattr(failure, "code", None) in required:
                return True
    return False


_DISPLAY_SCHEMAS: dict[str, type[Contract]] = {
    "get_place_details": GetPlaceDetailsOutput,
    "get_place_hours": GetPlaceHoursOutput,
    "gmail_search_messages": GmailSearchMessagesOutput,
    "gmail_list_messages": GmailListMessagesOutput,
    "gmail_recent_message_metadata": GmailRecentMessagesOutput,
    "gmail_get_message": GmailGetMessageOutput,
    "gmail_get_message_metadata": GmailGetMessageMetadataOutput,
    "gmail_get_thread": GmailGetThreadOutput,
    "list_events": CalendarListEventsOutput,
    "search_events": CalendarSearchEventsOutput,
    "get_event": CalendarGetEventOutput,
    "get_free_busy": CalendarGetFreeBusyOutput,
    "search_documents": SearchDocumentsOutput,
    "list_documents": ListDocumentsOutput,
    "get_document": GetDocumentOutput,
    "get_document_metadata": GetDocumentMetadataOutput,
    "get_document_content": GetDocumentContentOutput,
}


def _display_text(value: Any, *, limit: int = 300) -> str:
    """Bound provider-controlled text and make truncation explicit."""

    if value is None:
        return ""
    text = str(getattr(value, "text", value)).strip()
    truncated = bool(getattr(value, "truncated", False)) or len(text) > limit
    return text[:limit] + ("… [truncated]" if truncated else "")


def _display_calendar_event(event: Any) -> str:
    def boundary(value: Any) -> str:
        if value.kind == "all_day":
            return str(value.date)
        return value.date_time.isoformat()

    title = _display_text(event.summary, limit=150) or "Untitled event"
    return f"• {title}: {boundary(event.start)} – {boundary(event.end)}"


def _display_document_content(content: Any) -> str:
    lines: list[str] = []
    for block in content.blocks:
        if block.kind == "paragraph":
            line = "".join(_display_text(run.text, limit=300) for run in block.runs)
            if line:
                lines.append(line)
            if block.content_truncated:
                lines.append("[Paragraph truncated]")
        elif block.kind == "table":
            for row in block.rows:
                cells = []
                for cell in row.cells:
                    cells.append(
                        " ".join(
                            "".join(_display_text(run.text, limit=150) for run in paragraph.runs)
                            for paragraph in cell.paragraphs
                        )
                    )
                    if cell.content_truncated:
                        cells[-1] += " [truncated]"
                lines.append(" | ".join(cells) + (" [truncated]" if row.cells_truncated else ""))
            if block.rows_truncated:
                lines.append("[Table truncated]")
        else:
            lines.append("[Unsupported document element omitted]")
    if content.content_truncated:
        lines.append("[Document content truncated]")
    return "\n".join(lines)


def _render_observation(output: Contract) -> str | None:
    """Render only known schema fields; provider text remains untrusted data."""

    if isinstance(output, GetPlaceDetailsOutput):
        place = output.response.place
        name = _display_text(place.display_name, limit=150) or "Selected place"
        address = _display_text(place.formatted_address, limit=200)
        return f"{name}" + (f" — {address}" if address else "")
    if isinstance(output, GetPlaceHoursOutput):
        hours = output.response.current_opening_hours or output.response.regular_opening_hours
        if hours is None:
            return "Google Places did not return opening hours for the selected place."
        rows = [_display_text(item, limit=200) for item in hours.weekday_descriptions]
        status = (
            "Open now"
            if hours.open_now is True
            else "Closed now"
            if hours.open_now is False
            else "Opening hours"
        )
        return status + (":\n" + "\n".join(rows) if rows else ".")
    if isinstance(output, GmailRecentMessagesOutput):
        if not output.messages:
            return "Gmail returned no messages."
        rows = [
            f"• From: {_display_text(item.sender, limit=180) or 'Unavailable'}; "
            f"Subject: {_display_text(item.subject, limit=180) or 'Unavailable'}; "
            f"Message ID: {item.message_id}"
            for item in output.messages
        ]
        return "Most recent Gmail messages:\n" + "\n".join(rows)
    if isinstance(output, (GmailSearchMessagesOutput, GmailListMessagesOutput)):
        page = output.page
        if not page.messages:
            return "Gmail returned no matching messages."
        rows = [
            f"• Message ID: {item.message_id}; thread ID: {item.thread_id}"
            for item in page.messages[:10]
        ]
        suffix = (
            "\nMore results are available."
            if page.next_page_token or len(page.messages) > 10
            else ""
        )
        return (
            "Gmail returned these message references (subjects are not included in this result):\n"
            + "\n".join(rows)
            + suffix
        )
    if isinstance(output, (GmailGetMessageOutput, GmailGetMessageMetadataOutput)):
        message = output.message
        headers = [
            f"{header.name}: {_display_text(header.value, limit=180)}"
            for header in message.headers
            if header.name.casefold() in {"from", "to", "subject", "date"}
        ]
        snippet = _display_text(message.snippet)
        body = _display_text(getattr(message, "body_text", None), limit=800)
        suffix = "\n[Message body truncated]" if getattr(message, "body_truncated", False) else ""
        return (
            "\n".join(
                [
                    f"Gmail message {message.message_id} (thread {message.thread_id}):",
                    *headers,
                    *([f"Preview: {snippet}"] if snippet else []),
                    *([f"Body: {body}"] if body else []),
                ]
            )
            + suffix
        )
    if isinstance(output, GmailGetThreadOutput):
        thread = output.thread
        rows = []
        for message in thread.messages[:10]:
            subject = next(
                (
                    _display_text(h.value, limit=150)
                    for h in message.headers
                    if h.name.casefold() == "subject"
                ),
                "",
            )
            preview = _display_text(message.snippet, limit=250)
            rows.append(
                f"• {message.message_id}: {subject or 'No subject'}"
                + (f" — {preview}" if preview else "")
            )
        suffix = (
            "\n[Thread truncated]" if thread.messages_truncated or len(thread.messages) > 10 else ""
        )
        return (
            f"Gmail thread {thread.thread_id} (message excerpts):\n"
            + ("\n".join(rows) or "No messages returned.")
            + suffix
        )
    if isinstance(output, (CalendarListEventsOutput, CalendarSearchEventsOutput)):
        page = output.page
        rows = [_display_calendar_event(event) for event in page.events]
        suffix = (
            "\n[Additional events may be available]"
            if page.next_page_token or page.events_truncated
            else ""
        )
        return (
            "Calendar events:\n" + "\n".join(rows)
            if rows
            else "No events were returned for the requested window."
        ) + suffix
    if isinstance(output, CalendarGetEventOutput):
        return "Calendar event:\n" + _display_calendar_event(output.event)
    if isinstance(output, CalendarGetFreeBusyOutput):
        availability = output.availability
        rows = []
        for calendar in availability.calendars:
            if calendar.error_codes:
                rows.append("• A calendar's availability could not be retrieved.")
            else:
                rows.extend(
                    f"• Busy: {period.start.isoformat()} – {period.end.isoformat()}"
                    for period in calendar.busy[:10]
                )
                if calendar.busy_truncated or len(calendar.busy) > 10:
                    rows.append("• [Additional busy intervals omitted]")
        return (
            f"Calendar availability from {availability.time_min.isoformat()} to {availability.time_max.isoformat()} ({availability.time_zone}):\n"
            + ("\n".join(rows) or "No busy intervals were returned.")
        )
    if isinstance(output, (SearchDocumentsOutput, ListDocumentsOutput)):
        page = output.page
        rows = [
            f"• {_display_text(doc.name, limit=150)} (document ID: {doc.document_id})"
            for doc in page.documents[:10]
        ]
        suffix = (
            "\n[Results incomplete or truncated]"
            if page.incomplete_search
            or page.documents_truncated
            or page.next_page_token
            or len(page.documents) > 10
            else ""
        )
        return (
            "Google Docs results:\n" + "\n".join(rows)
            if rows
            else "No Google Docs documents were returned."
        ) + suffix
    if isinstance(output, GetDocumentMetadataOutput):
        doc = output.metadata
        return f"Google Docs metadata: {_display_text(doc.name, limit=150)} (document ID: {doc.document_id}; modified: {doc.modified_time.isoformat() if doc.modified_time else 'unknown'}; revision: {doc.head_revision_id or 'unknown'})."
    if isinstance(output, (GetDocumentOutput, GetDocumentContentOutput)):
        doc = output.document if isinstance(output, GetDocumentOutput) else output.result
        body = _display_document_content(doc.content)
        return (
            f"Google Docs document {doc.document_id} (revision {doc.revision_id or 'unknown'}):\n"
            + (body or "No extracted content was returned.")
        )
    return None


def _verified_observations_from_run(run: Any) -> str | None:
    """Project typed, receipt-backed observations only after final acceptance."""

    if run.response.status != TaskStatus.COMPLETED:
        return None
    rendered: list[str] = []
    for attempt in getattr(run, "attempts", ()):
        details = attempt.evaluation_details
        if details is None or attempt.evaluation.outcome != EvaluationOutcome.ACCEPTED:
            continue
        verified = {
            (assessment.execution_id, assessment.reference.model_dump_json())
            for assessment in details.evidence
            if assessment.provenance == EvidenceProvenance.VERIFIED
        }
        for receipt in details.private_receipts:
            schema = _DISPLAY_SCHEMAS.get(receipt.metadata.tool_name)
            if (
                schema is None
                or receipt.metadata.status != ToolExecutionStatus.SUCCEEDED
                or receipt.output_json is None
                or not receipt.evidence
                or not all(
                    (receipt.metadata.execution_id, evidence.model_dump_json()) in verified
                    for evidence in receipt.evidence
                )
            ):
                continue
            try:
                output = schema.model_validate_json(receipt.output_json)
                if tuple(output.evidence) != receipt.evidence:
                    continue
                text = _render_observation(output)
            except (TypeError, ValueError, AttributeError):
                continue
            if text:
                rendered.append(text)
    if not rendered:
        return None
    text = "\n\n".join(rendered)
    return text[:6000] + "\n[Additional result content omitted]" if len(text) > 6000 else text


def _verified_places_from_run(run: Any) -> PlaceMapResponse | None:
    """Return a UI map only from an accepted, independently verified receipt.

    The model's report is intentionally not consulted for provider observations.
    Raw receipts remain private: this creates a fresh bounded map projection.
    """

    if run.response.status != TaskStatus.COMPLETED:
        return None
    for attempt in reversed(tuple(getattr(run, "attempts", ()))):
        details = getattr(attempt, "evaluation_details", None)
        evaluation = getattr(attempt, "evaluation", None)
        if (
            details is None
            or evaluation is None
            or getattr(evaluation, "outcome", None) != EvaluationOutcome.ACCEPTED
        ):
            continue
        verified = {
            (
                assessment.execution_id,
                assessment.reference.model_dump_json(),
            )
            for assessment in details.evidence
            if assessment.provenance == EvidenceProvenance.VERIFIED
        }
        if not verified:
            continue
        for receipt in details.private_receipts:
            if (
                receipt.metadata.status != ToolExecutionStatus.SUCCEEDED
                or receipt.output_json is None
                or not receipt.evidence
                or not all(
                    (receipt.metadata.execution_id, item.model_dump_json()) in verified
                    for item in receipt.evidence
                )
            ):
                continue
            try:
                payload = json.loads(receipt.output_json)
                if receipt.metadata.tool_name == "search_places":
                    output = SearchPlacesOutput.model_validate(payload)
                elif receipt.metadata.tool_name == "nearby_places":
                    output = NearbyPlacesOutput.model_validate(payload)
                else:
                    continue
                if output.evidence != receipt.evidence:
                    continue
            except (TypeError, ValueError):
                continue
            return map_response(output.response)
    return None


def _project_run(run) -> ChatExecution:
    """Project an existing run without exposing reports, receipts, or raw data."""

    plan = run.execution_plan
    progress = None
    if plan is not None:
        progress = {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "tracking_enabled": plan.tracking_enabled,
            "todos": [
                {
                    "todo_id": todo.todo_id,
                    "description": todo.description,
                    "status": todo.status.value,
                    **({"specialist": todo.specialist} if todo.specialist else {}),
                    **(
                        {"execution_task_id": todo.execution_task_id}
                        if todo.execution_task_id
                        else {}
                    ),
                    **(
                        {"blocker": todo.blocker.model_dump(mode="json")}
                        if todo.blocker is not None
                        else {}
                    ),
                    **(
                        {"evaluation_outcome": todo.evaluation.outcome.value}
                        if todo.evaluation is not None
                        else {}
                    ),
                }
                for todo in plan.todos
            ],
            "events": [
                {
                    "event": event.event.value,
                    **({"todo_id": event.todo_id} if event.todo_id else {}),
                    **(
                        {"specialist_task_id": event.specialist_task_id}
                        if event.specialist_task_id
                        else {}
                    ),
                    **(
                        {"evaluation_outcome": event.evaluation_outcome.value}
                        if event.evaluation_outcome is not None
                        else {}
                    ),
                }
                for event in run.planning_events
            ],
        }
    verified_references: list[EvidenceReference] = []
    for attempt in run.attempts:
        details = attempt.evaluation_details
        if details is None:
            continue
        verified_references.extend(
            assessment.reference
            for assessment in details.evidence
            if assessment.provenance == EvidenceProvenance.VERIFIED
        )
    seen_evidence: set[tuple[str, str, str]] = set()
    evidence = tuple(
        ChatEvidence(
            source_type=item.source_type,
            source_id=item.source_id,
            description=item.description,
        )
        for item in verified_references
        if not (key := (item.source_type, item.source_id, item.description)) in seen_evidence
        and not seen_evidence.add(key)
    )[:20]
    tools = tuple(
        {"tool_name": item.tool_name, "status": item.status.value}
        for item in run.report.tool_metadata[:20]
    )
    error = run.report.errors[0] if run.report.errors else None
    message = run.response.summary
    if run.response.status == TaskStatus.COMPLETED and run.attempts:
        message = _verified_observations_from_run(run) or (
            "The read-only request completed. No displayable observation was returned."
        )
    return ChatExecution(
        task_id=run.response.task_id,
        conversation_id=run.response.conversation_id,
        status=run.response.status,
        message=message,
        progress=progress,
        evidence=evidence,
        tools=tools,
        error=error,
        places=_verified_places_from_run(run),
        email=verified_email_from_run(run),
    )
