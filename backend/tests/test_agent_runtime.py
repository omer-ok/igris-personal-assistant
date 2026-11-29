"""Deterministic tests for the HTTP-to-existing-workflow composition root."""

import hashlib
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from app.agent_runtime import (
    ChatExecutionService,
    ChatHistoryTurn,
    PlaceCoordinate,
    PlaceNearbySearchInput,
    _calendar_operations,
    _document_operations,
    _gmail_operations,
    _input_is_within_user_scope,
    _nearby_types,
    _places_operations,
    _project_run,
    _render_observation,
    _run_requires_google_authorization,
    _verified_observations_from_run,
    classify_chat_route,
    select_capabilities,
)
from app.config import Settings
from app.contracts import (
    Contract,
    EvidenceReference,
    TaskStatus,
    ToolExecutionMetadata,
    ToolExecutionStatus,
)
from app.integrations.google.calendar.schemas import CalendarListEventsOutput
from app.integrations.google.documents.schemas import GetDocumentContentOutput
from app.integrations.google.gmail.schemas import (
    GmailGetMessageOutput,
    GmailListMessagesOutput,
    GmailMessagePage,
    GmailMessageReference,
)
from app.personal.calendar import CalendarOperation
from app.personal.documents import DocumentOperation
from app.personal.gmail import GmailOperation
from app.personal.places import PlacesOperation
from app.personal.registry import (
    PersonalToolOutput,
    PersonalToolSpec,
    ToolAuthorizationReceipt,
    ToolReceipt,
)
from app.runtime import (
    PermissionCategory,
    PermissionGrant,
    TrustedAccessContext,
    build_runtime_context,
)


class Query(Contract):
    query: str


class QueryOutput(PersonalToolOutput):
    value: str


READ = PermissionGrant(permission="fixture.read", category=PermissionCategory.READ)


async def fixture_handler(_: Query) -> QueryOutput:
    return QueryOutput(value="unused")


@pytest.mark.parametrize(
    ("prompt", "place_type"),
    [
        ("Find coffee shops near me", "cafe"),
        ("Restaurants nearby", "restaurant"),
        ("Find pharmacies around me", "pharmacy"),
        ("Hotels near my location", "hotel"),
        ("Mosques near me", "mosque"),
        ("Find supermarkets nearby", "supermarket"),
        ("Find a burger spot near me", "restaurant"),
        ("Find burger spots nearby", "restaurant"),
    ],
)
def test_nearby_categories_follow_the_user_request(prompt, place_type):
    assert select_capabilities(prompt).places
    assert _nearby_types(prompt) == (place_type,)


def fixture_spec() -> PersonalToolSpec:
    return PersonalToolSpec(
        name="fixture_search",
        description="Fixture read-only search",
        permission=READ,
        input_schema=Query,
        output_schema=QueryOutput,
        handler=fixture_handler,
    )


def context():
    return build_runtime_context(
        task_id="task",
        conversation_id="conversation",
        clock=lambda: datetime(2026, 11, 20, 8, tzinfo=UTC),
        trusted_access=TrustedAccessContext(permissions=(READ,)),
    )


def test_capability_selection_is_closed_and_read_only():
    selected = select_capabilities("Find unread Gmail emails and calendar meetings")
    assert selected.gmail is True
    assert selected.calendar is True
    assert selected.documents is False
    assert selected.places is False
    write_request = select_capabilities("write an email and transfer money")
    assert write_request.gmail is True
    assert write_request.calendar is False
    assert write_request.documents is False
    assert write_request.places is False
    assert select_capabilities("Check my email at my email address").places is False
    message_search = select_capabilities("Find messages from Nazi Omer")
    assert message_search.gmail is True
    assert message_search.places is False
    meeting_email = select_capabilities("Find meeting emails from yesterday")
    assert meeting_email.gmail is True
    assert meeting_email.calendar is False
    assert select_capabilities("Show my next meeting").calendar is True
    assert (
        select_capabilities(
            "Tell me something interesting",
            history=(ChatHistoryTurn(role="user", content="Find cafes near me"),),
        ).places
        is False
    )


@pytest.mark.asyncio
async def test_selected_place_capability_rejects_forged_cross_conversation_and_unseen_places():
    def no_model():
        raise AssertionError("invalid selections must be rejected before model composition")

    service = ChatExecutionService(
        settings=Settings(),
        oauth_service=None,
        places_service=None,
        supervisor_settings_factory=no_model,
    )
    token = service._place_selections.issue("conversation-a", ("observed",))
    for conversation, place, capability in (
        ("conversation-a", "forged", token),
        ("conversation-b", "observed", token),
        ("conversation-a", "observed", "forged"),
    ):
        result = await service.execute(
            objective="Show hours of this place",
            browser_session_id=None,
            conversation_id=conversation,
            selected_place_id=place,
            place_selection_token=capability,
        )
        assert result.status == TaskStatus.FAILED
        assert result.error and result.error.code == "PLACE_SELECTION_INVALID"


def test_casual_and_information_requests_do_not_enter_task_planning_paths():
    assert (
        classify_chat_route(
            objective="Hello",
            selection=select_capabilities("Hello"),
            location=None,
            location_hint=None,
        )
        == "conversation"
    )
    assert (
        classify_chat_route(
            objective="Explain the difference between a list and a tuple",
            selection=select_capabilities("Explain the difference between a list and a tuple"),
            location=None,
            location_hint=None,
        )
        == "information"
    )
    assert (
        classify_chat_route(
            objective="Find nearby cafes",
            selection=select_capabilities("Find nearby cafes"),
            location=None,
            location_hint=None,
        )
        == "needs_location"
    )
    assert (
        classify_chat_route(
            objective="Find nearby cafes",
            selection=select_capabilities("Find nearby cafes"),
            location=PlaceCoordinate(latitude=24.86, longitude=67),
            location_hint=None,
        )
        == "specialist"
    )


@pytest.mark.parametrize(
    ("message", "route"),
    [
        ("Hi, check my emails", "specialist"),
        ("Hey, find coffee nearby", "needs_location"),
        ("Hello, send an email", "needs_approval"),
        ("Hi, explain artificial intelligence", "information"),
    ],
)
def test_greeting_prefix_does_not_swallow_requests(message, route):
    selection = select_capabilities(
        message, history=(ChatHistoryTurn(role="user", content="Find restaurants nearby"),)
    )
    assert (
        classify_chat_route(
            objective=message, selection=selection, location=None, location_hint=None
        )
        == route
    )


def test_assistant_capability_list_does_not_establish_a_places_search():
    selection = select_capabilities(
        "Sounds good",
        history=(
            ChatHistoryTurn(role="user", content="Hi"),
            ChatHistoryTurn(
                role="assistant",
                content="I can help with your Gmail, Calendar, Documents, and Places tasks.",
            ),
        ),
    )
    assert not selection.places


def test_server_policy_exposes_only_task_relevant_read_tools():
    assert _gmail_operations("Find unread Gmail emails") == (GmailOperation.FETCH_MESSAGES,)
    assert _gmail_operations("List email labels") == (GmailOperation.LIST_LABELS,)
    assert _calendar_operations("Check free calendar availability") == (
        CalendarOperation.GET_FREE_BUSY,
    )
    assert _document_operations("Search project documents") == (DocumentOperation.SEARCH_DOCUMENTS,)
    assert _places_operations("Find a cafe nearby") == (PlacesOperation.SEARCH_PLACES,)


def test_input_policy_binds_query_terms_to_the_original_request():
    spec = fixture_spec()
    runtime = context()
    assert _input_is_within_user_scope(
        objective="Find unread project emails",
        context=runtime,
        spec=spec,
        value=Query(query="project unread"),
    )
    assert not _input_is_within_user_scope(
        objective="Find unread project emails",
        context=runtime,
        spec=spec,
        value=Query(query="payroll records"),
    )


@pytest.mark.asyncio
async def test_missing_browser_session_stops_google_work_before_model_or_handler_execution():
    def no_model():
        raise AssertionError("model composition must not run before OAuth preflight")

    service = ChatExecutionService(
        settings=Settings(),
        oauth_service=None,
        places_service=None,
        supervisor_settings_factory=no_model,
    )
    result = await service.execute(objective="Search Gmail emails", browser_session_id=None)
    assert result.status.value == "failed"
    assert result.error is not None
    assert result.error.code == "GMAIL_AUTHORIZATION_REQUIRED"
    assert result.authorization_actions[0].integration == "gmail"


@pytest.mark.asyncio
async def test_greeting_is_natural_without_model_planning_or_tool_execution():
    def no_model():
        raise AssertionError("a greeting must not compose a model workflow")

    service = ChatExecutionService(
        settings=Settings(),
        oauth_service=None,
        places_service=None,
        supervisor_settings_factory=no_model,
    )
    result = await service.execute(objective="Hello", browser_session_id=None)
    assert result.status == TaskStatus.COMPLETED
    assert "Planning completed" not in result.message
    assert "Igris" in result.message


@pytest.mark.asyncio
async def test_failed_tool_free_model_response_is_not_marked_completed():
    def unavailable_model():
        raise RuntimeError("provider details must not reach the caller")

    service = ChatExecutionService(
        settings=Settings(),
        oauth_service=None,
        places_service=None,
        supervisor_settings_factory=unavailable_model,
    )
    result = await service.execute(
        objective="Explain the difference between a list and a tuple", browser_session_id=None
    )
    assert result.status == TaskStatus.FAILED
    assert result.error is not None and result.error.code == "CONVERSATION_UNAVAILABLE"


def test_nearby_scope_requires_the_exact_server_owned_request():
    spec = PersonalToolSpec(
        name="nearby_places",
        description="Fixture nearby Places search",
        permission=READ,
        input_schema=PlaceNearbySearchInput,
        output_schema=QueryOutput,
        handler=fixture_handler,
    )
    trusted = PlaceNearbySearchInput(
        center=PlaceCoordinate(latitude=24.86, longitude=67),
        radius_meters=2_000,
        included_types=("cafe",),
    )
    assert _input_is_within_user_scope(
        objective="Find nearby cafes",
        context=context(),
        spec=spec,
        value=trusted,
        trusted_nearby_request=trusted,
    )
    assert not _input_is_within_user_scope(
        objective="Find nearby cafes",
        context=context(),
        spec=spec,
        value=trusted.model_copy(update={"radius_meters": 5_000}),
        trusted_nearby_request=trusted,
    )


@pytest.mark.asyncio
async def test_consequential_request_never_reaches_a_read_tool_or_model():
    def no_model():
        raise AssertionError("consequential work must stop before model composition")

    service = ChatExecutionService(
        settings=Settings(),
        oauth_service=None,
        places_service=None,
        supervisor_settings_factory=no_model,
    )
    result = await service.execute(objective="Send an email to the team", browser_session_id=None)
    assert result.status.value == "needs_approval"
    assert result.error is not None
    assert result.error.code == "HUMAN_APPROVAL_REQUIRED"


def test_frontend_projection_never_labels_unverified_report_evidence_as_verified():
    report_evidence = EvidenceReference(
        source_type="fixture", source_id="unverified", description="Unverified claim"
    )
    run = SimpleNamespace(
        execution_plan=None,
        planning_events=(),
        attempts=(),
        report=SimpleNamespace(evidence=(report_evidence,), tool_metadata=(), errors=()),
        response=SimpleNamespace(
            task_id="task",
            conversation_id="conversation",
            status=TaskStatus.FAILED,
            summary="Task failed.",
        ),
    )
    assert _project_run(run).evidence == ()


def test_revoked_documents_grant_is_detected_from_failed_report():
    failure = SimpleNamespace(code="DOCUMENT_AUTHORIZATION_REQUIRED")
    run = SimpleNamespace(
        personal_reports=(SimpleNamespace(tool_metadata=(SimpleNamespace(failure=failure),)),)
    )
    assert _run_requires_google_authorization(run)


def test_gmail_inbox_uses_server_bound_full_message_fetch():
    assert _gmail_operations("check my email") == (GmailOperation.FETCH_MESSAGES,)


def test_only_authorized_receipts_with_matching_evidence_are_displayed():
    evidence = EvidenceReference(source_type="gmail_page", source_id="page", description="Page")
    output = GmailListMessagesOutput(
        page=GmailMessagePage(
            messages=(GmailMessageReference(message_id="message123", thread_id="thread123"),)
        ),
        evidence=(evidence,),
    )
    input_json = '{"query":"fixture"}'
    now = datetime(2026, 11, 20, tzinfo=UTC)
    authorization = ToolAuthorizationReceipt(
        task_id="child",
        conversation_id="conv",
        tool_name="gmail_list_messages",
        required_permission=READ,
        input_sha256=hashlib.sha256(input_json.encode()).hexdigest(),
        authorized=True,
    )
    receipt = ToolReceipt(
        task_id="child",
        conversation_id="conv",
        required_permission=READ,
        metadata=ToolExecutionMetadata(
            tool_name="gmail_list_messages",
            status=ToolExecutionStatus.SUCCEEDED,
            execution_id="exec1",
            started_at=now,
            finished_at=now,
        ),
        input_json=input_json,
        output_json=output.model_dump_json(),
        evidence=(evidence,),
        proposed_actions=(),
        authorization=authorization,
    )
    run = SimpleNamespace(
        response=SimpleNamespace(status=TaskStatus.COMPLETED, conversation_id="conv"),
        authorized_receipts=(receipt,),
    )
    assert "message123" in _verified_observations_from_run(run)
    run.authorized_receipts = (replace(receipt, input_json='{"query":"forged"}'),)
    assert _verified_observations_from_run(run) is None
    run.authorized_receipts = (
        replace(receipt, evidence=(evidence.model_copy(update={"source_id": "forged"}),)),
    )
    assert _verified_observations_from_run(run) is None
    run.authorized_receipts = (receipt,)
    run.response.status = TaskStatus.FAILED
    assert _verified_observations_from_run(run) is None


def test_typed_calendar_event_and_document_content_are_visible_with_provenance():
    calendar = CalendarListEventsOutput.model_validate(
        {
            "page": {
                "calendar_id": "primary",
                "events": [
                    {
                        "event_id": "event1",
                        "calendar_id": "primary",
                        "summary": {"text": "Team review"},
                        "start": {"kind": "timed", "date_time": "2026-11-20T09:00:00+05:00"},
                        "end": {"kind": "timed", "date_time": "2026-11-20T10:00:00+05:00"},
                    }
                ],
            }
        }
    )
    calendar_text = _render_observation(calendar)
    assert (
        calendar_text is not None and "Team review" in calendar_text and "+05:00" in calendar_text
    )
    document = GetDocumentContentOutput.model_validate(
        {
            "result": {
                "document_id": "doc1",
                "revision_id": "rev1",
                "content": {
                    "blocks": [
                        {"kind": "paragraph", "runs": [{"text": {"text": "Document text"}}]}
                    ],
                    "content_truncated": True,
                },
            }
        }
    )
    document_text = _render_observation(document)
    assert document_text is not None and "doc1" in document_text and "rev1" in document_text
    assert "Document text" in document_text and "truncated" in document_text


def test_gmail_message_renders_only_known_headers_and_marks_truncation():
    output = GmailGetMessageOutput.model_validate(
        {
            "message": {
                "message_id": "msg1",
                "thread_id": "thread1",
                "label_ids": [],
                "headers": [
                    {"name": "Subject", "value": {"text": "An update"}},
                    {"name": "X-Private", "value": {"text": "not displayed"}},
                ],
                "body_text": {"text": "A" * 900},
                "body_truncated": True,
            }
        }
    )
    text = _render_observation(output)
    assert text is not None and "An update" in text and "not displayed" not in text
    assert "truncated" in text and "A" * 801 not in text
