"""Evaluate one explicit attachment download without exposing bytes to an LLM."""

import hashlib
import json
from collections.abc import Callable
from datetime import datetime
from uuid import uuid4

from app.contracts import (
    AgentTaskRequest,
    EvaluationOutcome,
    EvidenceReference,
    SpecialistTaskInput,
    SpecialistTaskReport,
    TaskStatus,
)
from app.email_workspace import EmailSelections
from app.evaluator.core import ApprovedScope, ApprovedStep, EvaluationInput, Evaluator
from app.integrations.google.gmail.schemas import GmailAttachmentInput
from app.integrations.google.gmail.service import GmailService, GmailServiceError
from app.personal.core import PersonalResult
from app.personal.gmail import GMAIL_READ_PERMISSION
from app.personal.registry import (
    PersonalToolOutput,
    PersonalToolRegistry,
    PersonalToolSpec,
    RegistryToolError,
    ToolCallBudget,
)
from app.runtime import TrustedAccessContext, build_runtime_context


class AttachmentDigest(PersonalToolOutput):
    sha256: str
    size: int


async def download_selected_attachment(
    *,
    service: GmailService,
    selections: EmailSelections,
    session: str,
    conversation: str,
    token: str,
    request: GmailAttachmentInput,
    clock: Callable[[], datetime],
    timezone: str,
) -> bytes:
    """Fetch only an observed attachment and release bytes after evaluator acceptance.

    The selected message's prior accepted receipt created the capability.
    The explicit browser action approves one typed read. Binary data stays in
    this local call, outside model messages, structured outputs, and receipts.
    """

    def allowed() -> bool:
        return selections.permits_attachment(
            token, session, conversation, request.message_id, request.attachment_id
        )

    if not allowed():
        raise RegistryToolError("SCOPE_DENIED")
    parent_id, child_id = uuid4().hex, uuid4().hex
    access = TrustedAccessContext(permissions=(GMAIL_READ_PERMISSION,))
    parent = build_runtime_context(
        task_id=parent_id,
        conversation_id=conversation,
        timezone=timezone,
        clock=clock,
        trusted_access=access,
    )
    child = build_runtime_context(
        task_id=child_id,
        conversation_id=conversation,
        timezone=timezone,
        clock=clock,
        trusted_access=access,
    )
    objective = "Download the selected authorized Gmail attachment"
    expected = "The authorized attachment bytes"
    task = SpecialistTaskInput(
        task_id=child_id,
        objective=objective,
        instructions=objective,
        expected_output=expected,
        context=child,
    )
    scope = ApprovedScope(
        parent_task_id=parent_id,
        conversation_id=conversation,
        original_objective=objective,
        plan_objective=objective,
        steps=(
            ApprovedStep(objective=objective, instructions=objective, expected_output=expected),
        ),
        selected_step=0,
        specialist_task_id=child_id,
        permissions=(GMAIL_READ_PERMISSION,),
    )
    evidence = EvidenceReference(
        source_type="gmail_attachment",
        source_id=request.attachment_id,
        description="Authorized Gmail attachment bytes",
    )
    observed: list[bytes] = []

    async def fetch(value: GmailAttachmentInput) -> AttachmentDigest:
        try:
            data = await service.get_attachment_bytes(value)
        except GmailServiceError as exc:
            raise RegistryToolError(exc.code) from None
        observed.append(data)
        return AttachmentDigest(
            sha256=hashlib.sha256(data).hexdigest(), size=len(data), evidence=(evidence,)
        )

    spec = PersonalToolSpec(
        name="gmail_download_selected_attachment",
        description=objective,
        permission=GMAIL_READ_PERMISSION,
        input_schema=GmailAttachmentInput,
        output_schema=AttachmentDigest,
        handler=fetch,
        timeout_seconds=30,
    )
    registry = PersonalToolRegistry((spec,), max_calls=1, max_concurrency=1)

    async def authorize(candidate, value):
        return candidate.name == spec.name and value == request and allowed()

    bound = registry.bind(child, clock, budget=ToolCallBudget(1), tool_input_authorizer=authorize)
    await bound.tools[0].ainvoke(request.model_dump())
    receipt = bound.receipts[0]
    report = SpecialistTaskReport[PersonalResult](
        task_id=child_id,
        agent_name="personal",
        status=TaskStatus.COMPLETED,
        summary="Authorized attachment retrieved",
        result=PersonalResult(fields=(), model_summary="Attachment retrieved"),
        evidence=(evidence,),
        tool_metadata=(receipt.metadata,),
        proposed_actions=(),
        approval_required=False,
        warnings=(),
        errors=(),
    )

    async def verify_scope(_data, candidate):
        return allowed() and candidate.input_json == request.model_dump_json()

    async def verify_evidence(candidate, reference):
        payload = json.loads(candidate.output_json or "{}")
        return (
            reference == evidence
            and len(observed) == 1
            and payload.get("sha256") == hashlib.sha256(observed[0]).hexdigest()
            and payload.get("size") == len(observed[0])
        )

    async def verify_completion(data):
        return len(observed) == 1 and len(data.receipts) == 1

    result = await Evaluator(
        evidence_verifier=verify_evidence,
        completion_verifier=verify_completion,
        tool_scope_verifier=verify_scope,
    ).evaluate_agent_task(
        EvaluationInput(
            request=AgentTaskRequest(conversation_id=conversation, objective=objective),
            parent_context=parent,
            scope=scope,
            task=task,
            report=report,
            receipts=bound.receipts,
            registered_tools=registry.manifest,
        )
    )
    if result.result.outcome != EvaluationOutcome.ACCEPTED or not allowed():
        raise RegistryToolError("EVALUATION_FAILED")
    return observed[0]
