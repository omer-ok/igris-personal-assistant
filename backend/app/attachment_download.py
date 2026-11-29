"""Authorize one explicit attachment download without exposing bytes to a model."""

import hashlib
from collections.abc import Callable
from datetime import datetime
from uuid import uuid4

from app.contracts import EvidenceReference, ToolExecutionStatus
from app.email_workspace import EmailSelections
from app.integrations.google.gmail.schemas import GmailAttachmentInput
from app.integrations.google.gmail.service import GmailService, GmailServiceError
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
    """Fetch only an observed attachment after exact authorization and receipt checks.

    The selected message's prior accepted receipt created the capability.
    The explicit browser action approves one typed read. Binary data stays in
    this local call, outside model messages, structured outputs, and receipts.
    """

    def allowed() -> bool:
        return service.is_bound_to_session(session) and selections.permits_attachment(
            token, session, conversation, request.message_id, request.attachment_id
        )

    if not allowed():
        raise RegistryToolError("SCOPE_DENIED")
    child_id = uuid4().hex
    access = TrustedAccessContext(permissions=(GMAIL_READ_PERMISSION,))
    child = build_runtime_context(
        task_id=child_id,
        conversation_id=conversation,
        timezone=timezone,
        clock=clock,
        trusted_access=access,
    )
    objective = "Download the selected authorized Gmail attachment"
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
    if len(bound.receipts) != 1 or len(observed) != 1 or not allowed():
        raise RegistryToolError("RECEIPT_INVALID")
    receipt = bound.receipts[0]
    authorization = receipt.authorization
    try:
        digest = AttachmentDigest.model_validate_json(receipt.output_json or "")
    except ValueError:
        raise RegistryToolError("RECEIPT_INVALID") from None
    if (
        receipt.task_id != child_id
        or receipt.conversation_id != conversation
        or receipt.metadata.tool_name != spec.name
        or receipt.metadata.status != ToolExecutionStatus.SUCCEEDED
        or receipt.required_permission != GMAIL_READ_PERMISSION
        or receipt.input_json != request.model_dump_json()
        or authorization is None
        or not authorization.authorized
        or authorization.task_id != child_id
        or authorization.conversation_id != conversation
        or authorization.tool_name != spec.name
        or authorization.required_permission != GMAIL_READ_PERMISSION
        or authorization.input_sha256 != hashlib.sha256(receipt.input_json.encode()).hexdigest()
        or receipt.evidence != (evidence,)
        or digest.evidence != receipt.evidence
        or digest.sha256 != hashlib.sha256(observed[0]).hexdigest()
        or digest.size != len(observed[0])
    ):
        raise RegistryToolError("RECEIPT_INVALID")
    return observed[0]
