"""Validate private, authorized observations before presenting provider data."""

import hashlib
import json
from collections.abc import Iterator
from typing import Any

from app.contracts import EvidenceReference, TaskStatus, ToolExecutionStatus
from app.personal.registry import ToolAuthorizationReceipt, ToolReceipt


def authorized_observations(run: Any) -> Iterator[ToolReceipt]:
    """Yield only live receipts which carry the exact pre-handler scope attestation.

    Receipt provenance records what the registered tool observed; it does not
    guarantee the external provider's facts are independently correct.
    """
    if run.response.status != TaskStatus.COMPLETED:
        return
    for receipt in getattr(run, "authorized_receipts", ()):
        if not isinstance(receipt, ToolReceipt):
            continue
        approval = receipt.authorization
        if (
            not isinstance(approval, ToolAuthorizationReceipt)
            or not approval.authorized
            or receipt.metadata.status != ToolExecutionStatus.SUCCEEDED
            or receipt.input_json is None
            or receipt.output_json is None
            or not receipt.evidence
            or receipt.conversation_id != run.response.conversation_id
            or approval.task_id != receipt.task_id
            or approval.conversation_id != receipt.conversation_id
            or approval.tool_name != receipt.metadata.tool_name
            or approval.required_permission != receipt.required_permission
            or approval.input_sha256
            != hashlib.sha256(receipt.input_json.encode("utf-8")).hexdigest()
        ):
            continue
        try:
            output = json.loads(receipt.output_json)
            references = tuple(
                EvidenceReference.model_validate(item) for item in output["evidence"]
            )
        except (KeyError, TypeError, ValueError):
            continue
        if references != receipt.evidence:
            continue
        yield receipt
