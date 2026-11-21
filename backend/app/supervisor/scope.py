"""Server-owned immutable task scope, independent of model assertions."""

from typing import Annotated

from pydantic import Field, StringConstraints

from app.contracts import Contract
from app.runtime import PermissionGrant

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ApprovedStep(Contract):
    objective: Text
    instructions: Text
    expected_output: Text


class ApprovedScope(Contract):
    parent_task_id: Text
    conversation_id: Text
    original_objective: Text
    plan_objective: Text
    steps: Annotated[tuple[ApprovedStep, ...], Field(min_length=1, max_length=20)]
    selected_step: Annotated[int, Field(strict=True, ge=0)]
    specialist_task_id: Text
    permissions: tuple[PermissionGrant, ...]
