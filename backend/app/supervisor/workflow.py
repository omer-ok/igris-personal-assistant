"""Server-scoped, bounded Supervisor → specialist → evaluator workflow.

Only application code may configure the approval and scope callbacks. Neither
model output nor a serialized runtime context is an authorization decision.
"""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated
from uuid import uuid4

from langchain_core.tools import StructuredTool
from pydantic import Field

from app.activity import emit_workflow_event
from app.budgets import ModelCallBudget
from app.contracts import (
    AgentTaskRequest,
    AgentTaskResponse,
    Contract,
    EvaluationCheck,
    EvaluationOutcome,
    EvaluationResult,
    FailureInfo,
    ProposedAction,
    SpecialistTaskInput,
    SpecialistTaskReport,
    TaskStatus,
)
from app.evaluator.core import EvidenceProvenance
from app.personal import PersonalResult, PersonalRun
from app.personal.core import _log_exception
from app.personal.registry import PersonalToolSpec, ToolCallBudget, ToolReceipt
from app.runtime import RuntimeContext, TrustedAccessContext, build_runtime_context
from app.supervisor.core import (
    PersonalDelegationInput,
    Supervisor,
    SupervisorLimits,
    SupervisorResult,
    SupervisorRun,
    TaskPlan,
    TraceEvent,
    WorkflowAttempt,
)
from app.supervisor.planning import (
    FrozenToolGrant,
    PlanningTracker,
    SupervisorPlanStep,
    VerifiedTodoCompletion,
)

if TYPE_CHECKING:
    from app.evaluator import ApprovedScope, Evaluator


class WorkflowLimits(Contract):
    """Limits are global to a workflow; graph steps reserve per-graph budgets."""

    max_personal_attempts: Annotated[int, Field(strict=True, ge=1, le=20)] = 3
    max_revisions: Annotated[int, Field(strict=True, ge=0, le=19)] = 2
    max_evaluation_calls: Annotated[int, Field(strict=True, ge=1, le=20)] = 3
    max_model_calls: Annotated[int, Field(strict=True, ge=1, le=500)] = 30
    max_evaluator_model_calls: Annotated[int, Field(strict=True, ge=0, le=100)] = 3
    max_specialist_tool_calls: Annotated[int, Field(strict=True, ge=0, le=100)] = 20
    max_graph_steps: Annotated[int, Field(strict=True, ge=2, le=2000)] = 120
    timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 60.0
    max_concurrency: Annotated[int, Field(strict=True, ge=1, le=20)] = 2


PlanAuthorizer = Callable[[AgentTaskRequest, TaskPlan], Awaitable[bool]]
InputAuthorizer = Callable[["ApprovedScope", PersonalToolSpec, Contract], Awaitable[bool]]


class EvaluatedWorkflow:
    """Trusted application configuration for a fail-closed evaluated workflow.

    Plan approval and tool-input scope checks are mandatory. All callbacks and
    the evaluator are supplied by trusted server code, never by model arguments.
    """

    def __init__(
        self,
        evaluator: "Evaluator",
        *,
        approve_plan: PlanAuthorizer,
        authorize_tool_input: InputAuthorizer,
        limits: WorkflowLimits | None = None,
    ) -> None:
        if not inspect.iscoroutinefunction(approve_plan):
            raise TypeError("approve_plan must be an async trusted callback")
        if not inspect.iscoroutinefunction(authorize_tool_input):
            raise TypeError("authorize_tool_input must be an async trusted callback")
        if not callable(getattr(evaluator, "evaluate_agent_task", None)):
            raise TypeError("an independent evaluator is required")
        self._evaluator = evaluator
        self._approve_plan = approve_plan
        self._authorize_tool_input = authorize_tool_input
        self.limits = limits or WorkflowLimits()
        self._semaphore = asyncio.Semaphore(self.limits.max_concurrency)

    async def run(
        self,
        supervisor: Supervisor,
        request: AgentTaskRequest,
        context: RuntimeContext,
        *,
        model_budget: ModelCallBudget | None = None,
    ) -> SupervisorRun:
        from app.evaluator import ApprovedScope, ApprovedStep, EvaluationInput, EvaluationRun

        if model_budget is not None and not isinstance(model_budget, ModelCallBudget):
            raise TypeError("model_budget must be a server-owned ModelCallBudget")
        model_budget = model_budget or ModelCallBudget(self.limits.max_model_calls)

        try:
            if not isinstance(request, AgentTaskRequest) or not isinstance(context, RuntimeContext):
                raise TypeError("invalid request")
            request = AgentTaskRequest.model_validate(request.model_dump(warnings=False))
            context = RuntimeContext.model_validate(context.model_dump(warnings=False))
        except Exception:  # noqa: BLE001 - do not expose malformed input or validation payloads
            message = "Invalid workflow request."
            try:
                timestamp = supervisor._clock()
                if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                    raise ValueError("naive injected clock")
                timestamp = timestamp.astimezone(UTC)
            except Exception:  # noqa: BLE001 - invalid input has no validated context fallback
                timestamp = datetime(1970, 1, 1, tzinfo=UTC)
            report = SpecialistTaskReport[SupervisorResult](
                task_id="invalid-task",
                agent_name="supervisor",
                status=TaskStatus.FAILED,
                summary=message,
                result=None,
                evidence=(),
                tool_metadata=(),
                proposed_actions=(),
                approval_required=False,
                warnings=(),
                errors=(FailureInfo(code="VALIDATION_ERROR", message=message),),
            )
            return SupervisorRun(
                response=AgentTaskResponse(
                    task_id="invalid-task",
                    conversation_id="invalid-conversation",
                    status=TaskStatus.FAILED,
                    summary=message,
                ),
                report=report,
                plan=None,
                trace=(
                    TraceEvent(
                        event="workflow_failed", task_id="invalid-task", timestamp=timestamp
                    ),
                ),
            )

        events: list[TraceEvent] = []
        attempts: list[WorkflowAttempt] = []
        proposals: list[ProposedAction] = []
        plan: TaskPlan | None = None
        progress: PlanningTracker | None = None
        graph_remaining = self.limits.max_graph_steps
        evaluation_calls = 0
        evaluator_model_remaining = self.limits.max_evaluator_model_calls
        revisions = 0
        budget = ToolCallBudget(self.limits.max_specialist_tool_calls)

        def event(name: str) -> None:
            try:
                observed = TraceEvent(
                    event=name, task_id=context.task_id, timestamp=supervisor._clock()
                )
                events.append(observed)
                # Terminal status is streamed only after the complete chat
                # response survives timeout checks and projection.
                if name not in {"workflow_completed", "workflow_failed", "approval_required"}:
                    emit_workflow_event(name, observed.timestamp)
            except Exception:  # noqa: BLE001 - trace clock cannot expose details
                events.append(
                    TraceEvent(
                        event="workflow_failed",
                        task_id=context.task_id,
                        timestamp=context.timestamp_utc,
                    )
                )
                raise ValueError("workflow trace unavailable") from None

        def finish(status: TaskStatus, summary: str, code: str | None = None) -> SupervisorRun:
            if progress is not None:
                try:
                    if status == TaskStatus.COMPLETED:
                        progress.workflow_completed()
                    elif status == TaskStatus.FAILED:
                        progress.block_open_todos(
                            failure=FailureInfo(
                                code=code or "WORKFLOW_FAILED",
                                message="The workflow did not complete.",
                            )
                        )
                        progress.workflow_failed()
                    elif status == TaskStatus.NEEDS_APPROVAL:
                        progress.workflow_needs_approval()
                    elif status == TaskStatus.NEEDS_REVISION:
                        progress.workflow_needs_revision()
                except Exception:  # noqa: BLE001 - lifecycle state must not claim completion
                    status, summary, code = (
                        TaskStatus.FAILED,
                        "Workflow progress tracking failed.",
                        "PLANNING_STATE_ERROR",
                    )
                    try:
                        progress.block_open_todos(
                            failure=FailureInfo(
                                code="PLANNING_STATE_ERROR",
                                message="The workflow did not complete.",
                            )
                        )
                        progress.workflow_failed()
                    except Exception:  # noqa: BLE001 - preserve the safe workflow result
                        summary = "Workflow progress tracking failed."
            try:
                event(
                    "workflow_completed"
                    if status == TaskStatus.COMPLETED
                    else "approval_required"
                    if status == TaskStatus.NEEDS_APPROVAL
                    else "workflow_failed"
                )
            except Exception:  # noqa: BLE001 - fixed fallback already recorded
                status, summary, code = TaskStatus.FAILED, "Workflow failed.", "INTERNAL_ERROR"
            reports = tuple(a.report for a in attempts)
            actionable = tuple(proposals) if status == TaskStatus.NEEDS_APPROVAL else ()
            warning = (
                ("Pending proposals are retained separately for review.",)
                if proposals and not actionable
                else ()
            )
            report = SpecialistTaskReport[SupervisorResult](
                task_id=context.task_id,
                agent_name="supervisor",
                status=status,
                summary=summary,
                result=SupervisorResult(fields=(), plan=plan) if plan is not None else None,
                evidence=tuple(e for r in reports for e in r.evidence),
                tool_metadata=tuple(m for r in reports for m in r.tool_metadata),
                proposed_actions=actionable,
                approval_required=bool(actionable),
                warnings=warning,
                errors=(FailureInfo(code=code, message=summary),) if code else (),
            )
            return SupervisorRun(
                response=AgentTaskResponse(
                    task_id=context.task_id,
                    conversation_id=request.conversation_id,
                    status=status,
                    summary=summary,
                ),
                report=report,
                plan=plan,
                trace=tuple(events),
                personal_reports=reports,
                attempts=tuple(attempts),
                pending_proposals=tuple(proposals),
                execution_plan=progress.plan if progress is not None else None,
                planning_events=progress.events if progress is not None else (),
            )

        def receipts_from_run(run: object) -> tuple[ToolReceipt, ...]:
            """Read trusted in-process receipts without trusting report fields.

            A malformed report must never erase observations which were already
            recorded by the registry.  Only a live ``PersonalRun`` may carry this
            private side channel; serialized/model-provided values are ignored.
            """

            if not isinstance(run, PersonalRun):
                return ()
            try:
                receipts = run.receipts
            except Exception:  # noqa: BLE001 - a malformed run is not authority
                return ()
            if not isinstance(receipts, tuple):
                return ()
            return tuple(receipt for receipt in receipts if isinstance(receipt, ToolReceipt))

        def retain_proposals(receipts: tuple[ToolReceipt, ...]) -> None:
            """Keep proposals separate from report validation and finalization."""

            proposals.extend(
                action
                for receipt in receipts
                for action in receipt.proposed_actions
                if isinstance(action, ProposedAction)
            )

        def failed_specialist_report(
            task: SpecialistTaskInput,
            receipts: tuple[ToolReceipt, ...],
            *,
            code: str,
            summary: str,
        ) -> SpecialistTaskReport[PersonalResult]:
            """Create a clearly labeled workflow failure record, never success.

            ``WorkflowAttempt`` intentionally requires a validated report.  If a
            specialist violates that boundary, this server-created record retains
            observable receipt metadata while making the failed validation explicit.
            Pending proposals remain only in ``SupervisorRun.pending_proposals``.
            """

            return SpecialistTaskReport[PersonalResult](
                task_id=task.task_id,
                agent_name="personal",
                status=TaskStatus.FAILED,
                summary=summary,
                result=None,
                evidence=tuple(evidence for receipt in receipts for evidence in receipt.evidence),
                tool_metadata=tuple(receipt.metadata for receipt in receipts),
                proposed_actions=(),
                approval_required=False,
                warnings=(
                    "This is a workflow-created failure record, not a validated specialist report.",
                    *(
                        ("Pending proposals are retained separately for review.",)
                        if any(receipt.proposed_actions for receipt in receipts)
                        else ()
                    ),
                ),
                errors=(FailureInfo(code=code, message=summary),),
            )

        def record_rejected_attempt(
            task: SpecialistTaskInput,
            number: int,
            report: SpecialistTaskReport[PersonalResult],
            *,
            check_name: str = "evaluation",
            explanation: str = "Evaluation failed.",
            summary: str = "Evaluation could not be completed.",
        ) -> None:
            """Retain a rejected attempt for dispatch, validation, or eval failures."""

            attempts.append(
                WorkflowAttempt(
                    task_id=task.task_id,
                    attempt=number,
                    report=report,
                    evaluation=EvaluationResult(
                        task_id=task.task_id,
                        agent_name="personal",
                        outcome=EvaluationOutcome.REJECTED,
                        summary=summary,
                        checks=(
                            EvaluationCheck(
                                name=check_name,
                                passed=False,
                                explanation=explanation,
                            ),
                        ),
                    ),
                )
            )

        try:

            async def execute() -> SupervisorRun:
                nonlocal \
                    plan, \
                    progress, \
                    graph_remaining, \
                    evaluation_calls, \
                    evaluator_model_remaining, \
                    revisions

                def checkpoint() -> None:
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        raise asyncio.CancelledError
                    if overall_timeout.expired():
                        raise TimeoutError

                event("task_accepted")
                if not isinstance(request, AgentTaskRequest) or not isinstance(
                    context, RuntimeContext
                ):
                    return finish(
                        TaskStatus.FAILED, "Invalid workflow request.", "VALIDATION_ERROR"
                    )
                if request.conversation_id != context.conversation_id:
                    return finish(
                        TaskStatus.FAILED, "Request context does not match.", "CONTEXT_MISMATCH"
                    )
                # Reserve the entire graph allowance, not an optimistic count
                # derived from model output. Each graph has its own hard cap.
                planning_steps = min(supervisor.limits.recursion_limit, graph_remaining - 1)
                if planning_steps < 1:
                    return finish(TaskStatus.FAILED, "Workflow graph limit reached.", "GRAPH_LIMIT")
                graph_remaining -= planning_steps
                planner = Supervisor(
                    supervisor._model,
                    limits=SupervisorLimits(
                        max_model_calls=supervisor.limits.max_model_calls,
                        max_tool_calls=supervisor.limits.max_tool_calls,
                        recursion_limit=planning_steps,
                        timeout_seconds=supervisor.limits.timeout_seconds,
                    ),
                    response_mode=supervisor._response_mode,
                    clock=supervisor._clock,
                )
                plan_result = await planner.run(request, context, model_budget=model_budget)
                checkpoint()
                if plan_result.response.status != TaskStatus.COMPLETED or plan_result.plan is None:
                    return finish(TaskStatus.FAILED, "Planning failed.", "PLANNING_FAILED")
                plan = TaskPlan.model_validate(plan_result.plan.model_dump(warnings=False))
                # The model proposal is normalized into a server-owned progress
                # object before it is approved. Tracking does not alter the
                # existing dispatch or authorization path.
                progress = PlanningTracker.create(
                    workflow_task_id=context.task_id,
                    conversation_id=context.conversation_id,
                    original_objective=request.objective,
                    steps=tuple(
                        SupervisorPlanStep(
                            step_id=f"step-{index + 1}",
                            description=step.description,
                            expected_output=step.expected_output,
                            proposed_specialist=step.proposed_specialist,
                            proposed_permissions=step.proposed_permissions,
                            approval_required=step.approval_required,
                            dependency_step_ids=tuple(
                                f"step-{dependency}" for dependency in step.depends_on
                            ),
                        )
                        for index, step in enumerate(plan.steps)
                    ),
                    tracking_enabled=plan.track_progress,
                    clock=supervisor._clock,
                )
                event("plan_created")
                progress.submit_for_approval()
                approved = await self._approve_plan(request, plan)
                checkpoint()
                if plan.objective != request.objective or approved is not True:
                    return finish(
                        TaskStatus.FAILED, "The task plan was not approved.", "SCOPE_DENIED"
                    )
                steps = tuple(
                    ApprovedStep(
                        objective=s.description,
                        instructions=s.description,
                        expected_output=s.expected_output,
                    )
                    for s in plan.steps
                )
                personal = supervisor._personal_agent
                if personal is None:
                    return finish(
                        TaskStatus.FAILED, "Personal Agent unavailable.", "PERSONAL_UNAVAILABLE"
                    )
                # This is an observability snapshot of the same server-selected
                # registry manifest that the existing per-step scope enforcement
                # freezes below. It never replaces ApprovedScope or its exact
                # argument authorization callback.
                approved_manifest = tuple(
                    FrozenToolGrant(tool_name=name, permission=grant)
                    for name, grant in sorted(personal.tool_manifest.items())
                    if grant in context.available_permissions
                )
                progress.approve(
                    permissions=context.available_permissions,
                    tool_manifest=approved_manifest,
                )
                frozen_operations_at_approval = tuple(
                    (entry.tool_name, entry.permission) for entry in approved_manifest
                )

                def make_tool(
                    scope_arg,
                    step_arg,
                    task_arg,
                    feedback_arg,
                    allocation_arg,
                    frozen_operations_arg,
                ):
                    captured: list[object] = []

                    async def authorize(spec: PersonalToolSpec, data: Contract) -> bool:
                        """Authorize an exact operation and its validated arguments.

                        The registry has already parsed ``data`` under the tool's
                        closed schema.  This layer binds it to the immutable
                        server snapshot made immediately after plan approval;
                        neither a model nor a later registry mutation can add a
                        tool or change its permission/category for this task.
                        The application callback then performs its task-specific
                        argument check against the same frozen scope.
                        """

                        registered_grant = dict(frozen_operations_arg).get(spec.name)
                        if (
                            registered_grant is None
                            or registered_grant != spec.permission
                            or spec.permission not in scope_arg.permissions
                        ):
                            return False
                        try:
                            canonical = spec.input_schema.model_validate(
                                data.model_dump(warnings=False)
                            )
                        except Exception:  # noqa: BLE001 - reject malformed tool data closed
                            return False
                        if canonical != data:
                            return False
                        try:
                            return (
                                await self._authorize_tool_input(scope_arg, spec, canonical)
                            ) is True
                        except asyncio.CancelledError:
                            raise
                        except TimeoutError:
                            raise
                        except Exception:  # noqa: BLE001 - deny policy failures without details
                            return False

                    async def call_personal_agent(
                        objective: str, instructions: str, expected_output: str
                    ) -> str:
                        if (objective, instructions, expected_output) != (
                            step_arg.objective,
                            step_arg.instructions,
                            step_arg.expected_output,
                        ):
                            raise ValueError("task scope mismatch")
                        run = await personal.run(
                            task_arg,
                            tool_budget=budget,
                            model_budget=model_budget,
                            max_tool_calls=self.limits.max_specialist_tool_calls,
                            tool_input_authorizer=authorize,
                            revision_feedback=feedback_arg,
                            recursion_limit=allocation_arg,
                        )
                        captured.append(run)
                        return "Specialist report available for independent evaluation."

                    tool = StructuredTool.from_function(
                        coroutine=call_personal_agent,
                        name="call_personal_agent",
                        description="Invoke the approved Personal Agent task.",
                        args_schema=PersonalDelegationInput,
                    )
                    return tool, captured

                for step_index, step in enumerate(steps):
                    subtask_id = uuid4().hex
                    todo = progress.todo_for_step(step_index) if progress is not None else None
                    scope = ApprovedScope(
                        parent_task_id=context.task_id,
                        conversation_id=context.conversation_id,
                        original_objective=request.objective,
                        plan_objective=plan.objective,
                        steps=steps,
                        selected_step=step_index,
                        specialist_task_id=subtask_id,
                        permissions=context.available_permissions,
                    )
                    # Preserve an immutable operation manifest at plan approval
                    # time.  It is intentionally separate from model-visible
                    # plan text and paired with the exact-argument callback.
                    scope = ApprovedScope.model_validate(scope.model_dump(warnings=False))
                    feedback: tuple[EvaluationCheck, ...] = ()
                    attempt_number = 0
                    while True:
                        if len(attempts) >= self.limits.max_personal_attempts:
                            return finish(
                                TaskStatus.FAILED,
                                "Specialist attempt limit reached.",
                                "ATTEMPT_LIMIT",
                            )
                        if evaluation_calls >= self.limits.max_evaluation_calls:
                            return finish(
                                TaskStatus.FAILED, "Evaluation limit reached.", "EVALUATION_LIMIT"
                            )
                        allocation = min(personal.limits.recursion_limit, graph_remaining)
                        if allocation < 1:
                            return finish(
                                TaskStatus.FAILED, "Workflow graph limit reached.", "GRAPH_LIMIT"
                            )
                        graph_remaining -= allocation
                        attempt_number += 1
                        refreshed = build_runtime_context(
                            task_id=subtask_id,
                            conversation_id=context.conversation_id,
                            timezone=context.timezone,
                            clock=supervisor._clock,
                            trusted_access=TrustedAccessContext(
                                permissions=context.available_permissions,
                                approval_policy=context.approval_policy,
                            ),
                            preferences=context.preferences,
                            memory_references=context.memory_references,
                        )
                        task = SpecialistTaskInput(
                            task_id=subtask_id,
                            objective=step.objective,
                            instructions=step.instructions,
                            expected_output=step.expected_output,
                            context=refreshed,
                        )

                        # Bind the exact server-approved scope and operation
                        # manifest per attempt; the model cannot set IDs, grants,
                        # tool names, categories, or raw arguments.
                        tool, captured = make_tool(
                            scope,
                            step,
                            task,
                            feedback,
                            allocation,
                            frozen_operations_at_approval,
                        )
                        if todo is not None:
                            progress.start_todo(todo.todo_id, specialist_task_id=subtask_id)
                            progress.specialist_started(todo.todo_id, specialist_task_id=subtask_id)
                        event("specialist_invoked")
                        try:
                            await tool.ainvoke(
                                {
                                    "objective": step.objective,
                                    "instructions": step.instructions,
                                    "expected_output": step.expected_output,
                                }
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001 - do not expose dispatch diagnostics
                            _log_exception("specialist_dispatch", exc)
                            receipts = tuple(
                                receipt
                                for captured_run in captured
                                for receipt in receipts_from_run(captured_run)
                            )
                            retain_proposals(receipts)
                            failed_report = failed_specialist_report(
                                task,
                                receipts,
                                code="SPECIALIST_DISPATCH_ERROR",
                                summary="Personal Agent dispatch failed.",
                            )
                            record_rejected_attempt(
                                task,
                                attempt_number,
                                failed_report,
                                check_name="dispatch",
                                explanation="Specialist dispatch failed.",
                                summary="Specialist dispatch could not be completed.",
                            )
                            return finish(
                                TaskStatus.FAILED,
                                "Personal Agent dispatch failed.",
                                "SPECIALIST_DISPATCH_ERROR",
                            )
                        if len(captured) != 1:
                            receipts = tuple(
                                receipt
                                for captured_run in captured
                                for receipt in receipts_from_run(captured_run)
                            )
                            retain_proposals(receipts)
                            failed_report = failed_specialist_report(
                                task,
                                receipts,
                                code="SPECIALIST_DISPATCH_ERROR",
                                summary="Personal Agent dispatch did not return one run.",
                            )
                            record_rejected_attempt(
                                task,
                                attempt_number,
                                failed_report,
                                check_name="dispatch",
                                explanation="Specialist dispatch did not return one run.",
                                summary="Specialist dispatch could not be completed.",
                            )
                            return finish(
                                TaskStatus.FAILED,
                                "Personal Agent dispatch failed.",
                                "SPECIALIST_DISPATCH_ERROR",
                            )
                        run = captured[0]
                        receipts = receipts_from_run(run)
                        retain_proposals(receipts)
                        if todo is not None:
                            progress.specialist_completed(
                                todo.todo_id, specialist_task_id=subtask_id
                            )
                        try:
                            checkpoint()
                        except asyncio.CancelledError:
                            raise
                        except TimeoutError:
                            failed_report = failed_specialist_report(
                                task,
                                receipts,
                                code="TIMEOUT",
                                summary="Workflow timed out after specialist execution.",
                            )
                            record_rejected_attempt(
                                task,
                                attempt_number,
                                failed_report,
                                check_name="timeout",
                                explanation="Workflow timed out before evaluation.",
                                summary="Specialist execution could not be evaluated before timeout.",
                            )
                            return finish(TaskStatus.FAILED, "Workflow timed out.", "TIMEOUT")
                        try:
                            if not isinstance(run, PersonalRun):
                                raise TypeError("invalid specialist run")
                            report = SpecialistTaskReport[PersonalResult].model_validate(
                                run.report.model_dump(warnings=False)
                            )
                            if report.task_id != subtask_id or report.agent_name != "personal":
                                raise ValueError("specialist identity mismatch")
                        except Exception:  # noqa: BLE001 - invalid reports are never passed to eval
                            failed_report = failed_specialist_report(
                                task,
                                receipts,
                                code="SPECIALIST_REPORT_INVALID",
                                summary="Personal Agent returned an invalid specialist report.",
                            )
                            record_rejected_attempt(
                                task,
                                attempt_number,
                                failed_report,
                                check_name="report_validation",
                                explanation="Specialist report validation failed.",
                                summary="Specialist report could not be evaluated.",
                            )
                            return finish(
                                TaskStatus.FAILED,
                                "Personal Agent returned an invalid specialist report.",
                                "SPECIALIST_REPORT_INVALID",
                            )
                        event("specialist_finished")
                        event("evaluation_started")
                        evaluation_calls += 1

                        if self._evaluator.requires_semantic and self._evaluator.semantic_available:
                            model_allocation = self._evaluator.limits.max_model_calls
                            graph_allocation = self._evaluator.limits.recursion_limit
                            if model_allocation > evaluator_model_remaining:
                                record_rejected_attempt(task, attempt_number, report)
                                return finish(
                                    TaskStatus.FAILED,
                                    "Evaluator model-call limit reached.",
                                    "EVALUATOR_MODEL_LIMIT",
                                )
                            if graph_allocation > graph_remaining:
                                record_rejected_attempt(task, attempt_number, report)
                                return finish(
                                    TaskStatus.FAILED,
                                    "Workflow graph limit reached.",
                                    "GRAPH_LIMIT",
                                )
                            evaluator_model_remaining -= model_allocation
                            graph_remaining -= graph_allocation
                        try:
                            evaluation = await self._evaluator.evaluate_agent_task(
                                EvaluationInput(
                                    request=request,
                                    parent_context=context,
                                    scope=scope,
                                    task=task,
                                    report=report,
                                    receipts=receipts,
                                    registered_tools=dict(frozen_operations_at_approval),
                                ),
                                model_budget=model_budget,
                            )
                            checkpoint()
                            evaluation = EvaluationRun.model_validate(
                                evaluation.model_dump(warnings=False)
                            )
                            # The validated result remains the public workflow
                            # contract. Preserve the live registry receipts only
                            # as a process-local capability for safe projections.
                            evaluation.retain_private_receipts(receipts)
                            result = EvaluationResult.model_validate(
                                evaluation.result.model_dump(warnings=False)
                            )
                            if result.task_id != subtask_id or result.agent_name != "personal":
                                raise ValueError("evaluation identity mismatch")
                        except asyncio.CancelledError:
                            if overall_timeout.expired():
                                record_rejected_attempt(task, attempt_number, report)
                            raise
                        except TimeoutError:
                            record_rejected_attempt(task, attempt_number, report)
                            return finish(TaskStatus.FAILED, "Evaluation timed out.", "TIMEOUT")
                        except Exception:  # noqa: BLE001 - do not expose evaluator diagnostics
                            record_rejected_attempt(task, attempt_number, report)
                            return finish(
                                TaskStatus.FAILED, "Evaluation failed.", "EVALUATION_ERROR"
                            )
                        attempts.append(
                            WorkflowAttempt(
                                task_id=subtask_id,
                                attempt=attempt_number,
                                report=report,
                                evaluation=result,
                                evaluation_details=evaluation,
                            )
                        )
                        if todo is not None:
                            progress.record_evaluation(
                                todo.todo_id,
                                specialist_task_id=subtask_id,
                                evaluation=result,
                            )
                        if evaluation.failure is not None:
                            event("evaluation_rejected")
                            known_failures = {
                                "EVALUATOR_TIMEOUT",
                                "EVALUATOR_MODEL_ERROR",
                                "EVALUATOR_VALIDATION_ERROR",
                                "EVALUATOR_LIMIT",
                                "EVALUATOR_MODEL_LIMIT",
                                "VERIFIER_ERROR",
                            }
                            failure_code = evaluation.failure.code
                            return finish(
                                TaskStatus.FAILED,
                                "Evaluation failed.",
                                failure_code
                                if failure_code in known_failures
                                else "EVALUATION_ERROR",
                            )
                        if result.outcome == EvaluationOutcome.ACCEPTED:
                            event("evaluation_accepted")
                            required = {
                                "identity",
                                "scope",
                                "receipts",
                                "permissions",
                                "tool_execution",
                                "evidence",
                                "completion",
                            }
                            if self._evaluator.requires_semantic:
                                required.add("semantics")
                            check_names = [check.name for check in result.checks]
                            if (
                                report.status != TaskStatus.COMPLETED
                                or proposals
                                or len(check_names) != len(set(check_names))
                                or not required.issubset(check_names)
                                or not all(check.passed for check in result.checks)
                            ):
                                return finish(
                                    TaskStatus.FAILED,
                                    "Accepted result conflicts with execution records.",
                                    "EVALUATION_CONFLICT",
                                )
                            if todo is not None:
                                verified = next(
                                    (
                                        assessment.reference
                                        for assessment in evaluation.evidence
                                        if assessment.provenance == EvidenceProvenance.VERIFIED
                                    ),
                                    None,
                                )
                                if verified is None:
                                    return finish(
                                        TaskStatus.FAILED,
                                        "Accepted result lacks verified completion evidence.",
                                        "EVALUATION_CONFLICT",
                                    )
                                progress.complete_todo(
                                    todo.todo_id,
                                    completion=VerifiedTodoCompletion(
                                        execution_task_id=subtask_id,
                                        evaluation=result,
                                        evidence=verified,
                                    ),
                                )
                            break
                        event("evaluation_rejected")
                        if report.status == TaskStatus.FAILED:
                            workflow_model_limit = any(
                                error.code == "WORKFLOW_MODEL_CALL_LIMIT" for error in report.errors
                            )
                            return finish(
                                TaskStatus.FAILED,
                                (
                                    "Workflow model-call limit reached."
                                    if workflow_model_limit
                                    else "Personal Agent execution failed."
                                ),
                                (
                                    "WORKFLOW_MODEL_CALL_LIMIT"
                                    if workflow_model_limit
                                    else "SPECIALIST_FAILED"
                                ),
                            )
                        if result.outcome == EvaluationOutcome.NEEDS_HUMAN_APPROVAL:
                            if not proposals:
                                if todo is not None:
                                    progress.block_todo(
                                        todo.todo_id,
                                        specialist_task_id=subtask_id,
                                        failure=FailureInfo(
                                            code="HUMAN_REVIEW_REQUIRED",
                                            message="Human review is required before this work can finish.",
                                        ),
                                    )
                                return finish(
                                    TaskStatus.NEEDS_REVISION, "Human review is required."
                                )
                            if len({a.action_id for a in proposals}) != len(proposals):
                                return finish(
                                    TaskStatus.FAILED,
                                    "Approval identifiers are ambiguous.",
                                    "AMBIGUOUS_ACTION_IDS",
                                )
                            if todo is not None:
                                progress.block_todo(
                                    todo.todo_id,
                                    specialist_task_id=subtask_id,
                                    failure=FailureInfo(
                                        code="APPROVAL_REQUIRED",
                                        message="Human approval is required before this work can finish.",
                                    ),
                                )
                            return finish(
                                TaskStatus.NEEDS_APPROVAL, "An action requires human approval."
                            )
                        if result.outcome != EvaluationOutcome.NEEDS_REVISION:
                            return finish(
                                TaskStatus.FAILED, "Specialist work was rejected.", "REJECTED"
                            )
                        if revisions >= self.limits.max_revisions:
                            if todo is not None:
                                progress.block_todo(
                                    todo.todo_id,
                                    specialist_task_id=subtask_id,
                                    failure=FailureInfo(
                                        code="REVISION_LIMIT",
                                        message="The allowed revision limit was reached.",
                                    ),
                                )
                            return finish(TaskStatus.NEEDS_REVISION, "Revision limit reached.")
                        revisions += 1
                        feedback = tuple(check for check in result.checks if not check.passed)
                        if todo is not None:
                            progress.revise_todo(
                                todo.todo_id,
                                reason="Independent evaluation requested a bounded revision.",
                                failed_checks=feedback,
                            )
                        event("revision_requested")
                return finish(TaskStatus.COMPLETED, "Task completed after independent evaluation.")

            async with asyncio.timeout(self.limits.timeout_seconds) as overall_timeout:
                async with self._semaphore:
                    result = await execute()
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise asyncio.CancelledError
            if overall_timeout.expired():
                events[:] = [event for event in events if event.event != "workflow_completed"]
                return finish(TaskStatus.FAILED, "Workflow timed out.", "TIMEOUT")
            return result
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            return finish(TaskStatus.FAILED, "Workflow timed out.", "TIMEOUT")
        except Exception:  # noqa: BLE001 - preserve a sanitized boundary
            return finish(TaskStatus.FAILED, "Workflow failed.", "INTERNAL_ERROR")
