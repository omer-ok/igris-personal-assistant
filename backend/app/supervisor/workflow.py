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
from app.personal import PersonalResult
from app.personal.registry import PersonalToolSpec, ToolCallBudget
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

if TYPE_CHECKING:
    from app.evaluator import ApprovedScope, Evaluator


class WorkflowLimits(Contract):
    """Limits are global to a workflow; graph steps reserve per-graph budgets."""

    max_personal_attempts: Annotated[int, Field(strict=True, ge=1, le=20)] = 3
    max_revisions: Annotated[int, Field(strict=True, ge=0, le=19)] = 2
    max_evaluation_calls: Annotated[int, Field(strict=True, ge=1, le=20)] = 3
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
        self, supervisor: Supervisor, request: AgentTaskRequest, context: RuntimeContext
    ) -> SupervisorRun:
        from app.evaluator import ApprovedScope, ApprovedStep, EvaluationInput, EvaluationRun

        try:
            if not isinstance(request, AgentTaskRequest) or not isinstance(context, RuntimeContext):
                raise TypeError("invalid request")
            request = AgentTaskRequest.model_validate(request.model_dump(warnings=False))
            context = RuntimeContext.model_validate(context.model_dump(warnings=False))
        except Exception:  # noqa: BLE001 - do not expose malformed input or validation payloads
            message = "Invalid workflow request."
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
                        event="workflow_failed", task_id="invalid-task", timestamp=datetime.now(UTC)
                    ),
                ),
            )

        events: list[TraceEvent] = []
        attempts: list[WorkflowAttempt] = []
        proposals: list[ProposedAction] = []
        plan: TaskPlan | None = None
        graph_remaining = self.limits.max_graph_steps
        evaluation_calls = 0
        evaluator_model_remaining = self.limits.max_evaluator_model_calls
        revisions = 0
        budget = ToolCallBudget(self.limits.max_specialist_tool_calls)

        def event(name: str) -> None:
            try:
                events.append(
                    TraceEvent(event=name, task_id=context.task_id, timestamp=supervisor._clock())
                )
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
            )

        try:

            async def execute() -> SupervisorRun:
                nonlocal \
                    plan, \
                    graph_remaining, \
                    evaluation_calls, \
                    revisions, \
                    evaluator_model_remaining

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
                plan_result = await planner.run(request, context)
                checkpoint()
                if plan_result.response.status != TaskStatus.COMPLETED or plan_result.plan is None:
                    return finish(TaskStatus.FAILED, "Planning failed.", "PLANNING_FAILED")
                plan = TaskPlan.model_validate(plan_result.plan.model_dump(warnings=False))
                event("plan_created")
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

                def make_tool(scope_arg, step_arg, task_arg, feedback_arg, allocation_arg):
                    captured = []

                    async def authorize(spec: PersonalToolSpec, data: Contract) -> bool:
                        return await self._authorize_tool_input(scope_arg, spec, data) is True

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

                        # Bind scope per attempt; the model cannot set IDs or grants.
                        tool, captured = make_tool(scope, step, task, feedback, allocation)
                        event("specialist_invoked")
                        await tool.ainvoke(
                            {
                                "objective": step.objective,
                                "instructions": step.instructions,
                                "expected_output": step.expected_output,
                            }
                        )
                        checkpoint()
                        run = captured[0]
                        report = SpecialistTaskReport[PersonalResult].model_validate(
                            run.report.model_dump(warnings=False)
                        )
                        if report.task_id != subtask_id or report.agent_name != "personal":
                            raise ValueError("specialist identity mismatch")
                        event("specialist_finished")
                        proposals.extend(run.pending_proposals)
                        event("evaluation_started")
                        evaluation_calls += 1

                        def record_failed_evaluation(task_id, number, checked_report) -> None:
                            rejected = EvaluationResult(
                                task_id=task_id,
                                agent_name="personal",
                                outcome=EvaluationOutcome.REJECTED,
                                summary="Evaluation could not be completed.",
                                checks=(
                                    EvaluationCheck(
                                        name="evaluation",
                                        passed=False,
                                        explanation="Evaluation failed.",
                                    ),
                                ),
                            )
                            attempts.append(
                                WorkflowAttempt(
                                    task_id=task_id,
                                    attempt=number,
                                    report=checked_report,
                                    evaluation=rejected,
                                )
                            )

                        if self._evaluator.requires_semantic and self._evaluator.semantic_available:
                            model_allocation = self._evaluator.limits.max_model_calls
                            graph_allocation = self._evaluator.limits.recursion_limit
                            if model_allocation > evaluator_model_remaining:
                                record_failed_evaluation(subtask_id, attempt_number, report)
                                return finish(
                                    TaskStatus.FAILED,
                                    "Evaluator model-call limit reached.",
                                    "EVALUATOR_MODEL_LIMIT",
                                )
                            if graph_allocation > graph_remaining:
                                record_failed_evaluation(subtask_id, attempt_number, report)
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
                                    receipts=run.receipts,
                                    registered_tools=personal.tool_manifest,
                                )
                            )
                            checkpoint()
                            evaluation = EvaluationRun.model_validate(
                                evaluation.model_dump(warnings=False)
                            )
                            result = EvaluationResult.model_validate(
                                evaluation.result.model_dump(warnings=False)
                            )
                            if result.task_id != subtask_id or result.agent_name != "personal":
                                raise ValueError("evaluation identity mismatch")
                        except asyncio.CancelledError:
                            if overall_timeout.expired():
                                record_failed_evaluation(subtask_id, attempt_number, report)
                            raise
                        except TimeoutError:
                            record_failed_evaluation(subtask_id, attempt_number, report)
                            return finish(TaskStatus.FAILED, "Evaluation timed out.", "TIMEOUT")
                        except Exception:  # noqa: BLE001 - do not expose evaluator diagnostics
                            record_failed_evaluation(subtask_id, attempt_number, report)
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
                        if evaluation.failure is not None:
                            event("evaluation_rejected")
                            known_failures = {
                                "EVALUATOR_TIMEOUT",
                                "EVALUATOR_MODEL_ERROR",
                                "EVALUATOR_VALIDATION_ERROR",
                                "EVALUATOR_LIMIT",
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
                            break
                        event("evaluation_rejected")
                        if report.status == TaskStatus.FAILED:
                            return finish(
                                TaskStatus.FAILED,
                                "Personal Agent execution failed.",
                                "SPECIALIST_FAILED",
                            )
                        if result.outcome == EvaluationOutcome.NEEDS_HUMAN_APPROVAL:
                            if not proposals:
                                return finish(
                                    TaskStatus.NEEDS_REVISION, "Human review is required."
                                )
                            if len({a.action_id for a in proposals}) != len(proposals):
                                return finish(
                                    TaskStatus.FAILED,
                                    "Approval identifiers are ambiguous.",
                                    "AMBIGUOUS_ACTION_IDS",
                                )
                            return finish(
                                TaskStatus.NEEDS_APPROVAL, "An action requires human approval."
                            )
                        if result.outcome != EvaluationOutcome.NEEDS_REVISION:
                            return finish(
                                TaskStatus.FAILED, "Specialist work was rejected.", "REJECTED"
                            )
                        if revisions >= self.limits.max_revisions:
                            return finish(TaskStatus.NEEDS_REVISION, "Revision limit reached.")
                        revisions += 1
                        feedback = tuple(check for check in result.checks if not check.passed)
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
