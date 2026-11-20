# Supervisor planning and TODO progress

This document describes the additional in-memory planning capability within
Milestone 1. It does not add a task database, persistent state, new specialist,
MCP planning server, Maps feature, or permission system.

## Boundaries

`TaskPlan` remains a model-produced proposal. `PlanningTracker` turns it into a
typed `SupervisorExecutionPlan` for one `EvaluatedWorkflow.run` call. The
tracker is not an authorization service. The existing workflow remains the
only execution authority:

```text
model-proposed plan
  → trusted plan approval
  → frozen ApprovedScope + frozen server tool manifest
  → exact input authorization in the Personal registry
  → private receipts
  → independent evidence/completion evaluation
  → verified TODO completion or a safe non-completed state
```

The visible frozen-plan snapshot is immutable observability data. The private
per-step `ApprovedScope`, tool-input authorizer, and receipt attestation are
still the controls that protect an actual handler invocation.

## Contracts and state

`backend/app/supervisor/planning.py` defines the Pydantic v2 contracts:

- `SupervisorExecutionPlan` and `SupervisorPlanStep`
- `TodoItem` and `TodoStatus`
- `PlanningLifecycleEvent` and `PlanningEventType`
- `PlanRevision`
- `FrozenPlanScope` / `FrozenToolGrant`

TODO IDs, plan-step IDs, dependencies, timestamps, optional specialist links,
execution task IDs, evaluation results, verified completion evidence, and safe
blockers are all structured fields. Plans reject duplicate IDs, unknown
dependencies, dependency cycles, invalid transitions, and completed TODOs
without accepted evaluation plus verified evidence. Completed TODOs cannot be
rewritten, blocked, or cancelled.

The tracker emits only safe event metadata: workflow, conversation, plan,
TODO, specialist-task and evaluation-outcome IDs/statuses. It does not emit
tool arguments, private receipts, credentials, raw message/document contents,
or private model reasoning.

## Revisions, approvals, and cancellation

A revision can only reset an evaluated `needs_revision` TODO to pending. It
records failed deterministic checks and binds to the original frozen-scope ID.
It cannot alter steps, tools, permissions, or specialist assignment. Existing
workflow revision, model, graph, tool, evaluation, concurrency, and duration
budgets remain shared and are not reset by progress tracking.

An approval-required result is marked distinctly from a failed result. No
proposed external action runs. A cancellation records cancellation of remaining
in-memory TODOs but does not claim to undo an external effect that may have
already occurred.

## Frontend

The Next.js `SupervisorProgress` component receives a narrow, runtime-checked
`SupervisorProgress` projection. It displays plan/TODO states, specialist
assignment, safe blockers, evaluation outcomes, and approval status. The
current HTTP API exposes no Supervisor run endpoint, so the dashboard renders
an empty state. Wiring a transport requires an explicitly authorized API change
and must project only the safe structured fields described above.

## Persistence limitation

All plan, TODO, event, revision, and frozen-scope snapshot data are discarded
when a workflow run finishes or the process exits. PostgreSQL, LangGraph
checkpoint persistence, long-term task history, and encrypted persistence are
deferred to Milestone 4.
