# Supervisor planning and progress

For an actionable task, the Supervisor proposes a structured plan. Trusted
server code approves the plan against the user's request and freezes the
per-step task identity, permissions and tool manifest. The Supervisor invokes
the Personal Agent through `call_personal_agent`; the registry validates actual
tool arguments and permissions before running a handler. Private receipts record
authorized tool observations. A receipt gives provenance, not independent
confirmation of an external provider's facts.

The authorized workflow shares model, tool, graph, concurrency and duration
limits across the task. Approval-required actions are distinct from failures;
no proposed external action is executed automatically. Cancellation does not
undo an external side effect that may already have occurred. The evaluator and
its revision loop are not part of this execution path.

For multi-step plans, `backend/app/supervisor/planning.py` maintains an in-memory
TODO snapshot with stable IDs and dependency order. A step starts when the
Personal Agent is actually dispatched, and completes only after successful
receipts match the task identity, frozen permissions and tool manifest. Failed,
blocked and cancelled work remains distinct. Single-step requests do not create
an empty TODO panel.

The dashboard receives a POST event stream containing fixed, non-sensitive
planning, specialist and tool events actually observed during execution, with
bounded step numbers where applicable. Terminal status follows response
projection. Coordinates, tool arguments, provider contents, private receipts,
credentials and model reasoning are not included in these progress events.
No task database, persistent checkpoint or long-term task history is introduced.
