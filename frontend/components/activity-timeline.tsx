import type { ActivityEvent } from "../lib/activity-stream";

const labels: Record<ActivityEvent["stage"], string> = {
  planning: "Planning", specialist: "Personal Agent", tool: "Integration", verification: "Verifying evidence",
  revision: "Revising", approval: "Approval", workflow: "Workflow",
};
const states: Record<ActivityEvent["status"], string> = {
  started: "Started", running: "In progress", completed: "Completed", failed: "Failed",
  cancelled: "Cancelled", needs_approval: "Needs approval", needs_revision: "Needs revision",
};

export function ActivityTimeline({ events, running, onCancel }: {
  events: ActivityEvent[]; running: boolean; onCancel: () => void;
}) {
  if (!events.length) return null;
  return <details className="activity-timeline" open>
    <summary>Task activity {running ? "· In progress" : ""}</summary>
    <ol>{events.map((item) => <li key={item.event_id}>
      <span>{labels[item.stage]}{item.tool_name ? ` · ${item.tool_name}` : ""}</span>
      <strong>{states[item.status]}</strong>
    </li>)}</ol>
    {running && <button type="button" onClick={onCancel}>Cancel task</button>}
  </details>;
}
