import { activityStepLabel, type ActivityEvent } from "../lib/activity-stream";

const labels: Record<ActivityEvent["stage"], string> = {
  planning: "Planning", specialist: "Personal Agent", tool: "Integration", approval: "Approval", workflow: "Workflow",
};
const states: Record<ActivityEvent["status"], string> = {
  started: "Started", running: "In progress", completed: "Completed", failed: "Failed",
  cancelled: "Cancelled", needs_approval: "Needs approval",
};

const operations: Partial<Record<NonNullable<ActivityEvent["tool_name"]>, string>> = {
  search_places: "Searching places", nearby_places: "Searching nearby places", get_place_details: "Retrieving place details", get_place_hours: "Checking opening hours", get_place_photos: "Retrieving place photos",
  gmail_search_messages: "Searching Gmail", gmail_list_messages: "Finding matching emails",
  gmail_get_message: "Retrieving email contents", gmail_get_thread: "Reading conversation thread",
  gmail_list_attachment_metadata: "Checking attachments", gmail: "Retrieving Gmail results",
};

export function ActivityTimeline({ events, running, onCancel }: {
  events: ActivityEvent[]; running: boolean; onCancel: () => void;
}) {
  if (!events.length) return null;
  const latest = events.at(-1)!;
  const label = latest.tool_name && operations[latest.tool_name] || labels[latest.stage];
  return <details className="activity-timeline">
    <summary>{label} · {states[latest.status]} {running && "· In progress"}</summary>
    <ol>{events.map((item) => <li key={item.event_id}>
      <span>{item.tool_name && operations[item.tool_name] || labels[item.stage]}{activityStepLabel(item) ? ` · ${activityStepLabel(item)}` : ""}</span>
      <strong>{states[item.status]}</strong>
    </li>)}</ol>
    {running && <button type="button" onClick={onCancel}>Cancel task</button>}
  </details>;
}
