import { isChatResponse, type ChatResponse } from "./contracts.ts";

export type ActivityEvent = {
  task_id: string;
  event_id: string;
  stage: "planning" | "specialist" | "tool" | "approval" | "workflow";
  status: "started" | "running" | "completed" | "failed" | "cancelled" | "needs_approval";
  timestamp: string;
  tool_name: "search_places" | "nearby_places" | "get_place_details" | "get_place_hours" | "get_place_photos" | "gmail_search_messages" | "gmail_list_messages" | "gmail_get_message" | "gmail_get_thread" | "gmail_list_attachment_metadata" | "gmail" | "calendar" | "places" | "documents" | "specialist" | null;
  step_index?: number | null;
  step_count?: number | null;
};

const stages = new Set(["planning", "specialist", "tool", "approval", "workflow"]);
const statuses = new Set(["started", "running", "completed", "failed", "cancelled", "needs_approval"]);
const tools = new Set(["search_places", "nearby_places", "get_place_details", "get_place_hours", "get_place_photos","gmail_search_messages", "gmail_list_messages", "gmail_get_message", "gmail_get_thread", "gmail_list_attachment_metadata", "gmail", "calendar", "places", "documents", "specialist"]);

export function isActivityEvent(value: unknown): value is ActivityEvent {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const item = value as Record<string, unknown>;
  const hasIndex = Object.hasOwn(item, "step_index");
  const hasCount = Object.hasOwn(item, "step_count");
  const validSteps = hasIndex === hasCount && (!hasIndex ||
    (item.step_index === null && item.step_count === null) ||
    (item.stage === "specialist" && typeof item.step_index === "number" && Number.isInteger(item.step_index) &&
      typeof item.step_count === "number" && Number.isInteger(item.step_count) &&
      item.step_index >= 1 && item.step_count <= 20 && item.step_index <= item.step_count));
  return validSteps && Object.keys(item).every((key) => ["task_id", "event_id", "stage", "status", "timestamp", "tool_name", "step_index", "step_count"].includes(key)) &&
    typeof item.task_id === "string" && /^[A-Za-z0-9_-]{1,128}$/.test(item.task_id) &&
    typeof item.event_id === "string" && /^[A-Za-z0-9_-]{1,128}$/.test(item.event_id) &&
    typeof item.stage === "string" && stages.has(item.stage) &&
    typeof item.status === "string" && statuses.has(item.status) &&
    typeof item.timestamp === "string" && Number.isFinite(Date.parse(item.timestamp)) &&
    (item.tool_name === null || (typeof item.tool_name === "string" && tools.has(item.tool_name)));
}

/** Only display step counts supplied by a validated specialist event. */
export function activityStepLabel(event: ActivityEvent): string | null {
  return event.stage === "specialist" && typeof event.step_index === "number" && typeof event.step_count === "number"
    ? `Step ${event.step_index} of ${event.step_count}` : null;
}

/** Read one bounded SSE POST; a disconnect is an error, never an auto-replay. */
export async function consumeChatStream(response: Response, onActivity: (event: ActivityEvent) => void): Promise<ChatResponse> {
  if (!response.body || !response.headers.get("content-type")?.startsWith("text/event-stream")) throw new Error("Invalid stream");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const seen = new Set<string>();
  let buffer = "";
  let taskId: string | null = null;
  let result: ChatResponse | null = null;
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      if (buffer.length > 1_000_000) throw new Error("Stream frame too large");
      let boundary: RegExpExecArray | null;
      while ((boundary = /\r?\n\r?\n/.exec(buffer)) !== null) {
        const frame = buffer.slice(0, boundary.index).replaceAll("\r", "");
        buffer = buffer.slice(boundary.index + boundary[0].length);
        const event = frame.split("\n").find((line) => line.startsWith("event:"))?.slice(6).trim();
        const payload = frame.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trimStart()).join("\n");
        if (!event && !payload) continue; // SSE heartbeat comment.
        if (!payload || result) throw new Error("Invalid stream frame");
        const data: unknown = JSON.parse(payload);
        if (event === "activity") {
          if (!isActivityEvent(data) || (taskId && taskId !== data.task_id) || seen.has(data.event_id) || seen.size >= 128) throw new Error("Invalid activity");
          taskId = data.task_id;
          seen.add(data.event_id);
          onActivity(data);
        } else if (event === "result") {
          if (!isChatResponse(data) || (taskId && taskId !== data.task_id)) throw new Error("Invalid final result");
          result = data;
        } else throw new Error("Unknown stream event");
      }
      if (done) break;
    }
    if (buffer.trim() || !result) throw new Error("Incomplete stream");
    return result;
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
