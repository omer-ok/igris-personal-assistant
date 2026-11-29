import { isPlaceMapResponse, isPlaceDetailsResponse, isPlaceHoursResponse, isPlacePhotosResponse, type PlaceDetailsResponse, type PlaceHoursResponse, type PlacePhotosResponse, type PlaceMapResponse } from "./places.ts";
import { isEmailWorkspaceResult, type EmailWorkspaceResult } from "./email.ts";

export type HealthResponse = { status: "ok" };
export type ChatHistoryTurn = { role: "user" | "assistant"; content: string };
export type ChatLocation = { latitude: number; longitude: number; accuracy_meters?: number; captured_at?: string };
export type ChatRequest = {
  message: string;
  conversation_id?: string;
  history?: ChatHistoryTurn[];
  location?: ChatLocation;
  location_capability_token?: string;
  location_hint?: string;
  selected_place_id?: string;
  place_selection_token?: string;
  selected_email_id?: string;
  email_selection_token?: string;
};
export type TaskStatus = "pending" | "running" | "completed" | "failed" | "needs_approval" | "needs_revision";
export type ChatEvidence = { source_type: string; source_id: string; description: string };
export type ChatToolStatus = { tool_name: string; status: "succeeded" | "failed" | "denied" | "timed_out" | "cancelled" };
export type ChatResponse = {
  task_id: string;
  conversation_id: string;
  status: TaskStatus;
  message: string;
  progress?: SupervisorProgress | null;
  evidence?: ChatEvidence[];
  tools?: ChatToolStatus[];
  error?: { code: string; message: string; retryable?: boolean } | null;
  authorization_actions?: ChatAuthorizationAction[];
  location_request?: ChatLocationRequest | null;
  location_context?: ChatLocationContext | null;
  location_capability_token?: string | null;
  places?: PlaceMapResponse | null;
  place_details?: PlaceDetailsResponse | null;
  place_hours?: PlaceHoursResponse | null;
  place_photos?: PlacePhotosResponse | null;
  directions_url?: string | null;
  place_selection_token?: string | null;
  email?: EmailWorkspaceResult | null;
  email_selection_token?: string | null;
};
export type ChatAuthorizationAction = {
  integration: "gmail" | "calendar" | "documents";
  label: string;
  url: "/api/v1/integrations/google/gmail/authorize" | "/api/v1/integrations/google/calendar/authorize" | "/api/v1/integrations/google/documents/authorize";
};
export type ChatLocationRequest = { message: string; manual_location_supported: boolean };
export type ChatLocationContext = {
  coordinate: ChatLocation;
  radius_meters: number;
  source: "device" | "selected_place";
  reused: boolean;
};
export type TodoStatus = "pending" | "in_progress" | "completed" | "blocked" | "cancelled";
export type PlanStatus =
  | "proposed"
  | "awaiting_approval"
  | "approved"
  | "executing"
  | "completed"
  | "failed"
  | "needs_approval"
  | "cancelled";

export type SupervisorTodo = {
  todo_id: string;
  description: string;
  status: TodoStatus;
  specialist?: string;
  execution_task_id?: string;
  blocker?: { code: string; message: string };
};

export type SupervisorProgressEvent = {
  event: string;
  todo_id?: string;
  specialist_task_id?: string;
};

export type SupervisorProgress = {
  plan_id: string;
  status: PlanStatus;
  tracking_enabled: boolean;
  todos: SupervisorTodo[];
  events?: SupervisorProgressEvent[];
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const todoStatuses = new Set<TodoStatus>(["pending", "in_progress", "completed", "blocked", "cancelled"]);
const planStatuses = new Set<PlanStatus>([
  "proposed",
  "awaiting_approval",
  "approved",
  "executing",
  "completed",
  "failed",
  "needs_approval",
  "cancelled",
]);
const taskStatuses = new Set<TaskStatus>(["pending", "running", "completed", "failed", "needs_approval", "needs_revision"]);
const toolStatuses = new Set<ChatToolStatus["status"]>(["succeeded", "failed", "denied", "timed_out", "cancelled"]);

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isCoordinate(value: unknown): value is ChatLocation {
  return isRecord(value) && hasOnlyKeys(value, ["latitude", "longitude", "accuracy_meters", "captured_at"]) &&
    (value.accuracy_meters === undefined || (typeof value.accuracy_meters === "number" && Number.isFinite(value.accuracy_meters) && value.accuracy_meters >= 0 && value.accuracy_meters <= 100000)) &&
    (value.captured_at === undefined || (typeof value.captured_at === "string" && /Z$/.test(value.captured_at) && Number.isFinite(Date.parse(value.captured_at)))) &&
    typeof value.latitude === "number" && Number.isFinite(value.latitude) && value.latitude >= -90 && value.latitude <= 90 &&
    typeof value.longitude === "number" && Number.isFinite(value.longitude) && value.longitude >= -180 && value.longitude <= 180;
}

function isChatHistoryTurn(value: unknown): value is ChatHistoryTurn {
  return isRecord(value) && hasOnlyKeys(value, ["role", "content"]) &&
    (value.role === "user" || value.role === "assistant") && isNonEmptyString(value.content) && value.content.length <= 1000;
}

function isAuthorizationAction(value: unknown): value is ChatAuthorizationAction {
  const urls = new Set([
    "/api/v1/integrations/google/gmail/authorize",
    "/api/v1/integrations/google/calendar/authorize",
    "/api/v1/integrations/google/documents/authorize",
  ]);
  return isRecord(value) && hasOnlyKeys(value, ["integration", "label", "url"]) &&
    (value.integration === "gmail" || value.integration === "calendar" || value.integration === "documents") &&
    isNonEmptyString(value.label) && value.label.length <= 80 && typeof value.url === "string" && urls.has(value.url);
}

function isLocationRequest(value: unknown): value is ChatLocationRequest {
  return isRecord(value) && hasOnlyKeys(value, ["message", "manual_location_supported"]) &&
    isNonEmptyString(value.message) && value.message.length <= 240 && typeof value.manual_location_supported === "boolean";
}

function isLocationContext(value: unknown): value is ChatLocationContext {
  return isRecord(value) && hasOnlyKeys(value, ["coordinate", "radius_meters", "source", "reused"]) &&
    isCoordinate(value.coordinate) && typeof value.radius_meters === "number" &&
    Number.isFinite(value.radius_meters) && value.radius_meters > 0 && value.radius_meters <= 50_000 &&
    (value.source === "device" || value.source === "selected_place") && typeof value.reused === "boolean";
}

function hasOnlyKeys(value: Record<string, unknown>, allowed: readonly string[]): boolean {
  return Object.keys(value).every((key) => allowed.includes(key));
}

function isSupervisorTodo(value: unknown): value is SupervisorTodo {
  if (!isRecord(value) || !hasOnlyKeys(value, [
    "todo_id", "description", "status", "specialist", "execution_task_id", "blocker",
  ])) return false;
  if (!isNonEmptyString(value.todo_id) || !isNonEmptyString(value.description) ||
    typeof value.status !== "string" || !todoStatuses.has(value.status as TodoStatus)) return false;
  if (value.specialist !== undefined && !isNonEmptyString(value.specialist)) return false;
  if (value.execution_task_id !== undefined && !isNonEmptyString(value.execution_task_id)) return false;
  if (value.blocker !== undefined && (!isRecord(value.blocker) || !hasOnlyKeys(value.blocker, ["code", "message"]) ||
    !isNonEmptyString(value.blocker.code) || !isNonEmptyString(value.blocker.message))) return false;
  return true;
}

function isSupervisorProgressEvent(value: unknown): value is SupervisorProgressEvent {
  if (!isRecord(value) || !hasOnlyKeys(value, ["event", "todo_id", "specialist_task_id"])) return false;
  if (!isNonEmptyString(value.event)) return false;
  if (value.todo_id !== undefined && !isNonEmptyString(value.todo_id)) return false;
  if (value.specialist_task_id !== undefined && !isNonEmptyString(value.specialist_task_id)) return false;
  return true;
}

export function isHealthResponse(value: unknown): value is HealthResponse {
  return isRecord(value) && value.status === "ok";
}

export function isChatResponse(value: unknown): value is ChatResponse {
  if (!isRecord(value) || !hasOnlyKeys(value, ["task_id", "conversation_id", "status", "message", "progress", "evidence", "tools", "error", "authorization_actions", "location_request", "location_context", "location_capability_token", "places", "place_details", "place_hours", "place_photos", "directions_url", "place_selection_token", "email", "email_selection_token"]) ||
    !isNonEmptyString(value.task_id) || !isNonEmptyString(value.conversation_id) || !isNonEmptyString(value.message) ||
    typeof value.status !== "string" || !taskStatuses.has(value.status as TaskStatus)) return false;
  if (value.progress !== undefined && value.progress !== null && !isSupervisorProgress(value.progress)) return false;
  if (value.evidence !== undefined && (!Array.isArray(value.evidence) || !value.evidence.every((item) =>
    isRecord(item) && hasOnlyKeys(item, ["source_type", "source_id", "description"]) &&
    isNonEmptyString(item.source_type) && isNonEmptyString(item.source_id) && isNonEmptyString(item.description)))) return false;
  if (value.tools !== undefined && (!Array.isArray(value.tools) || !value.tools.every((item) =>
    isRecord(item) && hasOnlyKeys(item, ["tool_name", "status"]) && isNonEmptyString(item.tool_name) &&
    typeof item.status === "string" && toolStatuses.has(item.status as ChatToolStatus["status"])) )) return false;
  if (value.authorization_actions !== undefined && (!Array.isArray(value.authorization_actions) || !value.authorization_actions.every(isAuthorizationAction))) return false;
  if (value.location_request !== undefined && value.location_request !== null && !isLocationRequest(value.location_request)) return false;
  if (value.location_context !== undefined && value.location_context !== null && !isLocationContext(value.location_context)) return false;
  if (value.location_capability_token !== undefined && value.location_capability_token !== null && (typeof value.location_capability_token !== "string" || !/^[A-Za-z0-9_-]{32,100}$/.test(value.location_capability_token))) return false;
  if (value.place_details != null && !isPlaceDetailsResponse(value.place_details)) return false;
  if (value.place_hours != null && !isPlaceHoursResponse(value.place_hours)) return false;
  if (value.place_photos != null && !isPlacePhotosResponse(value.place_photos)) return false;
  if (value.directions_url != null && (typeof value.directions_url !== "string" || !value.directions_url.startsWith("https://www.google.com/maps/dir/?api=1&"))) return false;
  if (value.places !== undefined && value.places !== null && !isPlaceMapResponse(value.places)) return false;
  if (value.place_selection_token !== undefined && value.place_selection_token !== null && (typeof value.place_selection_token !== "string" || !/^[A-Za-z0-9_-]{32,100}$/.test(value.place_selection_token))) return false;
  if (value.email !== undefined && value.email !== null && !isEmailWorkspaceResult(value.email)) return false;
  if (value.email_selection_token !== undefined && value.email_selection_token !== null && (typeof value.email_selection_token !== "string" || !/^[A-Za-z0-9_-]{32,100}$/.test(value.email_selection_token))) return false;
  return value.error === undefined || value.error === null ||
    (isRecord(value.error) && hasOnlyKeys(value.error, ["code", "message", "retryable"]) &&
      isNonEmptyString(value.error.code) && isNonEmptyString(value.error.message) &&
      (value.error.retryable === undefined || typeof value.error.retryable === "boolean"));
}

export function isChatRequest(value: unknown): value is ChatRequest {
  if (!isRecord(value) || !hasOnlyKeys(value, ["message", "conversation_id", "history", "location", "location_capability_token", "location_hint", "selected_place_id", "place_selection_token", "selected_email_id", "email_selection_token"]) ||
    typeof value.message !== "string" || value.message.trim().length === 0 || value.message.length > 4000) return false;
  if (value.conversation_id !== undefined && (!isNonEmptyString(value.conversation_id) || value.conversation_id.length < 8 || value.conversation_id.length > 128)) return false;
  if (value.history !== undefined && (!Array.isArray(value.history) || value.history.length > 6 || !value.history.every(isChatHistoryTurn))) return false;
  if (value.location !== undefined && !isCoordinate(value.location)) return false;
  if (value.location_capability_token !== undefined && (typeof value.location_capability_token !== "string" || !/^[A-Za-z0-9_-]{32,100}$/.test(value.location_capability_token))) return false;
  if (value.location_capability_token !== undefined && value.conversation_id === undefined) return false;
  if ((value.selected_place_id === undefined) !== (value.place_selection_token === undefined)) return false;
  if (value.selected_place_id !== undefined && (typeof value.selected_place_id !== "string" || !/^[A-Za-z0-9_-]{1,256}$/.test(value.selected_place_id))) return false;
  if (value.place_selection_token !== undefined && (typeof value.place_selection_token !== "string" || !/^[A-Za-z0-9_-]{32,100}$/.test(value.place_selection_token))) return false;
  if ((value.selected_email_id === undefined) !== (value.email_selection_token === undefined)) return false;
  if (value.selected_email_id !== undefined && (typeof value.selected_email_id !== "string" || !/^[A-Za-z0-9_-]{1,256}$/.test(value.selected_email_id))) return false;
  if (value.email_selection_token !== undefined && (typeof value.email_selection_token !== "string" || !/^[A-Za-z0-9_-]{32,100}$/.test(value.email_selection_token))) return false;
  return value.location_hint === undefined ||
    (isNonEmptyString(value.location_hint) && value.location_hint.length <= 160 && !/[\r\n]/.test(value.location_hint));
}

/** Validate the intentionally safe, frontend-facing Supervisor progress projection. */
export function isSupervisorProgress(value: unknown): value is SupervisorProgress {
  if (!isRecord(value) || !hasOnlyKeys(value, ["plan_id", "status", "tracking_enabled", "todos", "events"])) return false;
  if (!isNonEmptyString(value.plan_id) || typeof value.status !== "string" ||
    !planStatuses.has(value.status as PlanStatus) || typeof value.tracking_enabled !== "boolean" ||
    !Array.isArray(value.todos) || !value.todos.every(isSupervisorTodo)) return false;
  return value.events === undefined || (Array.isArray(value.events) && value.events.every(isSupervisorProgressEvent));
}
