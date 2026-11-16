export type HealthResponse = { status: "ok" };
export type ChatRequest = { message: string };
export type ChatResponse = { status: "unavailable"; message: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isHealthResponse(value: unknown): value is HealthResponse {
  return isRecord(value) && value.status === "ok";
}

export function isChatResponse(value: unknown): value is ChatResponse {
  return isRecord(value) && value.status === "unavailable" &&
    typeof value.message === "string" && value.message.length > 0;
}

export function isChatRequest(value: unknown): value is ChatRequest {
  return isRecord(value) && Object.keys(value).length === 1 &&
    typeof value.message === "string" && value.message.trim().length > 0 &&
    value.message.length <= 4000;
}
