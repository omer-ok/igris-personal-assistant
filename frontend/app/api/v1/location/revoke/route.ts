import { backendUrl, localRequest, readBoundedBody } from "../../../../../lib/server";

function valid(value: unknown): value is { conversation_id: string; location_capability_token: string } {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  return Object.keys(record).every((key) => ["conversation_id", "location_capability_token"].includes(key)) &&
    typeof record.conversation_id === "string" && record.conversation_id.length >= 8 && record.conversation_id.length <= 128 &&
    typeof record.location_capability_token === "string" && /^[A-Za-z0-9_-]{32,100}$/.test(record.location_capability_token);
}

export async function POST(request: Request) {
  if (!localRequest(request)) return Response.json({ error: "Request rejected" }, { status: 403 });
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
    return Response.json({ error: "Invalid request" }, { status: 415 });
  }
  try {
    const body = await readBoundedBody(request, 2_000);
    if (body === null) return Response.json({ error: "Invalid request" }, { status: 400 });
    let input: unknown;
    try { input = JSON.parse(body); } catch { return Response.json({ error: "Invalid request" }, { status: 400 }); }
    if (!valid(input)) return Response.json({ error: "Invalid request" }, { status: 400 });
    const token = process.env.IGRIS_LOCAL_API_TOKEN;
    if (!token || token.length < 32) return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503 });
    const response = await fetch(backendUrl("/api/v1/location/revoke"), {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
      body: JSON.stringify(input),
      cache: "no-store",
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(8_000)]),
    });
    if (!response.ok) return Response.json({ code: "BACKEND_UNAVAILABLE" }, { status: 503 });
    const output: unknown = await response.json();
    if (typeof output !== "object" || output === null || Array.isArray(output) ||
      Object.keys(output).length !== 1 || typeof (output as { revoked?: unknown }).revoked !== "boolean") {
      return Response.json({ code: "BACKEND_UNAVAILABLE" }, { status: 503 });
    }
    return Response.json(output, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ code: "BACKEND_UNAVAILABLE" }, { status: 503 });
  }
}
