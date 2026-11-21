import { isHealthResponse } from "../../../../lib/contracts";
import { backendUrl } from "../../../../lib/server";

export async function GET() {
  try {
    const token = process.env.IGRIS_LOCAL_API_TOKEN;
    if (!token || token.length < 32) {
      return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503, headers: { "Cache-Control": "no-store" } });
    }
    const response = await fetch(backendUrl("/api/v1/ready"), {
      headers: { Authorization: `Bearer ${token}` }, cache: "no-store", signal: AbortSignal.timeout(5000),
    });
    if (response.status === 401) return Response.json({ code: "LOCAL_TOKEN_MISMATCH" }, { status: 503, headers: { "Cache-Control": "no-store" } });
    if (response.status === 503) return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503, headers: { "Cache-Control": "no-store" } });
    const result: unknown = await response.json();
    if (!response.ok || !isHealthResponse(result)) throw new Error("invalid health");
    return Response.json(result, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ error: "Backend unavailable" }, { status: 503 });
  }
}
