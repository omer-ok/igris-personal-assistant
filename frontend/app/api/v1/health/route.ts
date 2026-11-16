import { isHealthResponse } from "../../../../lib/contracts";
import { backendUrl } from "../../../../lib/server";

export async function GET() {
  try {
    const response = await fetch(backendUrl("/api/v1/health"), {
      cache: "no-store", signal: AbortSignal.timeout(5000),
    });
    const result: unknown = await response.json();
    if (!response.ok || !isHealthResponse(result)) throw new Error("invalid health");
    return Response.json(result, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ error: "Backend unavailable" }, { status: 503 });
  }
}
