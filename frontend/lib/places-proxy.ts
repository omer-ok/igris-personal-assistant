import "server-only";

import { backendUrl, localRequest, readBoundedBody } from "./server";

export async function proxyPlaces(request: Request, path: string, validInput: (value: unknown) => boolean, validResponse: (value: unknown) => boolean): Promise<Response> {
  if (!localRequest(request)) return Response.json({ error: "Request rejected" }, { status: 403 });
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) return Response.json({ error: "Invalid request" }, { status: 415 });
  try {
    const raw = await readBoundedBody(request, 16_384);
    if (raw === null) return Response.json({ error: "Invalid request" }, { status: 400 });
    let body: unknown;
    try { body = JSON.parse(raw); } catch { return Response.json({ error: "Invalid request" }, { status: 400 }); }
    if (!validInput(body)) return Response.json({ error: "Invalid request" }, { status: 400 });
    const token = process.env.IGRIS_LOCAL_API_TOKEN;
    if (!token || token.length < 32) throw new Error("missing configuration");
    const response = await fetch(backendUrl(path), { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` }, body: JSON.stringify(body), cache: "no-store", signal: AbortSignal.any([request.signal, AbortSignal.timeout(15_000)]) });
    const result: unknown = await response.json();
    if (!response.ok) {
      // Keep backend/provider details private while preserving a category the
      // UI can use for a helpful retry/configuration message.
      const category = response.status === 404 ? "not_found" : response.status === 429 ? "rate_limited" :
        response.status === 502 ? "invalid_response" : response.status === 503 ? "unavailable" : "failed";
      return Response.json({ error: "Places request could not be completed", category }, {
        status: response.status, headers: { "Cache-Control": "no-store" },
      });
    }
    if (!validResponse(result)) throw new Error("invalid response");
    return Response.json(result, { headers: { "Cache-Control": "no-store" } });
  } catch { return Response.json({ error: "Places service unavailable" }, { status: 503, headers: { "Cache-Control": "no-store" } }); }
}
