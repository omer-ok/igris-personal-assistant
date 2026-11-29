import "server-only";
import { backendUrl, localRequest, readBoundedBody } from "./server";
import { isChatResponse } from "./contracts";

export async function gmailResumeProxy(request: Request, operation: "pending" | "resume") {
  if (!localRequest(request)) return Response.json({ code: "REQUEST_REJECTED" }, { status: 403 });
  const body = await readBoundedBody(request, 16_384);
  if (body === null) return Response.json({ code: "INVALID_REQUEST" }, { status: 400 });
  const token = process.env.IGRIS_LOCAL_API_TOKEN;
  if (!token || token.length < 32) return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503 });
  const session = request.headers.get("cookie")?.split(";").map((part) => part.trim()).find((part) => /^igris_google_oauth_session=[A-Za-z0-9_-]{32,256}$/.test(part));
  try {
    const response = await fetch(backendUrl(`/api/v1/integrations/google/gmail/${operation}`), {
      method: "POST", body, headers: { "Content-Type": "application/json", Accept: operation === "resume" ? "text/event-stream" : "application/json", Authorization: `Bearer ${token}`, ...(session ? { Cookie: session } : {}) },
      cache: "no-store", signal: AbortSignal.any([request.signal, AbortSignal.timeout(70_000)]),
    });
    const headers = new Headers({ "Content-Type": "application/json", "Cache-Control": "no-store" });
    const cookie = response.headers.get("set-cookie");
    if (cookie?.startsWith("igris_google_oauth_session=")) headers.set("Set-Cookie", cookie);
    if (!response.ok) return Response.json({ code: "GMAIL_RESUME_UNAVAILABLE" }, { status: response.status });
    if (operation === "resume" && response.body && response.headers.get("content-type")?.startsWith("text/event-stream")) {
      return new Response(response.body, { headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no" } });
    }
    const result: unknown = await response.json();
    const valid = operation === "resume" ? isChatResponse(result) :
      typeof result === "object" && result !== null && Object.keys(result).length === 1 &&
      "resume_id" in result && typeof result.resume_id === "string" && /^[A-Za-z0-9_-]{43}$/.test(result.resume_id);
    if (!valid) return Response.json({ code: "BACKEND_UNAVAILABLE" }, { status: 502 });
    return Response.json(result, { status: response.status, headers });
  } catch { return Response.json({ code: "BACKEND_UNAVAILABLE" }, { status: 503 }); }
}
