import { isChatRequest } from "../../../../../lib/contracts";
import { backendUrl, localRequest, readBoundedBody } from "../../../../../lib/server";

const SESSION_COOKIE = "igris_google_oauth_session";

export async function POST(request: Request) {
  if (!localRequest(request)) return Response.json({ error: "Request rejected" }, { status: 403 });
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
    return Response.json({ error: "Invalid request" }, { status: 415 });
  }
  try {
    const body = await readBoundedBody(request, 25_000);
    if (body === null) return Response.json({ error: "Invalid request" }, { status: 400 });
    let input: unknown;
    try { input = JSON.parse(body); } catch { return Response.json({ error: "Invalid request" }, { status: 400 }); }
    if (!isChatRequest(input)) return Response.json({ error: "Invalid request" }, { status: 400 });
    const token = process.env.IGRIS_LOCAL_API_TOKEN;
    if (!token || token.length < 32) return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503 });
    const rawCookie = request.headers.get("cookie")?.split(";").map((part) => part.trim()).find((part) => part.startsWith(`${SESSION_COOKIE}=`));
    const value = rawCookie?.slice(SESSION_COOKIE.length + 1);
    const cookie = value && /^[A-Za-z0-9_-]{32,256}$/.test(value) ? `${SESSION_COOKIE}=${value}` : null;
    const response = await fetch(backendUrl("/api/v1/chat/stream"), {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}`, ...(cookie ? { Cookie: cookie } : {}) },
      body: JSON.stringify(input), cache: "no-store",
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(70_000)]),
    });
    if (response.status === 401) return Response.json({ code: "LOCAL_TOKEN_MISMATCH" }, { status: 503 });
    if (response.status === 503) return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503 });
    if (!response.ok || !response.body || !response.headers.get("content-type")?.startsWith("text/event-stream")) {
      return Response.json({ code: "BACKEND_UNAVAILABLE" }, { status: 503 });
    }
    return new Response(response.body, { headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no" } });
  } catch {
    return Response.json({ code: "BACKEND_UNAVAILABLE" }, { status: 503 });
  }
}
