import { isChatRequest, isChatResponse } from "../../../../lib/contracts";
import { backendUrl, localRequest, readBoundedBody } from "../../../../lib/server";

const SESSION_COOKIE = "igris_google_oauth_session";

function localFailure(code: "LOCAL_TOKEN_MISMATCH" | "LOCAL_CHAT_UNCONFIGURED" | "BACKEND_UNAVAILABLE") {
  return Response.json({ code }, { status: 503, headers: { "Cache-Control": "no-store" } });
}

function googleSessionCookie(request: Request): string | null {
  const cookie = request.headers.get("cookie");
  if (!cookie) return null;
  const item = cookie.split(";").map((part) => part.trim()).find((part) => part.startsWith(`${SESSION_COOKIE}=`));
  if (!item) return null;
  const value = item.slice(SESSION_COOKIE.length + 1);
  // The backend generates URL-safe session identifiers. Forward only that
  // single HttpOnly session cookie, never arbitrary browser cookies.
  return /^[A-Za-z0-9_-]{32,256}$/.test(value) ? `${SESSION_COOKIE}=${value}` : null;
}

export async function POST(request: Request) {
  if (!localRequest(request)) return Response.json({ error: "Request rejected" }, { status: 403 });
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
    return Response.json({ error: "Invalid request" }, { status: 415 });
  }
  try {
    const body = await readBoundedBody(request, 25_000);
    if (body === null) return Response.json({ error: "Invalid request" }, { status: 400 });
    let input: unknown;
    try { input = JSON.parse(body); }
    catch { return Response.json({ error: "Invalid request" }, { status: 400 }); }
    if (!isChatRequest(input)) return Response.json({ error: "Invalid request" }, { status: 400 });
    const token = process.env.IGRIS_LOCAL_API_TOKEN;
    if (!token || token.length < 32) return localFailure("LOCAL_CHAT_UNCONFIGURED");
    const sessionCookie = googleSessionCookie(request);
    const response = await fetch(backendUrl("/api/v1/chat"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
        ...(sessionCookie ? { Cookie: sessionCookie } : {}),
      },
      body: JSON.stringify(input), cache: "no-store", signal: AbortSignal.timeout(70_000),
    });
    if (response.status === 401) return localFailure("LOCAL_TOKEN_MISMATCH");
    if (response.status === 503) return localFailure("LOCAL_CHAT_UNCONFIGURED");
    let result: unknown;
    try { result = await response.json(); }
    catch { return localFailure("BACKEND_UNAVAILABLE"); }
    if (!response.ok || !isChatResponse(result)) return localFailure("BACKEND_UNAVAILABLE");
    return Response.json(result, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return localFailure("BACKEND_UNAVAILABLE");
  }
}
