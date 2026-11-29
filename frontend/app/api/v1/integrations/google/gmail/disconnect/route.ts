import { backendUrl, localRequest } from "../../../../../../../lib/server";

export async function POST(request: Request): Promise<Response> {
  if (!localRequest(request)) return Response.json({ code: "REQUEST_REJECTED" }, { status: 403 });
  const token = process.env.IGRIS_LOCAL_API_TOKEN;
  if (!token || token.length < 32) return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503 });
  const session = request.headers.get("cookie")?.split(";").map((part) => part.trim()).find((part) => /^igris_google_oauth_session=[A-Za-z0-9_-]{32,256}$/.test(part));
  try {
    const result = await fetch(backendUrl("/api/v1/integrations/google/gmail/disconnect"), {
      method: "POST", cache: "no-store",
      headers: { Authorization: `Bearer ${token}`, Origin: new URL(request.url).origin, ...(session ? { Cookie: session } : {}) },
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(30_000)]),
    });
    const value: unknown = await result.json();
    if (result.ok && typeof value === "object" && value !== null && "status" in value && value.status === "disconnected" && Object.keys(value).length === 1) {
      return Response.json({ status: "disconnected" }, { headers: { "Cache-Control": "no-store" } });
    }
    return Response.json({ code: "GMAIL_DISCONNECT_FAILED" }, { status: result.ok ? 502 : result.status });
  } catch {
    return Response.json({ code: "GMAIL_DISCONNECT_FAILED" }, { status: 503 });
  }
}
