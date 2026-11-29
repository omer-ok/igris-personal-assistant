import { backendUrl, localRequest, readBoundedBody } from "../../../../../lib/server";

const SESSION_COOKIE = "igris_google_oauth_session";
const identifier = (value: unknown) => typeof value === "string" && /^[A-Za-z0-9_-]{1,256}$/.test(value);

function valid(value: unknown): value is {
  conversation_id: string;
  email_selection_token: string;
  message_id: string;
  attachment_id: string;
} {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  return Object.keys(record).every((key) => ["conversation_id", "email_selection_token", "message_id", "attachment_id"].includes(key)) &&
    typeof record.conversation_id === "string" && record.conversation_id.length >= 8 && record.conversation_id.length <= 128 &&
    typeof record.email_selection_token === "string" && /^[A-Za-z0-9_-]{32,100}$/.test(record.email_selection_token) &&
    identifier(record.message_id) && typeof record.attachment_id === "string" && /^[A-Za-z0-9_-]{1,4096}$/.test(record.attachment_id);
}

export async function POST(request: Request) {
  if (!localRequest(request)) return Response.json({ error: "Request rejected" }, { status: 403 });
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
    return Response.json({ error: "Invalid request" }, { status: 415 });
  }
  try {
    const body = await readBoundedBody(request, 8_192);
    if (body === null) return Response.json({ error: "Invalid request" }, { status: 400 });
    let input: unknown;
    try { input = JSON.parse(body); } catch { return Response.json({ error: "Invalid request" }, { status: 400 }); }
    if (!valid(input)) return Response.json({ error: "Invalid request" }, { status: 400 });
    const token = process.env.IGRIS_LOCAL_API_TOKEN;
    if (!token || token.length < 32) return Response.json({ code: "LOCAL_CHAT_UNCONFIGURED" }, { status: 503 });
    const rawCookie = request.headers.get("cookie")?.split(";").map((part) => part.trim()).find((part) => part.startsWith(`${SESSION_COOKIE}=`));
    const value = rawCookie?.slice(SESSION_COOKIE.length + 1);
    if (!value || !/^[A-Za-z0-9_-]{32,256}$/.test(value)) return Response.json({ code: "GOOGLE_AUTHORIZATION_REQUIRED" }, { status: 401 });
    const response = await fetch(backendUrl("/api/v1/email/attachment"), {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}`, Cookie: `${SESSION_COOKIE}=${value}` },
      body: JSON.stringify(input),
      cache: "no-store",
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(35_000)]),
    });
    if (!response.ok) {
      const code = response.status === 403 ? "ATTACHMENT_NOT_AUTHORIZED" : response.status === 401 ? "GOOGLE_AUTHORIZATION_REQUIRED" : "ATTACHMENT_UNAVAILABLE";
      return Response.json({ code }, { status: response.status === 403 ? 403 : 503 });
    }
    const content = await response.arrayBuffer();
    if (content.byteLength > 256_000) return Response.json({ code: "ATTACHMENT_TOO_LARGE" }, { status: 413 });
    return new Response(content, {
      headers: {
        "Content-Type": "application/octet-stream",
        "Content-Disposition": 'attachment; filename="gmail-attachment"',
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch {
    return Response.json({ code: "ATTACHMENT_UNAVAILABLE" }, { status: 503 });
  }
}
