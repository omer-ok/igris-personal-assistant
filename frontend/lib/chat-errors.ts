const notices = {
  LOCAL_TOKEN_MISMATCH: "The local frontend and backend use different credentials. Stop both services and start Igris with python3 dev.py.",
  LOCAL_CHAT_UNCONFIGURED: "Local chat credentials are not configured. Start both services with python3 dev.py.",
  BACKEND_UNAVAILABLE: "Could not reach the backend. Check that both local services are running and try again.",
  GMAIL_RESUME_UNAVAILABLE: "This Gmail request has expired, was already resumed, or belongs to a different session. Review the preserved request and send it again.",
} as const;

type NoticeCode = keyof typeof notices;

/** Only fixed local-operation notices may reach the browser. */
export function chatFailureNotice(value: unknown): string {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return notices.BACKEND_UNAVAILABLE;
  const code = (value as Record<string, unknown>).code;
  return typeof code === "string" && code in notices
    ? notices[code as NoticeCode]
    : notices.BACKEND_UNAVAILABLE;
}
