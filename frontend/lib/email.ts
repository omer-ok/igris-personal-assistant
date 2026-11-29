/** Bounded, read-only Gmail data projected from independently verified receipts. */
export type EmailAttachment = { attachment_id?: string | null; filename: string; mime_type: string; size_bytes: number | null };
export type EmailMessage = {
  message_id: string;
  thread_id: string;
  sender: string | null;
  subject: string | null;
  recipients: string | null;
  date: string | null;
  snippet: string | null;
  body_text: string | null;
  body_html?: string | null;
  body_truncated: boolean;
  labels: string[] | null;
  attachments: EmailAttachment[] | null;
};
export type EmailWorkspaceResult = { messages: EmailMessage[]; has_more: boolean; failures?: { message_id: string; code: string }[] };
export type EmailFilter = "all" | "inbox" | "unread" | "important" | "sent" | "drafts";

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function onlyKeys(value: Record<string, unknown>, allowed: readonly string[]): boolean {
  return Object.keys(value).every((key) => allowed.includes(key));
}

function nullableText(value: unknown): value is string | null {
  return value === null || (typeof value === "string" && value.length <= 16_384);
}

function identifier(value: unknown): value is string {
  return typeof value === "string" && /^[A-Za-z0-9_-]{1,256}$/.test(value);
}

function isAttachment(value: unknown): value is EmailAttachment {
  return record(value) && onlyKeys(value, ["attachment_id", "filename", "mime_type", "size_bytes"]) &&
    (value.attachment_id === undefined || value.attachment_id === null || (typeof value.attachment_id === "string" && /^[A-Za-z0-9_-]{1,4096}$/.test(value.attachment_id))) &&
    typeof value.filename === "string" && value.filename.length <= 16_384 &&
    typeof value.mime_type === "string" && value.mime_type.length > 0 && value.mime_type.length <= 256 &&
    (value.size_bytes === null || (Number.isSafeInteger(value.size_bytes) && Number(value.size_bytes) >= 0 && Number(value.size_bytes) <= 100_000_000));
}

export function isEmailMessage(value: unknown): value is EmailMessage {
  if (!record(value) || !onlyKeys(value, ["message_id", "thread_id", "sender", "subject", "recipients", "date", "snippet", "body_text", "body_html", "body_truncated", "labels", "attachments"]) ||
      !identifier(value.message_id) || !identifier(value.thread_id) || typeof value.body_truncated !== "boolean") return false;
  if (value.body_html !== undefined && !nullableText(value.body_html)) return false;
  if (![value.sender, value.subject, value.recipients, value.date, value.snippet, value.body_text].every(nullableText)) return false;
  if (value.labels !== null && (!Array.isArray(value.labels) || value.labels.length > 20 || !value.labels.every(identifier))) return false;
  return value.attachments === null || (Array.isArray(value.attachments) && value.attachments.length <= 10 && value.attachments.every(isAttachment));
}

export function isEmailWorkspaceResult(value: unknown): value is EmailWorkspaceResult {
  if (!record(value) || !onlyKeys(value, ["messages", "has_more", "failures"]) || typeof value.has_more !== "boolean" ||
      !Array.isArray(value.messages) || value.messages.length > 50 || !value.messages.every(isEmailMessage)) return false;
  if (value.failures !== undefined && (!Array.isArray(value.failures) || value.failures.length > 50 || !value.failures.every((failure) => record(failure) && onlyKeys(failure, ["message_id", "code"]) && identifier(failure.message_id) && typeof failure.code === "string" && /^GMAIL_(MALFORMED_RESPONSE|RESPONSE_TOO_LARGE|NOT_FOUND|INVALID_BODY_ENCODING|MCP_INVALID_RESPONSE)$/.test(failure.code)))) return false;
  return new Set(value.messages.map((message: EmailMessage) => message.message_id)).size === value.messages.length;
}

export function emailHasLabels(result: EmailWorkspaceResult): boolean {
  return result.messages.length > 0 && result.messages.every((message) => message.labels !== null);
}

export function visibleEmails(result: EmailWorkspaceResult, filter: EmailFilter, query: string): EmailMessage[] {
  const label = { all: null, inbox: "INBOX", unread: "UNREAD", important: "IMPORTANT", sent: "SENT", drafts: "DRAFT" }[filter];
  const normalized = query.trim().toLocaleLowerCase();
  return result.messages.filter((message) => {
    if (label && !message.labels?.includes(label)) return false;
    return !normalized || [message.sender, message.subject, message.snippet, message.recipients].some((text) => text?.toLocaleLowerCase().includes(normalized));
  });
}
