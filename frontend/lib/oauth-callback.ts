/** Fixed OAuth notices: query strings and provider errors are never rendered directly. */
const ERROR_MESSAGES: Record<string, string> = {
  GMAIL_STORAGE_UNAVAILABLE: "Gmail could not save its connection in macOS Keychain. Unlock the login Keychain, allow Igris access, and retry.",
  GMAIL_REFRESH_TOKEN_MISSING: "Google did not provide offline Gmail access. Reconnect and grant consent; persistent access was not established.",
  GMAIL_ACCOUNT_SESSION_MISMATCH: "Gmail is connected in another browser session. Disconnect it from that browser first.",
  GMAIL_IDENTITY_UNAVAILABLE: "Gmail account identity could not be verified. Please retry connecting.",
  GOOGLE_ACCESS_DENIED: "Google authorization was denied. You can try connecting again when ready.",
  OAUTH_STATE_MISMATCH: "The authorization session could not be verified. Start the connection again.",
  OAUTH_STATE_EXPIRED: "The authorization session expired. Start the connection again.",
  OAUTH_REDIRECT_MISMATCH: "The Google callback does not match the configured redirect URI. Check the server and Google Cloud settings.",
  OAUTH_INVALID_CLIENT: "Google rejected the OAuth client configuration. Check the server and Google Cloud settings.",
  OAUTH_INVALID_GRANT: "Google rejected the authorization grant. Start the connection again.",
  OAUTH_TOKEN_EXCHANGE_FAILED: "The Google connection could not be completed. Try again.",
  OAUTH_SESSION_MISSING: "The browser authorization session is missing. Open the dashboard on localhost and start the connection again.",
  OAUTH_SCOPE_INSUFFICIENT: "Google did not grant all permissions required for this request. Review the permissions and try again.",
  OAUTH_CALLBACK_FAILED: "The Google connection could not be completed. Try again.",
};

const PENDING_AUTH_MESSAGE = "igris-pending-chat-message";
const STATUSES = new Set(["connected", "partial_consent", "denied", "failed"]);

type PendingStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;

export function rememberPendingRequest(storage: PendingStorage, message: string): boolean {
  if (!message.trim() || message.length > 4000) return false;
  try {
    storage.setItem(PENDING_AUTH_MESSAGE, message);
    return true;
  } catch {
    return false;
  }
}

export function readOAuthReturn(search: string, storage: PendingStorage | null): { pending: string | null; notice: string } | null {
  const params = new URLSearchParams(search);
  const status = params.get("google_authorization");
  if (!status || !STATUSES.has(status)) return null;

  let pending: string | null = null;
  try {
    const stored = storage?.getItem(PENDING_AUTH_MESSAGE);
    if (stored && stored.trim() && stored.length <= 4000) pending = stored;
    storage?.removeItem(PENDING_AUTH_MESSAGE);
  } catch {
    // A browser can disable storage; this must not suppress the safe notice.
  }
  const code = params.get("oauth_error");
  const knownError = code && Object.hasOwn(ERROR_MESSAGES, code) ? ERROR_MESSAGES[code] : null;
  const fallback = status === "connected"
    ? "Google authorization returned. Review and resend your request; Igris will check the granted access."
    : status === "partial_consent"
      ? ERROR_MESSAGES.OAUTH_SCOPE_INSUFFICIENT
      : status === "denied"
        ? ERROR_MESSAGES.GOOGLE_ACCESS_DENIED
        : ERROR_MESSAGES.OAUTH_CALLBACK_FAILED;
  // A callback URL is not proof of a grant; only failed outcomes may use an
  // error notice. A subsequent server-side scope check establishes access.
  return { pending, notice: status === "connected" ? fallback : knownError || fallback };
}
