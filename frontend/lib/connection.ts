/** Back off after a failed check without stopping recovery when the backend starts late. */
export function healthRetryDelay(attempt: number): number {
  return Math.min(1000 * 2 ** Math.max(0, Math.min(attempt, 5)), 30_000);
}

export function isLocalAuthenticationFailure(value: unknown): boolean {
  return typeof value === "object" && value !== null && "code" in value &&
    (value.code === "LOCAL_TOKEN_MISMATCH" || value.code === "LOCAL_CHAT_UNCONFIGURED");
}
