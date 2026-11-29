const KEY = "igris-gmail-resume";
type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;

export function clearGmailResume(storage: Store): void {
  storage.removeItem(KEY);
}

export function rememberGmailResume(storage: Store, id: string, message: string): void {
  if (!/^[A-Za-z0-9_-]{43}$/.test(id) || !message.trim() || message.length > 4000) throw new Error("Invalid pending request");
  storage.setItem(KEY, JSON.stringify({ id, message }));
}

/** Backend owns expiry, session binding and callback proof. Consume locally once too. */
export function takeGmailResume(storage: Store, search: string): { id: string; message: string } | null {
  const status = new URLSearchParams(search).get("google_authorization");
  if (!status) return null;
  const raw = storage.getItem(KEY);
  storage.removeItem(KEY);
  if (status !== "connected" || !raw) return null;
  try {
    const value = JSON.parse(raw);
    if (typeof value.id !== "string" || !/^[A-Za-z0-9_-]{43}$/.test(value.id) || typeof value.message !== "string" || !value.message.trim() || value.message.length > 4000) return null;
    return { id: value.id, message: value.message };
  } catch { return null; }
}
