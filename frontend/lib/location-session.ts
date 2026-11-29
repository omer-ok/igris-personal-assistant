const KEY = "igris.location-capability.v1";

export type StoredLocationCapability = { conversationId: string; token: string };

function valid(value: unknown): value is StoredLocationCapability {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  return Object.keys(record).every((key) => ["conversationId", "token"].includes(key)) &&
    typeof record.conversationId === "string" && record.conversationId.length >= 8 && record.conversationId.length <= 128 &&
    typeof record.token === "string" && /^[A-Za-z0-9_-]{32,100}$/.test(record.token);
}

/** Persist only the opaque capability. Precise coordinates never enter browser storage. */
export function rememberLocationCapability(storage: Storage, value: StoredLocationCapability): boolean {
  if (!valid(value)) return false;
  try {
    storage.setItem(KEY, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

export function readLocationCapability(storage: Storage): StoredLocationCapability | null {
  try {
    const raw = storage.getItem(KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (!valid(parsed)) {
      storage.removeItem(KEY);
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function forgetLocationCapability(storage: Storage): void {
  try { storage.removeItem(KEY); } catch { /* Storage access may be denied. */ }
}
