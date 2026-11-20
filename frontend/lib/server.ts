import "server-only";

/** The foundation only talks to a local backend selected by its operator. */
export function backendUrl(path: string): URL {
  // Keep the browser OAuth cookie on the same host as the local UI. Cookies
  // are host-only (ports do not matter), so localhost must not silently turn
  // into 127.0.0.1 for the authorization redirect/BFF round trip.
  const raw = process.env.IGRIS_BACKEND_URL || "http://localhost:8000";
  const url = new URL(raw);
  if (url.protocol !== "http:" || !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname) ||
      url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
    throw new Error("Invalid backend configuration");
  }
  return new URL(path, url);
}

export function localRequest(request: Request): boolean {
  try {
    const target = new URL(request.url);
    const origin = request.headers.get("origin");
    return ["localhost", "127.0.0.1", "[::1]"].includes(target.hostname) &&
      origin !== null && origin === target.origin;
  } catch {
    return false;
  }
}

export async function readBoundedBody(request: Request, limit: number): Promise<string | null> {
  const reader = request.body?.getReader();
  if (!reader) return null;
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > limit) {
        await reader.cancel();
        return null;
      }
      chunks.push(value);
    }
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return null;
  } finally {
    reader.releaseLock();
  }
}
