import type { ChatLocation } from "./contracts.ts";

export type LocationFailure = "denied" | "unavailable" | "timeout" | "cancelled";

export class LocationError extends Error {
  readonly reason: LocationFailure;

  constructor(reason: LocationFailure) {
    super(reason);
    this.reason = reason;
  }
}

/** Ask the browser only when the user's words actually request device location. */
export function needsDeviceLocation(message: string): boolean {
  const text = message.trim().toLowerCase();
  if (/\b(?:this|that|selected)\s+(?:place|location|one)\b/.test(text)) return false;
  if (/\b(?:near|around|close to)\s+(?:me|my (?:current )?location|where i am)\b/.test(text)) return true;
  return /\bnearby\b/.test(text) && !/\b(?:in|near|around)\s+[a-z][a-z\s,-]+/i.test(text);
}

/** Keep place follow-ups tied to a previously observed, user-selected ID. */
export function refersToSelectedPlace(message: string, selectedName?: string | null): boolean {
  const text = message.trim().toLowerCase();
  if (needsDeviceLocation(text)) return false;
  const placeWords = /\b(?:place|hours|open|opening|details?|near|nearby|around|coffee|restaurant|mosque|pharmacy|hotel|supermarket)\b/;
  if (!placeWords.test(text)) return false;
  return /\b(?:this|that|selected)\b/.test(text) ||
    /^(?:show|what(?:'s| is| are)?|tell me|when is|is it)?\s*(?:the\s+)?(?:opening\s+)?hours\b/.test(text) ||
    Boolean(selectedName && text.includes(selectedName.toLowerCase()));
}

/** Use a fresh reading for each explicit request; never cache a position. */
export function requestDeviceLocation(geolocation: Pick<Geolocation, "getCurrentPosition"> | undefined, signal: AbortSignal): Promise<ChatLocation> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(new LocationError("cancelled")); return; }
    if (!geolocation) { reject(new LocationError("unavailable")); return; }
    let settled = false;
    const finish = (result: ChatLocation | LocationError) => {
      if (settled) return;
      settled = true;
      signal.removeEventListener("abort", cancel);
      if (result instanceof LocationError) reject(result); else resolve(result);
    };
    const cancel = () => finish(new LocationError("cancelled"));
    signal.addEventListener("abort", cancel, { once: true });
    try {
      geolocation.getCurrentPosition(
        ({ coords }) => {
          const { latitude, longitude } = coords;
          if (!Number.isFinite(latitude) || !Number.isFinite(longitude) || Math.abs(latitude) > 90 || Math.abs(longitude) > 180) finish(new LocationError("unavailable"));
          else finish({ latitude, longitude });
        },
        (failure) => finish(new LocationError(failure.code === 1 ? "denied" : failure.code === 3 ? "timeout" : "unavailable")),
        { enableHighAccuracy: false, maximumAge: 0, timeout: 10_000 },
      );
    } catch { finish(new LocationError("unavailable")); }
  });
}

export function locationFailureMessage(reason: LocationFailure): string {
  if (reason === "denied") return "Location permission was denied. You can allow it in your browser and retry, or enter a location manually.";
  if (reason === "timeout") return "Finding your location took too long. Retry or enter a location manually.";
  return "Your device location is unavailable. Retry or enter a location manually.";
}

/** Geographic straight-line distance, not route distance or travel time. */
export function straightLineDistanceKm(a: ChatLocation, b: ChatLocation): number {
  const rad = Math.PI / 180;
  const latitude = (b.latitude - a.latitude) * rad;
  const longitude = (b.longitude - a.longitude) * rad;
  const haversine = Math.sin(latitude / 2) ** 2 + Math.cos(a.latitude * rad) * Math.cos(b.latitude * rad) * Math.sin(longitude / 2) ** 2;
  return 6371.0088 * 2 * Math.asin(Math.sqrt(Math.min(1, haversine)));
}
