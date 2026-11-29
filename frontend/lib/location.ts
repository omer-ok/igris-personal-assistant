import type { ChatLocation } from "./contracts.ts";

export type LocationFailure = "denied" | "unavailable" | "timeout" | "cancelled" | "unsupported";

export class LocationError extends Error {
  readonly reason: LocationFailure;

  constructor(reason: LocationFailure) {
    super(reason);
    this.reason = reason;
  }
}

/** Ask the browser only when the user's words actually request device location. */
export function explicitPlaceLocation(message: string): boolean {
  return /\b(?:in|near|around|close to)\s+(?!(?:me|here|my|where|this|that|the same|same|the selected)\b)[a-z][a-z\s,-]+/i.test(message);
}

export function needsDeviceLocation(message: string): boolean {
  const text = message.trim().toLowerCase();
  if (/\b(?:email|gmail|calendar|document|explain|meaning)\b/.test(text) || explicitPlaceLocation(text)) return false;
  if (/\b(?:other|another) branch|\bshow (?:me )?more\b/.test(text)) return false;
  if (/\b(?:this|that|selected|same)\s+(?:place|location|one|area)\b/.test(text)) return false;
  if (/\b(?:near|around|close to)\s+(?:me|here|my (?:current )?location|where i am)\b/.test(text)) return true;
  if (/\bwhich\b.*\b(closest|nearest)\b/.test(text)) return false;
  return /\b(?:nearby|closest|nearest)\b/.test(text);
}

/** Querying permission never opens the browser's native prompt. */
export async function locationPermission(permissions: Pick<Permissions, "query"> | undefined, supported: boolean): Promise<PermissionState | "unsupported"> {
  if (!supported) return "unsupported";
  try { return permissions ? (await permissions.query({ name: "geolocation" })).state : "prompt"; }
  catch { return "prompt"; }
}

export function usesPlaceSearchContext(message: string): boolean {
  return /\b(?:directions?|photos?|reviews?|hours|opening|details?|closest|nearest)\b|\bis (?:it|this|that).*open|\b(?:other|another) branch|\bshow (?:me )?more(?: places| restaurants)?[?.! ]*$|\b(?:the )?same (?:location|area)\b|\bonly.*open now/i.test(message) &&
    !/\b(?:email|gmail|document|calendar)\b/i.test(message) && !explicitPlaceLocation(message) && !needsDeviceLocation(message);
}

/** Retry one user-initiated nearby request after a backend restart invalidates its capability. */
export function shouldRefreshStaleLocation(input: {
  message: string;
  errorCode?: string | null;
  hasCapability: boolean;
  hasLocation: boolean;
  hasLocationHint: boolean;
  alreadyRetried: boolean;
}): boolean {
  return input.errorCode === "LOCATION_SESSION_INVALID" && input.hasCapability &&
    !input.hasLocation && !input.hasLocationHint && !input.alreadyRetried &&
    needsDeviceLocation(input.message);
}

/** Keep place follow-ups tied to a previously observed, user-selected ID. */
export function refersToSelectedPlace(message: string, selectedName?: string | null): boolean {
  const text = message.trim().toLowerCase();
  if (needsDeviceLocation(text) || explicitPlaceLocation(text)) return false;
  if (usesPlaceSearchContext(text)) return true;
  const placeWords = /\b(?:place|hours|open|opening|details?|near|nearby|around|coffee|restaurant|mosque|pharmacy|hotel|supermarket)\b/;
  if (!placeWords.test(text)) return false;
  return /\b(?:this|that|selected)\b/.test(text) ||
    /^(?:show|what(?:'s| is| are)?|tell me|when is|is it)?\s*(?:the\s+)?(?:opening\s+)?hours\b/.test(text) ||
    Boolean(selectedName && text.includes(selectedName.toLowerCase()));
}

/** Obtain a fresh reading when creating or refreshing the server-side session capability. */
export function requestDeviceLocation(geolocation: Pick<Geolocation, "getCurrentPosition"> | undefined, signal: AbortSignal): Promise<ChatLocation> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(new LocationError("cancelled")); return; }
    if (!geolocation) { reject(new LocationError("unsupported")); return; }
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
        ({ coords, timestamp }) => {
          const { latitude, longitude } = coords;
          if (!Number.isFinite(latitude) || !Number.isFinite(longitude) || Math.abs(latitude) > 90 || Math.abs(longitude) > 180) finish(new LocationError("unavailable"));
          else finish({ latitude, longitude,
            ...(Number.isFinite(coords.accuracy) && coords.accuracy >= 0 && coords.accuracy <= 100000 ? { accuracy_meters: coords.accuracy } : {}),
            ...(Number.isFinite(timestamp) ? { captured_at: new Date(timestamp).toISOString() } : {}),
          });
        },
        (failure) => finish(new LocationError(failure.code === 1 ? "denied" : failure.code === 3 ? "timeout" : "unavailable")),
        { enableHighAccuracy: true, maximumAge: 0, timeout: 10_000 },
      );
    } catch { finish(new LocationError("unavailable")); }
  });
}

export function locationFailureMessage(reason: LocationFailure): string {
  if (reason === "unsupported") return "This browser does not support geolocation. Share a neighbourhood or location instead.";
  if (reason === "denied") return "Location permission was denied. You can enable location in your browser’s site settings and retry, or enter a location manually.";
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

export function formatDistance(origin: ChatLocation | null | undefined, destination: ChatLocation | null | undefined): string | null {
  if (!origin || !destination || ![origin, destination].every(p => Number.isFinite(p.latitude) && Number.isFinite(p.longitude) && Math.abs(p.latitude) <= 90 && Math.abs(p.longitude) <= 180)) return null;
  const km = straightLineDistanceKm(origin, destination);
  return km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(1)} km`;
}
