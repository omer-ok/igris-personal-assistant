import { isPlacePhotosResponse, type PlacePhoto, type PlacePhotoReference } from "./places.ts";

/** A concurrency queue only: no photo names, results or URIs survive a request. */
export function photoQueue(limit = 3) {
  let active = 0;
  const waiting: Array<() => void> = [];
  return async function schedule<T>(work: () => Promise<T>, signal: AbortSignal): Promise<T> {
    if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
    await new Promise<void>((resolve, reject) => {
      const start = () => { signal.removeEventListener("abort", abort); active++; resolve(); };
      const abort = () => { const i = waiting.indexOf(start); if (i >= 0) waiting.splice(i, 1); reject(new DOMException("Cancelled", "AbortError")); };
      if (active < limit) start(); else { waiting.push(start); signal.addEventListener("abort", abort, { once: true }); }
    });
    try { if (signal.aborted) throw new DOMException("Cancelled", "AbortError"); return await work(); }
    finally { active--; waiting.shift()?.(); }
  };
}
const schedule = photoQueue();
export async function loadCardPhoto(placeId: string, reference: PlacePhotoReference, signal: AbortSignal): Promise<PlacePhoto | null> {
  return schedule(async () => {
    const response = await fetch("/api/v1/places/photos", {
      method: "POST", headers: { "Content-Type": "application/json" }, cache: "no-store", signal,
      body: JSON.stringify({ place_id: placeId, photo_resource_names: [reference.resource_name], max_width_px: 480 }),
    });
    if (!response.ok) throw new Error("Photo unavailable");
    const data: unknown = await response.json();
    if (!isPlacePhotosResponse(data) || data.place_id !== placeId || data.photos.length > 1 || data.photos.some(photo => photo.resource_name !== reference.resource_name)) throw new Error("Invalid photo response");
    return data.photos[0] ?? null;
  }, signal);
}
