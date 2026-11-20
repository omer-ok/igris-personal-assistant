type MapInstance = { fitBounds(bounds: unknown): void; setCenter(center: { lat: number; lng: number }): void; setZoom(zoom: number): void };
type Listener = { remove(): void };
type AdvancedMarker = { map: MapInstance | null; zIndex?: number; addListener(name: string, listener: () => void): Listener };
type MapsApi = { maps: { Map: new (element: HTMLElement, options: Record<string, unknown>) => MapInstance; LatLngBounds: new () => { extend(value: { lat: number; lng: number }): void }; importLibrary(name: "maps" | "marker"): Promise<Record<string, unknown>> } };

let loader: Promise<MapsApi> | null = null;

export function mapsScriptUrl(apiKey: string): string { const url = new URL("https://maps.googleapis.com/maps/api/js"); url.searchParams.set("key", apiKey); url.searchParams.set("v", "weekly"); url.searchParams.set("loading", "async"); return url.toString(); }

export async function loadGoogleMaps(apiKey: string): Promise<MapsApi> {
  if (!apiKey.trim()) throw new Error("Google Maps API key is not configured");
  const existing = (globalThis as typeof globalThis & { google?: MapsApi }).google;
  if (existing?.maps?.importLibrary) return existing;
  if (!loader) loader = new Promise<MapsApi>((resolve, reject) => {
    const script = document.createElement("script");
    script.src = mapsScriptUrl(apiKey); script.async = true; script.onerror = () => reject(new Error("Google Maps failed to load"));
    script.onload = () => { const api = (globalThis as typeof globalThis & { google?: MapsApi }).google; if (api?.maps?.importLibrary) resolve(api); else reject(new Error("Google Maps did not initialise")); };
    document.head.append(script);
  }).catch((error: unknown) => { loader = null; throw error; });
  return loader;
}

/** Reflect the same selected place in the imperative Maps marker layer. */
export function setMarkerSelection(markers: Map<string, { marker: AdvancedMarker; pin: HTMLElement }>, selectedId: string | null): void {
  for (const [id, entry] of markers) {
    entry.pin.style.color = id === selectedId ? "#f4b66a" : "#5289ee";
    entry.marker.zIndex = id === selectedId ? 1 : 0;
  }
}

export type { AdvancedMarker, Listener, MapInstance, MapsApi };
