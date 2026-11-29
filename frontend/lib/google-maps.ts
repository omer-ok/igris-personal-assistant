type MapInstance = { fitBounds(bounds: unknown): void; setCenter(center: { lat: number; lng: number }): void; setZoom(zoom: number): void };
type AdvancedMarker = { map: MapInstance | null; zIndex?: number; append(child: PinElement | HTMLElement): void; addEventListener(name: "gmp-click", listener: () => void): void; removeEventListener(name: "gmp-click", listener: () => void): void };
type PinElement = { background: string; borderColor: string; glyphColor: string; glyphText?: string; scale: number };
type MapsApi = { maps: { Map: new (element: HTMLElement, options: Record<string, unknown>) => MapInstance; LatLngBounds: new () => { extend(value: { lat: number; lng: number }): void }; importLibrary(name: "maps" | "marker" | "core"): Promise<Record<string, unknown>> } };

let loader: Promise<MapsApi> | null = null;
const authListeners = new Set<() => void>();
let authenticationFailed = false;

export function onMapsAuthenticationFailure(listener: () => void): () => void {
  authListeners.add(listener);
  if (authenticationFailed) listener();
  return () => { authListeners.delete(listener); };
}

export function mapsScriptUrl(apiKey: string): string { const url = new URL("https://maps.googleapis.com/maps/api/js"); url.searchParams.set("key", apiKey); url.searchParams.set("v", "weekly"); url.searchParams.set("loading", "async"); url.searchParams.set("callback", "__igrisMapsReady"); return url.toString(); }

export async function loadGoogleMaps(apiKey: string): Promise<MapsApi> {
  if (!apiKey.trim()) throw new Error("Google Maps API key is not configured");
  const existing = (globalThis as typeof globalThis & { google?: MapsApi }).google;
  if (existing?.maps?.importLibrary) return existing;
  if (!loader) loader = new Promise<MapsApi>((resolve, reject) => {
    const scope = globalThis as typeof globalThis & { gm_authFailure?: () => void; __igrisMapsReady?: () => void };
    const previousFailure = scope.gm_authFailure;
    scope.gm_authFailure = () => {
      authenticationFailed = true;
      previousFailure?.();
      authListeners.forEach((listener) => listener());
    };
    const script = document.createElement("script");
    const timeout = setTimeout(() => {
      delete scope.__igrisMapsReady;
      script.remove();
      reject(new Error("Google Maps timed out"));
    }, 20_000);
    scope.__igrisMapsReady = () => {
      clearTimeout(timeout);
      delete scope.__igrisMapsReady;
      const api = (globalThis as typeof globalThis & { google?: MapsApi }).google;
      if (api?.maps?.importLibrary) resolve(api); else reject(new Error("Google Maps did not initialise"));
    };
    script.src = mapsScriptUrl(apiKey); script.async = true; script.onerror = () => { clearTimeout(timeout); delete scope.__igrisMapsReady; script.remove(); reject(new Error("Google Maps failed to load")); };
    document.head.append(script);
  }).catch((error: unknown) => { loader = null; throw error; });
  return loader;
}

type MarkerEntry = { marker: AdvancedMarker; pin?: PinElement; visual?: HTMLElement; anchor?: boolean };

/** Reflect the same selected place in the imperative Maps marker layer. */
export function setMarkerSelection(markers: Map<string, MarkerEntry>, selectedId: string | null): void {
  for (const [id, entry] of markers) {
    if (entry.visual) {
      entry.visual.classList.toggle("is-selected", id === selectedId);
      entry.marker.zIndex = entry.anchor ? 2 : id === selectedId ? 1 : 0;
      continue;
    }
    if (!entry.pin) continue;
    if (entry.anchor) {
      entry.pin.background = "#f4b66a";
      entry.pin.borderColor = "#8b5a22";
      entry.pin.scale = 1.1;
      entry.marker.zIndex = 2;
    } else {
      const selected = id === selectedId;
      entry.pin.background = selected ? "#f4b66a" : "#5289ee";
      entry.pin.borderColor = selected ? "#8b5a22" : "#244b91";
      entry.pin.glyphColor = "#ffffff";
      entry.pin.scale = selected ? 1.25 : 1;
      entry.marker.zIndex = id === selectedId ? 1 : 0;
    }
  }
}

export type { AdvancedMarker, MapInstance, MapsApi, PinElement, MarkerEntry };
