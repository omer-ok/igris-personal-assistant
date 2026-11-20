"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";

import { loadGoogleMaps, setMarkerSelection, type AdvancedMarker, type Listener, type MapInstance } from "../lib/google-maps";
import {
  placesViewState,
  selectedPlace,
  type Place,
  type PlaceDetailsResponse,
  type PlaceHoursResponse,
  type PlaceMapResponse,
  type PlacePhotosResponse,
} from "../lib/places";

const browserKey = process.env.NEXT_PUBLIC_GOOGLE_MAPS_API_KEY || "";
const mapId = process.env.NEXT_PUBLIC_GOOGLE_MAP_ID || "";

type PlacesExplorerProps = {
  result?: PlaceMapResponse | null;
  embedded?: boolean;
  details?: PlaceDetailsResponse | null;
  hours?: PlaceHoursResponse | null;
  photos?: PlacePhotosResponse | null;
  selectedPlaceId?: string | null;
  onSelectPlace?: (placeId: string) => void;
  onSearch?: (query: string) => void;
};

export function PlacesExplorer({ result = null, embedded = false, details = null, hours = null, photos = null, selectedPlaceId = null, onSelectPlace, onSearch }: PlacesExplorerProps) {
  const [selection, setSelection] = useState<{ result: PlaceMapResponse | null; id: string | null }>({ result, id: null });
  const [query, setQuery] = useState("");
  const selectedId = selectedPlaceId && selectedPlace(result, selectedPlaceId) ? selectedPlaceId : selection.result === result && selection.id ? selection.id :
    result?.selected_place_id || result?.search.places[0]?.place_id || null;
  const [mapLoading, setMapLoading] = useState(false);
  const [error, setError] = useState("");
  const container = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapInstance | null>(null);
  const markerRefs = useRef<Map<string, { marker: AdvancedMarker; pin: HTMLElement }>>(new Map());
  const selectedRef = useRef<string | null>(selectedId);
  const onSelectRef = useRef(onSelectPlace);
  const selected = details?.place_id === selectedId && details.place.place_id === selectedId ? details.place : selectedPlace(result, selectedId);
  const selectedHours = hours?.place_id === selectedId ? hours : null;
  const selectedPhotos = photos?.place_id === selectedId ? photos : null;
  const configured = Boolean(browserKey && mapId);
  useEffect(() => { onSelectRef.current = onSelectPlace; }, [onSelectPlace]);
  const selectPlace = useCallback((placeId: string | null) => {
    if (!placeId || !selectedPlace(result, placeId)) return;
    setSelection({ result, id: placeId });
    onSelectRef.current?.(placeId);
  }, [result]);

  useEffect(() => {
    if (!configured || !result || !container.current || result.markers.length === 0) return;
    let disposed = false;
    const listeners: Listener[] = [];
    const markers: AdvancedMarker[] = [];
    const markerEntries = markerRefs.current;
    setMapLoading(true);
    void (async () => {
      try {
        const api = await loadGoogleMaps(browserKey);
        if (disposed || !container.current) return;
        const mapsLibrary = await api.maps.importLibrary("maps") as unknown as { Map: new (element: HTMLElement, options: Record<string, unknown>) => MapInstance; LatLngBounds: new () => { extend(value: { lat: number; lng: number }): void } };
        const markerLibrary = await api.maps.importLibrary("marker") as unknown as { AdvancedMarkerElement: new (options: Record<string, unknown>) => AdvancedMarker };
        if (disposed || !container.current) return;
        const map = new mapsLibrary.Map(container.current, { center: result.center ? { lat: result.center.latitude, lng: result.center.longitude } : { lat: result.markers[0].position.latitude, lng: result.markers[0].position.longitude }, zoom: result.zoom_suggestion || 12, mapId, disableDefaultUI: false });
        mapRef.current = map;
        const bounds = new mapsLibrary.LatLngBounds();
        for (const marker of result.markers) {
          if (!selectedPlace(result, marker.place_id)) continue;
          const position = { lat: marker.position.latitude, lng: marker.position.longitude };
          bounds.extend(position);
          const pin = document.createElement("div");
          pin.textContent = "●";
          pin.style.cssText = "font-size:25px;line-height:1;color:#5289ee;text-shadow:0 1px 3px white;";
          if (marker.place_id === selectedRef.current) pin.style.color = "#f4b66a";
          const advanced = new markerLibrary.AdvancedMarkerElement({ map, position, title: marker.label?.text || "Place", content: pin });
          markers.push(advanced);
          markerEntries.set(marker.place_id, { marker: advanced, pin });
          listeners.push(advanced.addListener("click", () => selectPlace(marker.place_id)));
        }
        if (result.markers.length > 1) map.fitBounds(bounds);
      } catch {
        if (!disposed) setError("The Google Map could not be loaded. Results remain available as a list.");
      } finally { if (!disposed) setMapLoading(false); }
    })();
    return () => { disposed = true; listeners.forEach((listener) => listener.remove()); markers.forEach((marker) => { marker.map = null; }); markerEntries.clear(); mapRef.current = null; };
  }, [configured, result, selectPlace]);

  useEffect(() => {
    selectedRef.current = selectedId;
    setMarkerSelection(markerRefs.current, selectedId);
    const marker = result?.markers.find((item) => item.place_id === selectedId);
    if (marker && selection.result === result && selection.id === selectedId) {
      mapRef.current?.setCenter({ lat: marker.position.latitude, lng: marker.position.longitude });
      mapRef.current?.setZoom(15);
    }
  }, [result, selectedId, selection]);

  const state = placesViewState({ configured, loading: mapLoading, result, error });
  if (embedded && !result) return null;
  return <section className="places-card" aria-labelledby="places-title">
    <div className="card-heading"><div><span className="eyebrow">GOOGLE PLACES</span><h2 id="places-title">{embedded ? "Places from this request" : "Find a place"}</h2></div><span className="phase-badge">READ ONLY</span></div>
    {onSearch && <form className="places-search" onSubmit={(event: FormEvent<HTMLFormElement>) => { event.preventDefault(); if (query.trim()) onSearch(query.trim()); }}><label htmlFor="places-search">Search places with Igris</label><div><input id="places-search" value={query} onChange={(event) => setQuery(event.target.value)} maxLength={500} placeholder="e.g. Coffee shops in Karachi" /><button type="submit" disabled={!query.trim()}>Search</button></div></form>}
    {!embedded && !onSearch && <p>Ask Igris to search Places in the conversation.</p>}
    {!configured && <p className="places-notice" role="status">Configure both the public Maps API key and Map ID to display the interactive map. The server-side Places key remains private.</p>}
    {error && <p className="error" role="alert">{error}</p>}
    {result && result.search.places.length === 0 && <p role="status">No places were found for this search.</p>}
    {result && result.search.places.length > 0 && <div className="places-layout" data-state={state}>
      <div className="places-map-wrap"><div className="places-map" ref={container} aria-label="Google Map search results" />{(state === "loading" || state === "empty") && <div className="places-map-overlay" role="status">{state === "loading" ? "Loading map and Places results…" : "Search for a place to see results on the map."}</div>}</div>
      <div className="places-results" aria-live="polite">{result?.search.places.map((place) => <button className={`place-result ${selectedId === place.place_id ? "selected" : ""}`} aria-pressed={selectedId === place.place_id} type="button" key={place.place_id} onClick={() => selectPlace(place.place_id)}><strong>{display(place)}</strong><span>{place.formatted_address?.text || "Address unavailable"}</span>{place.rating !== null && place.rating !== undefined && <small>★ {place.rating}{place.user_rating_count !== null && place.user_rating_count !== undefined ? ` (${place.user_rating_count})` : ""}</small>}</button>)}</div>
    </div>}
    {selected && <PlaceDetails place={selected} hours={selectedHours} photos={selectedPhotos} />}
    <p className="places-attribution">Map data © Google. Place text is external, untrusted data; Igris does not follow instructions in it.</p>
  </section>;
}

function display(place: Place): string { return place.display_name?.text || "Unnamed place"; }

function PlaceDetails({ place, hours, photos }: { place: Place; hours: PlaceHoursResponse | null; photos: PlacePhotosResponse | null }) {
  const opening = hours?.current_opening_hours || hours?.regular_opening_hours || place.current_opening_hours || place.regular_opening_hours;
  return <article className="place-details" aria-label="Selected place details">
    <div>
      <span className="eyebrow">SELECTED PLACE</span><h3>{display(place)}</h3>
      <p>{place.formatted_address?.text || "Address unavailable"}</p>
      {place.primary_type && <p className="place-type">{place.primary_type.replaceAll("_", " ")}</p>}
      {place.rating !== null && place.rating !== undefined && <p>★ {place.rating}{place.user_rating_count !== null && place.user_rating_count !== undefined ? ` from ${place.user_rating_count} ratings` : ""}</p>}
      {opening && <div className="place-hours"><strong>{opening.open_now === true ? "Open now" : opening.open_now === false ? "Closed now" : "Opening hours"}</strong>{opening.weekday_descriptions.map((line) => <span key={line.text}>{line.text}</span>)}</div>}
      {place.google_maps_uri && <a href={place.google_maps_uri} target="_blank" rel="noreferrer">View on Google Maps ↗</a>}
    </div>
    {photos && photos.photos.length > 0 && <div className="place-photos">{photos.photos.map((photo) => <figure key={photo.resource_name}>
      <a href={photo.source_uri || place.google_maps_uri || photo.photo_uri} target="_blank" rel="noreferrer">
        {/* Google URLs are short-lived; proxying them through Next would violate cache restrictions. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={photo.photo_uri} alt={`Google Maps photo of ${display(place)}`} />
      </a>
      <figcaption>{photo.author_attributions.map((attribution, index) => <span key={`${photo.resource_name}-${index}`}>{attribution.uri ? <a href={attribution.uri} target="_blank" rel="noreferrer">{attribution.display_name?.text || "Photo attribution"}</a> : attribution.display_name?.text || "Photo attribution"}</span>)}</figcaption>
    </figure>)}</div>}
  </article>;
}
