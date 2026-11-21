"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";

import { loadGoogleMaps, onMapsAuthenticationFailure, setMarkerSelection, type AdvancedMarker, type Listener, type MapInstance } from "../lib/google-maps";
import { straightLineDistanceKm } from "../lib/location";
import type { ChatLocation } from "../lib/contracts";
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
  anchor?: Place | null;
  currentLocation?: ChatLocation | null;
  onSelectPlace?: (placeId: string) => void;
  onSearch?: (query: string) => void;
};

export function PlacesExplorer({ result = null, embedded = false, details = null, hours = null, photos = null, selectedPlaceId = null, anchor = null, currentLocation = null, onSelectPlace, onSearch }: PlacesExplorerProps) {
  const [selection, setSelection] = useState<{ result: PlaceMapResponse | null; id: string | null }>({ result, id: null });
  const [query, setQuery] = useState("");
  const selectedId = selectedPlaceId && selectedPlace(result, selectedPlaceId) ? selectedPlaceId : selection.result === result && selection.id ? selection.id :
    result?.selected_place_id || result?.search.places[0]?.place_id || null;
  const [mapLoading, setMapLoading] = useState(false);
  const [error, setError] = useState("");
  const container = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapInstance | null>(null);
  const markerRefs = useRef<Map<string, { marker: AdvancedMarker; pin: HTMLElement; anchor?: boolean }>>(new Map());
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
    if (!configured || !container.current) return;
    let disposed = false;
    const listeners: Listener[] = [];
    const markers: AdvancedMarker[] = [];
    const markerEntries = markerRefs.current;
    const unsubscribe = onMapsAuthenticationFailure(() => {
      if (!disposed) setError("Google Maps authentication failed. Check the Maps JavaScript API, billing, and allowed localhost referrers in Google Cloud.");
    });
    setMapLoading(true);
    void (async () => {
      try {
        const api = await loadGoogleMaps(browserKey);
        if (disposed || !container.current) return;
        const [mapsLibrary, markerLibrary, coreLibrary] = await Promise.all([
          api.maps.importLibrary("maps") as unknown as Promise<{ Map: new (element: HTMLElement, options: Record<string, unknown>) => MapInstance }>,
          api.maps.importLibrary("marker") as unknown as Promise<{ AdvancedMarkerElement: new (options: Record<string, unknown>) => AdvancedMarker }>,
          api.maps.importLibrary("core") as unknown as Promise<{ LatLngBounds: new () => { extend(value: { lat: number; lng: number }): void } }>,
        ]);
        if (disposed || !container.current) return;
        const center = currentLocation || result?.center || result?.markers[0]?.position;
        const map = new mapsLibrary.Map(container.current, { center: center ? { lat: center.latitude, lng: center.longitude } : { lat: 24.8607, lng: 67.0011 }, zoom: result?.zoom_suggestion || 11, mapId, disableDefaultUI: false });
        mapRef.current = map;
        const bounds = new coreLibrary.LatLngBounds();
        const mapMarkers = [
          ...(currentLocation ? [{ place_id: "device:current", position: currentLocation, label: null, anchor: true, current: true }] : []),
          ...(anchor?.location ? [{ place_id: `anchor:${anchor.place_id}`, position: anchor.location, label: anchor.display_name, anchor: true, current: false }] : []),
          ...(result?.markers || []).map((marker) => ({ ...marker, anchor: false, current: false })),
        ];
        for (const marker of mapMarkers) {
          if (!marker.anchor && !selectedPlace(result, marker.place_id)) continue;
          const position = { lat: marker.position.latitude, lng: marker.position.longitude };
          bounds.extend(position);
          const pin = document.createElement("div");
          pin.textContent = marker.current ? "◉" : marker.anchor ? "◆" : "●";
          pin.style.cssText = "font-size:25px;line-height:1;color:#5289ee;text-shadow:0 1px 3px white;";
          if (marker.current) { pin.style.color = "#1877ff"; pin.style.fontSize = "34px"; }
          else if (marker.anchor || marker.place_id === selectedRef.current) pin.style.color = "#f4b66a";
          const advanced = new markerLibrary.AdvancedMarkerElement({ map, position, title: marker.current ? "Your current location" : marker.anchor ? `Search anchor: ${marker.label?.text || "Selected place"}` : marker.label?.text || "Place", content: pin });
          markers.push(advanced);
          if (!marker.current) markerEntries.set(marker.place_id, { marker: advanced, pin, anchor: marker.anchor });
          if (!marker.anchor) listeners.push(advanced.addListener("click", () => selectPlace(marker.place_id)));
        }
        if (mapMarkers.length > 1) map.fitBounds(bounds);
        if (currentLocation) map.setCenter({ lat: currentLocation.latitude, lng: currentLocation.longitude });
      } catch {
        if (!disposed) setError((current) => current || "The Google Map could not be loaded. Results remain available as a list.");
      } finally { if (!disposed) setMapLoading(false); }
    })();
    return () => { disposed = true; unsubscribe(); listeners.forEach((listener) => listener.remove()); markers.forEach((marker) => { marker.map = null; }); markerEntries.clear(); mapRef.current = null; };
  }, [anchor, configured, currentLocation, result, selectPlace]);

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
    {result?.search.truncated && <p className="places-notice" role="status">Some results were omitted because the response was too large.</p>}
    {anchor?.location && <p className="places-anchor" role="status">◆ Search anchored at {display(anchor)}. Coordinates came from your verified selected place.</p>}
    {currentLocation && <p className="places-anchor" role="status">◉ Your current location is shown on the map for this search.</p>}
    <div className="places-layout" data-state={state}>
      <div className="places-map-wrap"><div className="places-map" ref={container} aria-label="Google Map search results" />{state === "loading" && <div className="places-map-overlay" role="status">Loading map…</div>}{!configured && <div className="places-map-overlay" role="status">Map configuration is incomplete.</div>}</div>
      <div className="places-results" aria-live="polite">{result?.search.places.map((place) => <button className={`place-result ${selectedId === place.place_id ? "selected" : ""}`} aria-pressed={selectedId === place.place_id} type="button" key={place.place_id} onClick={() => selectPlace(place.place_id)}><strong>{display(place)}</strong><span>{place.formatted_address?.text || "Address unavailable"}</span>{place.primary_type && <small className="place-type">{place.primary_type.replaceAll("_", " ")}</small>}{currentLocation && place.location && <small>{straightLineDistanceKm(currentLocation, place.location).toFixed(1)} km straight-line distance</small>}{place.rating !== null && place.rating !== undefined && <small>★ {place.rating}{place.user_rating_count !== null && place.user_rating_count !== undefined ? ` (${place.user_rating_count})` : ""}</small>}</button>)}</div>
    </div>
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
