"use client";

import { useCallback, useEffect, useRef, useState, useId } from "react";

import { loadGoogleMaps, onMapsAuthenticationFailure, setMarkerSelection, type AdvancedMarker, type MapInstance, type PinElement, type MarkerEntry } from "../lib/google-maps";
import { markerAsset, markerCategory } from "../lib/place-markers";
import { PlaceCardPhoto } from "./place-card-photo";
import { formatDistance } from "../lib/location";
import type { ChatLocation } from "../lib/contracts";
import {
  directionsUrl,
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
  originSource?: "device" | "selected_place";
  hasSavedLocation?: boolean;
  onSelectPlace?: (placeId: string) => void;
  onAction?: (message: string, placeId: string) => void;
  busy?: boolean;
  onRefreshLocation?: () => void;
  onForgetLocation?: () => void;
};

export function PlacesExplorer({ result = null, embedded = false, details = null, hours = null, photos = null, selectedPlaceId = null, anchor = null, currentLocation = null, originSource = "device", hasSavedLocation = false, onSelectPlace, onAction, busy = false, onRefreshLocation, onForgetLocation }: PlacesExplorerProps) {
  const [selection, setSelection] = useState<{ result: PlaceMapResponse | null; id: string | null }>({ result, id: null });
  const titleId = useId();
  const section = useRef<HTMLElement | null>(null);
  const [visible, setVisible] = useState(false);
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    if (!section.current) return;
    if (typeof IntersectionObserver === "undefined") { const timer = setTimeout(() => setVisible(true), 0); return () => clearTimeout(timer); }
    const observer = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { setVisible(true); observer.disconnect(); } }, { rootMargin: "150px" });
    observer.observe(section.current);
    return () => observer.disconnect();
  }, []);
  const selectedId = selectedPlaceId && selectedPlace(result, selectedPlaceId) ? selectedPlaceId : selection.result === result && selection.id ? selection.id :
    result?.selected_place_id || result?.search.places[0]?.place_id || null;
  const [mapLoading, setMapLoading] = useState(false);
  const [error, setError] = useState("");
  const container = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapInstance | null>(null);
  const markerRefs = useRef<Map<string, MarkerEntry>>(new Map());
  const cardRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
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
    cardRefs.current.get(placeId)?.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
  }, [result]);

  useEffect(() => {
    if (!visible || !configured || !container.current || !result?.search.places.length || (!currentLocation && !result.markers.length)) return;
    let disposed = false;
    const listeners: Array<{ marker: AdvancedMarker; listener: () => void }> = [];
    const markers: AdvancedMarker[] = [];
    const markerEntries = markerRefs.current;
    const unsubscribe = onMapsAuthenticationFailure(() => {
      if (!disposed) setError("Google Maps authentication failed. Check the Maps JavaScript API, billing, and allowed localhost referrers in Google Cloud.");
    });
    setError("");
    setMapLoading(true);
    void (async () => {
      try {
        const api = await loadGoogleMaps(browserKey);
        if (disposed || !container.current) return;
        const [mapsLibrary, markerLibrary, coreLibrary] = await Promise.all([
          api.maps.importLibrary("maps") as unknown as Promise<{ Map: new (element: HTMLElement, options: Record<string, unknown>) => MapInstance }>,
          api.maps.importLibrary("marker") as unknown as Promise<{
            AdvancedMarkerElement: new (options: Record<string, unknown>) => AdvancedMarker;
            PinElement: new (options: Record<string, unknown>) => PinElement;
          }>,
          api.maps.importLibrary("core") as unknown as Promise<{ LatLngBounds: new () => { extend(value: { lat: number; lng: number }): void } }>,
        ]);
        if (disposed || !container.current) return;
        const center = currentLocation || result?.center || result?.markers[0]?.position;
        const map = new mapsLibrary.Map(container.current, { center: center ? { lat: center.latitude, lng: center.longitude } : undefined, zoom: result?.zoom_suggestion || 11, mapId, disableDefaultUI: false });
        mapRef.current = map;
        const bounds = new coreLibrary.LatLngBounds();
        const mapMarkers = [
          ...(currentLocation ? [{ place_id: "device:current", position: currentLocation, label: null, anchor: true, current: true }] : []),
          ...(anchor?.location ? [{ place_id: `anchor:${anchor.place_id}`, position: anchor.location, label: anchor.display_name, anchor: true, current: false }] : []),
          ...(result?.markers || []).map((marker) => ({ ...marker, anchor: false, current: false })),
        ];
        for (const [markerIndex, marker] of mapMarkers.entries()) {
          if (!marker.anchor && !selectedPlace(result, marker.place_id)) continue;
          const position = { lat: marker.position.latitude, lng: marker.position.longitude };
          bounds.extend(position);
          const resultIndex = marker.current || marker.anchor ? null : result?.markers.findIndex((item) => item.place_id === marker.place_id) ?? markerIndex;
          const selectedMarker = marker.place_id === selectedRef.current;
          const place = selectedPlace(result, marker.place_id);
          const category = marker.current && originSource === "device" ? "home" : place ? markerCategory(place) : null;
          let pin: PinElement | undefined;
          let visual: HTMLDivElement | undefined;
          if (category) {
            visual = document.createElement("div");
            visual.className = `igris-map-marker${selectedMarker ? " is-selected" : ""}${marker.current ? " is-current" : ""}`;
            visual.dataset.category = category;
            const image = document.createElement("img");
            image.src = markerAsset(category); image.alt = ""; image.width = 64; image.height = 80;
            visual.append(image);
            if (!marker.anchor) {
              const badge = document.createElement("span");
              badge.className = "igris-marker-number"; badge.textContent = String((resultIndex ?? 0) + 1);
              visual.append(badge);
            }
          } else {
          pin = new markerLibrary.PinElement({
            glyphText: marker.current ? "◎" : marker.anchor ? "◆" : String((resultIndex ?? 0) + 1),
            background: marker.current ? "#1877ff" : marker.anchor || selectedMarker ? "#f4b66a" : "#5289ee",
            borderColor: marker.current ? "#0b3d91" : marker.anchor || selectedMarker ? "#8b5a22" : "#244b91",
            glyphColor: "#ffffff",
            scale: marker.current ? 1.35 : marker.anchor ? 1.1 : selectedMarker ? 1.25 : 1,
          });
          }
          const advanced = new markerLibrary.AdvancedMarkerElement({ map, position, anchorLeft: "-50%", anchorTop: "-100%", zIndex: marker.current ? 3 : selectedMarker ? 1 : 0, title: marker.current ? (originSource === "device" ? "Device search origin" : "Selected-place search origin") : marker.anchor ? `Search anchor: ${marker.label?.text || "Selected place"}` : `${(resultIndex ?? 0) + 1}. ${marker.label?.text || "Place"}${selectedPlace(result, marker.place_id)?.rating != null ? ` · ★ ${selectedPlace(result, marker.place_id)?.rating}` : ""}`, gmpClickable: !marker.anchor });
          advanced.append(visual || pin!);
          markers.push(advanced);
          if (!marker.current) markerEntries.set(marker.place_id, { marker: advanced, pin, visual, anchor: marker.anchor });
          if (!marker.anchor) {
            const listener = () => selectPlace(marker.place_id);
            advanced.addEventListener("gmp-click", listener);
            listeners.push({ marker: advanced, listener });
          }
        }
        if (mapMarkers.length > 1) map.fitBounds(bounds);
      } catch {
        if (!disposed) setError((current) => current || "The Google Map could not be loaded. Results remain available as a list.");
      } finally { if (!disposed) setMapLoading(false); }
    })();
    return () => { disposed = true; unsubscribe(); listeners.forEach(({ marker, listener }) => marker.removeEventListener("gmp-click", listener)); markers.forEach((marker) => { marker.map = null; }); markerEntries.clear(); mapRef.current = null; };
  }, [anchor, configured, currentLocation, result, selectPlace, visible, originSource]);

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
  return <section ref={section} className={`places-card places-inline ${expanded ? "map-expanded" : ""}`} aria-labelledby={titleId}>
    <div className="places-inline-heading"><span className="eyebrow">GOOGLE PLACES</span><h2 id={titleId}>{result?.search.result_count || 0} {result?.search.result_count === 1 ? "place" : "places"} found</h2></div>
    {result && result.search.places.length === 0 && <p role="status">No places were found. Try another category or neighbourhood.</p>}
    {result?.search.truncated && <p className="places-notice" role="status">Some results were omitted because the response was too large.</p>}
    {selected && <>
      <PlaceDetails place={selected} hours={selectedHours} photos={selectedPhotos} origin={currentLocation} />
      <div className="chat-actions place-actions">
        <a className="directions-action" href={directionsUrl(selected)} target="_blank" rel="noopener noreferrer">↗ Get directions</a>
        {onAction && <><button type="button" disabled={busy} onClick={() => onAction("Show details of this place", selected.place_id)}>View details</button><button type="button" disabled={busy} onClick={() => onAction("Show opening hours of this place", selected.place_id)}>Opening hours</button><button type="button" disabled={busy} onClick={() => onAction("Show photos of this place", selected.place_id)}>View photos</button></>}
        {selected.google_maps_uri && <a href={selected.google_maps_uri} target="_blank" rel="noopener noreferrer">Reviews on Google Maps ↗</a>}
      </div>
    </>}
    {result && result.search.places.length > 1 && <details className="place-alternatives"><summary>{result.search.places.length - 1} other options</summary><ol>{result.search.places.filter(p => p.place_id !== selectedId).map(place => <li key={place.place_id}><button type="button" onClick={() => selectPlace(place.place_id)}>{display(place)}{formatDistance(currentLocation, place.location) && ` · ${formatDistance(currentLocation, place.location)} straight-line`}</button></li>)}</ol></details>}
    {Boolean(result?.search.places.length) && <>
      <div className="inline-map-toolbar"><span>{currentLocation ? "Search origin shown · straight-line distances" : "Search results · no precise origin supplied"}</span><button type="button" aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>{expanded ? "Smaller map" : "Expand map"}</button></div>
      <div className="places-layout" data-state={state}>
        <div className="places-map-wrap"><div className="places-map" ref={container} aria-label="Google Map search results" />{(state === "loading" || (!visible && configured)) && <div className="places-map-overlay" role="status">Loading map results…</div>}{!configured && <div className="places-map-overlay" role="status">The interactive map is not configured. Place details and directions remain available.</div>}{!currentLocation && !result?.markers.length && <div className="places-map-overlay" role="status">No map coordinates were returned. Place details remain available.</div>}{error && <div className="places-map-error" role="alert">{error}</div>}</div>
        <div className="places-results" aria-label="Choose a place">{result?.search.places.map((place, index) => {
          const opening = place.current_opening_hours || place.regular_opening_hours;
          return <article className={`place-result-card ${selectedId === place.place_id ? "selected" : ""}`} key={`${place.place_id}:${place.photos[0]?.resource_name || "no-photo"}`}><PlaceCardPhoto place={place} onSelect={() => selectPlace(place.place_id)} /><button className={`place-result ${selectedId === place.place_id ? "selected" : ""}`} aria-pressed={selectedId === place.place_id} type="button" key={place.place_id} ref={node => { if (node) cardRefs.current.set(place.place_id, node); else cardRefs.current.delete(place.place_id); }} onClick={() => selectPlace(place.place_id)}>
            <strong>{index + 1}. {display(place)}</strong>
            {place.formatted_address && <small>{place.formatted_address.text}</small>}
            {place.primary_type && <small className="place-type">{place.primary_type.replaceAll("_", " ")}</small>}
            {place.rating != null && <small>★ {place.rating}{place.user_rating_count != null ? ` (${place.user_rating_count})` : ""}</small>}
            {opening?.open_now != null && <small className={opening.open_now ? "place-open" : "place-closed"}>{opening.open_now ? "Open now" : "Closed now"}</small>}
            {formatDistance(currentLocation, place.location) && <small>{formatDistance(currentLocation, place.location)} straight-line</small>}
          </button></article>;
        })}</div>
      </div>
    </>}
    {anchor?.location && <p className="places-anchor">Search around {display(anchor)}.</p>}
    {(hasSavedLocation || onRefreshLocation) && <div className="chat-actions">{onRefreshLocation && <button type="button" onClick={onRefreshLocation}>Refresh location</button>}{hasSavedLocation && <button type="button" onClick={onForgetLocation}>Forget location</button>}</div>}
    <p className="places-attribution">Google Maps · Distances are straight-line, not travel distances. Opening hours may change.</p>
    {selected?.attributions.map((item, index) => <span className="places-attribution" key={index}>{item.uri ? <a href={item.uri} target="_blank" rel="noopener noreferrer">{item.display_name?.text || "Source"}</a> : item.display_name?.text}</span>)}
  </section>;
}

function display(place: Place): string { return place.display_name?.text || "Unnamed place"; }

function PlaceDetails({ place, hours, photos, origin }: { place: Place; hours: PlaceHoursResponse | null; photos: PlacePhotosResponse | null; origin: ChatLocation | null }) {
  const opening = hours?.current_opening_hours || hours?.regular_opening_hours || place.current_opening_hours || place.regular_opening_hours;
  return <article className="place-details" aria-label="Selected place details">
    <div>
      <span className="eyebrow">SELECTED PLACE</span><h3>{display(place)}</h3>
      {place.formatted_address && <p>{place.formatted_address.text}</p>}
      {formatDistance(origin, place.location) && <p>{formatDistance(origin, place.location)} away · straight-line distance</p>}
      {place.phone_number && <p>Phone: {place.phone_number.text}</p>}
      {place.website_uri && <a href={place.website_uri} target="_blank" rel="noopener noreferrer">Website ↗</a>}
      {place.primary_type && <p className="place-type">{place.primary_type.replaceAll("_", " ")}</p>}
      {place.rating !== null && place.rating !== undefined && <p>★ {place.rating}{place.user_rating_count !== null && place.user_rating_count !== undefined ? ` from ${place.user_rating_count} ratings` : ""}</p>}
      {opening && <div className="place-hours"><strong>{opening.open_now === true ? "Open now" : opening.open_now === false ? "Closed now" : "Opening hours"}</strong>{opening.weekday_descriptions.map((line) => <span key={line.text}>{line.text}</span>)}</div>}
      {place.google_maps_uri && <a href={place.google_maps_uri} target="_blank" rel="noreferrer">View on Google Maps ↗</a>}
    </div>
    {photos && photos.photos.length > 0 && <div className="place-photos">{photos.photos.map((photo) => <figure key={photo.resource_name}>
      <a href={photo.source_uri || place.google_maps_uri || photo.photo_uri} target="_blank" rel="noreferrer">
        {/* Google URLs are short-lived; proxying them through Next would violate cache restrictions. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img referrerPolicy="no-referrer" src={photo.photo_uri} alt={`Google Maps photo of ${display(place)}`} />
      </a>
      <figcaption>{photo.author_attributions.map((attribution, index) => <span key={`${photo.resource_name}-${index}`}>{attribution.uri ? <a href={attribution.uri} target="_blank" rel="noreferrer">{attribution.display_name?.text || "Photo attribution"}</a> : attribution.display_name?.text || "Photo attribution"}</span>)}</figcaption>
    </figure>)}</div>}
  </article>;
}
