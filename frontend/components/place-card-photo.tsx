"use client";
import { useEffect, useRef, useState } from "react";
import { loadCardPhoto } from "../lib/place-photo-loader";
import type { Place, PlacePhoto } from "../lib/places";

export function PhotoAttribution({ photo }: { photo: PlacePhoto }) {
  return <figcaption className="place-photo-attribution">
    {photo.author_attributions.map((author, index) => <span key={index}>{author.uri ? <a href={author.uri} target="_blank" rel="noopener noreferrer">{author.display_name?.text || "Photo author"}</a> : author.display_name?.text || "Photo author"}</span>)}
    {photo.source_uri && <a href={photo.source_uri} target="_blank" rel="noopener noreferrer">View photo on Google Maps ↗</a>}
  </figcaption>;
}

/** Own one current display request; unmount aborts work and discards its URI. */
export function PlaceCardPhoto({ place, onSelect }: { place: Place; onSelect: () => void }) {
  const container = useRef<HTMLElement | null>(null);
  const [photo, setPhoto] = useState<PlacePhoto | null>(null);
  const [status, setStatus] = useState<"waiting" | "loading" | "ready" | "unavailable">(place.photos.length ? "waiting" : "unavailable");
  const [loaded, setLoaded] = useState(false);
  const reference = place.photos[0];
  useEffect(() => {
    if (!reference || !container.current) return;
    const controller = new AbortController();
    let started = false;
    const start = () => {
      if (started || controller.signal.aborted) return;
      started = true;
      setStatus("loading");
      void loadCardPhoto(place.place_id, reference, controller.signal).then(value => {
        if (!controller.signal.aborted) { setPhoto(value); setStatus(value ? "ready" : "unavailable"); }
      }).catch(() => { if (!controller.signal.aborted) setStatus("unavailable"); });
    };
    // Defer one task so React Strict Mode's setup/cleanup probe makes no duplicate request.
    const observer = typeof IntersectionObserver === "undefined" ? null : new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) { start(); observer?.disconnect(); }
    }, { rootMargin: "120px" });
    const timer = setTimeout(() => { if (observer && container.current) observer.observe(container.current); else start(); }, 0);
    return () => { clearTimeout(timer); controller.abort(); observer?.disconnect(); };
  }, [place.place_id, reference]);
  return <figure ref={container} className="place-card-photo" data-photo-state={status}>
    <button type="button" className="place-photo-select" onClick={onSelect} aria-label={`Select ${place.display_name?.text || "place"}`}>
      {status !== "unavailable" && !loaded && <span className="place-photo-skeleton" aria-hidden="true" />}
      {status === "ready" && photo && <>
        {/* The original ephemeral Google image is displayed directly, never Next-optimized/cached. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={photo.photo_uri} alt={`Photo of ${place.display_name?.text || "place"}`} loading="lazy" decoding="async" referrerPolicy="no-referrer" onLoad={() => setLoaded(true)} onError={() => { setPhoto(null); setStatus("unavailable"); }} />
      </>}
      {status === "unavailable" && <span className="place-photo-fallback">◇<small>Photo unavailable</small></span>}
    </button>
    {status === "ready" && photo && <PhotoAttribution photo={photo} />}
  </figure>;
}
