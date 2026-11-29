import assert from "node:assert/strict";
import test from "node:test";

import { mapsScriptUrl, setMarkerSelection, type AdvancedMarker, type PinElement } from "../lib/google-maps.ts";
import { isPlaceMapResponse, isPlacePhotosInput, placesViewState, selectedPlace, type Place, type PlaceMapResponse } from "../lib/places.ts";

const place: Place = {
  place_id: "ChIJplace_1", display_name: { text: "Safe Café", truncated: false }, formatted_address: { text: "1 Test Street", truncated: false }, location: { latitude: 24.86, longitude: 67 }, primary_type: "cafe", types: ["cafe"], rating: 4.5, user_rating_count: 12, google_maps_uri: "https://www.google.com/maps/place/test", business_status: null, regular_opening_hours: null, current_opening_hours: null, time_zone: null, photos: [{ resource_name: "places/ChIJplace_1/photos/AUacSh_photo_1", author_attributions: [{ display_name: { text: "Photo author", truncated: false }, uri: "https://maps.google.com/author", photo_uri: null }], source_uri: "https://www.google.com/maps/place/test" }], attributions: [], content_is_untrusted: true,
};
const map: PlaceMapResponse = { search: { query: "cafe", search_mode: "text", places: [place], result_count: 1, truncated: false, warnings: [] }, center: { latitude: 24.86, longitude: 67 }, zoom_suggestion: 14, markers: [{ place_id: "ChIJplace_1", position: { latitude: 24.86, longitude: 67 }, label: { text: "Safe Café", truncated: false } }], selected_place_id: "ChIJplace_1", bounds: null };

test("validates bounded structured map responses and rejects leaked provider data", () => {
  assert.equal(isPlaceMapResponse(map), true);
  assert.equal(isPlaceMapResponse({ ...map, raw_provider_response: "private" }), false);
  assert.equal(isPlaceMapResponse({ ...map, search: { ...map.search, result_count: 2 } }), false);
  assert.equal(isPlaceMapResponse({ ...map, markers: [{ ...map.markers[0], position: { latitude: 99, longitude: 0 } }] }), false);
});

test("maps loading URL and presentation states stay client-safe", () => {
  const url = new URL(mapsScriptUrl("public-browser-key"));
  assert.equal(url.origin, "https://maps.googleapis.com");
  assert.equal(url.searchParams.get("v"), "weekly");
  assert.equal(placesViewState({ configured: false, loading: false, result: map, error: "" }), "config_missing");
  assert.equal(placesViewState({ configured: true, loading: true, result: null, error: "" }), "loading");
  assert.equal(placesViewState({ configured: true, loading: false, result: null, error: "" }), "empty");
  assert.equal(placesViewState({ configured: true, loading: false, result: map, error: "" }), "ready");
  assert.equal(placesViewState({ configured: true, loading: false, result: map, error: "failed" }), "error");
});

test("result and marker selection resolve only returned places and photo requests retain attribution references", () => {
  assert.equal(selectedPlace(map, map.markers[0].place_id)?.display_name?.text, "Safe Café");
  assert.equal(selectedPlace(map, "unknown"), null);
  assert.equal(isPlacePhotosInput({ place_id: "ChIJplace_1", photo_resource_names: [place.photos[0].resource_name], max_width_px: 800 }), true);
  assert.equal(isPlacePhotosInput({ place_id: "ChIJplace_1", photo_resource_names: ["https://attacker.test/image"], max_width_px: 800 }), false);
});

test("the verified anchor marker stays distinct while result marker selection changes", () => {
  const pin = (): PinElement => ({ background: "", borderColor: "", glyphColor: "", scale: 1 });
  const anchorPin = pin();
  const resultPin = pin();
  const marker = (): AdvancedMarker => ({ map: null, zIndex: 0, append: () => undefined, addEventListener: () => undefined, removeEventListener: () => undefined });
  const markers = new Map<string, { marker: AdvancedMarker; pin: PinElement; anchor?: boolean }>([
    ["anchor:ChIJmosque", { marker: marker(), pin: anchorPin, anchor: true }],
    ["ChIJplace_1", { marker: marker(), pin: resultPin }],
  ]);
  setMarkerSelection(markers, "ChIJplace_1");
  assert.equal(anchorPin.background, "#f4b66a");
  assert.equal(resultPin.background, "#f4b66a");
  assert.equal(resultPin.scale, 1.25);
  assert.equal(markers.get("anchor:ChIJmosque")?.marker.zIndex, 2);
});
