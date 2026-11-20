import type { Place, PlaceMapResponse } from "../../lib/places.ts";

const place: Place = {
  place_id: "ChIJplace_1", display_name: { text: "Safe Café", truncated: false }, formatted_address: { text: "1 Test Street", truncated: false }, location: { latitude: 24.86, longitude: 67 }, primary_type: "cafe", types: ["cafe"], rating: 4.5, user_rating_count: 12, google_maps_uri: "https://www.google.com/maps/place/test", business_status: null, regular_opening_hours: null, current_opening_hours: null, time_zone: null, photos: [], attributions: [], content_is_untrusted: true,
};

export const map: PlaceMapResponse = {
  search: { query: "cafe", search_mode: "text", places: [place], result_count: 1, truncated: false, warnings: [] },
  center: { latitude: 24.86, longitude: 67 }, zoom_suggestion: 14,
  markers: [{ place_id: "ChIJplace_1", position: { latitude: 24.86, longitude: 67 }, label: { text: "Safe Café", truncated: false } }],
  selected_place_id: "ChIJplace_1", bounds: null,
};
