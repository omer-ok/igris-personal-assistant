import assert from "node:assert/strict";
import test from "node:test";
import { existsSync } from "node:fs";
import { markerAsset, markerCategories, markerCategory, type MarkerCategory } from "../lib/place-markers.ts";
import { setMarkerSelection, type MarkerEntry } from "../lib/google-maps.ts";
const fixture = (type: string, name = "Fixture") => ({ primary_type: type, types: [type], display_name: { text: name, truncated: false } });

test("all marker categories resolve to the 24 local SVG assets", () => {
  const providers = ["", "chicken_restaurant", "hamburger_restaurant", "pizza_restaurant", "cafe", "restaurant", "pharmacy", "hospital", "gas_station", "shopping_mall", "hotel", "bank", "university", "park", "supermarket", "movie_theater", "gym", "veterinary_care", "library", "electric_vehicle_charging_station", "car_repair", "taxi_stand", "subway_station", "bus_stop"];
  assert.equal(markerCategories.length, 24);
  markerCategories.forEach((category, index) => {
    assert.equal(markerCategory(fixture(providers[index]), index === 0), category);
    assert.ok(existsSync(new URL(`../public${markerAsset(category)}`, import.meta.url)));
  });
});

test("food names refine compatible types and never override contradictory provider categories", () => {
  const cases: Array<[string, MarkerCategory]> = [["KFC", "chicken-restaurant"], ["McDonald's", "burger-restaurant"], ["McDonald’s", "burger-restaurant"], ["Burger O'Clock", "burger-restaurant"], ["Pizza Corner", "pizza-restaurant"], ["Coffee Corner", "coffee-shop"], ["Fixture Dining", "restaurant"]];
  for (const [name, expected] of cases) {
    assert.equal(markerCategory(fixture("fast_food_restaurant", name)), expected);
    assert.equal(markerCategory(fixture("hospital", name)), "hospital");
  }
  assert.equal(markerCategory(fixture("pizza_restaurant", "Chicken Palace")), "pizza-restaurant");
  assert.equal(markerCategory(fixture("museum", "Burger Art")), null);
  assert.equal(markerCategory(fixture("", "KFC")), null);
  assert.equal(markerCategory({ ...fixture("point_of_interest"), types: ["point_of_interest", "cafe"] }), "coffee-shop");
});

test("SVG selection uses the same marker identities and preserves anchor priority", () => {
  const entry = (anchor = false): MarkerEntry => ({ marker: { map: null, append() {}, addEventListener() {}, removeEventListener() {} }, anchor, visual: { classList: { toggle(name: string, value: boolean) { assert.equal(name, "is-selected"); selected.push(value); } } } as unknown as HTMLElement });
  const selected: boolean[] = [];
  const markers = new Map([["first", entry()], ["second", entry()], ["origin", entry(true)]]);
  setMarkerSelection(markers, "second");
  assert.deepEqual(selected, [false, true, false]);
  assert.equal(markers.get("second")!.marker.zIndex, 1);
  assert.equal(markers.get("origin")!.marker.zIndex, 2);
});
