import assert from "node:assert/strict";
import test from "node:test";
import { LocationError, needsDeviceLocation, refersToSelectedPlace, requestDeviceLocation, shouldRefreshStaleLocation, straightLineDistanceKm } from "../lib/location.ts";

test("only device-location intent triggers the browser prompt", () => {
  for (const message of ["Find coffee shops near me", "Restaurants nearby", "Find pharmacies around me", "Hotels near my location", "Mosques near me", "Find supermarkets nearby"]) assert.equal(needsDeviceLocation(message), true, message);
  for (const message of ["Find mosques in Karachi", "Find coffee shops near Masjid Quba", "Find restaurants near this place", "Show opening hours"]) assert.equal(needsDeviceLocation(message), false, message);
  assert.equal(refersToSelectedPlace("Show opening hours"), true);
  assert.equal(refersToSelectedPlace("Find restaurants near this place"), true);
  assert.equal(refersToSelectedPlace("Find restaurants near me"), false);
});

test("returns actual browser coordinates and uses a fresh bounded lookup", async () => {
  let requested: PositionOptions | undefined;
  const geolocation = { getCurrentPosition(success: PositionCallback, _error?: PositionErrorCallback | null, options?: PositionOptions) { requested = options; success({ coords: { latitude: 24.86, longitude: 67 } } as GeolocationPosition); } };
  assert.deepEqual(await requestDeviceLocation(geolocation, new AbortController().signal), { latitude: 24.86, longitude: 67 });
  assert.equal(requested?.maximumAge, 0);
  assert.equal(requested?.timeout, 10_000);
});

test("only retries an invalid saved capability for the same explicit nearby request", () => {
  assert.equal(shouldRefreshStaleLocation({ message: "Find a burger spot near me", errorCode: "LOCATION_SESSION_INVALID", hasCapability: true, hasLocation: false, hasLocationHint: false, alreadyRetried: false }), true);
  assert.equal(shouldRefreshStaleLocation({ message: "Find burgers in Karachi", errorCode: "LOCATION_SESSION_INVALID", hasCapability: true, hasLocation: false, hasLocationHint: true, alreadyRetried: false }), false);
  assert.equal(shouldRefreshStaleLocation({ message: "Find burgers near me", errorCode: "LOCATION_SESSION_INVALID", hasCapability: true, hasLocation: false, hasLocationHint: false, alreadyRetried: true }), false);
  assert.equal(shouldRefreshStaleLocation({ message: "Find burgers near me", errorCode: "OTHER", hasCapability: true, hasLocation: false, hasLocationHint: false, alreadyRetried: false }), false);
});

test("permission denial, timeout, unavailable location, and cancellation stay distinct", async () => {
  for (const [code, reason] of [[1, "denied"], [2, "unavailable"], [3, "timeout"]] as const) {
    const geo = { getCurrentPosition(_success: PositionCallback, error?: PositionErrorCallback | null) { error?.({ code } as GeolocationPositionError); } };
    await assert.rejects(requestDeviceLocation(geo, new AbortController().signal), (error: unknown) => error instanceof LocationError && error.reason === reason);
  }
  await assert.rejects(requestDeviceLocation(undefined, new AbortController().signal), (error: unknown) => error instanceof LocationError && error.reason === "unsupported");
  const abort = new AbortController();
  const pending = requestDeviceLocation({ getCurrentPosition() {} }, abort.signal);
  abort.abort();
  await assert.rejects(pending, (error: unknown) => error instanceof LocationError && error.reason === "cancelled");
});

test("distances describe straight-line geometry", () => {
  assert.equal(straightLineDistanceKm({ latitude: 0, longitude: 0 }, { latitude: 0, longitude: 0 }), 0);
  assert.ok(Math.abs(straightLineDistanceKm({ latitude: 0, longitude: 0 }, { latitude: 0, longitude: 1 }) - 111.2) < 0.5);
});

test("permission checks are non-prompting and unknown support stays explicit", async () => {
  const { locationPermission } = await import("../lib/location.ts");
  for (const state of ["prompt", "granted", "denied"] as const) {
    assert.equal(await locationPermission({ query: async () => ({ state } as PermissionStatus) }, true), state);
  }
  assert.equal(await locationPermission(undefined, true), "prompt");
  assert.equal(await locationPermission(undefined, false), "unsupported");
  assert.equal(await locationPermission({ query: async () => { throw new Error("unsupported query"); } }, true), "prompt");
});

test("precise readings include accuracy and timestamp without a location watcher", async () => {
  const geo = { getCurrentPosition(success: PositionCallback, _error?: PositionErrorCallback | null, options?: PositionOptions) {
    assert.equal(options?.enableHighAccuracy, true);
    assert.equal(options?.maximumAge, 0);
    success({ coords: { latitude: 1, longitude: 2, accuracy: 12 }, timestamp: 1700000000000 } as GeolocationPosition);
  } };
  const result = await requestDeviceLocation(geo, new AbortController().signal);
  assert.equal(result.accuracy_meters, 12);
  assert.equal(result.captured_at, "2023-11-14T22:13:20.000Z");
});

test("new nearby requests and related search context are distinguished", async () => {
  const { usesPlaceSearchContext, formatDistance } = await import("../lib/location.ts");
  for (const text of ["Find a KFC near me", "Find the nearest pharmacy", "Find cafes around here"]) assert.equal(needsDeviceLocation(text), true);
  for (const text of ["Find petrol stations in Gulshan-e-Iqbal", "Find pharmacies near LuckyOne Mall", "Check Gmail", "Hello", "Explain nearby search", "Find cafes near the same location"]) assert.equal(needsDeviceLocation(text), false, text);
  for (const text of ["Which one is closest?", "Show me directions", "Show photos", "Show more restaurants", "Find coffee shops near the same location"]) assert.equal(usesPlaceSearchContext(text), true, text);
  assert.equal(usesPlaceSearchContext("Show more emails"), false);
  assert.equal(formatDistance({ latitude: NaN, longitude: 0 }, { latitude: 0, longitude: 0 }), null);
  assert.equal(formatDistance(null, { latitude: 0, longitude: 0 }), null);
  assert.equal(formatDistance({ latitude: 0, longitude: 0 }, { latitude: 0.001, longitude: 0 }), "111 m");
});
