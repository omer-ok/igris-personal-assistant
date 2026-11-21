import assert from "node:assert/strict";
import test from "node:test";
import { LocationError, needsDeviceLocation, refersToSelectedPlace, requestDeviceLocation, straightLineDistanceKm } from "../lib/location.ts";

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

test("permission denial, timeout, unavailable location, and cancellation stay distinct", async () => {
  for (const [code, reason] of [[1, "denied"], [2, "unavailable"], [3, "timeout"]] as const) {
    const geo = { getCurrentPosition(_success: PositionCallback, error?: PositionErrorCallback | null) { error?.({ code } as GeolocationPositionError); } };
    await assert.rejects(requestDeviceLocation(geo, new AbortController().signal), (error: unknown) => error instanceof LocationError && error.reason === reason);
  }
  await assert.rejects(requestDeviceLocation(undefined, new AbortController().signal), (error: unknown) => error instanceof LocationError && error.reason === "unavailable");
  const abort = new AbortController();
  const pending = requestDeviceLocation({ getCurrentPosition() {} }, abort.signal);
  abort.abort();
  await assert.rejects(pending, (error: unknown) => error instanceof LocationError && error.reason === "cancelled");
});

test("distances describe straight-line geometry", () => {
  assert.equal(straightLineDistanceKm({ latitude: 0, longitude: 0 }, { latitude: 0, longitude: 0 }), 0);
  assert.ok(Math.abs(straightLineDistanceKm({ latitude: 0, longitude: 0 }, { latitude: 0, longitude: 1 }) - 111.2) < 0.5);
});
