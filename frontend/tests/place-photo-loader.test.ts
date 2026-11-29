import assert from "node:assert/strict";
import test from "node:test";
import { loadCardPhoto, photoQueue } from "../lib/place-photo-loader.ts";
const reference = { resource_name: "places/fixture/photos/photo", author_attributions: [] };

test("one bounded photo per card uses the existing endpoint, no cache or credential", async t => {
  const photo = { ...reference, photo_uri: "https://example.test/photo", source_uri: "https://www.google.com/maps/photo/fixture", author_attributions: [{ display_name: { text: "Author", truncated: false }, uri: "https://example.test/author" }] };
  t.mock.method(globalThis, "fetch", async (url: string, options: RequestInit) => {
    assert.equal(url, "/api/v1/places/photos");
    assert.equal(options.cache, "no-store");
    assert.deepEqual(JSON.parse(options.body as string), { place_id: "fixture", photo_resource_names: [reference.resource_name], max_width_px: 480 });
    assert.deepEqual(options.headers, { "Content-Type": "application/json" });
    return Response.json({ place_id: "fixture", photos: [photo], content_is_untrusted: true });
  });
  assert.deepEqual(await loadCardPhoto("fixture", reference, new AbortController().signal), photo);
});

test("photo errors and mismatched observations are rejected independently of search", async t => {
  for (const status of [404, 429, 503]) {
    const stub = t.mock.method(globalThis, "fetch", async () => new Response(null, { status }));
    await assert.rejects(loadCardPhoto("fixture", reference, new AbortController().signal), /Photo unavailable/);
    stub.mock.restore();
  }
  t.mock.method(globalThis, "fetch", async () => Response.json({ place_id: "other", photos: [], content_is_untrusted: true }));
  await assert.rejects(loadCardPhoto("fixture", reference, new AbortController().signal), /Invalid photo/);
});

test("bounded photo concurrency and queued cancellation do not cache completed work", async () => {
  const schedule = photoQueue(2);
  const releases: Array<() => void> = [];
  let active = 0, maximum = 0, count = 0;
  const work = async () => { active++; count++; maximum = Math.max(active, maximum); await new Promise<void>(resolve => releases.push(resolve)); active--; return count; };
  const first = schedule(work, new AbortController().signal);
  const second = schedule(work, new AbortController().signal);
  const controller = new AbortController();
  const third = schedule(work, controller.signal);
  const rejected = assert.rejects(third, { name: "AbortError" });
  await Promise.resolve();
  assert.equal(active, 2);
  controller.abort(); await rejected;
  releases.splice(0).forEach(release => release());
  await Promise.all([first, second]);
  assert.equal(count, 2); assert.equal(maximum, 2);
  const again = schedule(work, new AbortController().signal);
  await Promise.resolve(); releases.splice(0).forEach(release => release()); await again;
  assert.equal(count, 3);
});
