import assert from "node:assert/strict";
import test from "node:test";

import { loadGoogleMaps, mapsScriptUrl } from "../lib/google-maps.ts";

test("loads the Maps script once and waits for Google's async callback", async () => {
  assert.equal(new URL(mapsScriptUrl("test-public-key")).searchParams.get("callback"), "__igrisMapsReady");
  const globalScope = globalThis as typeof globalThis & { google?: unknown; __igrisMapsReady?: () => void };
  const priorDocument = Object.getOwnPropertyDescriptor(globalScope, "document");
  const priorGoogle = Object.getOwnPropertyDescriptor(globalScope, "google");
  let script: { onload?: () => void } | undefined;
  let appended = 0;
  Object.defineProperty(globalScope, "document", { configurable: true, value: {
    createElement: () => ({ remove() {} }),
    head: { append(element: { onload?: () => void }) { script = element; appended += 1; } },
  } });
  try {
    let settled = false;
    const first = loadGoogleMaps("test-public-key").then((value) => { settled = true; return value; });
    const second = loadGoogleMaps("test-public-key");
    assert.equal(appended, 1);
    script?.onload?.();
    await Promise.resolve();
    assert.equal(settled, false);
    const fakeApi = { maps: { importLibrary: async () => ({}) } };
    Object.defineProperty(globalScope, "google", { configurable: true, value: fakeApi });
    globalScope.__igrisMapsReady?.();
    assert.equal(await first, fakeApi);
    assert.equal(await second, fakeApi);
  } finally {
    if (priorDocument) Object.defineProperty(globalScope, "document", priorDocument); else Reflect.deleteProperty(globalScope, "document");
    if (priorGoogle) Object.defineProperty(globalScope, "google", priorGoogle); else Reflect.deleteProperty(globalScope, "google");
  }
});
