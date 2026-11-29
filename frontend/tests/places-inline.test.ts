import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync, existsSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { createElement, type ComponentType } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";
import { map } from "./fixtures/place-map.ts";
import { directionsUrl, isPlace } from "../lib/places.ts";

const require = createRequire(import.meta.url);
function load(path: string): Record<string, unknown> {
  const compiled = ts.transpileModule(readFileSync(path, "utf8"), { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022 } }).outputText;
  const exports = {};
  new Function("require", "exports", compiled)((name: string) => {
    if (!name.startsWith(".")) return require(name);
    const base = resolve(dirname(path), name);
    return load(existsSync(base) ? base : existsSync(base + ".ts") ? base + ".ts" : base + ".tsx");
  }, exports);
  return exports;
}
const { PlacesExplorer } = load(fileURLToPath(new URL("../components/places-explorer.tsx", import.meta.url))) as { PlacesExplorer: ComponentType<Record<string, unknown>> };

test("actual inline component renders results, alternatives and official directions with absent fields omitted", () => {
  const html = renderToStaticMarkup(createElement(PlacesExplorer, { embedded: true, result: map, onAction() {} }));
  assert.ok(html.includes("Get directions"));
  assert.ok(html.includes("Opening hours"));
  assert.ok(html.includes("View photos"));
  assert.ok(html.includes('aria-pressed="true"'));
  assert.ok(html.includes('aria-label="Choose a place"'));
  assert.ok(!html.includes("Places workspace"));
  assert.ok(!html.includes("Phone:"));
  const url = new URL(directionsUrl(map.search.places[0]));
  assert.equal(url.hostname, "www.google.com");
  assert.equal(url.searchParams.get("api"), "1");
  assert.equal(url.searchParams.get("destination_place_id"), map.search.places[0].place_id);
  assert.equal(url.searchParams.has("origin"), false);
});

test("empty result has no fabricated map or cards", () => {
  const html = renderToStaticMarkup(createElement(PlacesExplorer, { embedded: true, result: { ...map, search: { ...map.search, places: [], result_count: 0 }, markers: [], selected_place_id: null } }));
  assert.ok(html.includes("No places were found"));
  assert.ok(!html.includes("Get directions"));
});

test("details reject unsafe website links and accept optional contact data", () => {
  assert.ok(isPlace({ ...map.search.places[0], phone_number: { text: "fixture phone", truncated: false }, website_uri: "https://example.test/" }));
  assert.equal(isPlace({ ...map.search.places[0], website_uri: "javascript:alert(1)" }), false);
});

test("automatic photo cards reserve space and have no image fetch during server render", () => {
  const source = { ...map.search.places[0], photos: [{ resource_name: "places/fixture/photos/photo", author_attributions: [] }] };
  const html = renderToStaticMarkup(createElement(PlacesExplorer, { embedded: true, result: { ...map, search: { ...map.search, places: [source] } } }));
  assert.ok(html.includes('data-photo-state="waiting"'));
  assert.ok(html.includes("place-photo-skeleton"));
  assert.ok(!html.includes('src="https://'));
  const empty = renderToStaticMarkup(createElement(PlacesExplorer, { embedded: true, result: map }));
  assert.ok(empty.includes("Photo unavailable"));
});

test("photo attribution and individual Google Maps source remain visible and escaped", () => {
  const { PhotoAttribution } = load(fileURLToPath(new URL("../components/place-card-photo.tsx", import.meta.url))) as { PhotoAttribution: ComponentType<Record<string, unknown>> };
  const html = renderToStaticMarkup(createElement(PhotoAttribution, { photo: { resource_name: "places/fixture/photos/photo", photo_uri: "https://example.test/photo", source_uri: "https://www.google.com/maps/photo/fixture", author_attributions: [{ display_name: { text: "<script>Author</script>", truncated: false }, uri: "https://example.test/author" }] } }));
  assert.ok(html.includes("https://www.google.com/maps/photo/fixture"));
  assert.ok(html.includes("View photo on Google Maps"));
  assert.ok(html.includes("https://example.test/author"));
  assert.ok(!html.includes("<script>"));
});
