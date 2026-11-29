import assert from "node:assert/strict";
import test from "node:test";

import { forgetLocationCapability, readLocationCapability, rememberLocationCapability } from "../lib/location-session.ts";

class MemoryStorage implements Storage {
  private values = new Map<string, string>();
  get length() { return this.values.size; }
  clear() { this.values.clear(); }
  getItem(key: string) { return this.values.get(key) ?? null; }
  key(index: number) { return [...this.values.keys()][index] ?? null; }
  removeItem(key: string) { this.values.delete(key); }
  setItem(key: string, value: string) { this.values.set(key, value); }
}

test("stores only a bounded opaque location capability and conversation binding", () => {
  const storage = new MemoryStorage();
  const value = { conversationId: "conversation-1", token: "x".repeat(43) };
  assert.equal(rememberLocationCapability(storage, value), true);
  assert.deepEqual(readLocationCapability(storage), value);
  const serialized = storage.getItem("igris.location-capability.v1") || "";
  assert.equal(serialized.includes("latitude"), false);
  assert.equal(serialized.includes("longitude"), false);
  forgetLocationCapability(storage);
  assert.equal(readLocationCapability(storage), null);
});

test("rejects malformed location capabilities", () => {
  const storage = new MemoryStorage();
  storage.setItem("igris.location-capability.v1", JSON.stringify({ conversationId: "short", token: "secret" }));
  assert.equal(readLocationCapability(storage), null);
  assert.equal(storage.length, 0);
});
