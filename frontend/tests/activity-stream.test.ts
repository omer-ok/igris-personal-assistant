import assert from "node:assert/strict";
import test from "node:test";

import { activityStepLabel, consumeChatStream, isActivityEvent } from "../lib/activity-stream.ts";

const observation = { task_id: "task1", event_id: "e1", stage: "tool", status: "started", timestamp: "2026-01-01T00:00:00Z", tool_name: "gmail" } as const;
const result = { task_id: "task1", conversation_id: "conversation1", status: "completed", message: "Done" };

function makeResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  return new Response(new ReadableStream({ start(controller) { for (const chunk of chunks) controller.enqueue(encoder.encode(chunk)); controller.close(); } }), { headers: { "Content-Type": "text/event-stream" } });
}

test("reads chunked CRLF FastAPI frames and validates the final result", async () => {
  const raw = `id: e1\r\nevent: activity\r\ndata: ${JSON.stringify(observation)}\r\n\r\nevent: result\r\ndata: ${JSON.stringify(result)}\r\n\r\n`;
  const events: string[] = [];
  const received = await consumeChatStream(makeResponse([raw.slice(0, 45), raw.slice(45, -4), raw.slice(-4)]), (event) => events.push(event.stage));
  assert.deepEqual(events, ["tool"]);
  assert.equal(received.task_id, "task1");
});

test("rejects private fields, mismatched task identities and interrupted streams", async () => {
  assert.equal(isActivityEvent({ ...observation, prompt: "private" }), false);
  const activity = `event: activity\ndata: ${JSON.stringify(observation)}\n\n`;
  await assert.rejects(consumeChatStream(makeResponse([activity, `event: result\ndata: ${JSON.stringify({ ...result, task_id: "other" })}\n\n`]), () => {}));
  await assert.rejects(consumeChatStream(makeResponse([activity]), () => {}));
});

test("validates bounded specialist step metadata as an all-or-none pair", () => {
  const specialist = { ...observation, stage: "specialist", tool_name: null };
  for (const fields of [{}, { step_index: null, step_count: null }, { step_index: 1, step_count: 1 }, { step_index: 2, step_count: 20 }]) {
    assert.equal(isActivityEvent({ ...specialist, ...fields }), true);
  }
  for (const fields of [
    { step_index: 1 }, { step_count: 2 }, { step_index: null, step_count: 2 },
    { step_index: 1, step_count: null }, { step_index: 0, step_count: 2 },
    { step_index: 2, step_count: 1 }, { step_index: 1, step_count: 21 },
    { step_index: 1.5, step_count: 2 }, { step_index: true, step_count: 2 },
    { step_index: "1", step_count: 2 },
  ]) assert.equal(isActivityEvent({ ...specialist, ...fields }), false);
  assert.equal(isActivityEvent({ ...observation, step_index: 1, step_count: 2 }), false);
  assert.equal(activityStepLabel({ ...specialist, stage: "specialist", step_index: 2, step_count: 3 }), "Step 2 of 3");
  assert.equal(activityStepLabel({ ...specialist, stage: "specialist", step_index: null, step_count: null }), null);
});

test("accepts step events from the stream and rejects malformed steps", async () => {
  const step = { ...observation, stage: "specialist", tool_name: null, step_index: 1, step_count: 2 };
  const events: string[] = [];
  const frame = (value: unknown) => `event: activity\ndata: ${JSON.stringify(value)}\n\n`;
  await consumeChatStream(makeResponse([frame(step), `event: result\ndata: ${JSON.stringify(result)}\n\n`]), (event) => events.push(activityStepLabel(event) || ""));
  assert.deepEqual(events, ["Step 1 of 2"]);
  await assert.rejects(consumeChatStream(makeResponse([frame({ ...step, step_count: 0 })]), () => {}));
});
