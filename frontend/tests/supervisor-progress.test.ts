import assert from "node:assert/strict";
import test from "node:test";

import type { SupervisorProgress } from "../lib/contracts.ts";
import { buildSupervisorProgressView } from "../lib/supervisor-progress.ts";

test("renders pending, active, completed, blocked, and cancelled progress states", () => {
  const progress: SupervisorProgress = {
    plan_id: "plan-1",
    status: "needs_approval",
    tracking_enabled: true,
    todos: [
      { todo_id: "1", description: "Pending", status: "pending" },
      { todo_id: "2", description: "Active", status: "in_progress", specialist: "personal" },
      { todo_id: "3", description: "Done", status: "completed", evaluation_outcome: "accepted" },
      {
        todo_id: "4",
        description: "Blocked",
        status: "blocked",
        blocker: { code: "SCOPE_DENIED", message: "The operation is outside approved scope." },
      },
      { todo_id: "5", description: "Cancelled", status: "cancelled" },
    ],
  };

  const view = buildSupervisorProgressView(progress);
  assert.equal(view.activeTodoId, "2");
  assert.equal(view.approvalRequired, true);
  assert.deepEqual(view.rows.map((row) => row.label), [
    "Pending", "In progress", "Completed", "Blocked", "Cancelled",
  ]);
  assert.equal(view.rows[2].evaluationLabel, "accepted");
  assert.equal(view.rows[3].blocker?.message, "The operation is outside approved scope.");
});

test("handles missing and incomplete progress without inventing work", () => {
  const empty = buildSupervisorProgressView(null);
  assert.equal(empty.rows.length, 0);
  assert.equal(empty.detail, "No active supervised plan.");

  const noTodos = buildSupervisorProgressView({
    plan_id: "plan-2",
    status: "completed",
    tracking_enabled: false,
    todos: [],
  });
  assert.equal(noTodos.detail, "This request does not need a TODO list.");
  assert.equal(noTodos.activeTodoId, null);
});
