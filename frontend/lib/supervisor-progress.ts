import type { SupervisorProgress, SupervisorTodo, TodoStatus } from "./contracts";

export type ProgressRow = SupervisorTodo & {
  label: string;
  tone: TodoStatus;
};

export type SupervisorProgressView = {
  heading: string;
  detail: string;
  rows: ProgressRow[];
  activeTodoId: string | null;
  approvalRequired: boolean;
};

const labels: Record<TodoStatus, string> = {
  pending: "Pending",
  in_progress: "In progress",
  completed: "Completed",
  blocked: "Blocked",
  cancelled: "Cancelled",
};

/** Derive a safe, render-ready view from a validated backend projection. */
export function buildSupervisorProgressView(progress: SupervisorProgress | null): SupervisorProgressView {
  if (!progress) {
    return {
      heading: "Supervisor progress",
      detail: "No active supervised plan.",
      rows: [],
      activeTodoId: null,
      approvalRequired: false,
    };
  }

  const rows = progress.todos.map((todo) => ({
    ...todo,
    label: labels[todo.status],
    tone: todo.status,
  }));
  const active = rows.find((todo) => todo.status === "in_progress") ?? null;
  const approvalRequired = progress.status === "needs_approval";

  return {
    heading: "Supervisor progress",
    detail: progress.tracking_enabled
      ? `${rows.filter((todo) => todo.status === "completed").length} of ${rows.length} steps completed.`
      : "This request does not need a TODO list.",
    rows,
    activeTodoId: active?.todo_id ?? null,
    approvalRequired,
  };
}
