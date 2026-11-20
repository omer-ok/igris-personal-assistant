import type { SupervisorProgress, SupervisorTodo, TodoStatus } from "./contracts";

export type ProgressRow = SupervisorTodo & {
  label: string;
  tone: TodoStatus;
  evaluationLabel: string | null;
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

function evaluationLabel(value: SupervisorTodo): string | null {
  if (!value.evaluation_outcome) return null;
  return value.evaluation_outcome === "needs_human_approval"
    ? "Human approval required"
    : value.evaluation_outcome.replaceAll("_", " ");
}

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
    evaluationLabel: evaluationLabel(todo),
  }));
  const active = rows.find((todo) => todo.status === "in_progress") ?? null;
  const approvalRequired = progress.status === "needs_approval" ||
    rows.some((todo) => todo.evaluation_outcome === "needs_human_approval");

  return {
    heading: "Supervisor progress",
    detail: progress.tracking_enabled
      ? `${rows.filter((todo) => todo.status === "completed").length} of ${rows.length} steps verified.`
      : "This request does not need a TODO list.",
    rows,
    activeTodoId: active?.todo_id ?? null,
    approvalRequired,
  };
}
