import type { SupervisorProgress as SupervisorProgressData } from "../lib/contracts";
import { buildSupervisorProgressView } from "../lib/supervisor-progress";

type Props = { progress: SupervisorProgressData | null };

/** Presentational only: callers must validate a safe backend progress projection first. */
export function SupervisorProgress({ progress }: Props) {
  const view = buildSupervisorProgressView(progress);

  return (
    <section className="progress-card" aria-labelledby="supervisor-progress-title">
      <div className="progress-heading">
        <div>
          <span className="eyebrow">EXECUTION</span>
          <h2 id="supervisor-progress-title">{view.heading}</h2>
        </div>
        {view.approvalRequired && <span className="approval-badge">APPROVAL REQUIRED</span>}
      </div>
      <p className="progress-detail">{view.detail}</p>
      {view.rows.length > 0 && (
        <ol className="todo-list">
          {view.rows.map((todo) => (
            <li className="todo-row" key={todo.todo_id}>
              <span className={`todo-status ${todo.tone}`}>{todo.label}</span>
              <div>
                <strong>{todo.description}</strong>
                <p>
                  {todo.specialist ? `${todo.specialist} specialist` : "Supervisor step"}
                  {todo.evaluationLabel ? ` · Evaluation: ${todo.evaluationLabel}` : ""}
                </p>
                {todo.blocker && <p className="todo-blocker" role="status">{todo.blocker.message}</p>}
              </div>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
