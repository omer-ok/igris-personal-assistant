# Igris Personal Assistant

Igris is a local-first personal assistant in development. This repository provides a FastAPI foundation, a Next.js dashboard, and a Supervisor with a Personal Agent boundary. The chat response remains a placeholder; neither agent is connected to external integrations. The intended architecture and milestone sequence are in [AGENTS.md](AGENTS.md).

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
- Node.js 22.18 or newer and npm.
- Two available local ports: 8000 for FastAPI and 3000 for Next.js.

Install dependencies from the project root:

```sh
(cd backend && uv sync --locked)
(cd frontend && npm ci)
```

## Run locally

Run these commands together in one terminal from the project root. They generate a fresh local token in memory, pass it to both processes, and stop the backend when the frontend exits. The token is not displayed.

```sh
(
  export IGRIS_LOCAL_API_TOKEN="$(cd backend && uv run --locked python -c 'import secrets; print(secrets.token_urlsafe(32))')"
  (cd backend && exec uv run uvicorn app.main:app --host 127.0.0.1 --port 8000) &
  IGRIS_BACKEND_PID=$!
  trap 'kill "$IGRIS_BACKEND_PID" 2>/dev/null || true' EXIT
  cd frontend && npm run dev
)
```

Open [http://localhost:3000](http://localhost:3000). The frontend server forwards API requests to the local backend with the shared token; the token is not sent to the browser. Stop the session with Ctrl-C.

Check the backend health endpoint in another terminal:

```sh
curl --fail http://127.0.0.1:8000/api/v1/health
curl --fail http://localhost:3000/api/v1/health
```

To run the services separately, give both processes the same independently generated `IGRIS_LOCAL_API_TOKEN` of at least 32 characters. Do not paste secrets into source files or put the token in a `NEXT_PUBLIC_` variable. The backend returns an unavailable response for chat if its token is missing or too short.

## Configuration

[.env.example](.env.example) lists the supported Milestone 0 variables. The defaults work with the local commands above. The applications read process environment variables; the root `.env` is not automatically loaded by the backend. No OAuth or Maps credentials are required for the foundation.

| Variable | Process | Purpose |
| --- | --- | --- |
| `IGRIS_LOCAL_API_TOKEN` | Backend and frontend server | Shared local chat API token, at least 32 characters. |
| `IGRIS_FRONTEND_ORIGIN` | Backend | Exact allowed frontend origin; defaults to `http://localhost:3000`. |
| `IGRIS_LOG_LEVEL` | Backend | Logging level: `DEBUG`, `INFO`, `WARNING`, or `ERROR`; defaults to `INFO`. |
| `IGRIS_BACKEND_URL` | Frontend server | Local backend origin; defaults to `http://127.0.0.1:8000`. |

The existing `.env` may contain secrets. Keep it private and untracked; Git ignores local environment files. Do not commit real credentials, expose them to the browser, or include them in logs or test reports. The browser Maps key, when introduced in a later phase, is public and must be separately restricted; server credentials remain private.

## Verify

From the project root:

```sh
(cd backend && uv run pytest)
(cd backend && uv run ruff check .)
(cd frontend && npm test)
(cd frontend && npm run lint)
(cd frontend && npm run typecheck)
(cd frontend && npm run build)
```

These checks do not require Google credentials or external services. Milestone 0 uses no PostgreSQL, Qdrant, database migrations, RAG, or persistent encrypted token storage.

The Next.js lint configuration currently includes plugins whose declared peer dependencies stop at ESLint 9, which is end-of-life. Upgrade to ESLint 10 when those peer ranges support it. The `minimatch` override in the frontend manifest addresses a development dependency advisory; remove it once a compatible upstream `typescript-estree` release includes the fix.

## Agent contracts and runtime context

The Phase 1.1 contracts in `backend/app/contracts.py` define task, report, evidence, action, and evaluation data. `backend/app/runtime.py` builds an immutable context from an explicitly supplied clock and server-selected access data. Each task needs a fresh context. Optional memory references are identifiers only and have no storage implementation.

Validation does not establish trust: future request handlers must construct access context from server-owned authorization state, and execution boundaries must independently authorize the actual tool and action parameters. A serialized context, specialist report, evidence reference, or proposed permission is a claim, not proof. Specialist-specific result types should use `SpecialistTaskReport[ResultType]` for schema validation and JSON round trips.

## Planning Supervisor

The Supervisor in `backend/app/supervisor/` creates a structured plan and can delegate through one narrow Personal Agent tool. It has no evaluator or persistent state and is not connected to the chat endpoint. Without a Personal Agent, a completed report means only that planning finished; delegated results remain pending evaluation. Plan content is untrusted model output, not verified evidence or authorization.

For a future server-side invocation, set `IGRIS_MODEL` to an OpenAI model that supports native structured output and tool calling, and supply `OPENAI_API_KEY` through the process environment. `IGRIS_MODEL_TIMEOUT_SECONDS` sets the provider timeout (default 30 seconds). The backend does not automatically load the root `.env`. Do not expose the key in public frontend variables, logs, or test fixtures. The OpenAI model integration disables SDK retries and response storage; no live provider call is made by the tests. Fine-tuned models must also support the validation keywords in the plan schema; incompatible models fail rather than silently switching strategies.

The Supervisor bounds model calls, tool calls, graph steps, and total execution time. The optional tool-based structured-output fallback counts its synthetic schema call against the tool-call limit. Cancellation cannot undo an external side effect or guarantee that a remote service stops work.

## Personal Agent

The independently testable Personal Agent in `backend/app/personal/` owns its own registry and receives a fresh runtime context for each delegated task. The Supervisor registers only `call_personal_agent`, never the specialist's internal tools. It retains the validated specialist report separately from model-visible status and count information. Specialist completion does not finalize the user's task: evaluation is deferred.

The registry is empty by default and currently accepts only explicitly registered, async, read-category tools with typed inputs and outputs. It checks each required permission against the trusted per-task context before running the handler, bounds calls, concurrency and time, and records tool metadata. Only inert local tools are used in tests. The MCP registry is an interface only; no MCP client or server is connected. A trusted server-supplied, task-specific completion criterion is required to report completed work; otherwise completion remains unverified. Pending proposed actions require approval and do not execute writes.

Runtime context and registered handlers must come from trusted server code. Schema validation cannot prove their origin, Python cannot sandbox a trusted handler, and cancellation is cooperative. Evidence references and model summaries remain claims until independently verified.
