---
name: agent-testing-evaluation
description: Test and evaluate Igris agents and their backend or MCP integrations with pytest, regression datasets, and performance measurements.
---

# Agent testing and evaluation for Igris

Igris is intended to combine a FastAPI backend, agent orchestration, and MCP tools. Inspect existing interfaces, test configuration, dependencies, model providers, and evaluation infrastructure before choosing fixtures or commands. Do not assume a service, model, dataset, or framework API exists. Check the [pytest documentation](https://docs.pytest.org/en/stable/) and the installed orchestration and MCP SDKs' official documentation.

- Build deterministic unit and async integration tests around typed boundaries. Use the repository's configured async pytest plugin and isolate external calls with fakes or mock MCP servers that implement the real protocol and representative tool schemas. Include at least a contract test against the actual adapter or a local SDK server when feasible; a fake alone cannot establish protocol compatibility. Clean up clients, tasks, and servers even on failure.
- Cover routing to specialists, structured output validation, successful and failed tools, timeouts, cancellation, malformed or adversarial tool output, authorization, and human approval or rejection when those capabilities exist. Assert observable behavior and side effects, not fragile exact model prose. Never send real secrets or private user data into fixtures, traces, or evaluation datasets.
- Version representative evaluation cases with inputs, expected properties or reference outputs, and clear scoring criteria. Include normal, ambiguous, adversarial, and regression cases; track model, prompt, tools, dataset revision, sampling settings, and environment. Separate deterministic checks from stochastic model evaluations, repeat probabilistic runs and report distributions; use human review for subjective or high-impact outcomes.
- Measure end-to-end and tool latency, error and task-success rates, token usage and cost where available, with concurrency and environment recorded. Compare like-for-like baselines, define meaningful thresholds, and avoid flaky wall-clock assertions in normal unit tests. Real model or external service evaluations require appropriate credentials, budget, isolation, and authorization for any side effects.

Example: a deterministic async boundary test using a typed fake; replace `dispatch` with the project's actual public interface and use its configured async test marker.

```python
from collections.abc import Awaitable, Callable
import pytest

async def dispatch(tool: Callable[[str], Awaitable[str]], query: str) -> str:
    return await tool(query)

@pytest.mark.anyio
async def test_dispatch_returns_tool_result() -> None:
    async def fake_tool(query: str) -> str:
        return f"found: {query}"

    assert await dispatch(fake_tool, "calendar") == "found: calendar"
```

The example uses AnyIO's pytest plugin; adapt the marker to the project's installed plugin. Run focused tests first, then the relevant integration and evaluation suites with the repository's actual commands. Report failures, unavailable services, dataset and model versions, and measured results; do not claim a live evaluation ran when it did not.
