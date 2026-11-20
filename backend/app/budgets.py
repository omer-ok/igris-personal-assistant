"""Small, in-memory execution budgets shared by one trusted workflow run.

The counters deliberately live outside LangChain graph state.  A retry, a new
specialist attempt, or a concurrently scheduled tool/model invocation therefore
cannot reset an allowance by constructing a fresh graph.  They are process-local
only and contain no task content, credentials, or persistent state.
"""

from __future__ import annotations

from threading import Lock
from typing import Any

from langchain.agents.middleware import AgentMiddleware


class ModelCallBudgetExceeded(Exception):
    """Raised before a model request when the workflow allowance is exhausted."""


class ModelCallBudget:
    """Thread-safe, server-owned allowance for actual attempted model calls."""

    def __init__(self, limit: int) -> None:
        if type(limit) is not int or limit < 0:
            raise ValueError("invalid workflow model-call limit")
        self._limit = limit
        self._used = 0
        self._lock = Lock()

    def claim(self) -> bool:
        """Atomically reserve one model invocation, if available."""
        with self._lock:
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def limit(self) -> int:
        return self._limit


class SharedModelCallLimitMiddleware(AgentMiddleware):
    """Claim a shared workflow allowance for each LangChain model invocation.

    This is intentionally an outer agent middleware.  LangChain routes each
    structured-output retry or agent-loop model call through this hook, so a
    newly built graph cannot silently obtain a new allowance.
    """

    def __init__(self, budget: ModelCallBudget) -> None:
        if not isinstance(budget, ModelCallBudget):
            raise TypeError("model budget must be server-owned")
        self._budget = budget

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        if not self._budget.claim():
            raise ModelCallBudgetExceeded
        return await handler(request)
