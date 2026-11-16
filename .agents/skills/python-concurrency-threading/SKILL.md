---
name: python-concurrency-threading
description: Design or review Igris Python concurrency involving asyncio, threads, process pools, blocking work, and shared-state safety.
---

# Python concurrency and threading for Igris

Igris's intended FastAPI, agent, and MCP workflows share an asynchronous execution path. Inspect actual call sites, Python version, workload, and resource lifecycle first; do not assume an executor or service already exists. Consult [asyncio tasks](https://docs.python.org/3/library/asyncio-task.html) and [concurrent.futures](https://docs.python.org/3/library/concurrent.futures.html) for the supported Python version.

- Prefer async I/O for network and database work. For a blocking I/O library, use `asyncio.to_thread` or a bounded, lifecycle-managed `ThreadPoolExecutor`; confirm the library and its objects are thread-safe. For substantial pure-Python CPU work, consider a bounded `ProcessPoolExecutor` or separate worker after measuring serialization and startup costs. Process jobs and arguments must be picklable; manage worker lifecycle and shutdown outside request hot paths.
- Cancelling an await on a thread or process job does not forcibly stop running work. Set timeouts in the underlying library, design cooperative shutdown where possible, and account for side effects that may complete after cancellation. Never call blocking `Future.result()` or executor shutdown with `wait=True` on the event loop.
- Avoid shared mutable state; use `threading.Lock` for state shared by OS threads and `asyncio.Lock` only among tasks on the same event loop. Do not access asyncio objects from worker threads directly: use `loop.call_soon_threadsafe` or `asyncio.run_coroutine_threadsafe` as appropriate. Do not hold a thread lock across an `await`. Avoid a worker waiting for another job in the same saturated pool.
- Bound concurrency and queues, validate and type data crossing boundaries, protect secrets, and handle executor and worker errors at the service boundary. Avoid parallelizing actions with unsafe or non-idempotent side effects without explicit coordination.

Example: offload an existing synchronous I/O operation while keeping its library-specific timeout inside the function. `read_record` is a project function to supply, not a framework API.

```python
import asyncio
from collections.abc import Callable

async def load_record(read_record: Callable[[str, float], str], key: str) -> str:
    # The blocking implementation must enforce the supplied timeout itself.
    return await asyncio.to_thread(read_record, key, 2.0)
```

## Verify

Test simultaneous requests, contention and consistency, worker exceptions, underlying timeouts, cancellation and shutdown. Use synchronization primitives in tests rather than timing-only assertions. Measure event-loop responsiveness and throughput under representative load; compare process overhead before choosing a pool. Run the project's relevant tests and type checks.
