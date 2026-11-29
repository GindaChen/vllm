# Live Runtime Plugin Seams

Live runtime plugin seams let out-of-tree `vllm.general_plugins` packages attach worker RPCs and quiesce/resume callbacks without passing `--worker-extension-cls` or patching vLLM internals.

!!! warning "Security"
    Live runtime seams are **disabled by default** (`VLLM_ENABLE_LIVE_RUNTIME=0`). See [Security](../usage/security.md#1-minimize-exposed-endpoints) before enabling them, and use `VLLM_PLUGINS` to allowlist only trusted plugins.

## Enabling live runtime seams

Set `VLLM_ENABLE_LIVE_RUNTIME=1` alongside `VLLM_PLUGINS` before starting the engine or server:

```bash
VLLM_ENABLE_LIVE_RUNTIME=1 VLLM_PLUGINS=my_live_plugin vllm serve my-model
```

`VLLM_ENABLE_LIVE_RUNTIME` defaults to `False` and is separate from `VLLM_SERVER_DEV_MODE`:

- `VLLM_SERVER_DEV_MODE=1` registers HTTP admin endpoints (`/collective_rpc`, `/sleep`, `/reset_prefix_cache`) on the API server.
- `VLLM_ENABLE_LIVE_RUNTIME=1` enables in-process engine and worker plugin hooks registered in `vllm.plugins.live_runtime`.

## Writing a `vllm.general_plugins` plugin

Register callbacks in `vllm.plugins.live_runtime` inside a re-entrant `vllm.general_plugins` entry point. For custom weight transports, register an engine with `WeightTransferEngineFactory.register_engine` and pair it with worker RPCs registered via `register_worker_rpc`.

```python
# my_live_plugin/__init__.py
from typing import Any

from vllm.plugins.live_runtime import (
    register_quiesce_hook,
    register_resume_hook,
    register_step_gap_hook,
    register_worker_rpc,
)


def _worker_ping(worker: Any, tag: str) -> dict[str, Any]:
    return {"rank": worker.rank, "tag": tag}


def _step_gap_ping(engine_core: Any, payload: Any = None) -> dict[str, Any]:
    return {"running": len(engine_core.scheduler.running), "payload": payload}


def register() -> None:
    register_worker_rpc("live_ping", _worker_ping)
    register_step_gap_hook("live_ping_gap", _step_gap_ping)
    register_quiesce_hook("on_sleep", lambda core, level: None)
    register_resume_hook("on_wake", lambda core, tags: None)
```

```toml
# pyproject.toml
[project.entry-points."vllm.general_plugins"]
my_live_plugin = "my_live_plugin:register"
```

Registered worker RPCs bind onto `WorkerWrapperBase` during `init_worker()` when `VLLM_ENABLE_LIVE_RUNTIME=1` and raise `ValueError` on attribute collisions with `WorkerWrapperBase` or the worker class.

## EngineClient and EngineCore controls

`EngineClient` (`AsyncLLM`), `LLMEngine`, `EngineCoreClient`, and `EngineCore` expose live-runtime lifecycle operations over the engine control path:

- `run_in_step_gap(hook_name, payload=None)`: Runs a hook registered with `register_step_gap_hook` between engine steps with a msgpack-serializable payload. Registered step-gap hooks also execute with `payload=None` between steps while polling the input queue.
- `reset_runtime_state(seed=None)`: Drains any trailing idle lookahead batch in `batch_queue` (refusing active in-flight batches), resets prefix, multimodal, and encoder caches once across engine and workers, and reseeds worker RNGs deterministically.

## Quiesce and resume hooks

Quiesce and resume hooks registered with `register_quiesce_hook` and `register_resume_hook` run when `EngineCore.sleep()` finishes and when `EngineCore.wake_up()` fully restores the engine (receiving the requested `tags`).
