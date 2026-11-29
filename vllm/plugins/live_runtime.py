# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registries and helpers for opt-in live-runtime plugins.

Plugins loaded via `vllm.general_plugins` register handlers here for use when
`VLLM_ENABLE_LIVE_RUNTIME=1` is set. All registries are process-local and
re-entrant across frontend, EngineCore, and worker processes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

WorkerRpcHandler = Callable[..., Any]
StepGapHook = Callable[[Any, Any], Any]
QuiesceHook = Callable[[Any, int], None]
ResumeHook = Callable[[Any, list[str] | None], None]

_WORKER_RPCS: dict[str, WorkerRpcHandler] = {}
_STEP_GAP_HOOKS: dict[str, StepGapHook] = {}
_STEP_GAP_HOOK_VALUES: tuple[StepGapHook, ...] = ()
_QUIESCE_HOOKS: dict[str, QuiesceHook] = {}
_RESUME_HOOKS: dict[str, ResumeHook] = {}


def _register(registry: dict[str, Any], name: str, handler: Any) -> None:
    if not name:
        raise ValueError("Live runtime hook name must be non-empty.")
    if not callable(handler):
        raise TypeError(
            f"Live runtime hook {name!r} must be callable, "
            f"got {type(handler).__name__}."
        )
    registry[name] = handler


def register_worker_rpc(name: str, handler: WorkerRpcHandler) -> None:
    """Register a worker RPC handler invoked as `handler(worker, *args, **kwargs)`."""
    _register(_WORKER_RPCS, name, handler)


def unregister_worker_rpc(name: str) -> bool:
    """Unregister a worker RPC handler by name; returns True if it existed."""
    return _WORKER_RPCS.pop(name, None) is not None


def get_worker_rpcs() -> dict[str, WorkerRpcHandler]:
    """Return a copy of registered live-runtime worker RPC handlers."""
    return dict(_WORKER_RPCS)


def register_step_gap_hook(name: str, handler: StepGapHook) -> None:
    """Register a named step-gap hook invoked as `handler(engine_core, payload)`."""
    global _STEP_GAP_HOOK_VALUES
    _register(_STEP_GAP_HOOKS, name, handler)
    _STEP_GAP_HOOK_VALUES = tuple(_STEP_GAP_HOOKS.values())


def unregister_step_gap_hook(name: str) -> bool:
    """Unregister a step-gap hook by name; returns True if it existed."""
    global _STEP_GAP_HOOK_VALUES
    removed = _STEP_GAP_HOOKS.pop(name, None) is not None
    if removed:
        _STEP_GAP_HOOK_VALUES = tuple(_STEP_GAP_HOOKS.values())
    return removed


def get_step_gap_hooks() -> dict[str, StepGapHook]:
    """Return a copy of registered step-gap hooks."""
    return dict(_STEP_GAP_HOOKS)


def iter_step_gap_hooks() -> tuple[StepGapHook, ...]:
    """Return the cached tuple of registered step-gap hook callables."""
    return _STEP_GAP_HOOK_VALUES


def register_quiesce_hook(name: str, handler: QuiesceHook) -> None:
    """Register a quiesce callback invoked on `EngineCore.sleep`."""
    _register(_QUIESCE_HOOKS, name, handler)


def unregister_quiesce_hook(name: str) -> bool:
    """Unregister a quiesce hook by name; returns True if it existed."""
    return _QUIESCE_HOOKS.pop(name, None) is not None


def get_quiesce_hooks() -> dict[str, QuiesceHook]:
    """Return a copy of registered quiesce hooks."""
    return dict(_QUIESCE_HOOKS)


def register_resume_hook(name: str, handler: ResumeHook) -> None:
    """Register a resume callback invoked on `EngineCore.wake_up`."""
    _register(_RESUME_HOOKS, name, handler)


def unregister_resume_hook(name: str) -> bool:
    """Unregister a resume hook by name; returns True if it existed."""
    return _RESUME_HOOKS.pop(name, None) is not None


def get_resume_hooks() -> dict[str, ResumeHook]:
    """Return a copy of registered resume hooks."""
    return dict(_RESUME_HOOKS)


def clear_live_runtime_registry() -> None:
    """Clear all live-runtime plugin registrations (primarily for tests)."""
    global _STEP_GAP_HOOK_VALUES
    _WORKER_RPCS.clear()
    _STEP_GAP_HOOKS.clear()
    _STEP_GAP_HOOK_VALUES = ()
    _QUIESCE_HOOKS.clear()
    _RESUME_HOOKS.clear()


def _validate_bounded_int(name: str, value: Any, upper: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if not (1 <= value <= upper):
        raise ValueError(f"{name} ({value}) must be in `[1, {upper}]`")
    return value


def _rebuild_request_queue(old_q: Any, new_policy: Any, tally: Any) -> Any:
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

    drained: list[Any] = []
    while old_q:
        drained.append(old_q.pop_request())
    if new_policy == SchedulingPolicy.FCFS:
        drained.sort(key=lambda req: req.arrival_time)
    new_q = create_request_queue(new_policy, tally)
    for req in drained:
        new_q.add_request(req)
    return new_q


def apply_scheduler_live_config(
    scheduler: Any,
    vllm_config: Any,
    values: dict[str, Any],
    *,
    boot_max_seqs: int,
    boot_max_batched_tokens: int,
) -> dict[str, Any]:
    """Validate and atomically apply bounded live scheduler updates."""
    from vllm.v1.core.sched.request_queue import SchedulingPolicy

    required_attrs = (
        "max_num_running_reqs",
        "max_num_active_reqs",
        "max_num_scheduled_tokens",
        "policy",
        "running",
        "waiting",
        "kv_holding_waiting",
        "async_kv_waiting",
        "queued_workload_tally",
        "cache_aware_window",
    )
    missing = [attr for attr in required_attrs if not hasattr(scheduler, attr)]
    if missing:
        raise TypeError(
            f"Scheduler {type(scheduler).__name__} does not support live "
            f"config updates (missing attributes: {missing})"
        )

    if not isinstance(values, dict):
        raise TypeError(f"values must be a dict, got {type(values).__name__}")
    allowed = {"max_num_running_reqs", "max_num_scheduled_tokens", "scheduling_policy"}
    if unknown := sorted(set(values) - allowed):
        raise ValueError(f"Unsupported live config keys: {unknown}")

    sched_cfg = vllm_config.scheduler_config
    new_running: int | None = None
    if "max_num_running_reqs" in values:
        new_running = _validate_bounded_int(
            "max_num_running_reqs", values["max_num_running_reqs"], boot_max_seqs
        )
        if new_running < len(scheduler.running):
            raise ValueError(
                f"max_num_running_reqs ({new_running}) cannot be below current "
                f"running requests ({len(scheduler.running)})"
            )

    new_tokens: int | None = None
    if "max_num_scheduled_tokens" in values:
        new_tokens = _validate_bounded_int(
            "max_num_scheduled_tokens",
            values["max_num_scheduled_tokens"],
            boot_max_batched_tokens,
        )
        max_model_len = vllm_config.model_config.max_model_len
        if not sched_cfg.enable_chunked_prefill and new_tokens < max_model_len:
            raise ValueError(
                f"max_num_scheduled_tokens ({new_tokens}) cannot be smaller than "
                f"max_model_len ({max_model_len}) when chunked prefill is disabled"
            )

    new_policy: SchedulingPolicy | None = None
    if "scheduling_policy" in values:
        policy_val = values["scheduling_policy"]
        if not isinstance(policy_val, str):
            raise ValueError(
                f"scheduling_policy must be a str, got {type(policy_val).__name__}"
            )
        new_policy = SchedulingPolicy(policy_val)

    if new_running is not None:
        sched_cfg.max_num_seqs = new_running
        scheduler.max_num_running_reqs = new_running
        active_cap = sched_cfg.max_num_active_seqs
        scheduler.max_num_active_reqs = (
            new_running if active_cap is None else min(active_cap, new_running)
        )
    if new_tokens is not None:
        scheduler.max_num_scheduled_tokens = new_tokens
        sched_cfg.max_num_scheduled_tokens = new_tokens
    if new_policy is not None:
        sched_cfg.policy = new_policy.value
        if new_policy != scheduler.policy:
            scheduler.policy = new_policy
            tally = scheduler.queued_workload_tally
            scheduler.waiting = _rebuild_request_queue(
                scheduler.waiting, new_policy, tally
            )
            scheduler.kv_holding_waiting = _rebuild_request_queue(
                scheduler.kv_holding_waiting, new_policy, tally
            )
            scheduler.async_kv_waiting = _rebuild_request_queue(
                scheduler.async_kv_waiting, new_policy, tally
            )
            scheduler.cache_aware_window = (
                sched_cfg.cache_aware_admission_window
                if new_policy == SchedulingPolicy.FCFS
                and vllm_config.cache_config.enable_prefix_caching
                else 0
            )

    return {
        "max_num_running_reqs": scheduler.max_num_running_reqs,
        "max_num_scheduled_tokens": scheduler.max_num_scheduled_tokens,
        "scheduling_policy": scheduler.policy.value,
    }
