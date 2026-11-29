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
