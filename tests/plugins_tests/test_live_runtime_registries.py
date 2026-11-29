# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for VLLM_ENABLE_LIVE_RUNTIME gate and live_runtime plugin registries."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import OPTConfig

import vllm.envs as envs
import vllm.plugins as plugins_mod
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.plugins.live_runtime import (
    clear_live_runtime_registry,
    get_quiesce_hooks,
    get_resume_hooks,
    get_step_gap_hooks,
    get_worker_rpcs,
    iter_step_gap_hooks,
    register_quiesce_hook,
    register_resume_hook,
    register_step_gap_hook,
    register_worker_rpc,
    unregister_quiesce_hook,
    unregister_resume_hook,
    unregister_step_gap_hook,
    unregister_worker_rpc,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase, WorkerWrapperBase

pytestmark = pytest.mark.cpu_test


class _LiveRuntimeDummyWorker(WorkerBase):
    """Minimal real WorkerBase subclass compatible with CPU and GPU/ROCm."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.sleeping = False

    def init_device(self) -> None:
        self.device = torch.device("cpu")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        return None

    def get_kv_cache_layer_configs(self) -> dict[str, Any]:
        return {
            "layer.0": FullAttentionManager.layer_config(
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.bfloat16,
                )
            )
        }

    def determine_available_memory(self) -> int:
        return 64 * 1024 * 1024

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        return None

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def execute_model(self, scheduler_output: Any) -> ModelRunnerOutput | None:
        if scheduler_output.total_num_scheduled_tokens > 0:
            self._last_req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            return None
        self._last_req_ids = []
        return ModelRunnerOutput(req_ids=[], sampled_token_ids=[])

    def sample_tokens(self, grammar_output: Any) -> ModelRunnerOutput:
        req_ids = getattr(self, "_last_req_ids", [])
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[1] for _ in req_ids],
        )

    def sleep(self, level: int = 1) -> None:
        self.sleeping = True

    def wake_up(self, tags: list[str] | None = None) -> None:
        self.sleeping = False


def _build_vllm_config(tmp_path: Path) -> VllmConfig:
    model_dir = tmp_path / "opt_model"
    model_dir.mkdir(exist_ok=True)
    if not (model_dir / "config.json").exists():
        OPTConfig(
            architectures=["OPTForCausalLM"],
            vocab_size=128,
            hidden_size=128,
            ffn_dim=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=256,
        ).save_pretrained(model_dir)
    model_config = ModelConfig(
        model=str(model_dir),
        dtype="bfloat16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=128,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=128,
        enable_chunked_prefill=True,
        policy="fcfs",
        async_scheduling=False,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=False,
    )
    worker_cls = (
        f"{_LiveRuntimeDummyWorker.__module__}.{_LiveRuntimeDummyWorker.__qualname__}"
    )
    return VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=CacheConfig(block_size=16),
        parallel_config=ParallelConfig(worker_cls=worker_cls),
        device_config=DeviceConfig(device="cpu"),
    )


def _sample_general_plugin() -> None:
    register_worker_rpc("plugin_echo", lambda worker, val: (worker.rank, val))


@pytest.fixture(autouse=True)
def _clean_live_runtime_state():
    clear_live_runtime_registry()
    plugins_mod.plugins_loaded = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()
    yield
    clear_live_runtime_registry()
    plugins_mod.plugins_loaded = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


def test_registry_register_unregister_and_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        register_worker_rpc("", lambda w: None)
    with pytest.raises(TypeError, match="callable"):
        register_step_gap_hook("bad", "not_callable")  # type: ignore[arg-type]

    fn_rpc = lambda w: w  # noqa: E731
    fn_gap = lambda ec, p: p  # noqa: E731
    fn_q = lambda ec, lvl: None  # noqa: E731
    fn_r = lambda ec, tags: None  # noqa: E731

    register_worker_rpc("rpc_a", fn_rpc)
    register_step_gap_hook("gap_a", fn_gap)
    register_quiesce_hook("q_a", fn_q)
    register_resume_hook("r_a", fn_r)

    assert get_worker_rpcs() == {"rpc_a": fn_rpc}
    assert get_step_gap_hooks() == {"gap_a": fn_gap}
    assert iter_step_gap_hooks() == (fn_gap,)
    assert get_quiesce_hooks() == {"q_a": fn_q}
    assert get_resume_hooks() == {"r_a": fn_r}

    assert unregister_worker_rpc("rpc_a") is True
    assert unregister_worker_rpc("rpc_a") is False
    assert unregister_step_gap_hook("gap_a") is True
    assert iter_step_gap_hooks() == ()
    assert unregister_quiesce_hook("q_a") is True
    assert unregister_resume_hook("r_a") is True


def test_disabled_by_default_gating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("VLLM_ENABLE_LIVE_RUNTIME", raising=False)
    assert envs.VLLM_ENABLE_LIVE_RUNTIME is False

    vllm_config = _build_vllm_config(tmp_path)
    register_worker_rpc("live_echo", lambda worker, val: val)
    events: list[str] = []
    register_quiesce_hook("q", lambda ec, lvl: events.append("sleep"))
    register_resume_hook("r", lambda ec, tags: events.append("wake"))

    wrapper = WorkerWrapperBase(rpc_rank=0)
    wrapper.init_worker(
        [
            {
                "vllm_config": vllm_config,
                "local_rank": 0,
                "rank": 0,
                "distributed_init_method": "env://",
            }
        ]
    )
    assert not hasattr(wrapper.worker, "live_echo")

    client = InprocClient(vllm_config, UniProcExecutor, collect_stats=False)
    try:
        client.engine_core.sleep(level=0)
        assert client.engine_core.wake_up(tags=["scheduling"]) is True
        assert events == []
    finally:
        client.shutdown()


def test_general_plugin_entrypoint_and_collective_rpc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "sample_live_plugin")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    ep_value = (
        f"{_sample_general_plugin.__module__}:{_sample_general_plugin.__qualname__}"
    )
    ep = importlib.metadata.EntryPoint(
        name="sample_live_plugin",
        value=ep_value,
        group="vllm.general_plugins",
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group=None: (ep,) if group == "vllm.general_plugins" else (),
    )

    client = InprocClient(
        _build_vllm_config(tmp_path), UniProcExecutor, collect_stats=False
    )
    try:
        assert client.collective_rpc("plugin_echo", args=("hello",)) == [(0, "hello")]
    finally:
        client.shutdown()


@pytest.mark.parametrize(
    ("rpc_name", "match"),
    [
        ("init_device", "conflicts with live runtime worker RPC"),
        ("init_worker", "conflicts with live runtime worker RPC"),
        ("__dunder__", "Invalid live runtime worker RPC name"),
    ],
)
def test_worker_rpc_collision_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rpc_name: str, match: str
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    register_worker_rpc(rpc_name, lambda worker: None)
    wrapper = WorkerWrapperBase(rpc_rank=0)
    with pytest.raises(ValueError, match=match):
        wrapper.init_worker(
            [
                {
                    "vllm_config": _build_vllm_config(tmp_path),
                    "local_rank": 0,
                    "rank": 0,
                    "distributed_init_method": "env://",
                }
            ]
        )


def test_quiesce_and_resume_hooks_preserve_wake_up_tags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    client = InprocClient(
        _build_vllm_config(tmp_path), UniProcExecutor, collect_stats=False
    )
    try:
        core = client.engine_core
        events: list[tuple[str, Any]] = []
        register_quiesce_hook("q", lambda ec, lvl: events.append(("sleep", lvl)))
        register_resume_hook("r", lambda ec, tags: events.append(("wake", tags)))
        core.sleep(level=0)
        assert core.wake_up(tags=["scheduling"]) is True
        assert events == [("sleep", 0), ("wake", ["scheduling"])]
    finally:
        client.shutdown()
