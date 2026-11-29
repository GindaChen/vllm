# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for boot-capped apply_live_config on SchedulerConfig."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import OPTConfig

import vllm.envs as envs
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

pytestmark = pytest.mark.cpu_test


class _ConfigDummyWorker(WorkerBase):
    """Minimal real WorkerBase subclass compatible with CPU and GPU/ROCm."""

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


def _build_vllm_config(
    tmp_path: Path,
    *,
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 128,
    max_model_len: int = 128,
    enable_chunked_prefill: bool = True,
    scheduling_policy: str = "fcfs",
    async_scheduling: bool = False,
) -> VllmConfig:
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
            max_position_embeddings=max(256, max_model_len),
        ).save_pretrained(model_dir)
    model_config = ModelConfig(
        model=str(model_dir),
        dtype="bfloat16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_model_len,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_chunked_prefill=enable_chunked_prefill,
        policy=scheduling_policy,
        async_scheduling=async_scheduling,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=False,
    )
    worker_cls = f"{_ConfigDummyWorker.__module__}.{_ConfigDummyWorker.__qualname__}"
    return VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=CacheConfig(block_size=16),
        parallel_config=ParallelConfig(worker_cls=worker_cls),
        device_config=DeviceConfig(device="cpu"),
    )


def _make_request(
    req_id: str,
    *,
    priority: int = 0,
    arrival_time: float = 0.0,
    max_tokens: int = 4,
) -> Request:
    from vllm.utils.hashing import get_hash_fn_by_name

    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)
    block_hasher = get_request_block_hasher(16, hash_fn)
    return Request(
        request_id=req_id,
        prompt_token_ids=[1, 2, 3, 4],
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
        arrival_time=arrival_time,
        priority=priority,
        block_hasher=block_hasher,
    )


@pytest.fixture(autouse=True)
def _clean_envs_cache():
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()
    yield
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


def test_apply_live_config_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("VLLM_ENABLE_LIVE_RUNTIME", raising=False)
    client = InprocClient(
        _build_vllm_config(tmp_path), UniProcExecutor, collect_stats=False
    )
    try:
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
            client.apply_live_config({"max_num_running_reqs": 2})
    finally:
        client.shutdown()


def test_apply_live_config_bounds_drain_safety_and_policy_migration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    vllm_config = _build_vllm_config(
        tmp_path,
        max_num_seqs=8,
        max_num_batched_tokens=128,
        max_model_len=128,
        enable_chunked_prefill=False,
        scheduling_policy="fcfs",
    )
    client = InprocClient(vllm_config, UniProcExecutor, collect_stats=False)
    try:
        core = client.engine_core
        with pytest.raises(ValueError, match="Unsupported live config keys"):
            client.apply_live_config({"unknown_key": 1})
        with pytest.raises(ValueError, match="must be an int"):
            client.apply_live_config({"max_num_running_reqs": True})
        with pytest.raises(ValueError, match="\\[1, 8\\]"):
            client.apply_live_config({"max_num_running_reqs": 9})
        with pytest.raises(ValueError, match="chunked prefill"):
            client.apply_live_config(
                {"max_num_running_reqs": 4, "max_num_scheduled_tokens": 64}
            )
        # Failed multi-key update must remain atomic (no partial mutation).
        assert core.scheduler.max_num_running_reqs == 8

        core.scheduler.running.extend([_make_request("r1"), _make_request("r2")])
        with pytest.raises(ValueError, match="current running requests"):
            client.apply_live_config({"max_num_running_reqs": 1})
        core.scheduler.running.clear()

        # Refuses updates while scheduler is paused.
        core.pause_scheduler(mode="abort", clear_cache=False)
        with pytest.raises(RuntimeError, match="paused"):
            client.apply_live_config({"max_num_running_reqs": 4})
        core.resume_scheduler()

        # Migrate FCFS -> priority, then back to FCFS preserving arrival_time order.
        req_late_high = _make_request("late-high", priority=1, arrival_time=2.0)
        req_early_low = _make_request("early-low", priority=10, arrival_time=1.0)
        core.scheduler.waiting.add_request(req_early_low)
        core.scheduler.waiting.add_request(req_late_high)

        updated = client.apply_live_config(
            {
                "max_num_running_reqs": 4,
                "max_num_scheduled_tokens": 128,
                "scheduling_policy": "priority",
            }
        )
        assert updated == {
            "max_num_running_reqs": 4,
            "max_num_scheduled_tokens": 128,
            "scheduling_policy": "priority",
        }
        assert vllm_config.scheduler_config.max_num_seqs == 4
        assert [r.request_id for r in core.scheduler.waiting] == [
            "late-high",
            "early-low",
        ]

        client.apply_live_config({"scheduling_policy": "fcfs"})
        assert core.scheduler.policy == SchedulingPolicy.FCFS
        assert [r.request_id for r in core.scheduler.waiting] == [
            "early-low",
            "late-high",
        ]
    finally:
        client.shutdown()


def test_apply_live_config_async_scheduling_drains_idle_and_rejects_active(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    if current_platform.is_cpu():
        orig_check = current_platform.check_and_update_config

        def _keep_async_scheduling(vllm_config: VllmConfig) -> None:
            orig_check(vllm_config)
            vllm_config.scheduler_config.async_scheduling = True

        monkeypatch.setattr(
            current_platform, "check_and_update_config", _keep_async_scheduling
        )

    vllm_config = _build_vllm_config(tmp_path, async_scheduling=True)
    client = InprocClient(vllm_config, UniProcExecutor, collect_stats=False)
    try:
        core = client.engine_core
        assert core.batch_queue is not None

        core.add_request(_make_request("async-req-1", max_tokens=1))
        core.step_fn()
        assert core.scheduler.has_unfinished_requests()
        assert len(core.batch_queue) == 1

        # Active request + non-empty batch_queue refuses updates.
        with pytest.raises(RuntimeError, match="pipeline batches are in flight"):
            client.apply_live_config({"max_num_running_reqs": 4})

        # Step until no unfinished requests remain; trailing lookahead batch is
        # still in batch_queue even with un-flushed finished_req_ids.
        while core.scheduler.has_unfinished_requests():
            core.step_fn()
        assert not core.scheduler.has_unfinished_requests()
        assert len(core.batch_queue) == 1
        core.scheduler.finished_req_ids.add("pending-finish-flush")
        assert core.scheduler.has_requests()

        # Idle engine drains the trailing batch and succeeds.
        assert (
            client.apply_live_config({"max_num_running_reqs": 4})[
                "max_num_running_reqs"
            ]
            == 4
        )
        assert len(core.batch_queue) == 0
    finally:
        client.shutdown()
