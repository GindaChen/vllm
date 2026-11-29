# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for step-gap hook execution and deterministic reset_runtime_state."""

from __future__ import annotations

import random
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
from vllm.plugins.live_runtime import (
    clear_live_runtime_registry,
    register_step_gap_hook,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase, WorkerWrapperBase

pytestmark = pytest.mark.cpu_test


class _LifecycleDummyWorker(WorkerBase):
    """Minimal real WorkerBase subclass compatible with CPU and GPU/ROCm."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mm_reset_count = 0
        self.encoder_reset_count = 0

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

    def reset_mm_cache(self) -> None:
        self.mm_reset_count += 1

    def reset_encoder_cache(self) -> None:
        self.encoder_reset_count += 1


def _build_vllm_config(
    tmp_path: Path,
    *,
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
        async_scheduling=async_scheduling,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=False,
    )
    worker_cls = (
        f"{_LifecycleDummyWorker.__module__}.{_LifecycleDummyWorker.__qualname__}"
    )
    return VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=CacheConfig(block_size=16),
        parallel_config=ParallelConfig(worker_cls=worker_cls),
        device_config=DeviceConfig(device="cpu"),
    )


def _make_request(req_id: str, *, max_tokens: int = 1) -> Request:
    from vllm.utils.hashing import get_hash_fn_by_name

    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)
    block_hasher = get_request_block_hasher(16, hash_fn)
    return Request(
        request_id=req_id,
        prompt_token_ids=[1, 2, 3, 4],
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
        arrival_time=0.0,
        priority=0,
        block_hasher=block_hasher,
    )


@pytest.fixture(autouse=True)
def _clean_live_runtime_state():
    clear_live_runtime_registry()
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()
    yield
    clear_live_runtime_registry()
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


def test_lifecycle_seams_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("VLLM_ENABLE_LIVE_RUNTIME", raising=False)
    vllm_config = _build_vllm_config(tmp_path)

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
    with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
        wrapper.reset_runtime_state()

    client = InprocClient(vllm_config, UniProcExecutor, collect_stats=False)
    try:
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
            client.run_in_step_gap("missing")
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
            client.reset_runtime_state()
    finally:
        client.shutdown()


def test_step_gap_hook_execution_and_msgpack_roundtrip(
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
        register_step_gap_hook("echo_payload", lambda ec, payload: ("ok", payload))

        assert client.run_in_step_gap("echo_payload", {"k": 1}) == ("ok", {"k": 1})
        with pytest.raises(KeyError, match="Unknown live runtime step-gap hook"):
            client.run_in_step_gap("does_not_exist")
        with pytest.raises(TypeError, match="hook_name must be a str"):
            client.run_in_step_gap(123)  # type: ignore[arg-type]

        # Verify ZMQ UTILITY msgpack encoding + _convert_msgspec_args compatibility.
        encoded = MsgpackEncoder().encode(("echo_payload", {"step": 7}))
        decoded_args = MsgpackDecoder().decode(encoded)
        converted = EngineCoreProc._convert_msgspec_args(
            core.run_in_step_gap, decoded_args
        )
        assert core.run_in_step_gap(*converted) == ("ok", {"step": 7})
    finally:
        client.shutdown()


def test_reset_runtime_state_resets_once_and_reseeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    client = InprocClient(
        _build_vllm_config(tmp_path), UniProcExecutor, collect_stats=False
    )
    try:
        worker = client.engine_core.model_executor.driver_worker.worker
        random.seed(999)
        _ = random.random()

        client.reset_runtime_state(seed=123)
        sample_a = (random.random(), float(torch.rand(1).item()))
        assert worker.mm_reset_count == 1
        assert worker.encoder_reset_count == 1

        client.reset_runtime_state(seed=123)
        sample_b = (random.random(), float(torch.rand(1).item()))
        assert sample_a == sample_b
        assert worker.mm_reset_count == 2
        assert worker.encoder_reset_count == 2
    finally:
        client.shutdown()


def test_async_scheduling_drains_idle_batch_queue_and_rejects_active(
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

        # Active request + non-empty batch_queue refuses reset.
        with pytest.raises(RuntimeError, match="pipeline batches are in flight"):
            client.reset_runtime_state(seed=7)

        # Step until no unfinished requests remain; trailing lookahead batch is
        # still in batch_queue even with un-flushed finished_req_ids.
        while core.scheduler.has_unfinished_requests():
            core.step_fn()
        assert not core.scheduler.has_unfinished_requests()
        assert len(core.batch_queue) == 1
        core.scheduler.finished_req_ids.add("pending-finish-flush")
        assert core.scheduler.has_requests()

        # Idle engine drains the trailing batch and succeeds.
        assert client.reset_runtime_state(seed=7) is True
        assert len(core.batch_queue) == 0

        # Non-draining queue guard still refuses cleanly if progress stalls.
        core.batch_queue.append("stuck")  # type: ignore[arg-type]
        monkeypatch.setattr(core, "step_fn", lambda: (None, False))
        with pytest.raises(RuntimeError, match="pipeline batches are in flight"):
            client.reset_runtime_state(seed=7)
        core.batch_queue.clear()
    finally:
        client.shutdown()
