# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for opt-in live-runtime plugin seams."""

from __future__ import annotations

import importlib.metadata
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import OPTConfig

import vllm.compilation.cuda_graph as cuda_graph_mod
import vllm.envs as envs
import vllm.plugins as plugins_mod
from vllm.config import (
    CacheConfig,
    CUDAGraphMode,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.platforms import current_platform
from vllm.plugins.live_runtime import (
    clear_live_runtime_registry,
    register_quiesce_hook,
    register_resume_hook,
    register_step_gap_hook,
    register_worker_rpc,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.network_utils import get_open_port
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.worker.gpu import cudagraph_utils as cudagraph_utils_mod
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import sync_cudagraph_and_dp_padding
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase, WorkerWrapperBase

pytestmark = pytest.mark.cpu_test


class _LiveRuntimeDummyWorker(WorkerBase):
    """Minimal real WorkerBase subclass compatible with CPU and GPU/ROCm."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mm_reset_count = 0
        self.encoder_reset_count = 0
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

    def reset_mm_cache(self) -> None:
        self.mm_reset_count += 1

    def reset_encoder_cache(self) -> None:
        self.encoder_reset_count += 1

    def sleep(self, level: int = 1) -> None:
        self.sleeping = True

    def wake_up(self, tags: list[str] | None = None) -> None:
        self.sleeping = False


class _FakeCudaGraphDriver:
    """Stand-in for the external CUDA graph driver API on CPU hosts."""

    created: list[_FakeCudaGraphDriver] = []
    reject_keep_graph: bool = False

    def __init__(self, keep_graph: bool = False) -> None:
        if keep_graph and self.reject_keep_graph:
            raise RuntimeError("keep_graph unsupported on this runtime")
        self.keep_graph = keep_graph
        self.instantiated = False
        self.replay_count = 0
        self.created.append(self)

    def instantiate(self) -> None:
        self.instantiated = True

    def replay(self) -> None:
        self.replay_count += 1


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


def _sample_general_plugin() -> None:
    register_worker_rpc("plugin_echo", lambda worker, val: (worker.rank, val))
    register_step_gap_hook("plugin_gap", lambda core, payload: {"got": payload})


@pytest.fixture(autouse=True)
def _clean_live_runtime_state():
    clear_live_runtime_registry()
    plugins_mod.plugins_loaded = False
    _FakeCudaGraphDriver.created.clear()
    _FakeCudaGraphDriver.reject_keep_graph = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()
    yield
    clear_live_runtime_registry()
    plugins_mod.plugins_loaded = False
    _FakeCudaGraphDriver.created.clear()
    _FakeCudaGraphDriver.reject_keep_graph = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


def test_disabled_by_default_gating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("VLLM_ENABLE_LIVE_RUNTIME", raising=False)
    assert envs.VLLM_ENABLE_LIVE_RUNTIME is False

    vllm_config = _build_vllm_config(tmp_path)
    register_worker_rpc("live_echo", lambda worker, val: val)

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
    with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
        wrapper.reset_runtime_state()

    client = InprocClient(vllm_config, UniProcExecutor, collect_stats=False)
    try:
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
            client.apply_live_config({"max_num_running_reqs": 2})
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
            client.run_in_step_gap("missing")
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_LIVE_RUNTIME"):
            client.reset_runtime_state()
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
        assert client.run_in_step_gap("plugin_gap", {"k": 1}) == {"got": {"k": 1}}
    finally:
        client.shutdown()


def test_worker_rpc_collision_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    register_worker_rpc("init_device", lambda worker: None)
    wrapper = WorkerWrapperBase(rpc_rank=0)
    with pytest.raises(ValueError, match="conflicts with live runtime worker RPC"):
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
        with pytest.raises(ValueError, match="\\[1, 8\\]"):
            client.apply_live_config({"max_num_running_reqs": 9})
        with pytest.raises(ValueError, match="chunked prefill"):
            client.apply_live_config(
                {"max_num_running_reqs": 4, "max_num_scheduled_tokens": 64}
            )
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


def test_step_gap_msgpack_roundtrip_and_wake_up_tags(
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

        # Verify ZMQ UTILITY msgpack encoding + _convert_msgspec_args compatibility.
        encoded = MsgpackEncoder().encode(("echo_payload", {"step": 7}))
        decoded_args = MsgpackDecoder().decode(encoded)
        converted = EngineCoreProc._convert_msgspec_args(
            core.run_in_step_gap, decoded_args
        )
        assert core.run_in_step_gap(*converted) == ("ok", {"step": 7})

        events: list[tuple[str, Any]] = []
        register_quiesce_hook("q", lambda ec, lvl: events.append(("sleep", lvl)))
        register_resume_hook("r", lambda ec, tags: events.append(("wake", tags)))
        core.sleep(level=0)
        assert core.wake_up(tags=["scheduling"]) is True
        assert events == [("sleep", 0), ("wake", ["scheduling"])]
    finally:
        client.shutdown()


def test_cudagraph_wrapper_keep_graph_instantiate_and_selective_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    @contextmanager
    def fake_graph_ctx(graph, pool=None, stream=None):
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeCudaGraphDriver)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)
    monkeypatch.setattr(
        current_platform, "get_global_graph_pool", lambda: (0, 1), raising=False
    )
    monkeypatch.setattr(cuda_graph_mod, "current_stream", lambda: None)

    vllm_config = _build_vllm_config(tmp_path)
    hook_calls: list[BatchDescriptor] = []
    wrapper = cuda_graph_mod.CUDAGraphWrapper(
        runnable=lambda x: 42,
        vllm_config=vllm_config,
        runtime_mode=CUDAGraphMode.FULL,
        cudagraph_options=cuda_graph_mod.CUDAGraphOptions(
            keep_graph=True,
            pre_replay_hook=lambda desc, _entry: hook_calls.append(desc),
        ),
    )

    desc_a = BatchDescriptor(num_tokens=4)
    desc_b = BatchDescriptor(num_tokens=8)
    x = torch.tensor([1.0])

    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_a,
    ):
        assert wrapper(x) == 42
    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_b,
    ):
        wrapper(x)

    assert len(_FakeCudaGraphDriver.created) == 2
    assert all(g.instantiated for g in _FakeCudaGraphDriver.created)
    assert set(wrapper.captured_descriptors()) == {desc_a, desc_b}

    # Replay desc_b invokes pre_replay_hook; clearing it skips hook cleanly.
    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_b,
    ):
        wrapper(x)
        wrapper.pre_replay_hook = None
        wrapper(x)
    assert hook_calls == [desc_b]
    assert _FakeCudaGraphDriver.created[1].replay_count == 2

    # Selective reset drops only desc_a, leaving desc_b intact, and recaptures desc_a.
    assert wrapper.reset_graph(desc_a) is True
    assert wrapper.captured_descriptors() == (desc_b,)
    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_a,
    ):
        wrapper(x)
    assert len(_FakeCudaGraphDriver.created) == 3

    # Fallback when keep_graph=True is rejected by runtime.
    _FakeCudaGraphDriver.reject_keep_graph = True
    fallback_graph, used_keep = cuda_graph_mod.create_cudagraph(True)
    assert used_keep is False
    assert fallback_graph.keep_graph is False


def test_mrv2_cudagraph_manager_selective_reset_recapture_and_dp_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    @contextmanager
    def fake_graph_capture(_device, _stream=None):
        class _Ctx:
            stream = None

        yield _Ctx()

    @contextmanager
    def fake_graph_ctx(graph, pool=None, stream=None):
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeCudaGraphDriver)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)
    monkeypatch.setattr(cudagraph_utils_mod, "graph_capture", fake_graph_capture)
    monkeypatch.setattr(
        current_platform, "get_global_graph_pool", lambda: (0, 1), raising=False
    )

    vllm_config = _build_vllm_config(tmp_path)
    vllm_config.compilation_config.max_cudagraph_capture_size = 4

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
    try:
        manager = CudaGraphManager(
            vllm_config,
            torch.device("cpu"),
            CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens={1: 4},
            decode_request_sizes=[1, 2],
        )
        assert manager.keep_graph is True

        capture_calls: list[BatchExecutionDescriptor] = []

        def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
            if not warmup:
                capture_calls.append(desc)
            return lambda _mode: None

        manager.capture(create_forward_fn)
        assert len(_FakeCudaGraphDriver.created) == 2
        assert all(g.instantiated for g in _FakeCudaGraphDriver.created)

        desc_1 = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
        )
        desc_2 = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2, uniform_token_count=1
        )
        assert manager.dispatch(1, 1, 1, 0) == desc_1

        # Pre-replay hook fires in run_fullgraph.
        replayed: list[BatchExecutionDescriptor] = []
        manager.pre_replay_hook = lambda desc, _g: replayed.append(desc)
        manager.run_fullgraph(desc_1)
        assert replayed == [desc_1]

        # Selective reset drops desc_1; dispatch promotes desc_2 while desc_1 is absent.
        assert manager.reset_graph(desc_1) is True
        assert manager.captured_descriptors() == (desc_2,)
        assert manager.dispatch(1, 1, 1, 0) == desc_2

        # Recapturing only desc_1 succeeds without releasing desc_2.
        capture_calls.clear()
        manager.capture(create_forward_fn, descriptors=[desc_1])
        assert capture_calls == [desc_1]
        assert manager.dispatch(1, 1, 1, 0) == desc_1

        # Drop both -> dispatch falls back to NONE, and DP sync marks eager=True.
        assert manager.reset_graph(desc_1) is True
        assert manager.reset_graph(desc_2) is True
        eager_desc = manager.dispatch(1, 1, 1, 0)
        assert eager_desc.cg_mode == CUDAGraphMode.NONE

        class _FakeDPGroup:
            dead_dp_ranks: set[int] = set()

            def cpu_all_reduce_(self, tensor: torch.Tensor) -> None:
                return None

        monkeypatch.setattr(
            "vllm.v1.worker.gpu.dp_utils.get_dp_group", lambda: _FakeDPGroup()
        )
        monkeypatch.setattr(
            "vllm.v1.worker.gpu.dp_utils.should_skip_dp_coordination", lambda: True
        )
        piecewise_vote = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=1, num_reqs=1
        )
        synced_desc, sync_state = sync_cudagraph_and_dp_padding(
            manager,
            piecewise_vote,
            num_tokens=1,
            num_reqs=1,
            uniform_token_count=1,
            dp_size=2,
            dp_rank=0,
        )
        assert synced_desc.cg_mode == CUDAGraphMode.NONE
        assert sync_state is not None and sync_state.eager is True
    finally:
        cleanup_dist_env_and_memory()


def test_async_scheduling_drains_idle_batch_queue_and_rejects_active(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from vllm.platforms import current_platform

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

        # Schedule a 1-token request and step until it finishes with a trailing
        # lookahead batch still queued in core.batch_queue.
        core.add_request(_make_request("async-req-1", max_tokens=1))
        core.step_fn()
        assert core.scheduler.has_unfinished_requests()
        assert len(core.batch_queue) == 1

        # Active request + non-empty batch_queue refuses updates.
        with pytest.raises(RuntimeError, match="pipeline batches are in flight"):
            client.apply_live_config({"max_num_running_reqs": 4})
        with pytest.raises(RuntimeError, match="pipeline batches are in flight"):
            client.reset_runtime_state(seed=7)

        # Step until no unfinished requests remain; trailing lookahead batch is
        # still in batch_queue. Even when has_requests() is True due to
        # un-flushed finished_req_ids, has_unfinished_requests() is False so
        # updates drain the trailing batch cleanly.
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

        # Non-draining queue guard still refuses cleanly if progress stalls.
        core.batch_queue.append("stuck")  # type: ignore[arg-type]
        monkeypatch.setattr(core, "step_fn", lambda: (None, False))
        with pytest.raises(RuntimeError, match="pipeline batches are in flight"):
            client.reset_runtime_state(seed=7)
        core.batch_queue.clear()

        assert client.reset_runtime_state(seed=7) is True
    finally:
        client.shutdown()
