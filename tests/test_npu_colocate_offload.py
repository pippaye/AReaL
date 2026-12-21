# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for NPU native FSDP CPU offload and colocated XCCL weight sync."""

from __future__ import annotations

import os
import sys
import tempfile
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from areal.api.alloc_mode import ModelAllocation
from areal.api.io_struct import ParamSpec, WeightUpdateMeta
from areal.utils.colocate_shm import (
    ColocateShmReader,
    ColocateShmWriter,
    align_offset,
    assign_local_shm_device_ids,
    get_physical_device_id,
    plan_balanced_param_owners,
    plan_packed_chunks,
)
from areal.utils.network import find_free_ports
from areal.utils.offload import should_enable_tms_offload


def test_should_enable_tms_offload_disables_tms_on_npu():
    cfg = SimpleNamespace(
        enable_offload=True,
        actor=SimpleNamespace(backend="fsdp:d8c4", weight_update_mode="xccl"),
    )
    with patch("areal.infra.platforms.current_platform") as mock_platform:
        mock_platform.device_type = "npu"
        assert should_enable_tms_offload(cfg) is False

        mock_platform.device_type = "cuda"
        assert should_enable_tms_offload(cfg) is True

    cfg_off = SimpleNamespace(
        enable_offload=False,
        actor=SimpleNamespace(backend="fsdp:d8c4", weight_update_mode="xccl"),
    )
    assert should_enable_tms_offload(cfg_off) is False


def test_get_physical_device_id_single_and_tp_visible_devices(monkeypatch):
    mock_platform = SimpleNamespace(device_control_env_var="ASCEND_RT_VISIBLE_DEVICES")
    monkeypatch.setattr("areal.utils.colocate_shm.current_platform", mock_platform)

    # Actor worker with single visible device
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "5")
    assert get_physical_device_id(0) == "5"

    # vLLM TP4 worker with 4 visible devices; TP rank 1 -> physical NPU 5
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
    assert get_physical_device_id(0) == "4"
    assert get_physical_device_id(1) == "5"
    assert get_physical_device_id(3) == "7"


def test_plan_balanced_param_owners_separates_giant_tensors():
    # Simulate embed_tokens (2.5GB) + lm_head (2.5GB) + 16 smaller layers (200MB each)
    sizes = [2500, 2500] + [200] * 16
    owners = plan_balanced_param_owners(sizes, world_size=4)
    assert len(owners) == len(sizes)
    assert owners[0] != owners[1]
    loads = [0] * 4
    for sz, r in zip(sizes, owners):
        loads[r] += sz
    assert max(loads) - min(loads) <= 900


def test_colocate_shm_roundtrip_mixed_dtypes_and_oversized_chunk(tmp_path: Path):
    sync_dir = str(tmp_path / "sync_roundtrip")
    tensors = {
        "embed.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        "norm.weight": torch.randn(16, dtype=torch.float32),
        "proj.weight": torch.randn(8, 8, dtype=torch.float16),
        "scale": torch.tensor(3.5, dtype=torch.float32),  # 0-d scalar
        "mask": torch.randint(-128, 127, (17,), dtype=torch.int8),
        "empty": torch.empty((0, 4), dtype=torch.bfloat16),
    }

    total_bytes = 0
    for t in tensors.values():
        total_bytes = align_offset(total_bytes)
        total_bytes += t.numel() * t.element_size()

    writer = ColocateShmWriter(sync_dir=sync_dir, device_id="3", total_bytes=total_bytes)
    for name, t in tensors.items():
        writer.write(name, t)
    entries = writer.finalize()
    assert len(entries) == len(tensors)
    for e in entries:
        assert e["offset"] % 64 == 0

    reader = ColocateShmReader(sync_dir=sync_dir, device_ids=["3"])
    # Use a tiny bucket limit (256 bytes) so embed.weight (1024B) exercises the
    # oversized single-parameter chunk path while smaller tensors coalesce.
    chunks = plan_packed_chunks(reader.entries, max_chunk_bytes=256)
    assert len(chunks) >= 2
    assert any(c.nbytes > 256 and len(c.entries) == 1 for c in chunks)

    reconstructed: dict[str, torch.Tensor] = {}
    for chunk in chunks:
        if chunk.nbytes == 0:
            for e in chunk.entries:
                reconstructed[e["name"]] = torch.empty(
                    tuple(e["shape"]), dtype=getattr(torch, e["dtype"])
                )
            continue
        buf = reader.get_slice(chunk.file_idx, chunk.start_offset, chunk.end_offset).clone()
        for e in chunk.entries:
            t_dtype = getattr(torch, e["dtype"])
            shape = tuple(e["shape"])
            if e["nbytes"] == 0:
                reconstructed[e["name"]] = torch.empty(shape, dtype=t_dtype)
            else:
                rel = e["offset"] - chunk.start_offset
                reconstructed[e["name"]] = (
                    buf[rel : rel + e["nbytes"]].view(t_dtype).view(shape)
                )

    assert set(reconstructed.keys()) == set(tensors.keys())
    for name, expected in tensors.items():
        got = reconstructed[name]
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert torch.equal(got, expected)

    reader.close(unlink=True)
    assert not os.path.exists(os.path.join(sync_dir, "dev_3.bin"))
    assert not os.path.exists(os.path.join(sync_dir, "dev_3.json"))
    assert not os.path.exists(sync_dir)


def test_assign_local_shm_device_ids_balanced_and_unbalanced(tmp_path: Path):
    sync_dir = str(tmp_path / "sync_assign")
    os.makedirs(sync_dir, exist_ok=True)
    for dev in ("0", "1", "2", "3"):
        (tmp_path / "sync_assign" / f"dev_{dev}.json").write_text("[]", encoding="utf-8")

    # 1:1 balanced: 4 vLLM workers on hostA matching devs 0..3
    locs_balanced = [("hostA", "0"), ("hostA", "1"), ("hostA", "2"), ("hostA", "3")]
    for rank, dev in enumerate(("0", "1", "2", "3")):
        assert assign_local_shm_device_ids(
            sync_dir, rank, "hostA", dev, locs_balanced
        ) == [dev]

    # Unbalanced: only 2 vLLM workers (devs 0, 1) on hostA; devs 2, 3 distributed RR
    locs_unbalanced = [("hostA", "0"), ("hostA", "1")]
    assigned_0 = assign_local_shm_device_ids(sync_dir, 0, "hostA", "0", locs_unbalanced)
    assigned_1 = assign_local_shm_device_ids(sync_dir, 1, "hostA", "1", locs_unbalanced)
    assert sorted(assigned_0 + assigned_1) == ["0", "1", "2", "3"]
    assert set(assigned_0).isdisjoint(set(assigned_1))


def test_weight_update_meta_and_vllm_backend_colocate_requests():
    from areal.engine.vllm_remote import VLLMBackend, _disable_npu_expandable_segments

    gen_alloc = ModelAllocation.from_str("vllm:d8p1t4", name="rollout")
    meta = WeightUpdateMeta.from_fsdp_xccl(
        gen_allocation=gen_alloc,
        weight_chunked_mem_mb=512,
        colocate_mode=True,
        path="/dev/shm/areal_wu_test",
    )
    v1 = meta.with_version(1)
    v2 = meta.with_version(2)
    assert v1.colocate_mode is True
    assert v1.path is not None and v1.path.startswith("/dev/shm/areal_wu_test_v1_")
    assert v2.path is not None and v2.path != v1.path
    v1_s1 = v1.with_colocate_stage(1)
    assert v1_s1.colocate_stage == 1
    assert v1_s1.path == v1.path

    backend = VLLMBackend()
    v1_s1.nccl_master_address = "10.0.0.1"
    v1_s1.nccl_master_port = 29500
    v1_s1.nccl_group_name = "colocate_wu_v1"

    # Colocate init group: inference-only world_size=32, rank_offset starts at 0
    init_req0 = backend.build_init_weights_group_request("10.0.0.1:8000", 0, v1_s1)
    init_req3 = backend.build_init_weights_group_request("10.0.0.1:8003", 3, v1_s1)
    assert init_req0.payload["rank_offset"] == 0
    assert init_req0.payload["world_size"] == 32
    assert init_req3.payload["rank_offset"] == 12
    assert init_req3.payload["world_size"] == 32

    # Colocate update request uses /areal_update_weights_colocate
    wu_reqs = backend.build_distributed_weight_update_requests(v1_s1, [])
    assert len(wu_reqs.requests) == 1
    assert wu_reqs.requests[0].endpoint == "/areal_update_weights_colocate"
    assert wu_reqs.requests[0].payload["sync_dir"] == v1_s1.path
    assert wu_reqs.requests[0].payload["bucket_bytes"] == 512 * 1024 * 1024
    assert wu_reqs.requests[0].payload["destroy_group"] is True

    # Disaggregated mode stays completely unchanged
    disagg_meta = WeightUpdateMeta.from_fsdp_xccl(gen_allocation=gen_alloc)
    disagg_meta.nccl_master_address = "10.0.0.1"
    disagg_meta.nccl_master_port = 29501
    disagg_meta.nccl_group_name = "update_weight_group"
    disagg_init = backend.build_init_weights_group_request(
        "10.0.0.1:8000", 0, disagg_meta
    )
    assert disagg_init.payload["rank_offset"] == 1
    assert disagg_init.payload["world_size"] == 33
    disagg_wu = backend.build_distributed_weight_update_requests(
        disagg_meta, [ParamSpec("w", (2, 2), "bfloat16")]
    )
    assert [r.endpoint for r in disagg_wu.requests] == [
        "/areal_set_update_weight_meta",
        "/areal_update_weights_xccl",
    ]

    # NPU expandable_segments helper
    assert _disable_npu_expandable_segments(None) == "expandable_segments:False"
    assert (
        _disable_npu_expandable_segments("expandable_segments:True,max_split_size_mb:128")
        == "max_split_size_mb:128,expandable_segments:False"
    )


def test_native_fsdp_cpu_offload_and_onload_buffer_reuse():
    """Verify native CPU offload/onload helpers preserve values, cache buffers, and are idempotent."""
    from areal.engine.fsdp_engine import FSDPEngine

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
            self.register_buffer("scale_buf", torch.ones(4))

        def forward(self, x):
            return self.fc(x) * self.scale_buf

    model = _ToyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Run one step so AdamW populates exp_avg, exp_avg_sq, and scalar step
    x = torch.randn(2, 8)
    loss = model(x).sum()
    loss.backward()
    optimizer.step()

    expected_w = model.fc.weight.detach().clone()
    expected_m = optimizer.state[model.fc.weight]["exp_avg"].detach().clone()

    # Build a minimal FSDPEngine instance bypassing distributed init
    engine = object.__new__(FSDPEngine)
    engine._initialized = True
    engine.model = model
    engine.optimizer = optimizer
    engine.device = torch.device("cpu")
    engine.rank = 0
    engine.is_offload = False
    engine._cpu_group = None
    engine.logger = MagicMock()
    engine.get_device_stats = MagicMock(return_value=MagicMock())
    engine._native_offloaded_parts = set()
    engine._native_offload_weight_flat = None
    engine._native_offloaded_weight_indices = set()
    engine._native_offload_optim_flat = None
    engine._native_offloaded_optim_keys = set()
    engine._native_offload_chunk_bytes = 256 * 1024 * 1024

    # Offloading CPU tensors should cleanly leave them untouched, track parts,
    # and make offload()/onload() idempotent.
    with (
        patch("areal.engine.fsdp_engine.current_platform") as mock_plat,
        patch("areal.engine.fsdp_engine.dist.barrier") as mock_barrier,
    ):
        mock_plat.device_type = "npu"
        engine._native_offload_parts({"optimizer"})
        assert "optimizer" in engine._native_offloaded_parts
        assert "weights" not in engine._native_offloaded_parts
        assert mock_barrier.call_count == 1

        # Calling again is a no-op
        engine._native_offload_parts({"optimizer"})
        assert mock_barrier.call_count == 1

        # offload() offloads only the remaining weights and sets is_offload=True
        engine.offload()
        assert engine.is_offload is True
        assert engine._native_offloaded_parts == {"optimizer", "weights"}
        assert model.fc.weight.grad is None
        assert mock_barrier.call_count == 2

        # Second offload() is a no-op (idempotent for RLTrainer startup policy)
        engine.offload()
        assert mock_barrier.call_count == 2

        engine.onload()
        assert engine.is_offload is False
        assert engine._native_offloaded_parts == set()
        assert mock_barrier.call_count == 3
        assert torch.equal(model.fc.weight.detach(), expected_w)
        assert torch.equal(optimizer.state[model.fc.weight]["exp_avg"], expected_m)

        # Second onload() is a no-op
        engine.onload()
        assert mock_barrier.call_count == 3

        # Subsequent forward/backward/step continues working cleanly
        loss2 = model(x).sum()
        loss2.backward()
        optimizer.step()
        assert not torch.equal(model.fc.weight.detach(), expected_w)


def test_native_offload_real_non_cpu_device_buffer_reuse():
    """Exercise chunked flat D2H/H2D offload, buffer reuse, oversized & tied weights."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS accelerator unavailable for non-CPU offload verification")

    from areal.engine.fsdp_engine import FSDPEngine

    dev = torch.device("mps")

    class _MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 8).to(dev)  # weight=512B (> chunk_bytes=128)
            self.fc_small = nn.Linear(4, 4).to(dev)  # weight=64B (<= chunk_bytes)
            self.tied_alias = self.fc_small.weight  # tied parameter reference
            self.register_buffer("dev_buf", torch.ones(8, device=dev))
            self.register_buffer("empty_buf", torch.empty((0, 4), device=dev))
            self.register_buffer("cpu_only_buf", torch.arange(4, device="cpu"))

        def forward(self, x):
            return (self.fc(x) * self.dev_buf).sum() + self.fc_small(x[:, :4]).sum()

    model = _MixedModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(2, 16, device=dev)
    model(x).backward()
    optimizer.step()

    w_before = model.fc.weight.detach().cpu().clone()
    ws_before = model.fc_small.weight.detach().cpu().clone()
    m_before = optimizer.state[model.fc.weight]["exp_avg"].detach().cpu().clone()

    engine = object.__new__(FSDPEngine)
    engine._initialized = True
    engine.model = model
    engine.optimizer = optimizer
    engine.device = dev
    engine.rank = 0
    engine.is_offload = False
    engine._cpu_group = None
    engine.logger = MagicMock()
    engine.get_device_stats = MagicMock(return_value=MagicMock())
    engine._native_offloaded_parts = set()
    engine._native_offload_weight_flat = None
    engine._native_offloaded_weight_indices = set()
    engine._native_offload_optim_flat = None
    engine._native_offloaded_optim_keys = set()
    # Force multi-chunk flush AND oversized-tensor direct-copy paths
    engine._native_offload_chunk_bytes = 128

    with (
        patch("areal.engine.fsdp_engine.current_platform") as mock_plat,
        patch("areal.engine.fsdp_engine.dist.barrier"),
    ):
        mock_plat.device_type = "npu"

        # Cycle 1: offload -> device params/buffers/optim move to flat CPU buffer; cpu_only_buf stays CPU
        engine.offload()
        assert model.fc.weight.device.type == "cpu"
        assert model.fc_small.weight.device.type == "cpu"
        assert model.dev_buf.device.type == "cpu"
        assert model.empty_buf.device.type == "cpu"
        assert model.cpu_only_buf.device.type == "cpu"
        assert optimizer.state[model.fc.weight]["exp_avg"].device.type == "cpu"
        assert engine._native_offload_weight_flat is not None
        assert engine._native_offload_optim_flat is not None
        first_weight_ptr = engine._native_offload_weight_flat.data_ptr()
        first_optim_ptr = engine._native_offload_optim_flat.data_ptr()
        assert torch.allclose(model.fc.weight.detach(), w_before)
        assert torch.allclose(model.fc_small.weight.detach(), ws_before)
        assert torch.allclose(optimizer.state[model.fc.weight]["exp_avg"], m_before)

        # Cycle 1 onload: device params/buffers/optim return to dev; cpu_only_buf stays CPU!
        engine.onload()
        assert model.fc.weight.device.type == dev.type
        assert model.fc_small.weight.device.type == dev.type
        assert model.dev_buf.device.type == dev.type
        assert model.cpu_only_buf.device.type == "cpu"
        assert optimizer.state[model.fc.weight]["exp_avg"].device.type == dev.type
        assert torch.allclose(model.fc.weight.detach().cpu(), w_before)
        assert torch.allclose(model.fc_small.weight.detach().cpu(), ws_before)
        assert torch.allclose(
            optimizer.state[model.fc.weight]["exp_avg"].detach().cpu(), m_before
        )

        # Train one more step, then Cycle 2 offload MUST reuse the exact same flat CPU buffers!
        model(x).backward()
        optimizer.step()
        w_after_step2 = model.fc.weight.detach().cpu().clone()
        ws_after_step2 = model.fc_small.weight.detach().cpu().clone()

        engine.offload()
        assert engine._native_offload_weight_flat.data_ptr() == first_weight_ptr
        assert engine._native_offload_optim_flat.data_ptr() == first_optim_ptr
        assert torch.allclose(model.fc.weight.detach(), w_after_step2)
        assert torch.allclose(model.fc_small.weight.detach(), ws_after_step2)

        engine.onload()
        assert torch.allclose(model.fc.weight.detach().cpu(), w_after_step2)
        assert torch.allclose(model.fc_small.weight.detach().cpu(), ws_after_step2)


def test_colocate_shm_device_staged_roundtrip(tmp_path: Path):
    """Exercise device-staged ColocateShmWriter with multi-flush, oversized, scalar, and empty tensors."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS accelerator unavailable for device-staged SHM verification")

    dev = torch.device("mps")
    sync_dir = str(tmp_path / "sync_staged")
    cpu_tensors = {
        "small_a": torch.randn(4, 4, dtype=torch.bfloat16),  # 32B
        "small_b": torch.randn(8, 4, dtype=torch.float32),  # 128B
        "giant": torch.randn(32, 16, dtype=torch.float32),  # 2048B (> stage cap 256B)
        "scalar": torch.tensor(2.25, dtype=torch.float32),  # 4B 0-d scalar
        "empty": torch.empty((0, 4), dtype=torch.bfloat16),  # 0B
        "tail_c": torch.randn(6, 4, dtype=torch.float16),  # 48B
        "tail_d": torch.randn(10, 8, dtype=torch.bfloat16),  # 160B (triggers stage rollover)
    }

    total_bytes = 0
    for t in cpu_tensors.values():
        total_bytes = align_offset(total_bytes)
        total_bytes += t.numel() * t.element_size()

    writer = ColocateShmWriter(
        sync_dir=sync_dir,
        device_id="7",
        total_bytes=total_bytes,
        max_stage_bytes=256,
    )
    for name, t in cpu_tensors.items():
        writer.write(name, t.to(dev))
    entries = writer.finalize()
    assert len(entries) == len(cpu_tensors)
    assert writer._dev_stage is None

    reader = ColocateShmReader(sync_dir=sync_dir, device_ids=["7"])
    chunks = plan_packed_chunks(reader.entries, max_chunk_bytes=512)
    reconstructed: dict[str, torch.Tensor] = {}
    for chunk in chunks:
        if chunk.nbytes == 0:
            for e in chunk.entries:
                reconstructed[e["name"]] = torch.empty(
                    tuple(e["shape"]), dtype=getattr(torch, e["dtype"])
                )
            continue
        buf = reader.get_slice(
            chunk.file_idx, chunk.start_offset, chunk.end_offset
        ).clone()
        for e in chunk.entries:
            t_dtype = getattr(torch, e["dtype"])
            shape = tuple(e["shape"])
            if e["nbytes"] == 0:
                reconstructed[e["name"]] = torch.empty(shape, dtype=t_dtype)
            else:
                rel = e["offset"] - chunk.start_offset
                reconstructed[e["name"]] = (
                    buf[rel : rel + e["nbytes"]].view(t_dtype).view(shape)
                )

    assert set(reconstructed.keys()) == set(cpu_tensors.keys())
    for name, expected in cpu_tensors.items():
        got = reconstructed[name]
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert torch.equal(got, expected)

    reader.close(unlink=True)
    assert not os.path.exists(sync_dir)


def test_vllm_launch_server_enforces_sleep_env_on_npu(monkeypatch):
    """VLLMBackend.launch_server enables dev mode & disables expandable_segments on NPU."""
    from areal.engine.vllm_remote import VLLMBackend

    captured: dict = {}

    def _fake_popen(cmd, env, stdout, stderr):
        captured["cmd"] = cmd
        captured["env"] = dict(env)
        return MagicMock()

    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    with (
        patch("areal.engine.vllm_remote.subprocess.Popen", side_effect=_fake_popen),
        patch("areal.engine.vllm_remote.current_platform") as mock_plat,
    ):
        mock_plat.device_type = "npu"
        backend = VLLMBackend()
        backend.launch_server({"model": "dummy", "enable_sleep_mode": True})

    assert captured["env"]["VLLM_SERVER_DEV_MODE"] == "1"
    assert captured["env"]["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:False"


def _colocate_broadcast_worker(
    rank: int,
    world_size: int,
    master_port_world: int,
    master_ports_wu: list[int],
    sync_dirs: list[str],
    expected_by_round: list[dict[str, torch.Tensor]],
    result_queue: mp.Queue,
):
    """Subprocess worker exercising 2 consecutive colocate SHM + XCCL sync rounds.

    Each worker initializes an independent 1-rank default_pg (so
    ``default_pg.rank() == 0`` on EVERY process, matching separate multi-engine
    vLLM servers where each TP group has its own local WORLD rank 0..tp-1) and
    joins a 2-rank custom weight-update group via ``rank_offset=rank``.
    """
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port_world)
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)

        # Stub minimal vllm modules so VLLMWorkerExtension imports cleanly offline
        # without requiring vllm to be installed in the local test environment.
        vllm_mod = types.ModuleType("vllm")
        vllm_dist = types.ModuleType("vllm.distributed")
        vllm_ps = types.ModuleType("vllm.distributed.parallel_state")
        # Each independent engine has local TP rank 0; rank_offset distinguishes engines!
        vllm_ps.get_world_group = lambda: SimpleNamespace(rank=0)
        vllm_logger = types.ModuleType("vllm.logger")
        vllm_logger.init_logger = lambda name: MagicMock()
        vllm_lora = types.ModuleType("vllm.lora")
        vllm_lora_model = types.ModuleType("vllm.lora.lora_model")
        vllm_lora_model.LoRAModel = object
        vllm_lora_peft = types.ModuleType("vllm.lora.peft_helper")
        vllm_lora_peft.PEFTHelper = object
        vllm_lora_req = types.ModuleType("vllm.lora.request")
        vllm_lora_req.LoRARequest = object
        vllm_me = types.ModuleType("vllm.model_executor")
        vllm_ml = types.ModuleType("vllm.model_executor.model_loader")
        vllm_ml.get_model_loader = lambda *a, **kw: None
        vllm_mlu = types.ModuleType("vllm.model_executor.model_loader.utils")
        vllm_mlu.process_weights_after_loading = lambda *a, **kw: None
        vllm_cfg = types.ModuleType("vllm.config")
        vllm_cfg.set_current_vllm_config = lambda *_a, **_kw: nullcontext()
        for mod_name, mod in {
            "vllm": vllm_mod,
            "vllm.distributed": vllm_dist,
            "vllm.distributed.parallel_state": vllm_ps,
            "vllm.logger": vllm_logger,
            "vllm.lora": vllm_lora,
            "vllm.lora.lora_model": vllm_lora_model,
            "vllm.lora.peft_helper": vllm_lora_peft,
            "vllm.lora.request": vllm_lora_req,
            "vllm.model_executor": vllm_me,
            "vllm.model_executor.model_loader": vllm_ml,
            "vllm.model_executor.model_loader.utils": vllm_mlu,
            "vllm.config": vllm_cfg,
        }.items():
            sys.modules[mod_name] = mod

        dist.init_process_group(backend="gloo", rank=0, world_size=1)

        from areal.engine.vllm_ext.vllm_worker_extension import VLLMWorkerExtension

        class _FakeModel:
            def __init__(self):
                self.loaded: dict[str, torch.Tensor] = {}

            def named_parameters(self):
                return []

            def load_weights(self, weights):
                for name, tensor in weights:
                    self.loaded[name] = tensor.detach().clone()

        ext = VLLMWorkerExtension()
        fake_model = _FakeModel()
        ext.model_runner = SimpleNamespace(
            model=fake_model,
            model_config=None,
            vllm_config=None,
            device=torch.device("cpu"),
            lora_manager=None,
        )

        with patch("areal.utils.colocate_shm.current_platform") as mock_plat:
            mock_plat.device_control_env_var = "CUDA_VISIBLE_DEVICES"

            for round_idx, (port, sync_dir, expected) in enumerate(
                zip(master_ports_wu, sync_dirs, expected_by_round)
            ):
                fake_model.loaded.clear()
                # Stage 0: each rank writes its balanced subset into sync_dir
                items = list(expected.items())
                owners = plan_balanced_param_owners(
                    [t.numel() * t.element_size() for _, t in items], world_size
                )
                total_bytes = 0
                for idx, owner in enumerate(owners):
                    if owner == rank:
                        total_bytes = align_offset(total_bytes)
                        total_bytes += items[idx][1].numel() * items[idx][1].element_size()
                writer = ColocateShmWriter(
                    sync_dir=sync_dir,
                    device_id=str(rank),
                    total_bytes=total_bytes,
                )
                for idx, (name, tensor) in enumerate(items):
                    if owners[idx] == rank:
                        writer.write(name, tensor)
                writer.finalize()

                # Stage 1: init temporary inference-only group, broadcast, verify, destroy
                group_name = f"colocate_wu_round_{round_idx}"
                ok, msg = ext.areal_init_update_weight_group(
                    master_address="127.0.0.1",
                    master_port=str(port),
                    rank_offset=rank,
                    world_size=world_size,
                    backend="gloo",
                    group_name=group_name,
                )
                assert ok, msg
                # Wait until both ranks have written SHM before broadcasting
                dist.barrier(group=ext.weight_update_groups[group_name])

                ok, msg = ext.areal_update_weights_colocate(
                    sync_dir=sync_dir,
                    group_name=group_name,
                    bucket_bytes=128,  # force multi-chunk + oversized chunk handling
                    destroy_group=True,
                )
                assert ok, msg
                assert group_name not in ext.weight_update_groups

                assert set(fake_model.loaded.keys()) == set(expected.keys())
                for name, exp_t in expected.items():
                    got_t = fake_model.loaded[name]
                    assert got_t.dtype == exp_t.dtype
                    assert got_t.shape == exp_t.shape
                    assert torch.equal(got_t, exp_t)

                assert not os.path.exists(os.path.join(sync_dir, f"dev_{rank}.bin"))
                assert not os.path.exists(os.path.join(sync_dir, f"dev_{rank}.json"))

        dist.destroy_process_group()
        result_queue.put((rank, True, ""))
    except Exception as exc:  # noqa: BLE001
        import traceback

        result_queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))


def test_colocate_shm_broadcast_two_ranks_two_rounds():
    """End-to-end 2-rank Gloo test for SHM export + coalesced broadcast + group destroy."""
    ports = find_free_ports(4)
    with tempfile.TemporaryDirectory() as tmp_dir:
        sync_dirs = [
            os.path.join(tmp_dir, "round_0"),
            os.path.join(tmp_dir, "round_1"),
        ]
        expected_by_round = [
            {
                "embed.weight": torch.randn(16, 16, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(16, 16, dtype=torch.bfloat16),
                "layer0.norm": torch.randn(16, dtype=torch.float32),
                "layer0.proj": torch.randn(8, 8, dtype=torch.bfloat16),
            },
            {
                "embed.weight": torch.randn(16, 16, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(16, 16, dtype=torch.bfloat16),
                "layer0.norm": torch.randn(16, dtype=torch.float32),
                "layer0.proj": torch.randn(8, 8, dtype=torch.bfloat16),
            },
        ]
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_colocate_broadcast_worker,
                args=(r, 2, ports[r], ports[2:], sync_dirs, expected_by_round, q),
            )
            for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0, f"Worker exited with {p.exitcode}"

        results = [q.get(timeout=5) for _ in range(2)]
        for rank, ok, err in results:
            assert ok, f"Rank {rank} failed: {err}"
