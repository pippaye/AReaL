# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for Qwen3.5 NPU GDN backend resolution and conv1d layout."""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _FakeTensor:
    """Minimal tensor stub when torch is not installed in the test environment."""

    def __init__(self, shape: tuple[int, ...]):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)

    def squeeze(self, dim: int) -> _FakeTensor:
        idx = dim if dim >= 0 else self.ndim + dim
        if self.shape[idx] != 1:
            return self
        return _FakeTensor(self.shape[:idx] + self.shape[idx + 1 :])

    def transpose(self, d0: int, d1: int) -> _FakeTensor:
        a = d0 if d0 >= 0 else self.ndim + d0
        b = d1 if d1 >= 0 else self.ndim + d1
        dims = list(self.shape)
        dims[a], dims[b] = dims[b], dims[a]
        return _FakeTensor(tuple(dims))

    def expand(self, *sizes: int) -> _FakeTensor:
        return _FakeTensor(tuple(sizes))

    def contiguous(self) -> _FakeTensor:
        return self


def _load_fla_patch_npu():
    """Import ``fla_patch_npu`` offline with stubbed NPU/optional dependencies."""
    saved: dict[str, Any] = {}

    def _stub_module(name: str, mod: Any) -> None:
        if name not in saved:
            saved[name] = sys.modules.get(name)
        if mod is not None and getattr(mod, "__spec__", None) is None:
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules[name] = mod

    try:
        import torch  # noqa: F401
        has_real_torch = True
    except ImportError:
        has_real_torch = False
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = _FakeTensor  # type: ignore[attr-defined]
        torch_mod.LongTensor = _FakeTensor  # type: ignore[attr-defined]
        torch_mod.device = str  # type: ignore[attr-defined]
        torch_mod.int64 = "int64"  # type: ignore[attr-defined]
        nn_mod = types.ModuleType("torch.nn")
        nn_mod.Module = object  # type: ignore[attr-defined]
        nn_mod.Parameter = lambda x: x  # type: ignore[attr-defined]
        f_mod = types.ModuleType("torch.nn.functional")
        torch_mod.nn = nn_mod  # type: ignore[attr-defined]
        _stub_module("torch", torch_mod)
        _stub_module("torch.nn", nn_mod)
        _stub_module("torch.nn.functional", f_mod)

    if "torch_npu" not in sys.modules:
        npu_mod = types.ModuleType("torch_npu")
        npu_mod.npu_rotary_mul = lambda x, c, s: x  # type: ignore[attr-defined]
        npu_mod.npu_swiglu = lambda x, dim=-1: x  # type: ignore[attr-defined]
        npu_mod.npu_rms_norm = lambda x, w, epsilon=1e-6: (x, None)  # type: ignore[attr-defined]
        _stub_module("torch_npu", npu_mod)

    if "areal" not in sys.modules:
        areal_pkg = types.ModuleType("areal")
        areal_pkg.__path__ = [str(ROOT / "areal")]
        _stub_module("areal", areal_pkg)
    if "areal.engine" not in sys.modules:
        engine_pkg = types.ModuleType("areal.engine")
        engine_pkg.__path__ = [str(ROOT / "areal" / "engine")]
        _stub_module("areal.engine", engine_pkg)
    if "areal.engine.fsdp_utils" not in sys.modules:
        fu_pkg = types.ModuleType("areal.engine.fsdp_utils")
        fu_pkg.__path__ = [str(ROOT / "areal" / "engine" / "fsdp_utils")]
        _stub_module("areal.engine.fsdp_utils", fu_pkg)

    try:
        import colorlog  # noqa: F401
    except ImportError:
        import logging as _stdlib_logging

        if "areal.utils" not in sys.modules:
            utils_pkg = types.ModuleType("areal.utils")
            utils_pkg.__path__ = [str(ROOT / "areal" / "utils")]
            _stub_module("areal.utils", utils_pkg)
        log_mod = types.ModuleType("areal.utils.logging")
        log_mod.getLogger = _stdlib_logging.getLogger  # type: ignore[attr-defined]
        _stub_module("areal.utils.logging", log_mod)
        sys.modules["areal.utils"].logging = log_mod  # type: ignore[attr-defined]

    ulysses_mod = types.ModuleType("areal.models.fsdp.ulysses")
    ulysses_mod.gather_heads_scatter_seq = lambda x, **k: x  # type: ignore[attr-defined]
    ulysses_mod.gather_seq_scatter_heads = lambda x, **k: x  # type: ignore[attr-defined]
    ulysses_mod.get_ulysses_sequence_parallel_rank = lambda: 0  # type: ignore[attr-defined]
    ulysses_mod.get_ulysses_sequence_parallel_world_size = lambda: 1  # type: ignore[attr-defined]
    _stub_module("areal.models.fsdp.ulysses", ulysses_mod)

    # Prevent top-level apply() from touching transformers during import.
    _stub_module("transformers.models.qwen3_5.modeling_qwen3_5", None)

    mod_name = "areal.engine.fsdp_utils.fla_patch_npu"
    saved[mod_name] = sys.modules.get(mod_name)
    sys.modules.pop(mod_name, None)
    mod = importlib.import_module(mod_name)
    mod._APPLIED = False
    mod._NPU_GDN_CAUSAL_CONV1D = None
    mod._NPU_GDN_CAUSAL_CONV1D_WEIGHT_LAYOUT = "wd"

    def _cleanup() -> None:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    return mod, has_real_torch, _cleanup


class TestFlaPatchNpu(unittest.TestCase):
    def setUp(self) -> None:
        self.mod, self.has_real_torch, self._cleanup = _load_fla_patch_npu()

    def tearDown(self) -> None:
        self._cleanup()

    def test_conv1d_weight_layout_helpers(self) -> None:
        if self.has_real_torch:
            import torch

            w_3d = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 1, 4)
            w_shared = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
        else:
            w_3d = _FakeTensor((8, 1, 4))
            w_shared = _FakeTensor((1, 1, 4))

        wd = self.mod._as_gdn_triton_conv1d_weight(w_3d, local_dim=8)
        dw = self.mod._as_gdn_dw_conv1d_weight(w_3d, local_dim=8)
        self.assertEqual(tuple(wd.shape), (4, 8))
        self.assertEqual(tuple(dw.shape), (8, 4))

        dw_shared = self.mod._as_gdn_dw_conv1d_weight(w_shared, local_dim=6)
        self.assertEqual(tuple(dw_shared.shape), (6, 4))

        dw_from_wd = self.mod._as_gdn_dw_conv1d_weight(wd, local_dim=8)
        self.assertEqual(tuple(dw_from_wd.shape), (8, 4))
        if self.has_real_torch:
            import torch

            self.assertTrue(torch.equal(dw.transpose(-1, -2), wd))
            self.assertTrue(torch.equal(dw_from_wd, dw))

    def test_resolve_backend_falls_back_from_mindspeed_to_fla(self) -> None:
        fake_chunk = lambda *a, **k: (a[0], None)
        fake_conv = lambda *a, **k: (k["x"], None)
        fla_mod = types.ModuleType("fla")
        fla_ops = types.ModuleType("fla.ops")
        fla_gdr = types.ModuleType("fla.ops.gated_delta_rule")
        fla_gdr.chunk_gated_delta_rule = fake_chunk  # type: ignore[attr-defined]
        fla_modules = types.ModuleType("fla.modules")
        fla_conv = types.ModuleType("fla.modules.convolution")
        fla_conv.causal_conv1d = fake_conv  # type: ignore[attr-defined]

        def _fail_mindspeed():
            raise ImportError("No module named 'mindspeed.ops.triton'")

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(
                self.mod, "_load_mindspeed_gdn_backend", _fail_mindspeed
            ),
            mock.patch.dict(
                sys.modules,
                {
                    "fla": fla_mod,
                    "fla.ops": fla_ops,
                    "fla.ops.gated_delta_rule": fla_gdr,
                    "fla.modules": fla_modules,
                    "fla.modules.convolution": fla_conv,
                },
            ),
        ):
            os.environ.pop("AREAL_NPU_GDN_BACKEND", None)
            os.environ.pop("AREAL_DISABLE_NPU_GDN_CAUSAL_CONV1D", None)
            chunk_fn, conv_fn, layout, label = self.mod._resolve_npu_gdn_backend()

        self.assertIs(chunk_fn, fake_chunk)
        self.assertIs(conv_fn, fake_conv)
        self.assertEqual(layout, "dw")
        self.assertEqual(label, "fla")

    def test_resolve_backend_custom_provider_and_fallback(self) -> None:
        custom_chunk = lambda *a, **k: (a[0], None)
        custom_conv = lambda *a, **k: (k["x"], None)
        provider_mod = types.ModuleType("_test_custom_npu_gdn_provider")
        provider_mod.get_backend = lambda: (custom_chunk, custom_conv, "dw")  # type: ignore[attr-defined]

        with (
            mock.patch.dict(
                sys.modules, {"_test_custom_npu_gdn_provider": provider_mod}
            ),
            mock.patch.dict(
                os.environ,
                {"AREAL_NPU_GDN_BACKEND": "_test_custom_npu_gdn_provider:get_backend"},
                clear=False,
            ),
        ):
            os.environ.pop("AREAL_DISABLE_NPU_GDN_CAUSAL_CONV1D", None)
            chunk_fn, conv_fn, layout, label = self.mod._resolve_npu_gdn_backend()
            self.assertIs(chunk_fn, custom_chunk)
            self.assertIs(conv_fn, custom_conv)
            self.assertEqual(layout, "dw")
            self.assertEqual(label, "_test_custom_npu_gdn_provider:get_backend")

            os.environ["AREAL_DISABLE_NPU_GDN_CAUSAL_CONV1D"] = "1"
            chunk_fn2, conv_fn2, layout2, _ = self.mod._resolve_npu_gdn_backend()
            self.assertIs(chunk_fn2, custom_chunk)
            self.assertIsNone(conv_fn2)
            self.assertEqual(layout2, "dw")

        fallback_chunk = lambda *a, **k: (a[0], None)
        fallback_conv = lambda *a, **k: (k["x"], None)
        with (
            mock.patch.dict(
                os.environ,
                {"AREAL_NPU_GDN_BACKEND": "_nonexistent_provider:missing"},
                clear=False,
            ),
            mock.patch.object(
                self.mod,
                "_load_mindspeed_gdn_backend",
                side_effect=ImportError("no mindspeed"),
            ),
            mock.patch.object(
                self.mod,
                "_load_fla_gdn_backend",
                return_value=(fallback_chunk, fallback_conv, "dw", "fla"),
            ),
        ):
            os.environ.pop("AREAL_DISABLE_NPU_GDN_CAUSAL_CONV1D", None)
            chunk_fn3, conv_fn3, layout3, label3 = self.mod._resolve_npu_gdn_backend()
            self.assertIs(chunk_fn3, fallback_chunk)
            self.assertIs(conv_fn3, fallback_conv)
            self.assertEqual(layout3, "dw")
            self.assertEqual(label3, "fla")

    def test_patch_applies_to_qwen3_5_module_with_fla_fallback(self) -> None:
        fake_chunk = lambda *a, **k: (a[0], None)
        fake_conv = lambda *a, **k: (k["x"], None)
        qwen_mod = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
        qwen_mod.Qwen3_5GatedDeltaNet = type("Qwen3_5GatedDeltaNet", (), {})  # type: ignore[attr-defined]
        qwen_mod.chunk_gated_delta_rule = None  # type: ignore[attr-defined]
        qwen_mod.causal_conv1d_fn = None  # type: ignore[attr-defined]

        with (
            mock.patch.dict(
                sys.modules,
                {"transformers.models.qwen3_5.modeling_qwen3_5": qwen_mod},
            ),
            mock.patch.object(
                self.mod,
                "_resolve_npu_gdn_backend",
                return_value=(fake_chunk, fake_conv, "dw", "fla"),
            ),
        ):
            self.mod.patch_qwen3_5_chunk_gated_delta_rule_with_mindspeed()

        self.assertIs(qwen_mod.chunk_gated_delta_rule, fake_chunk)
        self.assertIs(qwen_mod.causal_conv1d_fn, fake_conv)
        self.assertIs(
            qwen_mod.Qwen3_5GatedDeltaNet.forward,
            self.mod.qwen3_5_gated_deltanet_forward,
        )
        self.assertIs(self.mod._NPU_GDN_CAUSAL_CONV1D, fake_conv)
        self.assertEqual(self.mod._NPU_GDN_CAUSAL_CONV1D_WEIGHT_LAYOUT, "dw")

    def test_gated_deltanet_forward_uses_dw_and_wd_conv_layouts(self) -> None:
        if not self.has_real_torch:
            self.skipTest("torch not installed in local minimal Python env")
        import torch
        from torch import nn

        recorded: dict[str, Any] = {}

        def _capture_conv(**kwargs):
            recorded["conv_weight_shape"] = tuple(kwargs["weight"].shape)
            recorded["conv_cu_seqlens"] = kwargs["cu_seqlens"].tolist()
            return kwargs["x"], None

        def _capture_gdn(q, k, v, **kwargs):
            recorded["gdn_q_shape"] = tuple(q.shape)
            recorded["gdn_cu_seqlens"] = kwargs["cu_seqlens"].tolist()
            return v, None

        class _DummyNorm(nn.Module):
            def forward(self, x, z):
                return x

        class _DummyGDN(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_idx = 0
                self.num_k_heads = 2
                self.num_v_heads = 4
                self.head_k_dim = 4
                self.head_v_dim = 4
                self.key_dim = 8
                self.value_dim = 16
                self.conv_kernel_size = 4
                self.activation = "silu"
                self.in_proj_qkv = nn.Linear(16, 32, bias=False)
                self.in_proj_z = nn.Linear(16, 16, bias=False)
                self.in_proj_b = nn.Linear(16, 4, bias=False)
                self.in_proj_a = nn.Linear(16, 4, bias=False)
                self.conv1d = nn.Conv1d(32, 32, kernel_size=4, groups=32, bias=False)
                self.A_log = nn.Parameter(torch.zeros(4))
                self.dt_bias = nn.Parameter(torch.zeros(4))
                self.norm = _DummyNorm()
                self.out_proj = nn.Linear(16, 16, bias=False)
                self.chunk_gated_delta_rule = _capture_gdn

        gdn = _DummyGDN()
        x = torch.randn(1, 6, 16)
        cu = torch.tensor([0, 3, 6], dtype=torch.int64)

        self.mod._NPU_GDN_CAUSAL_CONV1D = _capture_conv
        self.mod._NPU_GDN_CAUSAL_CONV1D_WEIGHT_LAYOUT = "dw"
        out_dw = self.mod.qwen3_5_gated_deltanet_forward(gdn, x, cu_seqlens=cu)
        self.assertEqual(tuple(out_dw.shape), (1, 6, 16))
        self.assertEqual(recorded["conv_weight_shape"], (32, 4))
        self.assertEqual(recorded["conv_cu_seqlens"], [0, 3, 6])
        self.assertEqual(recorded["gdn_q_shape"], (1, 6, 4, 4))
        self.assertEqual(recorded["gdn_cu_seqlens"], [0, 3, 6])

        recorded.clear()
        self.mod._NPU_GDN_CAUSAL_CONV1D_WEIGHT_LAYOUT = "wd"
        out_wd = self.mod.qwen3_5_gated_deltanet_forward(gdn, x, cu_seqlens=cu)
        self.assertEqual(tuple(out_wd.shape), (1, 6, 16))
        self.assertEqual(recorded["conv_weight_shape"], (4, 32))


if __name__ == "__main__":
    unittest.main()
