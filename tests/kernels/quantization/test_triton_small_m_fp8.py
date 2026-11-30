# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Triton small-M FP8 GEMM and its dispatch from CUTLASS.

Run `pytest tests/kernels/quantization/test_triton_small_m_fp8.py`.
"""

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear.scaled_mm import cutlass
from vllm.model_executor.kernels.linear.scaled_mm import (
    triton_small_m_fp8_plans as plans,
)
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.scaled_mm.triton_small_m_fp8 import (
    SmallMFp8Config,
    triton_small_m_fp8_mm,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.platforms import current_platform

FP8_DTYPE = torch.float8_e4m3fn
# bf16 rounding of the output dominates: about 1e-3 relative.
MAX_REL_ERR = 2e-3
requires_plans = pytest.mark.skipif(
    not torch.cuda.is_available() or plans.get_small_m_fp8_plan(2560, 9216) is None,
    reason="no small-M FP8 plans for this GPU",
)


def _rel_err(y: torch.Tensor, ref: torch.Tensor) -> float:
    return ((y.float() - ref).norm() / ref.norm()).item()


def _fp8_rows(rows: int, k: int, std: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 quantization, as used for weights and token activations."""
    x = torch.randn(rows, k, device="cuda") * std
    scale = x.abs().amax(dim=1) / 448.0
    return (x / scale[:, None]).to(FP8_DTYPE), scale


def _reference(a, a_s, b, b_s) -> torch.Tensor:
    return (a.float() * a_s[:, None]) @ (b.float() * b_s[:, None]).t()


@pytest.mark.cpu_test
def test_plans_are_well_formed():
    for by_shape in plans.SMALL_M_FP8_PLANS_BY_DEVICE.values():
        for (_, k), plan in by_shape.items():
            for m, config in plan.items():
                assert m in plans.TOKEN_COUNT_BUCKETS
                assert k % (config.block_k * config.split_k) == 0


@pytest.mark.cpu_test
def test_select_config_uses_the_next_measured_count():
    small, large = SmallMFp8Config(32, 128), SmallMFp8Config(64, 128)
    plan = {3: small, 8: large}
    select = plans.select_small_m_fp8_config
    # 1 and 5 round up to counts without an entry: CUTLASS.
    assert [select(plan, m) for m in (1, 2, 3, 5, 7, 8, 9, 1000)] == [
        None,
        None,
        small,
        None,
        large,
        large,
        None,
        None,
    ]


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(89)),
    reason="needs CUDA FP8 tensor cores",
)
@pytest.mark.parametrize("m", [1, 3, 17, 130])
@pytest.mark.parametrize("split_k", [1, 4])
def test_triton_small_m_fp8_matches_reference(m: int, split_k: int):
    torch.manual_seed(0)
    # N is not a multiple of block_n, to cover the masked tile.
    config = SmallMFp8Config(block_n=64, block_k=128, split_k=split_k)
    a, a_s = _fp8_rows(m, 1024, 1.0)
    b, b_s = _fp8_rows(200, 1024, 0.05)
    y = triton_small_m_fp8_mm(a, b, a_s, b_s, config, torch.bfloat16)
    assert y.shape == (m, 200) and y.dtype == torch.bfloat16
    assert _rel_err(y, _reference(a, a_s, b, b_s)) < MAX_REL_ERR
    # Split-K partials are reduced in a fixed order.
    assert torch.equal(y, triton_small_m_fp8_mm(a, b, a_s, b_s, config, torch.bfloat16))


@requires_plans
def test_every_plan_entry_matches_reference():
    torch.manual_seed(0)
    shapes = {
        s for by_shape in plans.SMALL_M_FP8_PLANS_BY_DEVICE.values() for s in by_shape
    }
    for n, k in sorted(shapes):
        plan = plans.get_small_m_fp8_plan(n, k)
        if plan is None:
            continue
        b, b_s = _fp8_rows(n, k, 0.05)
        for m, config in plan.items():
            a, a_s = _fp8_rows(m, k, 1.0)
            y = triton_small_m_fp8_mm(a, b, a_s, b_s, config, torch.bfloat16)
            err = _rel_err(y, _reference(a, a_s, b, b_s))
            assert err < MAX_REL_ERR, f"{(n, k)} M={m}: {err:.2e}"
            y_again = triton_small_m_fp8_mm(a, b, a_s, b_s, config, torch.bfloat16)
            assert torch.equal(y, y_again), f"{(n, k)} M={m}"


def _planned_layer(linear_backend: str, monkeypatch):
    """A CUTLASS FP8 kernel for a planned shape, with Triton calls counted."""
    n, k = 2560, 9216
    w, w_s = _fp8_rows(n, k, 0.05)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.t(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(w_s[:, None], requires_grad=False)
    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(n, k),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    calls = []
    real = cutlass.triton_small_m_fp8_mm
    monkeypatch.setattr(
        cutlass,
        "triton_small_m_fp8_mm",
        lambda *args: calls.append(args[0].shape[0]) or real(*args),
    )
    vllm_config = VllmConfig(kernel_config=KernelConfig(linear_backend=linear_backend))
    with set_current_vllm_config(vllm_config):
        kernel = cutlass.CutlassFP8ScaledMMLinearKernel(
            config, ("weight", "weight_scale", "input_scale", "input_scale_ub")
        )
        kernel.process_weights_after_loading(layer)
    return kernel, layer, (w, w_s), calls


@requires_plans
@pytest.mark.parametrize("linear_backend", ["auto", "cutlass"])
def test_cutlass_fp8_kernel_dispatch(linear_backend: str, monkeypatch):
    """Under automatic selection, planned token counts run the Triton kernel
    and the rest run CUTLASS; a forced backend always runs CUTLASS. Both
    paths keep the FP8 activation quantization the checkpoint requests."""
    torch.manual_seed(0)
    kernel, layer, (w, w_s), calls = _planned_layer(linear_backend, monkeypatch)
    for m in (3, 1024):
        a, a_s = _fp8_rows(m, w.shape[1], 1.0)
        x = QuantizedActivation(
            a, a_s[:, None], torch.bfloat16, a.shape, kFp8DynamicTokenSym
        )
        y = kernel.apply_weights(layer, x)
        assert y.dtype == torch.bfloat16
        assert _rel_err(y, _reference(a, a_s, w, w_s)) < MAX_REL_ERR
    assert calls == ([3] if linear_backend == "auto" else [])
