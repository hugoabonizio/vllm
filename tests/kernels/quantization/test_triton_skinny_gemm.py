# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Triton skinny GEMM and its measured plans.

Run `pytest tests/kernels/quantization/test_triton_skinny_gemm.py`.
"""

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import triton_skinny_gemm_plans as plans
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
    CutlassFP8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.triton_skinny_gemm import (
    TritonSkinnyGemmConfig,
    triton_skinny_gemm,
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


def _rel_err(y: torch.Tensor, ref: torch.Tensor) -> float:
    return ((y.float() - ref).norm() / ref.norm()).item()


def _fp8_weight(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.randn(n, k, device="cuda") * 0.05
    scale = w.abs().amax(dim=1) / 448.0
    return (w / scale[:, None]).to(FP8_DTYPE), scale


def _run_and_reference(
    mode: str, x: torch.Tensor, n: int, config: TritonSkinnyGemmConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two runs of `mode` on random weights and an fp32 reference."""
    k = x.shape[1]
    if mode == "bf16":
        w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.bfloat16)
        ref = x.float() @ w.float().t()
        args: tuple = (x, w, config, mode)
        kwargs: dict = {}
    else:
        w_q, w_s = _fp8_weight(n, k)
        w_ref = w_q.float() * w_s[:, None]
        kwargs = {"w_scale": w_s, "out_dtype": torch.bfloat16}
        if mode == "w8a8":
            x_s = x.float().abs().amax(dim=1) / 448.0
            x_q = (x.float() / x_s[:, None]).to(FP8_DTYPE)
            ref = (x_q.float() * x_s[:, None]) @ w_ref.t()
            args = (x_q, w_q, config, mode)
            kwargs["x_scale"] = x_s
        else:
            ref = x.float() @ w_ref.t()
            args = (x, w_q, config, mode)
    return triton_skinny_gemm(*args, **kwargs), triton_skinny_gemm(*args, **kwargs), ref


@pytest.mark.cpu_test
def test_plans_are_well_formed():
    for by_mode in plans.TRITON_SKINNY_GEMM_PLANS_BY_CAPABILITY.values():
        for mode, shapes in by_mode.items():
            assert mode in ("bf16", "w8a8", "w8a16")
            for (_, k), plan in shapes.items():
                for m, config in plan.items():
                    assert m in plans.TOKEN_COUNT_BUCKETS
                    assert k % (config.block_k * config.split_k) == 0


@pytest.mark.cpu_test
def test_select_config_uses_the_next_measured_count():
    small, large = TritonSkinnyGemmConfig(32, 128), TritonSkinnyGemmConfig(64, 128)
    plan = {3: small, 8: large}
    select = plans.select_triton_skinny_gemm_config
    # 1 and 5 round up to counts without an entry: default kernel.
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
@pytest.mark.parametrize("mode", ["bf16", "w8a8", "w8a16"])
@pytest.mark.parametrize("m", [1, 3, 17, 130])
@pytest.mark.parametrize("split_k", [1, 4])
def test_triton_skinny_gemm_matches_reference(mode: str, m: int, split_k: int):
    torch.manual_seed(0)
    # N is not a multiple of block_n, to cover the masked tile.
    config = TritonSkinnyGemmConfig(block_n=64, block_k=128, split_k=split_k)
    x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
    y, y_again, ref = _run_and_reference(mode, x, 200, config)
    assert y.shape == (m, 200)
    assert _rel_err(y, ref) < MAX_REL_ERR
    # Split-K partials are reduced in a fixed order.
    assert torch.equal(y, y_again)


@pytest.mark.skipif(
    not plans.TRITON_SKINNY_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability()
    ),
    reason="no Triton skinny GEMM plans for this GPU",
)
def test_every_plan_entry_matches_reference():
    torch.manual_seed(0)
    by_mode = plans.TRITON_SKINNY_GEMM_PLANS_BY_CAPABILITY[
        current_platform.get_device_capability()
    ]
    for mode, shapes in by_mode.items():
        for (n, k), plan in shapes.items():
            for m, config in plan.items():
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                y, y_again, ref = _run_and_reference(mode, x, n, config)
                err = _rel_err(y, ref)
                assert err < MAX_REL_ERR, f"{mode} {(n, k)} M={m}: {err:.2e}"
                assert torch.equal(y, y_again), f"{mode} {(n, k)} M={m}"


@pytest.mark.skipif(
    not plans.TRITON_SKINNY_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability()
    ),
    reason="no Triton skinny GEMM plans for this GPU",
)
def test_cutlass_fp8_kernel_dispatches_planned_token_counts():
    """A planned per-channel FP8 layer runs W8A16 on unquantized inputs and
    W8A8 on pre-quantized ones, and keeps CUTLASS past the plan."""
    by_mode = plans.TRITON_SKINNY_GEMM_PLANS_BY_CAPABILITY[
        current_platform.get_device_capability()
    ]
    n, k = next(iter(by_mode["w8a16"]))
    assert (n, k) in by_mode["w8a8"]
    torch.manual_seed(0)
    w_q, w_s = _fp8_weight(n, k)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w_q.t(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(w_s[:, None], requires_grad=False)
    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(n, k),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    with set_current_vllm_config(VllmConfig()):
        kernel = CutlassFP8ScaledMMLinearKernel(
            config, ("weight", "weight_scale", "input_scale", "input_scale_ub")
        )
    kernel.process_weights_after_loading(layer)
    assert kernel.w8a8_plan is not None and kernel.w8a16_plan is not None

    w_ref = w_q.float() * w_s[:, None]
    for m in (3, 1024):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        x_s = x.float().abs().amax(dim=1, keepdim=True) / 448.0
        x_q = (x.float() / x_s).to(FP8_DTYPE)
        qa = QuantizedActivation(x_q, x_s, x.dtype, x.shape, kFp8DynamicTokenSym)
        y_quantized = kernel.apply_weights(layer, qa)
        assert _rel_err(y_quantized, (x_q.float() * x_s) @ w_ref.t()) < MAX_REL_ERR
        y = kernel.apply_weights(layer, x)
        # Only W8A16 lands this close to the unquantized product; quantizing
        # the activation to FP8 costs about 2% here.
        err = _rel_err(y, x.float() @ w_ref.t())
        assert (err < MAX_REL_ERR) == (m == 3), f"M={m}: {err:.2e}"
