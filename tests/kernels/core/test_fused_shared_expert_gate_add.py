# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.kernels.triton.fused_shared_expert_gate_add import (
    fused_shared_expert_gate_add,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fused_shared_expert_gate_add Triton kernel requires a CUDA/ROCm device",
)

# (num_tokens, hidden_in, hidden_out): decode-sized and prefill-sized token
# counts on both sides of the 64-token block switch, a hidden size that is not
# a power of 2, and an empty batch.
SHAPES = [
    (1, 2560, 2560),
    (4, 2560, 2560),
    (64, 2048, 2048),
    (65, 2048, 2048),
    (333, 1000, 1000),
    (0, 2560, 2560),
]


def _unfused(x, w, shared, routed):
    """The chain the kernel replaces, in the inputs' dtype."""
    return routed + torch.sigmoid(F.linear(x, w)) * shared


def _fp32_reference(x, w, shared, routed):
    gate = torch.sigmoid(x.float() @ w.float().t())
    return routed.float() + gate * shared.float()


def _inputs(num_tokens, hidden_in, hidden_out, dtype, device="cuda"):
    x = torch.randn(num_tokens, hidden_in, dtype=dtype, device=device)
    # Scale so the gate covers both tails of the sigmoid.
    w = torch.randn(1, hidden_in, dtype=dtype, device=device) * 4 / hidden_in**0.5
    shared = torch.randn(num_tokens, hidden_out, dtype=dtype, device=device)
    routed = torch.randn(num_tokens, hidden_out, dtype=dtype, device=device)
    return x, w, shared, routed


@requires_cuda
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_fused_shared_expert_gate_add(shape, dtype):
    """The kernel rounds once, so in half precision it is at least as close to
    an FP32 reference as the unfused chain. It also stays close to that chain."""
    set_random_seed(0)
    x, w, shared, routed = _inputs(*shape, dtype)

    out = fused_shared_expert_gate_add(x, w, shared, routed)
    assert out.shape == routed.shape and out.dtype == dtype
    if out.numel() == 0:
        return
    assert out.data_ptr() not in (shared.data_ptr(), routed.data_ptr())

    ref = _fp32_reference(x, w, shared, routed)
    unfused = _unfused(x, w, shared, routed)
    if dtype != torch.float32:
        err_fused = (out.float() - ref).abs().max().item()
        err_unfused = (unfused.float() - ref).abs().max().item()
        assert err_fused <= err_unfused
    tol = {torch.float32: 1e-5, torch.float16: 1e-2, torch.bfloat16: 6e-2}[dtype]
    torch.testing.assert_close(out, unfused, atol=tol, rtol=tol)


@requires_cuda
@torch.inference_mode()
def test_fused_shared_expert_gate_add_strided_rows():
    """Row-strided views, as when the runner trims a padded routed output."""
    set_random_seed(0)
    num_tokens, hidden = 9, 2560
    x, w, shared, _ = _inputs(num_tokens, hidden, hidden, torch.bfloat16)
    routed_padded = torch.randn(num_tokens, hidden + 256, dtype=torch.bfloat16)
    routed_padded = routed_padded.cuda()
    routed = routed_padded[:, :hidden]
    x_padded = torch.randn(num_tokens, hidden + 64, dtype=torch.bfloat16).cuda()
    x_padded[:, :hidden] = x
    x_view = x_padded[:, :hidden]
    assert not routed.is_contiguous() and not x_view.is_contiguous()

    out = fused_shared_expert_gate_add(x_view, w, shared, routed)
    assert out.is_contiguous()
    torch.testing.assert_close(
        out.float(), _fp32_reference(x, w, shared, routed), atol=3e-2, rtol=1e-2
    )


@torch.inference_mode()
def test_fused_shared_expert_gate_add_eager_fallback():
    """Inputs the kernel does not take (here: CPU tensors) use the unfused
    expression exactly."""
    set_random_seed(0)
    x, w, shared, routed = _inputs(5, 64, 48, torch.float32, device="cpu")
    out = fused_shared_expert_gate_add(x, w, shared, routed)
    torch.testing.assert_close(out, _unfused(x, w, shared, routed), atol=0, rtol=0)
