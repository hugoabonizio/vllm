# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused shared-expert gate and combine: `routed + sigmoid(x @ w.T) * shared`.

Qwen3-Next style MoE blocks scale the shared expert's output by a per-token
sigmoid gate, a `Linear(hidden_size, 1)` of the block input. Unfused, that is a
GEMV, a sigmoid and a multiply on the shared-expert branch, then the add with
the routed output. This kernel computes the gate from `x` and writes the sum in
one launch.
"""

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _fused_shared_expert_gate_add_kernel(
    x_ptr,
    w_ptr,
    shared_ptr,
    routed_ptr,
    out_ptr,
    hidden_in,
    hidden_out,
    x_stride_t,
    shared_stride_t,
    routed_stride_t,
    out_stride_t,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # grid = (num_tokens, cdiv(hidden_out, BLOCK_N)). Every program recomputes
    # its token's gate (one row of x, which stays in L2) and writes one BLOCK_N
    # slice, so a decode step of a few tokens still spreads over many SMs.
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for k0 in range(0, hidden_in, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < hidden_in
        x = tl.load(x_ptr + row * x_stride_t + offs_k, mask=mask_k, other=0.0)
        w = tl.load(w_ptr + offs_k, mask=mask_k, other=0.0)
        acc += x.to(tl.float32) * w.to(tl.float32)
    gate = tl.sigmoid(tl.sum(acc, axis=0))

    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < hidden_out
    shared = tl.load(
        shared_ptr + row * shared_stride_t + offs_n, mask=mask_n, other=0.0
    )
    routed = tl.load(
        routed_ptr + row * routed_stride_t + offs_n, mask=mask_n, other=0.0
    )
    out = routed.to(tl.float32) + gate * shared.to(tl.float32)
    tl.store(
        out_ptr + row * out_stride_t + offs_n,
        out.to(out_ptr.dtype.element_ty),
        mask=mask_n,
    )


def _reference(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
) -> torch.Tensor:
    return routed + torch.sigmoid(F.linear(x, gate_weight)) * shared


def _fused_shared_expert_gate_add(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
) -> torch.Tensor:
    if (
        x.ndim != 2
        or shared.ndim != 2
        or routed.shape != shared.shape
        or x.shape[0] != routed.shape[0]
        or gate_weight.shape != (1, x.shape[1])
        or shared.dtype != routed.dtype
        or not gate_weight.is_contiguous()
        or x.stride(-1) != 1
        or shared.stride(-1) != 1
        or routed.stride(-1) != 1
    ):
        return _reference(x, gate_weight, shared, routed)

    num_tokens, hidden_out = routed.shape
    out = torch.empty_like(routed, memory_format=torch.contiguous_format)
    if num_tokens == 0 or hidden_out == 0:
        return out

    hidden_in = x.shape[1]
    # Few tokens: narrow slices so the launch still fills the GPU.
    block_n = 256 if num_tokens <= 64 else 1024
    grid = (num_tokens, triton.cdiv(hidden_out, block_n))
    _fused_shared_expert_gate_add_kernel[grid](
        x,
        gate_weight,
        shared,
        routed,
        out,
        hidden_in,
        hidden_out,
        x.stride(0),
        shared.stride(0),
        routed.stride(0),
        out.stride(0),
        BLOCK_K=min(1024, triton.next_power_of_2(hidden_in)),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


def _fused_shared_expert_gate_add_fake(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(routed, memory_format=torch.contiguous_format)


# A custom op keeps the shape-dependent launch parameters out of torch.compile.
direct_register_custom_op(
    op_name="fused_shared_expert_gate_add",
    op_func=_fused_shared_expert_gate_add,
    fake_impl=_fused_shared_expert_gate_add_fake,
)


def fused_shared_expert_gate_add(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
) -> torch.Tensor:
    """Return `routed + sigmoid(x @ gate_weight.T) * shared` as a new tensor.

    Args:
        x: (num_tokens, hidden_in) input of the shared-expert gate.
        gate_weight: (1, hidden_in) weight of the gate.
        shared: (num_tokens, hidden_out) ungated shared-expert output.
        routed: (num_tokens, hidden_out) routed-expert output.

    The gate, the sigmoid and the sum are computed in FP32 and rounded once to
    the output dtype (the dtype of `routed`). Inputs the kernel does not take
    (not on a CUDA device, a last dim with a stride other than 1, mismatched
    shapes or dtypes) use the eager expression.

    """
    if not x.is_cuda:
        return _reference(x, gate_weight, shared, routed)
    return torch.ops.vllm.fused_shared_expert_gate_add(x, gate_weight, shared, routed)
