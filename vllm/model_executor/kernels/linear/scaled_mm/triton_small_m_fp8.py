# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton W8A8 GEMM for per-channel FP8 linears that see a few tokens per step.

Computes `y[M, N] = (a[M, K] * a_scale[M]) @ (b[N, K] * b_scale[N])^T` with FP8
inputs, per-token activation scales and per-channel weight scales, the same
operation as `cutlass_scaled_mm` for that scheme. Narrow N tiles and an
optional deterministic split-K spread a decode-sized GEMM over every SM.
Accumulation is fp32 and the scales are applied once, at the end.
"""

from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton


@dataclass(frozen=True, slots=True)
class SmallMFp8Config:
    block_n: int
    block_k: int
    split_k: int = 1
    num_warps: int = 4
    num_stages: int = 4
    block_m: int | None = None
    """Rows per program; by default the token count rounded up to 16, 32 or
    64."""


@triton.jit
def _small_m_fp8_kernel(
    a_ptr,
    b_ptr,
    a_scale_ptr,
    b_scale_ptr,
    y_ptr,
    partial_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k_start + offs_k)[None, :]
    b_ptrs = b_ptr + offs_n[:, None] * stride_bn + (k_start + offs_k)[None, :]
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[:, None] < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, k_per_split, BLOCK_K):
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)
        b = tl.load(b_ptrs, mask=n_mask, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if SPLIT_K == 1:
        a_scale = tl.load(a_scale_ptr + offs_m, mask=offs_m < M, other=0.0)
        b_scale = tl.load(b_scale_ptr + offs_n, mask=offs_n < N, other=0.0)
        acc = acc * a_scale[:, None] * b_scale[None, :]
        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=out_mask)
    else:
        p_ptrs = partial_ptr + pid_k * M * N + offs_m[:, None] * N + offs_n[None, :]
        tl.store(p_ptrs, acc, mask=out_mask)


@triton.jit
def _split_k_reduce_kernel(
    partial_ptr,
    a_scale_ptr,
    b_scale_ptr,
    y_ptr,
    M,
    N,
    stride_ym,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # Fixed summation order, so the result does not depend on scheduling.
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + s * M * N + offs, mask=mask, other=0.0)
    m = offs // N
    n = offs % N
    acc = acc * tl.load(a_scale_ptr + m, mask=mask, other=0.0)
    acc = acc * tl.load(b_scale_ptr + n, mask=mask, other=0.0)
    tl.store(y_ptr + m * stride_ym + n, acc.to(y_ptr.dtype.element_ty), mask=mask)


def triton_small_m_fp8_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    config: SmallMFp8Config,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """FP8 W8A8 GEMM with per-token and per-channel scales.

    Args:
        a: `[M, K]` FP8 activations with unit stride along K.
        b: `[N, K]` FP8 weight with unit stride along K.
        a_scale: `[M]` fp32 per-token scales.
        b_scale: `[N]` fp32 per-channel scales.
        config: Tile sizes and split; K must be a multiple of
            `block_k * split_k`.
        out_dtype: bf16 or fp16 output dtype.

    Returns:
        `[M, N]` output in `out_dtype`.

    """
    m, k = a.shape
    n = b.shape[0]
    assert b.shape[1] == k and a.stride(1) == 1 and b.stride(1) == 1
    assert a_scale.numel() == m and b_scale.numel() == n
    assert k % (config.block_k * config.split_k) == 0
    assert out_dtype in (torch.bfloat16, torch.float16)
    y = torch.empty((m, n), device=a.device, dtype=out_dtype)
    if config.split_k > 1:
        partial = torch.empty(
            (config.split_k, m, n), device=a.device, dtype=torch.float32
        )
    else:
        partial = y
    block_m = config.block_m or (16 if m <= 16 else 32 if m <= 32 else 64)
    grid = (triton.cdiv(n, config.block_n), config.split_k, triton.cdiv(m, block_m))
    _small_m_fp8_kernel[grid](
        a,
        b,
        a_scale,
        b_scale,
        y,
        partial,
        m,
        n,
        k,
        a.stride(0),
        b.stride(0),
        y.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        SPLIT_K=config.split_k,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    if config.split_k > 1:
        block = 1024
        _split_k_reduce_kernel[(triton.cdiv(m * n, block),)](
            partial,
            a_scale,
            b_scale,
            y,
            m,
            n,
            y.stride(0),
            SPLIT_K=config.split_k,
            BLOCK=block,
        )
    return y
