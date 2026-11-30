# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton GEMMs for linear layers that see a few tokens per step.

Computes `y[M, N] = x[M, K] @ w[N, K]^T` with narrow N tiles and an optional
deterministic split-K, so that a decode-sized GEMM still spreads over every SM.
One kernel serves three modes:

- "bf16": bf16 `x` and `w`.
- "w8a8": FP8 `x` with per-token scales and FP8 `w` with per-channel scales.
- "w8a16": bf16/fp16 `x` and FP8 `w` with per-channel scales; the weight is
  converted to the activation dtype in registers and the activation is not
  quantized.

Every mode accumulates in fp32 and applies the scales once, at the end.
"""

from dataclasses import dataclass
from typing import Literal

import torch

from vllm.triton_utils import tl, triton

SkinnyGemmMode = Literal["bf16", "w8a8", "w8a16"]
_MODE_IDS: dict[str, int] = {"bf16": 0, "w8a8": 1, "w8a16": 2}


@dataclass(frozen=True, slots=True)
class TritonSkinnyGemmConfig:
    block_n: int
    block_k: int
    split_k: int = 1
    num_warps: int = 4
    num_stages: int = 4
    block_m: int | None = None
    """Rows per program; by default the token count rounded up to 16, 32 or
    64, which keeps every tile shape within SM120's 99 KiB of shared memory."""


@triton.jit
def _skinny_gemm_kernel(
    x_ptr,
    w_ptr,
    x_scale_ptr,
    w_scale_ptr,
    y_ptr,
    partial_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_ym,
    MODE: tl.constexpr,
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
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_start + offs_k)[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_start + offs_k)[None, :]
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[:, None] < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, k_per_split, BLOCK_K):
        x = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs, mask=n_mask, other=0.0)
        if MODE == 2:
            w = w.to(x_ptr.dtype.element_ty)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if SPLIT_K == 1:
        if MODE == 1:
            x_scale = tl.load(x_scale_ptr + offs_m, mask=offs_m < M, other=0.0)
            acc = acc * x_scale[:, None]
        if MODE >= 1:
            w_scale = tl.load(w_scale_ptr + offs_n, mask=offs_n < N, other=0.0)
            acc = acc * w_scale[None, :]
        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=out_mask)
    else:
        p_ptrs = partial_ptr + pid_k * M * N + offs_m[:, None] * N + offs_n[None, :]
        tl.store(p_ptrs, acc, mask=out_mask)


@triton.jit
def _split_k_reduce_kernel(
    partial_ptr,
    x_scale_ptr,
    w_scale_ptr,
    y_ptr,
    M,
    N,
    stride_ym,
    MODE: tl.constexpr,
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
    if MODE == 1:
        acc = acc * tl.load(x_scale_ptr + m, mask=mask, other=0.0)
    if MODE >= 1:
        acc = acc * tl.load(w_scale_ptr + n, mask=mask, other=0.0)
    tl.store(y_ptr + m * stride_ym + n, acc.to(y_ptr.dtype.element_ty), mask=mask)


def _default_block_m(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64


def triton_skinny_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    config: TritonSkinnyGemmConfig,
    mode: SkinnyGemmMode,
    x_scale: torch.Tensor | None = None,
    w_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute `x @ w.T` with `config`.

    Args:
        x: `[M, K]` activations with unit stride along K.
        w: `[N, K]` weight with unit stride along K.
        config: Tile sizes and split; K must be a multiple of
            `block_k * split_k`.
        mode: "bf16", "w8a8" or "w8a16" (see the module docstring).
        x_scale: `[M]` fp32 per-token scales ("w8a8").
        w_scale: `[N]` fp32 per-channel scales ("w8a8" and "w8a16").
        out_dtype: Output dtype; defaults to the dtype of `x` ("w8a8" needs
            it).

    Returns:
        `[M, N]` output in `out_dtype`.

    """
    m, k = x.shape
    n = w.shape[0]
    assert w.shape[1] == k and x.stride(1) == 1 and w.stride(1) == 1
    assert k % (config.block_k * config.split_k) == 0
    mode_id = _MODE_IDS[mode]
    assert (x_scale is not None) == (mode_id == 1)
    assert (w_scale is not None) == (mode_id >= 1)
    out_dtype = out_dtype or x.dtype
    y = torch.empty((m, n), device=x.device, dtype=out_dtype)
    if config.split_k > 1:
        partial = torch.empty(
            (config.split_k, m, n), device=x.device, dtype=torch.float32
        )
    else:
        partial = y
    block_m = config.block_m or _default_block_m(m)
    x_scale = y if x_scale is None else x_scale
    w_scale = y if w_scale is None else w_scale
    grid = (
        triton.cdiv(n, config.block_n),
        config.split_k,
        triton.cdiv(m, block_m),
    )
    _skinny_gemm_kernel[grid](
        x,
        w,
        x_scale,
        w_scale,
        y,
        partial,
        m,
        n,
        k,
        x.stride(0),
        w.stride(0),
        y.stride(0),
        MODE=mode_id,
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
            x_scale,
            w_scale,
            y,
            m,
            n,
            y.stride(0),
            MODE=mode_id,
            SPLIT_K=config.split_k,
            BLOCK=block,
        )
    return y
