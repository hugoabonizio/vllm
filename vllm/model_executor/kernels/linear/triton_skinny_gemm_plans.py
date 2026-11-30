# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measured Triton skinny GEMM plans.

Plans are keyed by device capability, mode, local `(N, K)` weight shape and
token count. A token count M runs the config of the smallest measured count
that is >= M, if that count has an entry; other token counts keep the default
kernel (cuBLAS for "bf16", CUTLASS for the FP8 modes). Entries are kept only
where the Triton kernel beats the default kernel by at least 3% under CUDA
graph replay, with the weights cycled to defeat L2 reuse
(`benchmarks/kernels/benchmark_triton_skinny_gemm.py`).
"""

import vllm.envs as envs
from vllm.model_executor.kernels.linear.triton_skinny_gemm import (
    SkinnyGemmMode,
    TritonSkinnyGemmConfig,
)
from vllm.platforms import current_platform

TritonSkinnyGemmPlan = dict[int, TritonSkinnyGemmConfig]

TOKEN_COUNT_BUCKETS = (1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)

_C = TritonSkinnyGemmConfig

# RTX PRO 6000 Blackwell (Max-Q), measured on the Qwen3.5-4B local shapes at
# TP=1 with per-channel FP8 weights. Counts of the form 3n are MTP verify
# steps with two draft tokens.
SM120_TRITON_SKINNY_GEMM_PLANS: dict[
    str, dict[tuple[int, int], TritonSkinnyGemmPlan]
] = {
    "bf16": {
        # Unquantized layers: the MTP layer, GDN in_proj_ba, the LM head and,
        # in some checkpoints, the other GDN projections.
        # LM head.
        (248320, 2560): {
            1: _C(64, 128, 1, 4, 4),
            6: _C(64, 128, 1, 4, 4),
            8: _C(64, 128, 1, 4, 4),
            9: _C(64, 128, 1, 4, 4),
            12: _C(64, 128, 1, 4, 4),
            16: _C(32, 128, 1, 4, 4),
            24: _C(32, 128, 1, 4, 4),
            32: _C(32, 128, 1, 4, 4),
            48: _C(64, 128, 1, 4, 4),
        },
        # GDN in_proj_qkvz, in checkpoints that keep the GDN layers in BF16
        # (e.g. RedHatAI/Qwen3.5-4B-FP8-dynamic).
        (12288, 2560): {
            1: _C(16, 128, 1, 4, 3),
            2: _C(32, 128, 1, 4, 3),
            3: _C(32, 128, 1, 4, 3),
            4: _C(32, 128, 1, 4, 3),
            6: _C(32, 128, 1, 4, 3),
            8: _C(64, 128, 1, 8, 3),
            9: _C(32, 128, 1, 4, 3),
            12: _C(32, 128, 1, 4, 3),
            16: _C(32, 128, 1, 4, 3),
            24: _C(32, 128, 1, 8, 3),
            32: _C(32, 128, 1, 4, 3),
            48: _C(64, 64, 1, 4, 4),
            64: _C(128, 128, 1, 8, 3),
        },
        # MLP gate/up.
        (18432, 2560): {
            1: _C(32, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(32, 128, 1, 4, 4),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 4),
            8: _C(32, 128, 1, 4, 4),
            9: _C(32, 128, 1, 4, 4),
            12: _C(32, 128, 1, 4, 4),
            16: _C(32, 128, 1, 4, 4),
            24: _C(32, 128, 1, 4, 4),
            32: _C(32, 128, 1, 4, 4),
            48: _C(64, 128, 1, 4, 4),
            64: _C(128, 128, 1, 8, 3),
        },
        # Attention QKV (with output gate).
        (10240, 2560): {
            1: _C(32, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(32, 128, 1, 4, 4),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 4),
            8: _C(32, 128, 1, 4, 4),
            9: _C(32, 128, 1, 4, 4),
            12: _C(32, 128, 1, 4, 4),
            16: _C(32, 128, 1, 4, 4),
            24: _C(64, 128, 1, 8, 4),
            32: _C(64, 128, 1, 8, 4),
        },
        # MLP down.
        (2560, 9216): {
            1: _C(64, 128, 4, 8, 4),
            2: _C(32, 128, 2, 4, 4),
            3: _C(32, 128, 2, 4, 4),
            4: _C(32, 128, 2, 4, 4),
            6: _C(32, 128, 2, 4, 4),
            8: _C(32, 128, 2, 4, 4),
            9: _C(32, 128, 2, 4, 4),
            12: _C(32, 128, 2, 4, 4),
            16: _C(32, 128, 2, 4, 4),
            24: _C(64, 128, 4, 4, 3),
            32: _C(64, 128, 4, 8, 3),
        },
        # MTP input projection (fc).
        (2560, 5120): {
            1: _C(32, 64, 4, 4, 4),
            2: _C(32, 64, 4, 4, 4),
            3: _C(32, 64, 4, 4, 4),
            4: _C(32, 64, 4, 4, 4),
            6: _C(32, 64, 4, 4, 4),
            8: _C(32, 64, 4, 4, 4),
            9: _C(32, 64, 4, 4, 4),
            12: _C(32, 64, 4, 4, 3),
            16: _C(32, 128, 4, 4, 3),
            24: _C(32, 64, 4, 4, 3),
            32: _C(64, 128, 4, 8, 3),
            48: _C(64, 128, 4, 4, 3),
            64: _C(64, 128, 4, 4, 3),
        },
        # Attention output and GDN out_proj.
        (2560, 4096): {
            1: _C(16, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(32, 128, 1, 4, 4),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 4),
            8: _C(32, 128, 1, 4, 4),
            9: _C(32, 128, 1, 4, 4),
            12: _C(32, 128, 1, 4, 4),
            16: _C(32, 128, 1, 4, 4),
            24: _C(32, 128, 1, 4, 4),
            32: _C(32, 128, 1, 4, 4),
            48: _C(64, 64, 4, 4, 3),
            64: _C(64, 64, 4, 4, 3),
        },
        # GDN in_proj_ba.
        (64, 2560): {
            2: _C(16, 64, 8, 4, 3),
            3: _C(16, 64, 8, 4, 3),
            4: _C(16, 64, 8, 4, 3),
            6: _C(16, 64, 8, 4, 3),
            8: _C(16, 64, 8, 4, 3),
            9: _C(16, 64, 8, 4, 3),
            12: _C(16, 64, 8, 4, 3),
            16: _C(16, 64, 8, 4, 3),
            24: _C(16, 64, 4, 4, 4),
            32: _C(16, 64, 8, 4, 3),
        },
    },
    "w8a8": {
        # FP8 per-channel layers; (248320, 2560) is the FP8 draft head from
        # draft_lm_head_quantization.
        # LM head.
        (248320, 2560): {
            2: _C(64, 256, 1, 4, 3),
            3: _C(64, 256, 1, 4, 3),
            4: _C(64, 256, 1, 4, 3),
            6: _C(64, 256, 1, 4, 3),
            8: _C(64, 256, 1, 4, 3),
            9: _C(64, 256, 1, 4, 3),
            12: _C(64, 256, 1, 4, 3),
            16: _C(64, 256, 1, 4, 3),
            24: _C(128, 256, 1, 4, 3),
            32: _C(128, 256, 1, 4, 3),
            48: _C(128, 256, 1, 4, 3),
        },
        # MLP gate/up.
        (18432, 2560): {
            1: _C(32, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(128, 256, 1, 4, 3),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 4),
            8: _C(32, 128, 1, 4, 4),
            9: _C(32, 128, 1, 4, 4),
            12: _C(128, 256, 1, 4, 3),
            16: _C(128, 256, 1, 4, 3),
            48: _C(64, 128, 1, 4, 4),
            96: _C(128, 128, 1, 8, 4, block_m=128),
            128: _C(128, 128, 1, 8, 3, block_m=128),
        },
        # GDN in_proj_qkvz.
        (12288, 2560): {
            1: _C(32, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(32, 128, 1, 4, 4),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 4),
            8: _C(32, 128, 1, 4, 4),
            9: _C(32, 128, 1, 4, 4),
            12: _C(32, 128, 1, 4, 4),
            16: _C(32, 128, 1, 4, 4),
            24: _C(64, 128, 1, 4, 4),
            32: _C(64, 128, 1, 4, 4),
            48: _C(128, 128, 1, 4, 4),
            64: _C(128, 128, 1, 4, 4),
            128: _C(128, 128, 1, 4, 3, block_m=64),
        },
        # Attention QKV (with output gate).
        (10240, 2560): {
            1: _C(32, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(64, 128, 1, 4, 4),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 4),
            8: _C(32, 128, 1, 4, 4),
            9: _C(32, 128, 1, 4, 4),
            12: _C(32, 128, 1, 4, 4),
            16: _C(32, 128, 1, 4, 4),
            24: _C(64, 128, 1, 4, 4),
            32: _C(64, 128, 1, 4, 4),
            48: _C(64, 128, 1, 4, 4),
            64: _C(64, 128, 1, 4, 4),
            96: _C(128, 256, 1, 4, 3, block_m=64),
            128: _C(128, 128, 1, 4, 3, block_m=64),
        },
        # MLP down.
        (2560, 9216): {
            1: _C(32, 256, 1, 4, 4),
            2: _C(32, 256, 1, 4, 4),
            3: _C(32, 256, 1, 4, 4),
            4: _C(32, 256, 1, 4, 4),
            6: _C(32, 256, 1, 4, 4),
            8: _C(32, 256, 1, 4, 4),
            9: _C(32, 256, 1, 4, 4),
            12: _C(32, 256, 1, 4, 4),
            16: _C(32, 256, 1, 4, 4),
            24: _C(32, 256, 1, 4, 4),
            32: _C(32, 256, 1, 4, 4),
            48: _C(64, 128, 4, 4, 3),
            64: _C(64, 128, 4, 4, 3),
            96: _C(64, 128, 2, 4, 4, block_m=64),
        },
        # Attention output and GDN out_proj.
        (2560, 4096): {
            1: _C(32, 256, 1, 4, 4),
            2: _C(32, 256, 1, 4, 4),
            3: _C(32, 256, 1, 4, 4),
            4: _C(32, 256, 1, 4, 4),
            6: _C(32, 256, 1, 4, 4),
            8: _C(32, 256, 1, 4, 4),
            9: _C(32, 256, 1, 4, 4),
            12: _C(32, 256, 1, 4, 4),
            16: _C(32, 256, 1, 4, 4),
            24: _C(32, 256, 1, 4, 4),
            32: _C(32, 256, 1, 4, 4),
            48: _C(32, 256, 1, 4, 4),
            64: _C(32, 256, 1, 4, 4),
            96: _C(64, 128, 2, 4, 4, block_m=64),
        },
    },
    "w8a16": {
        # FP8 per-channel layers whose input arrives unquantized.
        # MLP gate/up.
        (18432, 2560): {
            1: _C(32, 128, 1, 4, 3),
            2: _C(32, 128, 1, 4, 3),
            3: _C(32, 128, 1, 4, 3),
            4: _C(32, 128, 1, 4, 3),
            6: _C(32, 128, 1, 4, 3),
            8: _C(32, 128, 1, 4, 3),
            9: _C(32, 128, 1, 4, 3),
            12: _C(32, 128, 1, 4, 3),
            16: _C(64, 128, 1, 4, 3),
            24: _C(128, 256, 1, 4, 3),
        },
        # GDN in_proj_qkvz.
        (12288, 2560): {
            1: _C(32, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(32, 128, 1, 4, 4),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 3),
            8: _C(32, 128, 1, 4, 3),
            9: _C(32, 128, 1, 4, 3),
            12: _C(32, 128, 1, 4, 3),
            16: _C(32, 128, 1, 4, 4),
            24: _C(128, 256, 1, 4, 3),
            32: _C(128, 256, 1, 4, 3),
        },
        # Attention QKV (with output gate).
        (10240, 2560): {
            1: _C(32, 128, 1, 4, 4),
            2: _C(32, 128, 1, 4, 4),
            3: _C(32, 128, 1, 4, 4),
            4: _C(32, 128, 1, 4, 4),
            6: _C(32, 128, 1, 4, 4),
            8: _C(32, 128, 1, 4, 4),
            9: _C(32, 128, 1, 4, 4),
            12: _C(32, 128, 1, 4, 4),
            16: _C(32, 128, 1, 4, 4),
            24: _C(64, 128, 1, 4, 4),
            32: _C(64, 128, 1, 4, 4),
        },
        # MLP down.
        (2560, 9216): {
            1: _C(32, 128, 4, 4, 4),
            2: _C(32, 256, 2, 4, 3),
            3: _C(32, 256, 2, 4, 3),
            4: _C(32, 256, 2, 4, 3),
            6: _C(32, 256, 2, 4, 3),
            8: _C(32, 256, 2, 4, 3),
            9: _C(32, 256, 2, 4, 3),
            12: _C(32, 256, 2, 4, 3),
            16: _C(32, 256, 2, 4, 3),
            24: _C(64, 128, 4, 4, 3),
            32: _C(64, 128, 4, 4, 3),
        },
        # Attention output and GDN out_proj.
        (2560, 4096): {
            1: _C(32, 256, 1, 4, 4),
            2: _C(32, 256, 1, 4, 4),
            3: _C(32, 256, 1, 4, 4),
            4: _C(32, 256, 1, 4, 4),
            6: _C(32, 256, 1, 4, 4),
            8: _C(32, 256, 1, 4, 4),
            9: _C(32, 256, 1, 4, 4),
            12: _C(32, 256, 1, 4, 4),
            16: _C(32, 256, 1, 4, 4),
            24: _C(64, 128, 4, 4, 3),
            32: _C(64, 128, 4, 4, 3),
        },
    },
}

TRITON_SKINNY_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[str, dict[tuple[int, int], TritonSkinnyGemmPlan]]
] = {
    (12, 0): SM120_TRITON_SKINNY_GEMM_PLANS,
}


def get_triton_skinny_gemm_plan(
    mode: SkinnyGemmMode, n: int, k: int
) -> TritonSkinnyGemmPlan | None:
    """Return the token-count plan of `mode` for an `(N, K)` weight on this
    device, or None. Batch-invariant runs keep the default kernels."""
    if envs.VLLM_BATCH_INVARIANT:
        return None
    plans = TRITON_SKINNY_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability()
    )
    if plans is None:
        return None
    return plans.get(mode, {}).get((n, k))


def select_triton_skinny_gemm_config(
    plan: TritonSkinnyGemmPlan, m: int
) -> TritonSkinnyGemmConfig | None:
    """The config `plan` gives to `m` tokens, or None for the default kernel."""
    for bucket in TOKEN_COUNT_BUCKETS:
        if bucket >= m:
            return plan.get(bucket)
    return None
