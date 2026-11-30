# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measured plans for the Triton small-M FP8 GEMM (`triton_small_m_fp8.py`).

Plans are keyed by device (capability and SM count), local `(N, K)` weight
shape and token count. A token count M runs the config of the smallest
measured count that is >= M, if that count has an entry; every other case
keeps CUTLASS. An entry is kept only where the Triton kernel beats CUTLASS by
at least 3% under CUDA graph replay with the weights rotated past L2, and the
token counts it serves between measured ones were checked not to lose
(`benchmarks/kernels/benchmark_triton_small_m_fp8.py`).
"""

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units

from .triton_small_m_fp8 import SmallMFp8Config

SmallMFp8Plan = dict[int, SmallMFp8Config]

TOKEN_COUNT_BUCKETS = (1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128)

_C = SmallMFp8Config

# RTX PRO 6000 Blackwell Max-Q (SM120, 188 SMs, 300 W), measured on the
# Qwen3.5-4B per-channel FP8 local shapes at TP=1. Counts of the form 3n are
# MTP verify steps with two draft tokens. Other SM120 parts (e.g. the 170-SM
# RTX 5090) are not covered until measured.
RTX_PRO_6000_PLANS: dict[tuple[int, int], SmallMFp8Plan] = {
    # FP8 draft LM head (draft_lm_head_quantization).
    (248320, 2560): {
        1: _C(64, 256, 1, 4, 3),
        2: _C(64, 256, 1, 4, 3),
        3: _C(128, 256, 1, 4, 3),
        4: _C(128, 256, 1, 4, 3),
        6: _C(128, 256, 1, 4, 3),
        8: _C(128, 256, 1, 4, 3),
        9: _C(128, 256, 1, 4, 3),
        12: _C(128, 256, 1, 4, 3),
        16: _C(128, 256, 1, 4, 3),
        24: _C(128, 256, 1, 4, 3),
        32: _C(128, 256, 1, 4, 3),
        48: _C(128, 256, 1, 4, 3),
        64: _C(128, 256, 1, 4, 3),
        96: _C(128, 128, 1, 4, 3, block_m=128),
        128: _C(128, 128, 1, 4, 3, block_m=128),
    },
    # MLP gate/up.
    (18432, 2560): {
        1: _C(128, 256, 1, 4, 3),
        2: _C(128, 256, 1, 4, 3),
        3: _C(128, 256, 1, 4, 3),
        4: _C(128, 256, 1, 4, 3),
        6: _C(128, 256, 1, 4, 3),
        8: _C(128, 256, 1, 4, 3),
        9: _C(128, 256, 1, 4, 3),
        12: _C(128, 256, 1, 4, 3),
        16: _C(128, 256, 1, 4, 3),
        24: _C(128, 128, 1, 4, 3),
        32: _C(128, 128, 1, 4, 3),
        48: _C(128, 128, 1, 4, 3),
        64: _C(128, 128, 1, 4, 3),
        96: _C(128, 128, 1, 8, 3, block_m=128),
        128: _C(128, 128, 1, 8, 3, block_m=128),
    },
    # GDN in_proj_qkvz.
    (12288, 2560): {
        1: _C(32, 128, 1, 4, 4),
        2: _C(32, 128, 1, 4, 4),
        3: _C(32, 128, 1, 4, 4),
        4: _C(32, 128, 1, 4, 4),
        6: _C(32, 128, 1, 4, 4),
        8: _C(64, 128, 1, 4, 4),
        9: _C(64, 128, 1, 4, 4),
        12: _C(64, 128, 1, 4, 4),
        16: _C(32, 128, 1, 4, 4),
        24: _C(128, 128, 1, 4, 4),
        32: _C(128, 128, 1, 4, 4),
        48: _C(128, 128, 1, 4, 4),
        64: _C(128, 128, 1, 4, 4),
        96: _C(64, 128, 1, 4, 3),
        128: _C(128, 128, 1, 4, 3),
    },
    # Attention QKV (with output gate).
    (10240, 2560): {
        1: _C(32, 128, 1, 4, 4),
        2: _C(64, 128, 1, 4, 4),
        3: _C(64, 128, 1, 4, 4),
        4: _C(32, 128, 1, 4, 4),
        6: _C(32, 128, 1, 4, 4),
        8: _C(64, 128, 1, 4, 4),
        9: _C(64, 128, 1, 4, 4),
        12: _C(32, 128, 1, 4, 4),
        16: _C(64, 128, 1, 4, 4),
        24: _C(64, 128, 1, 4, 4),
        32: _C(64, 128, 1, 4, 4),
        48: _C(64, 128, 1, 4, 4),
        64: _C(128, 128, 1, 4, 4),
        96: _C(128, 128, 1, 4, 3, block_m=64),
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
        32: _C(32, 256, 2, 4, 4),
        48: _C(64, 128, 4, 4, 4),
        64: _C(64, 128, 4, 4, 3),
        96: _C(128, 128, 4, 8, 3),
        128: _C(128, 128, 4, 8, 3),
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
        96: _C(64, 128, 2, 4, 4),
    },
}

SMALL_M_FP8_PLANS_BY_DEVICE: dict[
    tuple[tuple[int, int], int], dict[tuple[int, int], SmallMFp8Plan]
] = {
    ((12, 0), 188): RTX_PRO_6000_PLANS,
}


def get_small_m_fp8_plan(n: int, k: int) -> SmallMFp8Plan | None:
    """Return the token-count plan for an `(N, K)` weight on this device, or
    None. Batch-invariant runs keep CUTLASS."""
    if envs.VLLM_BATCH_INVARIANT:
        return None
    capability = current_platform.get_device_capability()
    if capability is None:
        return None
    plans = SMALL_M_FP8_PLANS_BY_DEVICE.get(
        ((capability.major, capability.minor), num_compute_units())
    )
    return None if plans is None else plans.get((n, k))


def select_small_m_fp8_config(plan: SmallMFp8Plan, m: int) -> SmallMFp8Config | None:
    """The config `plan` gives to `m` tokens, or None for CUTLASS."""
    for bucket in TOKEN_COUNT_BUCKETS:
        if bucket >= m:
            return plan.get(bucket)
    return None
