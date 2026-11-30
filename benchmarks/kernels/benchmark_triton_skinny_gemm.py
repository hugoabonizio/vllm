# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune Triton skinny GEMM plans (`triton_skinny_gemm_plans.py`) on this GPU.

For each `(N, K)` weight and token count, sweeps tile configs and times the
fastest against the default kernel: cuBLAS for "bf16", CUTLASS for "w8a8" and
activation quantization plus CUTLASS for "w8a16", which replaces both. Times
are taken under CUDA graph replay, cycling through enough weight copies to
defeat L2 reuse. Prints one JSON line per measurement, then the plan entries
that beat the default kernel by at least `--min-speedup`.

    python benchmarks/kernels/benchmark_triton_skinny_gemm.py --mode w8a8 \
        --shapes 18432x2560 2560x9216 --m 1 2 3 4 6 8 9 12 16
"""

import argparse
import itertools
import json
from collections.abc import Callable

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.triton_skinny_gemm import (
    TritonSkinnyGemmConfig,
    triton_skinny_gemm,
)
from vllm.model_executor.kernels.linear.triton_skinny_gemm_plans import (
    TOKEN_COUNT_BUCKETS,
)

FP8_DTYPE = torch.float8_e4m3fn


def time_us(fn: Callable[[int], object], copies: int, reps: int = 10) -> float:
    for i in range(copies):
        fn(i)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            for i in range(copies):
                fn(i)
    graph.replay()
    times = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000 / (reps * copies))
    return min(times)


def candidate_configs(mode: str, n: int, k: int, m: int):
    if mode == "bf16":
        space = itertools.product(
            [16, 32, 64, 128, 256], [64, 128], [1, 2, 4, 8, 10, 20], [4, 8], [3, 4]
        )
        configs = [
            TritonSkinnyGemmConfig(bn, bk, sk, nw, st)
            for bn, bk, sk, nw, st in space
            if bn * bk <= 256 * 128
        ]
    else:
        block_ms = [None, 64, 128] if mode == "w8a8" and m > 64 else [None]
        space = itertools.product(
            [32, 64, 128],
            [128, 256],
            [1, 2, 4, 8],
            [4, 8] if m > 64 else [4],
            [3, 4],
            block_ms,
        )
        configs = [TritonSkinnyGemmConfig(*args) for args in space]
    # Split-K partials of a very wide N cost more traffic than they save.
    return [
        c
        for c in configs
        if k % (c.block_k * c.split_k) == 0 and not (c.split_k > 1 and n >= 65536)
    ]


def measure(mode: str, x: torch.Tensor, weights: list, scales: list) -> dict:
    """Time the default kernel and the fastest valid config for `x`."""
    (m, k), n = x.shape, weights[0].shape[0]
    copies = len(weights)
    x_q, x_s = ops.scaled_fp8_quant(x, None, use_per_token_if_dynamic=True)

    def default(i: int) -> torch.Tensor:
        if mode == "bf16":
            return F.linear(x, weights[i])
        a, a_s = x_q, x_s
        if mode == "w8a16":
            a, a_s = ops.scaled_fp8_quant(x, None, use_per_token_if_dynamic=True)
        return ops.cutlass_scaled_mm(
            a,
            weights[i].t(),
            scale_a=a_s,
            scale_b=scales[i][:, None],
            out_dtype=torch.bfloat16,
        )

    def run(config: TritonSkinnyGemmConfig, i: int) -> torch.Tensor:
        if mode == "bf16":
            return triton_skinny_gemm(x, weights[i], config, "bf16")
        if mode == "w8a8":
            return triton_skinny_gemm(
                x_q, weights[i], config, "w8a8", x_s.view(-1), scales[i]
            )
        return triton_skinny_gemm(x, weights[i], config, "w8a16", w_scale=scales[i])

    ref = default(0).float()
    # W8A16 skips the activation rounding, so it differs more from the default.
    tolerance = 5e-2 if mode == "w8a16" else 1e-2
    best = None
    for config in candidate_configs(mode, n, k, m):
        try:
            out = run(config, 0).float()
        except Exception:  # Out of shared memory or registers.
            continue
        if ((out - ref).norm() / ref.norm()).item() > tolerance:
            continue
        us = time_us(lambda i, c=config: run(c, i), copies)
        if best is None or us < best[0]:
            best = (us, config)
    default_us = time_us(default, copies)
    return {
        "mode": mode,
        "n": n,
        "k": k,
        "m": m,
        "default_us": round(default_us, 2),
        "triton_us": None if best is None else round(best[0], 2),
        "speedup": 0.0 if best is None else round(default_us / best[0], 3),
        "config": None if best is None else best[1],
    }


def sweep(mode: str, n: int, k: int, token_counts: list[int]):
    bytes_per_weight = n * k * (2 if mode == "bf16" else 1)
    l2_bytes = torch.cuda.get_device_properties().L2_cache_size
    copies = max(1, min(64, 2 * l2_bytes // bytes_per_weight + 1))
    weights, scales = [], []
    for _ in range(copies):
        w = torch.randn(n, k, device="cuda") * 0.05
        if mode == "bf16":
            weights.append(w.to(torch.bfloat16))
            scales.append(None)
        else:
            scale = w.abs().amax(dim=1) / 448.0
            weights.append((w / scale[:, None]).to(FP8_DTYPE))
            scales.append(scale)
    for m in token_counts:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        yield measure(mode, x, weights, scales)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["bf16", "w8a8", "w8a16"], required=True)
    parser.add_argument("--shapes", nargs="+", required=True, help="NxK weights")
    parser.add_argument(
        "--m", type=int, nargs="+", default=list(TOKEN_COUNT_BUCKETS[:13])
    )
    parser.add_argument("--min-speedup", type=float, default=1.03)
    args = parser.parse_args()

    plans: dict[tuple[int, int], dict[int, TritonSkinnyGemmConfig]] = {}
    for shape in args.shapes:
        n, k = (int(v) for v in shape.split("x"))
        for row in sweep(args.mode, n, k, args.m):
            print(json.dumps({**row, "config": repr(row["config"])}), flush=True)
            if row["speedup"] >= args.min_speedup:
                plans.setdefault((n, k), {})[row["m"]] = row["config"]
    print(f"# {args.mode} plan entries (speedup >= {args.min_speedup}):")
    for (n, k), plan in plans.items():
        print(f"({n}, {k}): {{")
        for m, config in plan.items():
            print(f"    {m}: {config},")
        print("},")


if __name__ == "__main__":
    main()
