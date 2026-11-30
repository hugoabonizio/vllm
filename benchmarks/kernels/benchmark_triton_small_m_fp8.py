# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune and check the Triton small-M FP8 plans (`triton_small_m_fp8_plans.py`).

Both modes time per-channel FP8 W8A8 GEMMs with bf16 output against
`cutlass_scaled_mm` under CUDA graph replay, rotating through enough weight
copies to exceed twice the L2 cache, so every weight is read from DRAM.

`--mode tune` sweeps tile configs at the bucket token counts and prints the
plan entries that beat CUTLASS by at least `--min-speedup`:

    python benchmarks/kernels/benchmark_triton_small_m_fp8.py --mode tune \
        --shapes 18432x2560 2560x9216

`--mode verify` times what this device's plans select at every token count
from 1 to the largest planned one, including the counts between measured
buckets, and reports any that lose to CUTLASS.
"""

import argparse
import itertools
import json
from collections.abc import Callable

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.triton_small_m_fp8 import (
    SmallMFp8Config,
    triton_small_m_fp8_mm,
)
from vllm.model_executor.kernels.linear.scaled_mm.triton_small_m_fp8_plans import (
    TOKEN_COUNT_BUCKETS,
    get_small_m_fp8_plan,
    select_small_m_fp8_config,
)

FP8_DTYPE = torch.float8_e4m3fn
OUT_DTYPE = torch.bfloat16
MAX_COPIES = 4096


def time_us(fn: Callable[[int], object], copies: int) -> float:
    reps = max(1, 512 // copies)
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


class Problem:
    """FP8 weights of one `(N, K)` shape, rotated past L2."""

    def __init__(self, n: int, k: int):
        l2_bytes = torch.cuda.get_device_properties().L2_cache_size
        self.copies = min(MAX_COPIES, -(-2 * l2_bytes // (n * k)) + 1)
        self.n, self.k = n, k
        self.weights, self.scales = [], []
        for _ in range(self.copies):
            w = torch.randn(n, k, device="cuda") * 0.05
            scale = w.abs().amax(dim=1) / 448.0
            self.weights.append((w / scale[:, None]).to(FP8_DTYPE))
            self.scales.append(scale)

    def inputs(self, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(m, self.k, device="cuda", dtype=torch.bfloat16)
        return ops.scaled_fp8_quant(x, None, use_per_token_if_dynamic=True)

    def cutlass(self, a, a_s, i: int) -> torch.Tensor:
        return ops.cutlass_scaled_mm(
            a,
            self.weights[i].t(),
            scale_a=a_s,
            scale_b=self.scales[i][:, None],
            out_dtype=OUT_DTYPE,
        )

    def triton(self, a, a_s, config: SmallMFp8Config, i: int) -> torch.Tensor:
        return triton_small_m_fp8_mm(
            a, self.weights[i], a_s.view(-1), self.scales[i], config, OUT_DTYPE
        )

    def check(self, a, a_s, config: SmallMFp8Config) -> bool:
        """Whether `config` runs and matches CUTLASS, in the output dtype."""
        ref = self.cutlass(a, a_s, 0)
        try:
            out = self.triton(a, a_s, config, 0)
        except Exception:  # Out of shared memory or registers.
            return False
        assert out.dtype == ref.dtype == OUT_DTYPE
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        return err < 1e-2


def candidate_configs(n: int, k: int, m: int) -> list[SmallMFp8Config]:
    space = itertools.product(
        [32, 64, 128],
        [128, 256],
        [1, 2, 4, 8],
        [4, 8] if m > 64 else [4],
        [3, 4],
        [None, 64, 128] if m > 64 else [None],
    )
    # Split-K partials of a very wide N cost more traffic than they save.
    return [
        c
        for c in (SmallMFp8Config(*args) for args in space)
        if k % (c.block_k * c.split_k) == 0 and not (c.split_k > 1 and n >= 65536)
    ]


def tune(problem: Problem, m: int) -> dict:
    a, a_s = problem.inputs(m)
    cutlass_us = time_us(lambda i: problem.cutlass(a, a_s, i), problem.copies)
    best = None
    for config in candidate_configs(problem.n, problem.k, m):
        if not problem.check(a, a_s, config):
            continue
        us = time_us(lambda i, c=config: problem.triton(a, a_s, c, i), problem.copies)
        if best is None or us < best[0]:
            best = (us, config)
    return {
        "n": problem.n,
        "k": problem.k,
        "m": m,
        "copies": problem.copies,
        "cutlass_us": round(cutlass_us, 2),
        "triton_us": None if best is None else round(best[0], 2),
        "speedup": 0.0 if best is None else round(cutlass_us / best[0], 3),
        "config": best and best[1],
    }


def compare(problem: Problem, m: int, config: SmallMFp8Config) -> tuple[float, float]:
    """CUTLASS and Triton times for `m` tokens with `config`."""
    a, a_s = problem.inputs(m)
    assert problem.check(a, a_s, config), f"{problem.n}x{problem.k} M={m}"
    cutlass_us = time_us(lambda i: problem.cutlass(a, a_s, i), problem.copies)
    triton_us = time_us(lambda i: problem.triton(a, a_s, config, i), problem.copies)
    return cutlass_us, triton_us


def verify(problem: Problem, plan: dict[int, SmallMFp8Config]) -> list[dict]:
    rows = []
    for m in range(1, max(plan) + 1):
        config = select_small_m_fp8_config(plan, m)
        if config is None:
            continue
        cutlass_us, triton_us = compare(problem, m, config)
        rows.append(
            {
                "n": problem.n,
                "k": problem.k,
                "m": m,
                "cutlass_us": round(cutlass_us, 2),
                "triton_us": round(triton_us, 2),
                "speedup": round(cutlass_us / triton_us, 3),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["tune", "verify"], required=True)
    parser.add_argument("--shapes", nargs="+", help="NxK weights (tune)")
    parser.add_argument("--m", type=int, nargs="+", default=list(TOKEN_COUNT_BUCKETS))
    parser.add_argument("--min-speedup", type=float, default=1.03)
    args = parser.parse_args()

    if args.mode == "verify":
        from vllm.model_executor.kernels.linear.scaled_mm import (
            triton_small_m_fp8_plans as plans,
        )

        shapes = [
            s
            for by_device in plans.SMALL_M_FP8_PLANS_BY_DEVICE.values()
            for s in by_device
        ]
        for n, k in dict.fromkeys(shapes):
            plan = get_small_m_fp8_plan(n, k)
            if plan is None:
                print(f"# no plan for ({n}, {k}) on this device")
                continue
            rows = verify(Problem(n, k), plan)
            for row in rows:
                print(json.dumps(row), flush=True)
            losses = [r["m"] for r in rows if r["speedup"] < 1.0]
            print(
                f"# ({n}, {k}): min speedup {min(r['speedup'] for r in rows):.3f}, "
                f"token counts slower than CUTLASS: {losses or 'none'}",
                flush=True,
            )
        return

    for shape in args.shapes:
        n, k = (int(v) for v in shape.split("x"))
        problem = Problem(n, k)
        entries = {}
        for m in args.m:
            row = tune(problem, m)
            print(json.dumps({**row, "config": repr(row["config"])}), flush=True)
            if row["speedup"] >= args.min_speedup:
                entries[m] = row["config"]
        print(f"# ({n}, {k}) plan entries (speedup >= {args.min_speedup}):")
        print(f"({n}, {k}): {{")
        for m, c in entries.items():
            block_m = "" if c.block_m is None else f", block_m={c.block_m}"
            print(
                f"    {m}: _C({c.block_n}, {c.block_k}, {c.split_k}, "
                f"{c.num_warps}, {c.num_stages}{block_m}),"
            )
        print("},", flush=True)


if __name__ == "__main__":
    main()
