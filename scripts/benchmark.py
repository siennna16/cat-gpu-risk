"""CPU vs GPU benchmark for the three compute stages of the model.

    python scripts/benchmark.py                 # every backend found on this machine
    python scripts/benchmark.py --quick         # smaller sizes, for a laptop
    python scripts/benchmark.py --backends numpy torch-cuda

Stages
  elt   events x locations hazard/vulnerability/financial calculation
  ylt   Monte Carlo year simulation (frequency, event choice, secondary uncertainty)
  grid  YLT plus 100 Cat XoL layers evaluated per occurrence

Each timing synchronises the device before and after, discards one warm-up run,
and reports the median of the repeats.
"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catmodel import available_backends, build_elt, get_backend, make_event_catalogue, make_portfolio, simulate  # noqa: E402
from catmodel.treaty import grid_layers  # noqa: E402

M = 1e6
GRID = [l.as_tuple() for l in grid_layers([100 * M * i for i in range(1, 11)], [100 * M * i for i in range(1, 11)])]

SIZES = {
    "full": {"elt": [1_000, 5_000, 20_000, 50_000], "ylt": [10_000, 100_000, 1_000_000, 10_000_000], "grid": [10_000, 100_000, 1_000_000, 5_000_000]},
    "quick": {"elt": [1_000, 5_000, 20_000], "ylt": [10_000, 100_000, 1_000_000], "grid": [10_000, 100_000, 1_000_000]},
}
# CPU backends get slow at the largest sizes; skip those unless --all-sizes.
CPU_CAP = {"elt": 50_000, "ylt": 10_000_000, "grid": 1_000_000}


def device_name(bn):
    if bn == "torch-cuda":
        import torch

        return torch.cuda.get_device_name(0)
    return f"{platform.processor() or platform.machine()} ({__import__('os').cpu_count()} cores)"


def time_it(fn, repeats):
    fn()  # warm-up (CUDA context, kernel compilation, caches)
    ts, mem = [], None
    for _ in range(repeats):
        s, mem = fn()
        ts.append(s)
    return float(np.median(ts)), mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--all-sizes", action="store_true")
    ap.add_argument("--out", default="results/benchmark")
    args = ap.parse_args()

    backends = args.backends or available_backends()
    sizes = SIZES["quick" if args.quick else "full"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cat = make_event_catalogue(20_000)
    base_pf = make_portfolio(5_000)
    rows = []
    for bn in backends:
        be = get_backend(bn, seed=1)
        dev = device_name(bn)
        is_gpu = bn == "torch-cuda"
        elt = build_elt(be, base_pf, cat)

        for stage in ["elt", "ylt", "grid"]:
            for n in sizes[stage]:
                if not is_gpu and not args.all_sizes and n > CPU_CAP[stage]:
                    continue
                reps = 1 if n >= 1_000_000 else args.repeats
                if stage == "elt":
                    pf = make_portfolio(n)

                    def fn(pf=pf):
                        be.reset_memory_peak()
                        _, s = build_elt(be, pf, cat, chunk_size=2048 if is_gpu else 256, return_timing=True)
                        return s, be.memory_peak_mb()

                    work = len(cat) * n
                else:

                    def fn(n=n, stage=stage):
                        r = simulate(be, elt, n, layers=GRID if stage == "grid" else None)
                        return r.seconds, r.peak_mem_mb

                    work = n
                secs, mem = time_it(fn, reps)
                rows.append(dict(backend=bn, device=dev, stage=stage, size=n, work_units=work, seconds=secs, peak_gpu_mem_mb=mem))
                print(f"{bn:11s} {stage:5s} size={n:>11,}  {secs:9.3f}s" + (f"  peak {mem:,.0f} MB" if mem else ""), flush=True)

    df = pd.DataFrame(rows)
    base = df[df.backend == "numpy"].set_index(["stage", "size"])["seconds"]
    df["speedup_vs_numpy"] = [base.get((r.stage, r.size), np.nan) / r.seconds for r in df.itertuples()]
    df.to_csv(out / "benchmark.csv", index=False)
    print(df.to_string(index=False))

    # chart: runtime vs problem size, one panel per stage
    labels = {"elt": "ELT: locations (x 20k events)", "ylt": "YLT: simulated years", "grid": "YLT + 100 XoL layers: years"}
    colours = {"numpy": "#6b7280", "torch-cpu": "#f59e0b", "torch-cuda": "#16a34a"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, stage in zip(axes, ["elt", "ylt", "grid"]):
        for bn, g in df[df.stage == stage].groupby("backend"):
            ax.plot(g["size"], g["seconds"], "o-", color=colours.get(bn, "#111827"), lw=2, label=bn)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(labels[stage], fontsize=9)
        ax.set_ylabel("seconds (log)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color="#e5e7eb")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Runtime by backend and problem size", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "benchmark.png", dpi=160)
    print(f"saved {out/'benchmark.csv'} and {out/'benchmark.png'}")


if __name__ == "__main__":
    main()
