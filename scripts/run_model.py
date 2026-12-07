"""End-to-end run: portfolio -> ELT -> YLT -> risk metrics -> Cat XoL analysis -> charts.

    python scripts/run_model.py --backend numpy --years 200000
    python scripts/run_model.py --backend torch-cuda --years 1000000   # on a GPU (e.g. Colab)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catmodel import (  # noqa: E402
    Layer,
    build_elt,
    ep_table,
    get_backend,
    layer_table,
    make_event_catalogue,
    make_portfolio,
    peril_contribution,
    simulate,
    summary,
)
from catmodel.metrics import ep_curve  # noqa: E402
from catmodel.treaty import grid_layers, grid_matrix  # noqa: E402

M = 1e6
PROGRAMME = [
    Layer("Layer 1", 150 * M, 150 * M, 1),
    Layer("Layer 2", 300 * M, 300 * M, 1),
    Layer("Layer 3", 600 * M, 600 * M, 1),
    Layer("Layer 4", 1200 * M, 800 * M, 1),
]
GRID_ATT = [100 * M * i for i in range(1, 11)]  # 100m .. 1,000m
GRID_LIM = [100 * M * i for i in range(1, 11)]  # 100m .. 1,000m

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
PERIL_COLOURS = {"TC": "#2563eb", "EQ": "#dc2626", "FL": "#0d9488"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--years", type=int, default=200_000)
    ap.add_argument("--locations", type=int, default=5_000)
    ap.add_argument("--events", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    be = get_backend(args.backend, seed=args.seed)

    pf = make_portfolio(args.locations)
    cat = make_event_catalogue(args.events)
    elt, t_elt = build_elt(be, pf, cat, return_timing=True)
    print(f"[{args.backend}] ELT: {len(elt):,} loss-causing events from {len(cat):,} x {len(pf.locations):,} in {t_elt:.2f}s")

    ylt = simulate(be, elt, args.years, layers=[l.as_tuple() for l in PROGRAMME])
    print(f"[{args.backend}] YLT: {args.years:,} years, {ylt.n_occurrences:,} occurrences in {ylt.seconds:.2f}s")

    grid = simulate(be, elt, args.years, layers=[l.as_tuple() for l in grid_layers(GRID_ATT, GRID_LIM)])
    print(f"[{args.backend}] Layer grid: {len(GRID_ATT) * len(GRID_LIM)} layers in {grid.seconds:.2f}s")

    sm = summary(ylt)
    sm.update(
        backend=ylt.backend,
        total_tiv=pf.total_tiv,
        n_locations=len(pf.locations),
        n_catalogue_events=len(cat),
        n_elt_events=len(elt),
        loss_causing_event_rate=float(elt["rate"].sum()),
        seconds_elt=t_elt,
        seconds_ylt=ylt.seconds,
        seconds_grid=grid.seconds,
    )
    ep = ep_table(ylt)
    pc = peril_contribution(ylt, 200)
    lt = layer_table(ylt, PROGRAMME)
    el_grid = grid_matrix(grid, GRID_ATT, GRID_LIM)
    lol_grid = grid_matrix(grid, GRID_ATT, GRID_LIM, "loss_on_line")

    (out / "summary.json").write_text(json.dumps(sm, indent=2))
    pf.locations.to_csv(out / "portfolio.csv", index=False)
    elt.to_csv(out / "event_loss_table.csv", index=False)
    ep.to_csv(out / "ep_table.csv", index=False)
    pc.to_csv(out / "peril_contribution.csv", index=False)
    lt.to_csv(out / "layer_analysis.csv", index=False)
    el_grid.to_csv(out / "layer_grid_expected_loss.csv")
    lol_grid.to_csv(out / "layer_grid_loss_on_line.csv")

    # ---- charts ---------------------------------------------------------
    # 1. EP curves
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for x, lab, c in [(ylt.annual_max, "OEP (largest event in year)", "#2563eb"), (ylt.annual_agg, "AEP (all events in year)", "#111827")]:
        rp, loss = ep_curve(x)
        ax.plot(rp, loss / M, lw=2, color=c, label=lab)
    for rp, h in [(100, 0.97), (200, 0.90)]:
        ax.axvline(rp, color=MUTED, lw=0.8, ls="--")
        ax.text(rp, ax.get_ylim()[1] * h, f" 1-in-{rp}", color=MUTED, fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xlim(1, args.years / 10)
    ax.set_xlabel("Return period (years)", color=INK)
    ax.set_ylabel("Gross loss (USD m)", color=INK)
    ax.set_title("Exceedance probability curves - SEA property book", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "charts" / "ep_curves.png", dpi=160)
    plt.close(fig)

    # 2. AAL share vs tail share by peril
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    xs = np.arange(len(pc))
    ax.bar(xs - 0.2, pc["AAL_share"] * 100, 0.38, color="#9ca3af", label="Share of AAL")
    ax.bar(xs + 0.2, pc["tail_share_200"] * 100, 0.38, color=[PERIL_COLOURS[p] for p in pc["peril"]], label="Share of 1-in-200 tail (co-TVaR)")
    for i, r in pc.iterrows():
        ax.text(i - 0.2, r["AAL_share"] * 100 + 1, f"{r['AAL_share']:.0%}", ha="center", fontsize=9, color=INK)
        ax.text(i + 0.2, r["tail_share_200"] * 100 + 1, f"{r['tail_share_200']:.0%}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xs, [{"TC": "Typhoon", "EQ": "Earthquake", "FL": "Flood"}[p] for p in pc["peril"]])
    ax.set_ylabel("%", color=INK)
    ax.set_title("What drives the average vs what drives the tail", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "charts" / "peril_contribution.png", dpi=160)
    plt.close(fig)

    # 3. Layer expected-loss heat-map
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    data = lol_grid.values * 100
    im = ax.imshow(data, cmap="Blues", origin="lower", aspect="auto")
    ax.set_xticks(range(len(GRID_LIM)), [f"{l/M:.0f}" for l in GRID_LIM])
    ax.set_yticks(range(len(GRID_ATT)), [f"{a/M:.0f}" for a in GRID_ATT])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if data[i, j] > data.max() * 0.55 else INK)
    ax.set_xlabel("Layer limit (USD m)", color=INK)
    ax.set_ylabel("Attachment point (USD m)", color=INK)
    ax.set_title("Reinsurer's expected loss as % of limit (loss on line)", color=INK, loc="left", fontsize=11)
    fig.colorbar(im, ax=ax, label="Loss on line (%)", shrink=0.85)
    fig.tight_layout()
    fig.savefig(out / "charts" / "layer_loss_on_line_grid.png", dpi=160)
    plt.close(fig)

    print(json.dumps({k: (round(v / M, 1) if isinstance(v, float) and v > 1e4 else v) for k, v in sm.items()}, indent=1))
    print(pc.round(3).to_string(index=False))
    print(lt[["layer", "structure", "expected_loss", "loss_on_line", "attach_return_period", "indicative_ROL"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
