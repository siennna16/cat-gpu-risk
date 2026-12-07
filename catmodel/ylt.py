"""Monte Carlo year simulation: ELT -> Year Loss Table (YLT).

For each simulated year:
  1. draw the number of loss-causing events, N ~ Poisson(total rate);
  2. pick which events happen, in proportion to their rates;
  3. draw each event's loss from a Beta distribution around its ELT mean
     (secondary uncertainty), scaled by the event's exposed value;
  4. reduce per year: aggregate loss (sum, for AEP/AAL), largest loss
     (max, for OEP) and, optionally, losses to a set of XoL layers.

Everything is vectorised over all occurrences in a batch of years, so it runs
as a handful of large array operations - which is what a GPU is good at.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backend import Timer
from .catalogue import PERILS


@dataclass
class YLTResult:
    n_years: int
    annual_agg: np.ndarray  # (n_years,) aggregate annual loss  -> AEP, AAL
    annual_max: np.ndarray  # (n_years,) largest single event    -> OEP
    peril_agg: np.ndarray  # (n_years, n_perils)
    layer_agg: np.ndarray | None = None  # (n_years, n_layers) annual layer loss after aggregate cap
    seconds: float = 0.0
    n_occurrences: int = 0
    backend: str = ""
    peak_mem_mb: float | None = None
    perils: list = field(default_factory=lambda: list(PERILS))


def beta_params(mean_ratio, sd_ratio):
    """Method-of-moments Beta parameters, with the variance capped to stay valid."""
    m = np.clip(mean_ratio, 1e-6, 1 - 1e-6)
    s = np.minimum(sd_ratio, 0.95 * np.sqrt(m * (1 - m)))
    k = m * (1 - m) / s**2 - 1
    return np.maximum(m * k, 1e-2), np.maximum((1 - m) * k, 1e-2)


def simulate(
    be,
    elt: pd.DataFrame,
    n_years: int = 100_000,
    layers=None,
    batch_occurrences: int = 20_000_000,
    secondary_uncertainty: bool = True,
):
    """Simulate ``n_years`` on backend ``be``.

    ``layers`` is an optional list of (attachment, limit, reinstatements) on an
    occurrence basis; the annual layer loss is capped at limit x (1 + reinstatements).
    Years are processed in batches so memory stays bounded for any ``n_years``.
    """
    xp = be.xp
    rates = elt["rate"].values
    lam = float(rates.sum())
    cum_p = be.asarray(np.cumsum(rates) / lam, dtype=None)

    exposed = be.asarray(elt["exposed_value"].values)
    mean_ratio = elt["mean_loss"].values / elt["exposed_value"].values
    sd_ratio = elt["sd_loss"].values / elt["exposed_value"].values
    a_np, b_np = beta_params(mean_ratio, sd_ratio)
    a, b = be.asarray(a_np), be.asarray(b_np)
    mean_loss = be.asarray(elt["mean_loss"].values)
    peril_id = be.asint(elt["peril_id"].values)
    n_perils = len(PERILS)

    if layers:
        att = be.asarray([l[0] for l in layers])
        lim = be.asarray([l[1] for l in layers])
        agg_cap = be.asarray([l[1] * (1 + l[2]) for l in layers])
        n_layers = len(layers)
    else:
        n_layers = 0

    # Size year batches so (occurrences x layers) stays under the memory budget.
    per_year = lam * max(1, n_layers)
    batch_years = int(max(1_000, min(n_years, batch_occurrences / per_year)))

    agg_parts, max_parts, peril_parts, layer_parts = [], [], [], []
    n_occ_total = 0
    be.reset_memory_peak()
    with Timer(be) as t:
        for y0 in range(0, n_years, batch_years):
            ny = min(batch_years, n_years - y0)
            counts = be.poisson(lam, ny)
            year_idx = be.repeat(be.arange(ny), counts)
            n_occ = int(year_idx.shape[0])
            n_occ_total += n_occ
            # Which event? Inverse-CDF on cumulative rates.
            ev = be.searchsorted(cum_p, be.uniform(n_occ))
            ev = xp.clip(ev, 0, len(rates) - 1)
            if secondary_uncertainty:
                loss = be.beta(a[ev], b[ev]) * exposed[ev]
            else:
                loss = mean_loss[ev]

            agg_parts.append(be.to_numpy(be.segment_sum(year_idx, loss, ny)))
            max_parts.append(be.to_numpy(be.segment_max(year_idx, loss, ny, counts)))
            key = year_idx * n_perils + peril_id[ev]
            peril_parts.append(be.to_numpy(be.segment_sum(key, loss, ny * n_perils)).reshape(ny, n_perils))

            if n_layers:
                occ_layer = xp.clip(loss[:, None] - att[None, :], 0.0, None)
                occ_layer = xp.minimum(occ_layer, lim[None, :])
                ann = be.segment_sum(year_idx, occ_layer, ny, counts=counts)
                ann = xp.minimum(ann, agg_cap[None, :])
                layer_parts.append(be.to_numpy(ann))

    return YLTResult(
        n_years=n_years,
        annual_agg=np.concatenate(agg_parts).astype(float),
        annual_max=np.concatenate(max_parts).astype(float),
        peril_agg=np.concatenate(peril_parts).astype(float),
        layer_agg=np.concatenate(layer_parts).astype(float) if n_layers else None,
        seconds=t.seconds,
        n_occurrences=n_occ_total,
        backend=f"{be.name}-{be.device}",
        peak_mem_mb=be.memory_peak_mb(),
    )
