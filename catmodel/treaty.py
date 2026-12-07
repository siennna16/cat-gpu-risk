"""Catastrophe excess-of-loss (Cat XoL) layer analysis on an occurrence basis.

Indicative technical pricing uses a standard-deviation loading:

    technical premium = (EL + k * sd) / (1 - expense ratio)
    rate on line (ROL) = technical premium / limit

This is a teaching simplification. Real treaty pricing also reflects capital
cost, reinstatement premiums, the reinsurer's portfolio, model blending and
market conditions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Layer:
    name: str
    attachment: float
    limit: float
    reinstatements: int = 1

    def as_tuple(self):
        return (self.attachment, self.limit, self.reinstatements)

    def label(self, unit=1e6):
        return f"{self.limit/unit:,.0f}m xs {self.attachment/unit:,.0f}m"


def layer_table(ylt, layers, risk_load_k=0.25, expense_ratio=0.10) -> pd.DataFrame:
    """Expected loss and indicative pricing per layer. ``ylt`` must have been run with these layers."""
    rows = []
    for j, ly in enumerate(layers):
        ann = ylt.layer_agg[:, j]
        el = ann.mean()
        sd = ann.std(ddof=1)
        premium = (el + risk_load_k * sd) / (1 - expense_ratio)
        rows.append(
            {
                "layer": ly.name,
                "structure": ly.label(),
                "attachment": ly.attachment,
                "limit": ly.limit,
                "reinstatements": ly.reinstatements,
                "expected_loss": el,
                "loss_on_line": el / ly.limit,
                "prob_attach": float((ylt.annual_max > ly.attachment).mean()),
                "prob_exhaust_occ": float((ylt.annual_max >= ly.attachment + ly.limit).mean()),
                "attach_return_period": 1 / max((ylt.annual_max > ly.attachment).mean(), 1 / ylt.n_years),
                "sd_layer_loss": sd,
                "indicative_premium": premium,
                "indicative_ROL": premium / ly.limit,
            }
        )
    return pd.DataFrame(rows)


def grid_layers(attachments, limits, reinstatements=1):
    """Every (attachment, limit) combination, for the sensitivity heat-map."""
    return [Layer(f"A{a/1e6:.0f}_L{l/1e6:.0f}", a, l, reinstatements) for a in attachments for l in limits]


def grid_matrix(ylt, attachments, limits, value="expected_loss"):
    """Turn a grid run into an (attachment x limit) DataFrame of EL or loss-on-line."""
    el = ylt.layer_agg.mean(axis=0).reshape(len(attachments), len(limits))
    if value == "loss_on_line":
        el = el / np.asarray(limits)[None, :]
    return pd.DataFrame(el, index=pd.Index(attachments, name="attachment"), columns=pd.Index(limits, name="limit"))
