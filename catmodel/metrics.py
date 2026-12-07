"""Risk metrics from a simulated Year Loss Table. Runs on NumPy (results are small)."""
from __future__ import annotations

import numpy as np
import pandas as pd

RETURN_PERIODS = [2, 5, 10, 25, 50, 100, 200, 250, 500, 1000]


def var(x, rp):
    """Loss exceeded with annual probability 1/rp (the 1-in-rp-year loss)."""
    return float(np.quantile(x, 1 - 1 / rp))


def tvar(x, rp):
    """Average loss in years at or beyond the 1-in-rp-year loss (Tail VaR / Expected Shortfall)."""
    v = var(x, rp)
    return float(x[x >= v].mean())


def ep_table(ylt, return_periods=RETURN_PERIODS) -> pd.DataFrame:
    rows = []
    for rp in return_periods:
        if rp > ylt.n_years:
            continue
        rows.append(
            {
                "return_period": rp,
                "exceedance_prob": 1 / rp,
                "OEP": var(ylt.annual_max, rp),
                "AEP": var(ylt.annual_agg, rp),
                "TVaR_AEP": tvar(ylt.annual_agg, rp),
            }
        )
    return pd.DataFrame(rows)


def ep_curve(x, n_points=400):
    """Full empirical EP curve (for plotting): return periods vs losses."""
    s = np.sort(x)[::-1]
    n = len(s)
    rp = n / np.arange(1, n + 1)
    pick = np.unique(np.geomspace(1, n, n_points).astype(int)) - 1
    return rp[pick], s[pick]


def summary(ylt) -> dict:
    agg = ylt.annual_agg
    aal = float(agg.mean())
    return {
        "years_simulated": ylt.n_years,
        "occurrences_simulated": ylt.n_occurrences,
        "AAL": aal,
        "AAL_std_error": float(agg.std(ddof=1) / np.sqrt(len(agg))),
        "annual_std": float(agg.std(ddof=1)),
        "OEP_100": var(ylt.annual_max, 100),
        "OEP_200": var(ylt.annual_max, 200),
        "AEP_100": var(agg, 100),
        "AEP_200": var(agg, 200),
        "VaR_99.5_AEP": var(agg, 200),
        "TVaR_99_AEP": tvar(agg, 100),
        "TVaR_99.5_AEP": tvar(agg, 200),
    }


def peril_contribution(ylt, rp=200) -> pd.DataFrame:
    """Share of AAL vs share of the tail (years beyond the 1-in-rp AEP) by peril.

    The tail share is a co-TVaR allocation: the average loss from each peril in
    the years where the total loss is at or above the 1-in-rp level.
    """
    agg = ylt.annual_agg
    tail = agg >= var(agg, rp)
    aal = ylt.peril_agg.mean(axis=0)
    co_tvar = ylt.peril_agg[tail].mean(axis=0)
    return pd.DataFrame(
        {
            "peril": ylt.perils,
            "AAL": aal,
            "AAL_share": aal / aal.sum(),
            f"coTVaR_{rp}": co_tvar,
            f"tail_share_{rp}": co_tvar / co_tvar.sum(),
        }
    )
