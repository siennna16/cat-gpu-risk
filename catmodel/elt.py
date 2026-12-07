"""Hazard -> vulnerability -> financial module, producing an Event Loss Table (ELT).

This is the "events x locations" step: for every stochastic event we compute
the hazard intensity at every location, turn it into a mean damage ratio with
a vulnerability curve, apply the policy deductible and add the losses up.
It is the most compute-heavy step of a cat model and the one that benefits
most from a GPU, because every event-location pair is independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backend import Timer
from .catalogue import PERILS

EARTH_R_KM = 6371.0

# Vulnerability parameters per construction class
# (Light/timber, Masonry, Reinforced concrete, Steel/industrial).
VULN = {
    # TC: MDR = cap * Phi(ln(V / theta) / beta), V in m/s
    "TC": dict(theta=[50.0, 60.0, 75.0, 65.0], beta=0.30, cap=[0.80, 0.60, 0.40, 0.50]),
    # EQ: MDR = cap * Phi((MMI - theta) / sigma)
    "EQ": dict(theta=[9.0, 8.3, 9.3, 9.6], sigma=1.0, cap=[0.80, 0.90, 0.70, 0.60]),
    # FL: MDR = cap * (1 - exp(-depth / d0)), depth in metres
    "FL": dict(d0=[0.8, 1.0, 1.5, 1.2], cap=[0.60, 0.50, 0.40, 0.50]),
}
# Deductible as a share of location TIV, per peril.
DEDUCTIBLE = {"TC": 0.01, "EQ": 0.02, "FL": 0.01}
# Secondary uncertainty: coefficient of variation of location loss, and the
# correlation used to combine location standard deviations into an event sd.
SECONDARY_CV = {"TC": 1.0, "EQ": 1.2, "FL": 0.9}
SD_CORRELATION = 0.2
MIN_EVENT_LOSS = 10_000.0  # events below this are dropped from the ELT


def _haversine_km(xp, lat1, lon1, lat2, lon2):
    """Great-circle distance, broadcasting events (column) against locations (row)."""
    p1, p2 = lat1 * (np.pi / 180), lat2 * (np.pi / 180)
    dphi = p2 - p1
    dlmb = (lon2 - lon1) * (np.pi / 180)
    h = xp.sin(dphi / 2) ** 2 + xp.cos(p1) * xp.cos(p2) * xp.sin(dlmb / 2) ** 2
    return 2 * EARTH_R_KM * xp.arcsin(xp.sqrt(xp.clip(h, 0.0, 1.0)))


def _class_param(be, values, cls):
    """Look up a per-construction-class parameter for every location."""
    return be.asarray(np.asarray(values, dtype=float))[cls]


def _mdr_chunk(be, peril, ev, loc):
    """Mean damage ratio, shape (events_in_chunk, locations)."""
    xp = be.xp
    cls = loc["cls"]
    p = VULN[peril]
    if peril == "TC":
        d = _haversine_km(xp, ev["lat"][:, None], ev["lon"][:, None], loc["lat"][None, :], loc["lon"][None, :])
        rmax = ev["rmax_km"][:, None]
        # Simple radial wind profile: flat inside Rmax, power-law decay outside.
        wind = ev["vmax_ms"][:, None] * xp.clip(rmax / xp.clip(d, 1.0, None), None, 1.0) ** 0.6
        theta = _class_param(be, p["theta"], cls)[None, :]
        cap = _class_param(be, p["cap"], cls)[None, :]
        return cap * be.ndtr(xp.log(xp.clip(wind, 1e-3, None) / theta) / p["beta"])
    if peril == "EQ":
        d = _haversine_km(xp, ev["lat"][:, None], ev["lon"][:, None], loc["lat"][None, :], loc["lon"][None, :])
        r = xp.sqrt(d**2 + ev["depth_km"][:, None] ** 2)
        # Illustrative intensity attenuation (Modified Mercalli Intensity).
        mmi = xp.clip(3.0 + 1.5 * ev["magnitude"][:, None] - 3.0 * xp.log10(r), 1.0, 12.0)
        theta = _class_param(be, p["theta"], cls)[None, :]
        cap = _class_param(be, p["cap"], cls)[None, :]
        return cap * be.ndtr((mmi - theta) / p["sigma"])
    # FL
    # A site floods if it is among the lowest `extent` share of its basin; depth
    # grows linearly from 0 at the flood edge to the event depth at the lowest sites.
    same_basin = ev["basin"][:, None] == loc["basin"][None, :]
    extent = ev["flood_extent"][:, None]
    rel = xp.clip((loc["flood_susc"][None, :] - (1 - extent)) / extent, 0.0, None)
    depth = xp.where(same_basin, ev["flood_depth_m"][:, None] * rel, 0.0 * rel)
    d0 = _class_param(be, p["d0"], cls)[None, :]
    cap = _class_param(be, p["cap"], cls)[None, :]
    return cap * (1 - xp.exp(-depth / d0))


def build_elt(be, portfolio, catalogue: pd.DataFrame, chunk_size: int = 512, return_timing: bool = False):
    """Compute the ELT on backend ``be``.

    Returns a DataFrame with one row per event that produces a loss:
    event_id, zone, peril, rate, mean_loss, sd_loss, exposed_value.
    """
    locs = portfolio.locations
    loc = {
        "lat": be.asarray(locs["lat"].values),
        "lon": be.asarray(locs["lon"].values),
        "tiv": be.asarray(locs["tiv"].values),
        "cls": be.asint(locs["construction"].values),
        "basin": be.asint(locs["flood_basin"].values),
        "flood_susc": be.asarray(locs["flood_susc"].values),
    }
    xp = be.xp
    out = []
    with Timer(be) as t:
        for peril in PERILS:
            sub = catalogue[catalogue["peril"] == peril]
            ded = DEDUCTIBLE[peril]
            cv = SECONDARY_CV[peril]
            for start in range(0, len(sub), chunk_size):
                chunk = sub.iloc[start : start + chunk_size]
                ev = {
                    c: be.asarray(chunk[c].fillna(0.5).values)
                    for c in ["lat", "lon", "vmax_ms", "rmax_km", "magnitude", "depth_km", "flood_depth_m", "flood_extent"]
                }
                ev["basin"] = be.asint(chunk["basin"].values)
                mdr = _mdr_chunk(be, peril, ev, loc)
                # Financial terms: location loss net of a TIV-based deductible.
                loss = xp.clip(mdr - ded, 0.0, None) * loc["tiv"][None, :]
                sd_loc = cv * loss
                mean = be.sum(loss, axis=1)
                sd = SD_CORRELATION * be.sum(sd_loc, axis=1) + (1 - SD_CORRELATION) * xp.sqrt(be.sum(sd_loc**2, axis=1))
                exposed = be.sum(xp.where(loss > 0, loc["tiv"][None, :], 0.0 * loss), axis=1)
                out.append((chunk.index.values, be.to_numpy(mean), be.to_numpy(sd), be.to_numpy(exposed)))

    idx = np.concatenate([o[0] for o in out])
    elt = catalogue.loc[idx, ["event_id", "zone", "zone_id", "peril", "peril_id", "rate"]].copy()
    elt["mean_loss"] = np.concatenate([o[1] for o in out]).astype(float)
    elt["sd_loss"] = np.concatenate([o[2] for o in out]).astype(float)
    elt["exposed_value"] = np.concatenate([o[3] for o in out]).astype(float)
    elt = elt[elt["mean_loss"] > MIN_EVENT_LOSS].reset_index(drop=True)
    return (elt, t.seconds) if return_timing else elt
