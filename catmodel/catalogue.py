"""Synthetic exposure portfolio and stochastic event catalogue for South-East Asia.

Everything in this module is illustrative. The parameters are chosen to give a
plausible-looking regional property book, not to reproduce any vendor model or
any real portfolio. Both generators are deterministic for a given seed.

Perils
------
TC  tropical cyclone (Philippines and Vietnam / South China Sea basins)
EQ  earthquake (Java-Sumatra subduction zone and the Philippine fault system)
FL  riverine / pluvial flood (Chao Phraya basin around Bangkok, Jakarta basin)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PERILS = ["TC", "EQ", "FL"]
PERIL_ID = {p: i for i, p in enumerate(PERILS)}

# Construction classes used by the vulnerability curves.
CLASSES = ["Light / timber", "Masonry", "Reinforced concrete", "Steel / industrial"]

# Exposure clusters: (city, country, lat, lon, spread_km, TIV share, flood basin id)
CLUSTERS = [
    ("Manila", "PH", 14.60, 121.00, 25, 0.22, -1),
    ("Cebu", "PH", 10.30, 123.90, 15, 0.06, -1),
    ("Ho Chi Minh City", "VN", 10.80, 106.70, 20, 0.14, -1),
    ("Hanoi", "VN", 21.00, 105.85, 15, 0.08, -1),
    ("Jakarta", "ID", -6.20, 106.85, 25, 0.22, 1),
    ("Surabaya", "ID", -7.25, 112.75, 15, 0.08, -1),
    ("Bangkok", "TH", 13.75, 100.50, 25, 0.20, 0),
]
FLOOD_BASINS = ["Chao Phraya (Bangkok)", "Ciliwung (Jakarta)"]

# Event source zones.
# TC: (name, peril, rate/yr, lat range, lon range, vmax floor m/s, vmax span m/s)
# EQ: (name, peril, rate/yr of M>=5.5, lat range, lon range, Mmin, Mmax)
# FL: (name, peril, rate/yr, basin id, median max depth m, log-sd)
SOURCE_ZONES = [
    ("TC Philippines", "TC", 6.0, (8.0, 19.0), (120.0, 126.5), 25.0, 55.0),
    ("TC Vietnam / SCS", "TC", 3.0, (9.0, 22.0), (105.5, 110.0), 22.0, 48.0),
    ("EQ Java-Sumatra", "EQ", 1.5, (-9.5, -6.0), (105.0, 115.0), 5.5, 8.5),
    ("EQ Philippines", "EQ", 2.0, (6.0, 19.0), (119.5, 126.5), 5.5, 8.3),
    ("FL Chao Phraya", "FL", 0.15, 0, 0.80, 0.60),
    ("FL Jakarta", "FL", 0.30, 1, 0.70, 0.50),
]

KM_PER_DEG = 111.2


@dataclass
class Portfolio:
    """Location-level exposure. All money in USD."""

    locations: pd.DataFrame

    @property
    def total_tiv(self) -> float:
        return float(self.locations["tiv"].sum())


def make_portfolio(n_locations: int = 5_000, total_tiv: float = 40e9, seed: int = 7) -> Portfolio:
    """Scatter ``n_locations`` risks around the exposure clusters.

    TIVs are lognormal and then rescaled so the book adds up to ``total_tiv``.
    """
    rng = np.random.default_rng(seed)
    shares = np.array([c[5] for c in CLUSTERS])
    cluster = rng.choice(len(CLUSTERS), size=n_locations, p=shares / shares.sum())

    lat0 = np.array([c[2] for c in CLUSTERS])[cluster]
    lon0 = np.array([c[3] for c in CLUSTERS])[cluster]
    spread = np.array([c[4] for c in CLUSTERS])[cluster] / KM_PER_DEG
    lat = lat0 + rng.normal(0, 1, n_locations) * spread
    lon = lon0 + rng.normal(0, 1, n_locations) * spread / np.cos(np.radians(lat0))

    # Construction mix: commercial / industrial book, so RC and steel dominate.
    cls = rng.choice(4, size=n_locations, p=[0.10, 0.25, 0.40, 0.25])

    tiv = rng.lognormal(mean=0.0, sigma=1.1, size=n_locations)
    tiv *= total_tiv / tiv.sum()

    basin = np.array([c[6] for c in CLUSTERS])[cluster]
    # Flood susceptibility in [0, 1]: how low-lying the site is within its basin
    # (1 = floods first). Zero outside the modelled basins.
    flood_susc = np.where(basin >= 0, rng.uniform(0.0, 1.0, n_locations), 0.0)

    df = pd.DataFrame(
        {
            "loc_id": np.arange(n_locations),
            "city": np.array([c[0] for c in CLUSTERS])[cluster],
            "country": np.array([c[1] for c in CLUSTERS])[cluster],
            "lat": lat,
            "lon": lon,
            "construction": cls,
            "tiv": tiv,
            "flood_basin": basin,
            "flood_susc": flood_susc,
        }
    )
    return Portfolio(df)


def _truncated_gr(rng, n, mmin, mmax, b=1.0):
    """Sample magnitudes from a truncated Gutenberg-Richter distribution."""
    beta = b * np.log(10)
    u = rng.uniform(size=n)
    c = 1 - np.exp(-beta * (mmax - mmin))
    return mmin - np.log(1 - u * c) / beta


def make_event_catalogue(n_events: int = 20_000, seed: int = 11) -> pd.DataFrame:
    """Build a stochastic catalogue.

    Each source zone gets a share of ``n_events`` in proportion to the square
    root of its rate (so rare zones still get enough samples), and every event
    in a zone carries an equal share of that zone's annual rate.
    """
    rng = np.random.default_rng(seed)
    rates = np.array([z[2] for z in SOURCE_ZONES])
    weights = np.sqrt(rates) / np.sqrt(rates).sum()
    n_per_zone = np.maximum(200, np.round(weights * n_events)).astype(int)

    frames = []
    for zone_id, (z, n) in enumerate(zip(SOURCE_ZONES, n_per_zone)):
        name, peril, rate = z[0], z[1], z[2]
        ev = pd.DataFrame({"zone": name, "zone_id": zone_id, "peril": peril, "rate": rate / n}, index=range(n))
        if peril == "TC":
            (la0, la1), (lo0, lo1), vfloor, vspan = z[3], z[4], z[5], z[6]
            ev["lat"] = rng.uniform(la0, la1, n)
            ev["lon"] = rng.uniform(lo0, lo1, n)
            ev["vmax_ms"] = vfloor + vspan * rng.beta(1.3, 3.5, n)  # max sustained wind
            ev["rmax_km"] = rng.uniform(20, 60, n)  # radius of maximum winds
            ev["magnitude"] = np.nan
            ev["depth_km"] = np.nan
            ev["basin"] = -1
            ev["flood_depth_m"] = np.nan
            ev["flood_extent"] = np.nan
        elif peril == "EQ":
            (la0, la1), (lo0, lo1), mmin, mmax = z[3], z[4], z[5], z[6]
            ev["lat"] = rng.uniform(la0, la1, n)
            ev["lon"] = rng.uniform(lo0, lo1, n)
            ev["magnitude"] = _truncated_gr(rng, n, mmin, mmax)
            ev["depth_km"] = rng.uniform(10, 60, n)
            ev["vmax_ms"] = np.nan
            ev["rmax_km"] = np.nan
            ev["basin"] = -1
            ev["flood_depth_m"] = np.nan
            ev["flood_extent"] = np.nan
        else:  # FL
            basin, median, logsd = z[3], z[4], z[5]
            ev["basin"] = basin
            ev["flood_depth_m"] = rng.lognormal(np.log(median), logsd, n)  # depth at the lowest sites
            # Share of the basin under water; larger floods are both deeper and wider.
            ev["flood_extent"] = np.clip(rng.beta(0.8, 8.0, n) * (ev["flood_depth_m"] / median) ** 0.5, 0.01, 0.9)
            for col in ["lat", "lon", "vmax_ms", "rmax_km", "magnitude", "depth_km"]:
                ev[col] = np.nan
        frames.append(ev)

    cat = pd.concat(frames, ignore_index=True)
    cat.insert(0, "event_id", np.arange(len(cat)))
    cat["peril_id"] = cat["peril"].map(PERIL_ID)
    return cat
