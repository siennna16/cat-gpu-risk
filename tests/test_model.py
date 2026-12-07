"""Correctness checks. Run with:  python -m pytest -q

The GPU tests run only where CUDA is available (e.g. Colab); the same code path
is covered on CPU through the torch-cpu backend.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catmodel import available_backends, build_elt, get_backend, make_event_catalogue, make_portfolio, simulate, summary  # noqa: E402
from catmodel.metrics import tvar, var  # noqa: E402

TORCH_BACKENDS = [b for b in available_backends() if b.startswith("torch")]


@pytest.fixture(scope="module")
def small():
    pf = make_portfolio(1_000)
    cat = make_event_catalogue(4_000)
    elt = build_elt(get_backend("numpy"), pf, cat)
    return pf, cat, elt


def test_catalogue_rates_add_up():
    cat = make_event_catalogue(4_000)
    assert cat.groupby("zone")["rate"].sum().round(6).to_dict() == {
        "EQ Java-Sumatra": 1.5, "EQ Philippines": 2.0, "FL Chao Phraya": 0.15,
        "FL Jakarta": 0.3, "TC Philippines": 6.0, "TC Vietnam / SCS": 3.0,
    }


def test_portfolio_tiv():
    assert make_portfolio(2_000, total_tiv=1e9).total_tiv == pytest.approx(1e9)


def test_elt_losses_bounded(small):
    pf, _, elt = small
    assert (elt["mean_loss"] > 0).all()
    assert (elt["mean_loss"] <= elt["exposed_value"]).all()
    assert elt["exposed_value"].max() <= pf.total_tiv * (1 + 1e-6)


@pytest.mark.parametrize("bn", TORCH_BACKENDS)
def test_elt_matches_numpy(small, bn):
    """Deterministic stage: GPU/torch ELT must equal the NumPy ELT (float32 tolerance)."""
    pf, cat, elt_np = small
    elt_t = build_elt(get_backend(bn), pf, cat)
    assert len(elt_t) == len(elt_np)
    np.testing.assert_allclose(elt_t["mean_loss"], elt_np["mean_loss"], rtol=2e-3)
    np.testing.assert_allclose(elt_t["sd_loss"], elt_np["sd_loss"], rtol=2e-3)


def test_aal_equals_analytic_mean(small):
    """Without secondary uncertainty, E[annual loss] = sum(rate x mean loss)."""
    _, _, elt = small
    analytic = float((elt["rate"] * elt["mean_loss"]).sum())
    y = simulate(get_backend("numpy", seed=3), elt, 400_000, secondary_uncertainty=False)
    se = y.annual_agg.std() / np.sqrt(y.n_years)
    assert abs(y.annual_agg.mean() - analytic) < 4 * se


def test_secondary_uncertainty_preserves_mean(small):
    _, _, elt = small
    analytic = float((elt["rate"] * elt["mean_loss"]).sum())
    y = simulate(get_backend("numpy", seed=4), elt, 400_000)
    se = y.annual_agg.std() / np.sqrt(y.n_years)
    assert abs(y.annual_agg.mean() - analytic) < 4 * se


@pytest.mark.parametrize("bn", TORCH_BACKENDS)
def test_simulation_statistically_matches_numpy(small, bn):
    """Random streams differ by backend, so compare AAL and tail within sampling error."""
    _, _, elt = small
    a = simulate(get_backend("numpy", seed=5), elt, 300_000)
    b = simulate(get_backend(bn, seed=5), elt, 300_000)
    se = np.hypot(a.annual_agg.std(), b.annual_agg.std()) / np.sqrt(300_000)
    assert abs(a.annual_agg.mean() - b.annual_agg.mean()) < 4 * se
    assert var(b.annual_agg, 100) == pytest.approx(var(a.annual_agg, 100), rel=0.08)


def test_year_reductions_consistent(small):
    _, _, elt = small
    y = simulate(get_backend("numpy", seed=6), elt, 50_000)
    assert (y.annual_max <= y.annual_agg + 1e-3).all()  # OEP loss <= AEP loss every year
    np.testing.assert_allclose(y.peril_agg.sum(axis=1), y.annual_agg, rtol=1e-4, atol=1.0)
    assert tvar(y.annual_agg, 200) >= var(y.annual_agg, 200)
    s = summary(y)
    assert s["AEP_200"] >= s["OEP_200"]


@pytest.mark.parametrize("bn", ["numpy"] + TORCH_BACKENDS)
def test_layer_losses(small, bn):
    _, _, elt = small
    layers = [(50e6, 50e6, 1), (100e6, 50e6, 0), (100e6, 50e6, 1)]
    y = simulate(get_backend(bn, seed=7), elt, 100_000, layers=layers)
    la = y.layer_agg
    assert (la >= 0).all()
    assert (la[:, 0] <= 100e6 * (1 + 1e-6)).all()  # limit x (1 + 1 reinstatement)
    assert (la[:, 1] <= 50e6 * (1 + 1e-6)).all()  # no reinstatement
    assert (la[:, 2] >= la[:, 1] - 1).all()  # more reinstatements never reduce recoveries
    # Occurrence check: layer loss is zero in years whose largest event is below attachment.
    assert (la[y.annual_max <= 50e6, 0] == 0).all()
    # Single-event years: layer loss equals clip(max - A, 0, L) exactly.
    one = np.isclose(y.annual_max, y.annual_agg)
    expect = np.clip(y.annual_max[one] - 50e6, 0, 50e6)
    np.testing.assert_allclose(la[one, 0], expect, rtol=1e-4, atol=50)
