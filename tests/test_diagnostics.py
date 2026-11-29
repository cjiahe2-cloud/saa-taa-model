"""Stage C diagnostics: simple rule, near-optimal range, resampling, unanchored MVO, TE frontier."""
import numpy as np
import pandas as pd
import pytest

from saataa.saa.diagnostics import near_optimal_range, resampled_weights, simple_rule, te_frontier, unanchored_mvo
from saataa.saa.hierarchical import block_inputs, build_saa
from test_saa import ANCHOR, BLOCKS, STAGE2, _eq_mu, market  # noqa: F401  (fixture)

REF = {"equities": 0.6, "govt_bonds": 0.4}


@pytest.fixture
def setup(market):
    W, cov, mu = market
    st2 = {**STAGE2, "risk_anchor": ANCHOR}
    mu_eq = _eq_mu(W, cov, {"equities": 0.5, "govt_bonds": 0.33, "credit": 0.17})
    r = build_saa(REF, W, cov, mu, 4.0, BLOCKS, st2, mu_equilibrium=mu_eq)
    Sb, mub = block_inputs(W, cov, mu)
    return W, cov, mu, mu_eq, st2, r, Sb, mub


def test_simple_rule_restores_reference_volatility(setup):
    W, cov, mu, mu_eq, st2, r, Sb, mub = setup
    rule = simple_rule(r, Sb, mub, 4.0)
    assert rule["volatility"] == pytest.approx(r.stats.loc["Volatility", "Reference"], rel=1e-4)
    assert rule["weights"].sum() == pytest.approx(1.0)
    assert np.allclose(rule["weights"][r.diversifiers.index], r.diversifiers["weight"])


def test_near_optimal_range_contains_saa(setup):
    W, cov, mu, mu_eq, st2, r, Sb, mub = setup
    nor = near_optimal_range(r, Sb, mub, st2, r.anchor["risk_aversion"])
    assert (nor["low"] <= nor["saa"] + 1e-9).all() and (nor["saa"] <= nor["high"] + 1e-9).all()


def test_resampling_is_reproducible_and_flags_convergence(setup):
    W, cov, mu, mu_eq, st2, r, Sb, mub = setup
    a = resampled_weights(REF, W, cov, mu, mu_eq, 4.0, BLOCKS, st2, n_draws=5, n_months=120, seed=1)
    b = resampled_weights(REF, W, cov, mu, mu_eq, 4.0, BLOCKS, st2, n_draws=5, n_months=120, seed=1)
    assert len(a) == 5 and "converged" in a
    pd.testing.assert_frame_equal(a, b)


def test_unanchored_mvo_hits_target_vol_and_is_long_only(setup):
    W, cov, mu, mu_eq, st2, r, Sb, mub = setup
    target = r.stats.loc["Volatility", "Reference"] / 100
    w = unanchored_mvo(Sb, mub, target, {"cash": 0.05})
    assert w.sum() == pytest.approx(1.0) and (w >= -1e-9).all()
    assert np.sqrt(w @ Sb @ w) <= target * (1 + 1e-4)


def test_te_frontier_respects_each_budget(setup):
    W, cov, mu, mu_eq, st2, r, Sb, mub = setup
    f = te_frontier(REF, W, cov, mu, mu_eq, 4.0, BLOCKS, st2, budgets=(0.005, 0.01, 0.02))
    assert f["converged"].all()
    assert (f["te_used"] <= f["te_budget"] + 1e-4).all()
