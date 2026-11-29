import numpy as np
import pandas as pd
import pytest

from saataa.saa.cma import covariance, equilibrium_excess, split_matrix
from saataa.saa.hierarchical import build_saa, resolve_limits

BLOCKS = {
    "equities": {"name": "Equities", "role": "core", "assets": {"a": {"split": 0.6}, "b": {"split": 0.4}}},
    "govt_bonds": {"name": "Govt", "role": "core", "assets": {"c": {"split": 1.0}}},
    "credit": {"name": "Credit", "role": "core", "assets": {"d": {"split": 1.0}}},
    "gold": {"name": "Gold", "role": "diversifier", "assets": {"g": {"split": 1.0}}},
    "commodities": {"name": "Commod", "role": "diversifier", "assets": {"k": {"split": 1.0}}},
    "cash": {"name": "Cash", "role": "core", "assets": {"cash": {"split": 1.0}}},
}
STAGE2 = {
    "block_limits": {"equities": {"band": 0.15}, "govt_bonds": {"band": 0.15, "floor": 0.05},
                     "credit": [0, 0.2], "cash": [0, 0.05]},
    "diversifiers": {"total_risk_budget": 0.10, "gold": {"risk_budget": 0.07, "max_weight": 0.10},
                     "commodities": {"risk_budget": 0.03, "max_weight": 0.05}},
    "max_iterations": 50, "tolerance": 1e-6,
}


@pytest.fixture
def market():
    vols = np.array([0.15, 0.17, 0.06, 0.08, 0.16, 0.18])
    C = np.array([[1, .8, .2, .6, .1, .3], [.8, 1, .2, .6, .1, .3], [.2, .2, 1, .6, .3, -.2],
                  [.6, .6, .6, 1, .2, .1], [.1, .1, .3, .2, 1, .1], [.3, .3, -.2, .1, .1, 1]])
    ids = list("abcdgk")
    cov = pd.DataFrame(C * np.outer(vols, vols), index=ids, columns=ids)
    cov = cov.reindex(index=ids + ["cash"], columns=ids + ["cash"]).fillna(0.0)
    mu = pd.Series([4.0, 4.5, 0.8, 1.6, 1.0, 1.0, 0.0], index=ids + ["cash"])
    return split_matrix(BLOCKS), cov, mu


def test_split_matrix_columns_sum_to_one():
    W = split_matrix(BLOCKS)
    assert np.allclose(W.sum(), 1.0)
    assert W.loc["a", "equities"] == pytest.approx(0.6)


def test_covariance_keeps_each_assets_volatility():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(0, [0.01, 0.04, 0.05], size=(120, 3)), columns=list("xyz"))
    cov = covariance(x, 120)
    assert np.allclose(np.sqrt(np.diag(cov)), x.std().values * np.sqrt(12))


def test_equilibrium_makes_market_portfolio_optimal(market):
    W, cov, _ = market
    c = cov.drop(index="cash", columns="cash")
    mkt = {"equities": 0.5, "govt_bonds": 0.33, "credit": 0.17}
    pi, info = equilibrium_excess(c, W, mkt, 0.3)
    w_mkt = (W @ pd.Series(mkt).reindex(W.columns).fillna(0)).reindex(c.index)
    implied = np.linalg.solve(c.values, pi.values / 100) / info["delta"]
    assert np.allclose(implied, w_mkt.values, atol=1e-8)
    assert info["market_excess"] / info["market_vol"] == pytest.approx(0.3)


def test_resolve_limits_band_and_floor():
    ref = pd.Series({"equities": 0.8, "govt_bonds": 0.2})
    lim = resolve_limits(STAGE2["block_limits"], ref)
    assert lim["equities"] == pytest.approx([0.65, 0.95])
    assert lim["govt_bonds"] == pytest.approx([0.05, 0.35])


@pytest.mark.parametrize("eq", [0.3, 0.6, 0.8])
def test_saa_respects_risk_target_budgets_and_limits(market, eq):
    W, cov, mu = market
    r = build_saa({"equities": eq, "govt_bonds": 1 - eq}, W, cov, mu, 4.0, BLOCKS, STAGE2)
    assert r.converged
    assert r.blocks.sum() == pytest.approx(1.0)
    assert r.assets.sum() == pytest.approx(1.0)
    assert (r.blocks >= -1e-8).all()
    assert r.stats.loc["Volatility", "SAA"] <= r.stats.loc["Volatility", "Reference"] * (1 + 1e-4)
    d = r.diversifiers
    assert (d["weight"] <= d["max_weight"] + 1e-6).all()
    assert (d["risk_share"] <= d["risk_budget"] + 1e-4).all()
    assert d["risk_share"].sum() <= STAGE2["diversifiers"]["total_risk_budget"] + 1e-4
    for b, (lo, hi) in r.limits.items():
        assert lo - 1e-6 <= r.blocks[b] <= hi + 1e-6
    # the reference itself is feasible (zero diversifiers), so the SAA should not be worse by more than the
    # cost of holding diversifiers
    assert r.stats.loc["Expected return", "SAA"] >= r.stats.loc["Expected return", "Reference"] - 0.5


def test_frontier_is_efficient_and_reference_lies_on_two_block_frontier(market):
    from saataa.saa.hierarchical import block_inputs, efficient_frontier
    W, cov, mu = market
    Sb, mub = block_inputs(W, cov, mu)
    two = efficient_frontier(Sb, mub, ["equities", "govt_bonds"], 4.0, n_points=30, max_vol=0.16)
    full = efficient_frontier(Sb, mub, list(Sb.index), 4.0, n_points=30, max_vol=0.16, max_weights={"cash": 0.05})
    assert two["expected_return"].is_monotonic_increasing and two["vol"].is_monotonic_increasing
    assert full["vol"].min() <= two["vol"].min() + 1e-6          # more assets -> can reach lower risk
    # a 60/40 mix of the two blocks lies on (not above) the two-block frontier
    w = np.array([0.6, 0.4])
    S = Sb.loc[["equities", "govt_bonds"], ["equities", "govt_bonds"]].values
    v, r = np.sqrt(w @ S @ w) * 100, 4.0 + mub[["equities", "govt_bonds"]].values @ w
    assert r <= np.interp(v, two["vol"], two["expected_return"]) + 1e-3
    # at the same volatility the expanded frontier is at least as high
    assert np.interp(v, full["vol"], full["expected_return"]) >= np.interp(v, two["vol"], two["expected_return"]) - 1e-3


def test_cash_rate_methods():
    from saataa.saa.cma import cash_rate
    fred = {"ust_10y": 4.9, "term_premium_10y": 0.9, "tbill_3m": 4.0, "ust_2y": 4.5}
    cfg = {"cash_rate_method": "yield_minus_term_premium", "cash_rate_manual": 3.0}
    assert cash_rate(cfg, fred)[0] == pytest.approx(4.0)
    assert cash_rate(cfg, fred, "tbill")[0] == pytest.approx(4.0)
    assert cash_rate(cfg, fred, "ust_2y")[0] == pytest.approx(4.5)
    assert cash_rate(cfg, fred, "manual")[0] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        cash_rate(cfg, fred, "bogus")


ANCHOR = {"objective": "utility", "max_tracking_error": 0.02, "max_equity_beta": "reference",
          "beta_block": "equities"}


def _eq_mu(W, cov, ref):
    """Equilibrium excess returns (percent) for which `ref` is the market portfolio."""
    c = cov.drop(index="cash", columns="cash")
    pi, _ = equilibrium_excess(c, W, ref, 0.3)
    return pi.reindex(cov.index).fillna(0.0)


def test_reference_is_optimal_under_its_own_equilibrium(market):
    """With only equities and bonds allowed and equilibrium returns, the utility optimiser returns the reference."""
    W, cov, _ = market
    ref = {"equities": 0.6, "govt_bonds": 0.4}
    mu = _eq_mu(W, cov, ref)
    st2 = {**STAGE2, "risk_anchor": ANCHOR,
           "block_limits": {"equities": [0, 1], "govt_bonds": [0, 1], "credit": [0, 0], "cash": [0, 0]},
           "diversifiers": {"total_risk_budget": 0.1, "gold": {"risk_budget": 0.07, "max_weight": 0.0},
                            "commodities": {"risk_budget": 0.03, "max_weight": 0.0}}}
    r = build_saa(ref, W, cov, mu, 4.0, BLOCKS, st2, mu_equilibrium=mu)
    assert r.converged
    assert r.blocks["equities"] == pytest.approx(0.6, abs=1e-3)
    assert r.blocks["govt_bonds"] == pytest.approx(0.4, abs=1e-3)


@pytest.mark.parametrize("eq", [0.3, 0.6, 0.8])
def test_risk_anchor_limits_hold(market, eq):
    W, cov, mu = market
    st2 = {**STAGE2, "risk_anchor": ANCHOR}
    r = build_saa({"equities": eq, "govt_bonds": 1 - eq}, W, cov, mu, 4.0, BLOCKS, st2,
                  mu_equilibrium=_eq_mu(W, cov, {"equities": 0.5, "govt_bonds": 0.33, "credit": 0.17}))
    assert r.converged
    assert r.anchor["tracking_error"] <= 0.02 + 1e-6
    assert r.anchor["equity_beta"] <= r.anchor["max_equity_beta"] + 1e-6
    assert r.stats.loc["Volatility", "SAA"] <= r.stats.loc["Volatility", "Reference"] * (1 + 1e-4)
    assert r.blocks.sum() == pytest.approx(1.0)


def test_utility_weights_respond_to_expected_returns(market):
    """The point of the utility objective: better credit returns -> more credit (not pinned on limits)."""
    W, cov, mu = market
    st2 = {**STAGE2, "risk_anchor": ANCHOR}
    ref = {"equities": 0.6, "govt_bonds": 0.4}
    mu_eq = _eq_mu(W, cov, {"equities": 0.5, "govt_bonds": 0.33, "credit": 0.17})
    lo = build_saa(ref, W, cov, mu_eq, 4.0, BLOCKS, st2, mu_equilibrium=mu_eq)
    hi = build_saa(ref, W, cov, mu_eq.add(pd.Series({"d": 0.3}), fill_value=0.0), 4.0, BLOCKS, st2,
                   mu_equilibrium=mu_eq)
    assert hi.blocks["credit"] > lo.blocks["credit"] + 0.01
