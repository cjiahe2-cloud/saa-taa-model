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
