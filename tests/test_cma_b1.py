"""Stage B1: blended covariance, correlation-shift sensitivity, term-premium bond returns, arithmetic conversion,
long-history proxies."""
import numpy as np
import pandas as pd
import pytest

from saataa.saa.cma import blended_covariance, covariance, shift_correlation, term_premium

FRED = {**{f"term_premium_{m}y": 0.1 * m for m in range(1, 10)}, "term_premium_10y": 1.0,
        "ust_10y": 4.5, "ust_30y": 4.9}


def _returns(n=240, k=3, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.03, size=(n, k)), columns=list("xyz")[:k],
                        index=pd.date_range("2000-01-31", periods=n, freq="ME"))


def test_blended_covariance_is_weighted_average_of_windows():
    x = _returns()
    blend, info = blended_covariance(x, [120, 240], [0.5, 0.5])
    assert np.allclose(blend, 0.5 * covariance(x, 120) + 0.5 * covariance(x, 240))
    assert [i["window_months"] for i in info] == [120, 240]
    assert all(0 <= i["shrinkage_intensity"] <= 1 for i in info)


def test_covariance_window_longer_than_history_raises():
    with pytest.raises(ValueError, match="months of common history"):
        covariance(_returns(n=100), 120, require_full=True)
    with pytest.raises(ValueError):
        blended_covariance(_returns(), [120, 240], [0.6, 0.6])


def test_shift_correlation_moves_cross_block_correlations_and_keeps_vols():
    cov = covariance(_returns(), 240)
    out = shift_correlation(cov, ["x"], ["y"], 0.3)
    sd0, sd1 = np.sqrt(np.diag(cov)), np.sqrt(np.diag(out))
    assert np.allclose(sd0, sd1)
    c0 = cov.loc["x", "y"] / (sd0[0] * sd0[1])
    c1 = out.loc["x", "y"] / (sd1[0] * sd1[1])
    assert c1 == pytest.approx(c0 + 0.3, abs=1e-3)
    assert np.linalg.eigvalsh(out.values).min() > 0


def test_term_premium_interpolates_and_caps_long_end():
    assert term_premium(FRED, 2, 1.0)[0] == pytest.approx(0.2)
    assert term_premium(FRED, 8.5, 1.0)[0] == pytest.approx(0.85)
    tp25, how = term_premium(FRED, 25, 1.0)
    assert 1.0 < tp25 <= 2.0 and "extrapolated" in how            # scaled by duration, flagged
    assert term_premium(FRED, 25, 0.2)[0] == pytest.approx(1.2)    # cap = 10Y premium + 0.2pp


def test_build_cma_arithmetic_minus_geometric_is_half_variance():
    from saataa.saa.cma import build_cma
    ids = ["eq", "bond"]
    x = _returns(k=2)
    x.columns = ids
    W = pd.DataFrame({"equities": [1.0, 0.0], "govt_bonds": [0.0, 1.0]}, index=ids)
    cfg = {"blend_equilibrium_weight": 0.5, "equilibrium_only": [],
           "covariance": {"windows_months": [120, 240], "window_weights": [0.5, 0.5]},
           "conditional": {"cash_rate_method": "tbill"},
           "equilibrium": {"market_sharpe": 0.3, "market_block_weights": {"equities": 0.6, "govt_bonds": 0.4}}}
    import saataa.saa.cma as cma_mod
    cond = pd.DataFrame({"conditional": [7.0, 4.5, 4.0], "method": "", "inputs": "", "source": "",
                         "verify": False, "cross_check": ""}, index=ids + ["cash"])
    cond["conditional_excess"] = cond["conditional"] - 4.0
    orig = cma_mod.conditional_returns
    cma_mod.conditional_returns = lambda *a, **k: cond
    try:
        t, cov, _ = build_cma(x, cfg, W, {}, {}, {})
    finally:
        cma_mod.conditional_returns = orig
    half_var = np.diag(cov) / 2 * 100
    assert np.allclose(t.loc[ids, "blended"] - t.loc[ids, "blended_geometric"], half_var)
    assert np.allclose(t.loc[ids, "arith_adjustment"], half_var)


def test_real_short_treasury_has_non_negative_term_premium():
    assert term_premium(FRED, 2, 1.0)[0] >= 0


def test_long_history_fills_only_before_etf_and_backfill():
    from saataa.data.returns import build_asset_returns
    idx = pd.date_range("2000-01-31", periods=24, freq="ME")
    etf = pd.Series(np.r_[[np.nan] * 12, 100 * 1.01 ** np.arange(12)], index=idx)
    fund = pd.Series(100 * 1.02 ** np.arange(24), index=idx)
    raw = pd.DataFrame({"ETF": etf, "FUND": fund, "^IRX": 4.0, "^FVX": 4.0})
    uni = {"assets": [{"id": "a", "ticker": "ETF", "backfill": None,
                       "long_history": {"ticker": "FUND", "name": "Fund"}}]}
    short, _ = build_asset_returns(uni, raw)
    long, src = build_asset_returns(uni, raw, long_history=True)
    assert short["a"].iloc[:13].isna().all()
    assert long["a"].iloc[1:12].round(6).eq(0.02).all()              # fund before the ETF
    assert long["a"].iloc[13:].round(6).eq(0.01).all()               # ETF afterwards, unchanged
    assert (src["a"].iloc[1:12] == "long_proxy").all() and (src["a"].iloc[13:] == "etf").all()
