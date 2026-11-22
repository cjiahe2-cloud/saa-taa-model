import numpy as np
import pandas as pd
import pytest

from saataa.data.returns import constant_maturity_return, par_bond_price
from saataa.factors.exposures import estimate_factor_model, factor_risk_contributions
from saataa.factors.macro import orthogonalise
from saataa.saa import optimizers as opt

IDX = pd.date_range("2000-01-31", periods=180, freq="ME")


def test_par_bond_prices_at_par():
    for y in (0.0, 0.01, 0.05, 0.12):
        assert par_bond_price(y, y, 10) == pytest.approx(1.0, abs=1e-6)


def test_constant_yields_earn_carry_only():
    y = pd.Series(4.0, index=IDX)
    r = constant_maturity_return(y, 10).dropna()
    assert np.allclose(r, 0.04 / 12, atol=2e-4)


def test_rising_yields_lose_roughly_duration_times_change():
    y = pd.Series([4.0, 5.0], index=IDX[:2])
    r = constant_maturity_return(y, 10).iloc[-1]
    assert -0.085 < r < -0.07  # ~8 years modified duration x 1% plus carry


def test_orthogonalise_has_no_lookahead():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"g": rng.normal(size=len(IDX))}, index=IDX)
    y = 0.5 * X["g"] + rng.normal(size=len(IDX))
    base = orthogonalise(y, X, 24)
    y2, X2 = y.copy(), X.copy()
    y2.iloc[120:] *= 10   # change the future
    X2.iloc[120:] *= -3
    changed = orthogonalise(y2, X2, 24)
    pd.testing.assert_series_equal(base.iloc[:120], changed.iloc[:120])


@pytest.fixture
def model():
    rng = np.random.default_rng(1)
    F = pd.DataFrame(rng.normal(0, 0.03, size=(len(IDX), 3)), index=IDX, columns=["f1", "f2", "f3"])
    B = np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.2], [0.1, 0.0, 1.0], [0.5, 0.5, 0.0], [0.3, 0.0, 0.6]])
    R = pd.DataFrame(F.values @ B.T + rng.normal(0, 0.01, size=(len(IDX), 5)), index=IDX,
                     columns=list("abcde"))
    return estimate_factor_model(R, F, IDX[-1], window=120, halflife=36, min_obs=36)


def test_risk_budget_exposures_match_budget(model):
    budget = {"f1": 0.5, "f2": 0.3, "f3": 0.2}
    x = opt.factor_risk_budget_exposures(model.factor_cov, budget, 0.001)
    rc = factor_risk_contributions(x, model.factor_cov).drop("specific")
    assert np.allclose(rc.values, list(budget.values()), atol=1e-4)
    assert float(x @ model.factor_cov @ x) == pytest.approx(0.001, rel=1e-6)


def test_factor_space_saa_respects_constraints(model):
    tgt = opt.factor_risk_budget_exposures(model.factor_cov, {"f1": 0.4, "f2": 0.4, "f3": 0.2}, 0.0005)
    w = opt.factor_space_saa(model, tgt, {"max_weight": 0.4, "idio_penalty": 1.0})
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-9).all() and (w <= 0.4 + 1e-6).all()


def test_mean_variance_respects_vol_target(model):
    mu = pd.Series([0.005, 0.004, 0.003, 0.006, 0.002], index=model.assets)
    tv = 0.0004
    w = opt.mean_variance_saa(model, mu, tv, {"max_weight": 0.6})
    assert float(w @ model.asset_cov @ w) <= tv * 1.01
