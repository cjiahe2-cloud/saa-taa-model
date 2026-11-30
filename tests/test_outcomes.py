import numpy as np
import pandas as pd
import pytest

from saataa.saa.outcomes import (annualised, max_drawdowns, outcome_summary, recolour, simulate_real_returns,
                                 stationary_bootstrap, wealth_fan)

ASSETS = ["eq", "bd"]


def _hist(n=240, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2006-11-30", periods=n, freq="ME")
    x = pd.DataFrame(rng.standard_normal((n, 2)) * [0.04, 0.01], index=idx, columns=ASSETS)
    return x, pd.Series(0.002, index=idx)


def _cov(scale=1.0):
    return pd.DataFrame([[0.0225, -0.001], [-0.001, 0.0036]], index=ASSETS, columns=ASSETS) * scale


def _w(eq, bd):
    return pd.Series({"eq": eq, "bd": bd, "cash": 1 - eq - bd})


def test_recolour_matches_target_covariance():
    x, _ = _hist()
    target = _cov().values / 12
    z = recolour(x.values, target)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(np.cov(z, rowvar=False, ddof=1), target, atol=1e-12)


def test_stationary_bootstrap_block_length_and_range():
    idx = stationary_bootstrap(100, 2000, 240, 18, np.random.default_rng(1))
    assert idx.min() >= 0 and idx.max() < 100
    breaks = (idx[:, 1:] != (idx[:, :-1] + 1) % 100).mean()
    assert breaks == pytest.approx(1 / 18, rel=0.05)


def test_deterministic_when_risk_is_zero():
    """No volatility, constant inflation, no mean uncertainty: real return is exact, and phases switch."""
    x, infl = _hist()
    mu1, mu2 = pd.Series({"eq": 0.05, "bd": 0.01}), pd.Series({"eq": 0.03, "bd": 0.02})
    out = simulate_real_returns({"p": _w(0.6, 0.3)}, x, infl, [(120, mu1), (120, mu2)], _cov(1e-14),
                                cash=0.04, inflation_mean=0.024, n_paths=50, mean_block=18,
                                mean_uncertainty_years=None, seed=7)["p"]
    exp1 = (1 + 0.04 / 12 + (0.6 * 0.05 + 0.3 * 0.01) / 12) / (1 + 0.024 / 12) - 1
    exp2 = (1 + 0.04 / 12 + (0.6 * 0.03 + 0.3 * 0.02) / 12) / (1 + 0.024 / 12) - 1
    assert np.allclose(out[:, :120], exp1, atol=1e-8) and np.allclose(out[:, 120:], exp2, atol=1e-8)


@pytest.mark.parametrize("method", ["bootstrap", "parametric"])
def test_common_random_numbers_and_reproducible(method):
    x, infl = _hist()
    mu = pd.Series({"eq": 0.04, "bd": 0.01})
    args = dict(hist_excess=x, hist_inflation=infl, mu_phases=[(240, mu)], cov_annual=_cov(), cash=0.04,
                inflation_mean=0.024, n_paths=300, mean_block=18, mean_uncertainty_years=20, seed=3,
                method=method, chunk=128)
    a = simulate_real_returns({"x": _w(0.6, 0.4), "y": _w(0.6, 0.4), "z": _w(0.3, 0.7)}, **args)
    b = simulate_real_returns({"x": _w(0.6, 0.4)}, **args)
    assert np.array_equal(a["x"], a["y"]) and np.array_equal(a["x"], b["x"])
    assert not np.array_equal(a["x"], a["z"])


def test_parametric_mean_matches_cma():
    x, infl = _hist()
    mu = pd.Series({"eq": 0.06, "bd": 0.01})
    out = simulate_real_returns({"eq": _w(1.0, 0.0)}, x, infl, [(240, mu)], _cov(), cash=0.0, inflation_mean=0.0,
                                n_paths=4000, mean_block=18, mean_uncertainty_years=None, seed=5,
                                method="parametric")["eq"]
    assert out.mean() * 12 == pytest.approx(0.06, abs=0.003)
    assert out.std() * np.sqrt(12) == pytest.approx(0.15, rel=0.02)


def test_weights_must_sum_to_one():
    x, infl = _hist()
    with pytest.raises(ValueError, match="sum to"):
        simulate_real_returns({"bad": pd.Series({"eq": 0.6, "bd": 0.3})}, x, infl,
                              [(12, pd.Series({"eq": 0.0, "bd": 0.0}))], _cov(), 0.0, 0.0, 10, 18, None, 1)


def test_drawdown_annualised_and_summary():
    real = np.array([[0.1, -0.5, 0.2] + [0.0] * 237,
                     [0.01] * 240])
    dd = max_drawdowns(real)
    assert dd[0] == pytest.approx(-0.5) and dd[1] == 0
    assert annualised(real, 20)[1] == pytest.approx(1.01 ** 12 - 1)
    s = outcome_summary(real, [10, 20], target=0.0, dd_threshold=-0.25, benchmark=real[::-1])
    assert s["20y P(real loss)"] == 50 and s["20y P(below target)"] == 50
    assert s["P(drawdown worse than -25%)"] == 50 and s["20y P(beats reference)"] == 50
    fan = wealth_fan(real, 20)
    assert list(fan.index) == list(range(21)) and (fan.loc[0] == 1).all()
