"""Stage D1 stress tests."""
import numpy as np
import pandas as pd
import pytest

from saataa.saa.stress import equity_crash, factor_scenario, historical_replay


def test_historical_replay_compounds_and_measures_drawdown():
    idx = pd.date_range("2008-01-31", periods=4, freq="ME")
    r = pd.DataFrame({"a": [0.10, -0.20, -0.10, 0.05], "b": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    out = historical_replay(r, pd.Series({"a": 0.5, "b": 0.5}), "2008-01-31", "2008-04-30")
    port = np.array([0.05, -0.10, -0.05, 0.025])
    assert out["total_return"] == pytest.approx((np.prod(1 + port) - 1) * 100)
    wealth = np.cumprod(1 + port)
    assert out["max_drawdown"] == pytest.approx((wealth.min() / wealth.max() - 1) * 100)
    assert out["months"] == 4


def test_historical_replay_rejects_missing_history():
    idx = pd.date_range("2008-01-31", periods=2, freq="ME")
    r = pd.DataFrame({"a": [0.1, -0.1], "b": [np.nan, 0.0]}, index=idx)
    with pytest.raises(ValueError, match="No return history"):
        historical_replay(r, pd.Series({"a": 0.5, "b": 0.5}), "2008-01-31", "2008-02-29")


def test_equity_crash_uses_covariance_beta():
    ids = ["eq", "bond"]
    cov = pd.DataFrame([[0.04, -0.004], [-0.004, 0.0025]], index=ids, columns=ids)
    W = pd.DataFrame({"equities": [1.0, 0.0]}, index=ids)
    assert equity_crash(cov, pd.Series({"eq": 1.0}), W, -0.3) == pytest.approx(-30.0)
    assert equity_crash(cov, pd.Series({"bond": 1.0}), W, -0.3) == pytest.approx(-0.004 / 0.04 * -30.0)


def test_factor_scenario_is_linear_in_shocks():
    betas = pd.DataFrame({"growth": [1.0, 0.2], "duration": [0.0, 1.0]}, index=["eq", "bond"])
    fcov = pd.DataFrame(np.diag([0.16 / 12, 0.01 / 12]), index=betas.columns, columns=betas.columns)
    w = pd.Series({"eq": 0.6, "bond": 0.4})
    one, moves = factor_scenario(betas, fcov, w, {"growth": -1.0})
    two, _ = factor_scenario(betas, fcov, w, {"growth": -2.0})
    assert moves["growth"] == pytest.approx(-40.0)                     # -1 sd of a 40% annual vol factor
    assert two == pytest.approx(2 * one)
    assert one == pytest.approx((0.6 * 1.0 + 0.4 * 0.2) * -40.0)
