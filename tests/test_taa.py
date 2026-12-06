import numpy as np
import pandas as pd
import pytest

from saataa.taa import signals as sg
from saataa.taa.ic import walk_forward_ic
from saataa.taa.sizing import combine, size_positions

ASSETS = ["a1", "a2", "b1", "b2"]
W = pd.DataFrame({"A": [0.6, 0.4, 0, 0], "B": [0, 0, 0.5, 0.5]}, index=ASSETS)
DECISIONS = {
    "a_vs_b": {"long": {"block": "A"}, "short": {"block": "B"}},
    "a1_vs_a2": {"long": {"assets": {"a1": 1.0}}, "short": {"assets": {"a2": 1.0}}},
}
BLOCK_OF = pd.Series({"a1": "A", "a2": "A", "b1": "B", "b2": "B"})
SIZING = {"risk_model": "diagonal", "tracking_error": 0.02, "full_budget_score": 0.75, "max_position": 0.05,
          "max_active_block": 0.05, "max_active_asset": 0.05}


def test_decision_matrix_legs():
    P = sg.decision_matrix(DECISIONS, W)
    assert np.allclose(P.sum(axis=1), 0)                        # dollar-neutral
    assert np.isclose(P.loc["a_vs_b"].clip(lower=0).sum(), 1)   # long leg sums to 1
    assert P.loc["a_vs_b", "a1"] == pytest.approx(0.6)          # block leg uses the within-block split


def test_pair_weights_renormalise_and_switch_off():
    P = sg.decision_matrix(DECISIONS, W)
    Pt = sg.pair_weights(P, pd.Series({"a1": True, "a2": True, "b1": True, "b2": False}))
    assert Pt.loc["a_vs_b", "b1"] == pytest.approx(-1.0)        # short leg renormalised over b1 only
    Pt = sg.pair_weights(P, pd.Series({"a1": True, "a2": False, "b1": True, "b2": True}), min_coverage=0.7)
    assert (Pt.loc["a_vs_b"] == 0).all()                       # long leg coverage 0.6 < 0.7
    assert (Pt.loc["a1_vs_a2"] == 0).all()


def test_momentum_and_value_signs():
    idx = pd.date_range("2000-01-31", periods=80, freq="ME")
    pr = pd.DataFrame({"x": 0.01}, index=idx)                   # steady outperformance
    vol = pd.DataFrame({"x": 0.10}, index=idx)
    assert sg.momentum(pr, vol, 12)["x"].iloc[-1] == pytest.approx(0.12 / 0.10)
    assert sg.reversal(pr, vol, 60, 12)["x"].iloc[-1] < 0       # long-run winner looks expensive (old proxy)
    assert np.isnan(sg.reversal(pr, vol, 60, 12)["x"].iloc[50]) # not enough history yet


def test_macro_indicator_lag():
    idx = pd.date_range("2000-01-31", periods=5, freq="ME")
    s = pd.Series([1.0, 2, 3, 4, 5], index=idx)
    assert sg.macro_indicator(s, "level", 1).iloc[-1] == 4      # publication delay: t uses t-1's value


def test_walk_forward_ic_has_no_look_ahead():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=100, freq="ME")
    sig = pd.DataFrame(rng.standard_normal((100, 3)), index=idx)
    out = sig * 0.5 + pd.DataFrame(rng.standard_normal((100, 3)), index=idx)
    ic = walk_forward_ic(sig, out, min_months=12, min_obs=30)
    assert ic.iloc[:12].isna().all()
    t = idx[60]
    changed = out.copy()
    changed.loc[t:] = 99.0                                      # outcomes from t on are not yet known at t
    ic2 = walk_forward_ic(sig, changed, min_months=12, min_obs=30)
    assert ic2[t] == pytest.approx(ic[t])
    assert 0.2 < ic.iloc[-1] < 0.7


def test_combine_drops_negative_ic_and_renormalises():
    scores = {"m": pd.Series({"x": 1.0, "y": 1.0}), "v": pd.Series({"x": -2.0, "y": np.nan}),
              "c": pd.Series({"x": 0.5, "y": -1.0})}
    score, ic = combine(scores, {"m": 0.06, "v": -0.03, "c": 0.02})
    assert score["x"] == pytest.approx((0.06 * 1 + 0.02 * 0.5) / 0.08)   # value ignored (IC < 0)
    assert ic["x"] == pytest.approx((0.06 ** 2 + 0.02 ** 2) / 0.08)


def _cov():
    return pd.DataFrame([[0.10 ** 2, 0.0], [0.0, 0.05 ** 2]], index=list(DECISIONS), columns=list(DECISIONS))


def test_size_positions_respects_limits_and_signs():
    P = sg.decision_matrix(DECISIONS, W)
    saa = pd.Series({"a1": 0.30, "a2": 0.20, "b1": 0.25, "b2": 0.25})
    score = pd.Series({"a_vs_b": 3.0, "a1_vs_a2": -0.5})
    ic = pd.Series({"a_vs_b": 0.08, "a1_vs_a2": 0.08})
    t = size_positions(score, ic, _cov(), P, saa, BLOCK_OF, SIZING)
    assert t.position["a_vs_b"] > 0 and t.position["a1_vs_a2"] < 0     # follows signal signs
    assert t.position.abs().max() <= 0.05 + 1e-6
    assert t.active.groupby(BLOCK_OF).sum().abs().max() <= 0.05 + 1e-6
    assert (saa + t.active).min() >= -1e-8
    assert t.te <= 0.02 + 1e-6
    assert t.active.sum() == pytest.approx(0, abs=1e-9)                 # tilts are self-financing


def test_size_positions_long_only_blocks_short_of_unheld_asset():
    P = sg.decision_matrix(DECISIONS, W)
    saa = pd.Series({"a1": 0.0, "a2": 0.50, "b1": 0.25, "b2": 0.25})
    t = size_positions(pd.Series({"a_vs_b": 0.0, "a1_vs_a2": -2.0}), pd.Series({"a_vs_b": 0.05, "a1_vs_a2": 0.05}),
                       _cov(), P, saa, BLOCK_OF, SIZING)
    assert t.position["a1_vs_a2"] == pytest.approx(0, abs=1e-8)       # cannot sell a1 below zero
    assert t.position["a_vs_b"] == pytest.approx(0, abs=1e-8)         # zero score -> no position


# --------------------------------------------------------------------------------------------- total limit
from saataa.taa.sizing import total_limit_scale  # noqa: E402

COV2 = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=["x", "y"], columns=["x", "y"])


def _te(w):
    return float(np.sqrt(w.values @ COV2.values @ w.values))


def test_total_limit_not_binding():
    base, tilt = pd.Series({"x": 0.05, "y": -0.05}), pd.Series({"x": 0.01, "y": -0.01})
    assert total_limit_scale(tilt, base, COV2, 0.03) == 1.0


def test_total_limit_scales_tilt_to_the_limit():
    base, tilt = pd.Series({"x": 0.05, "y": -0.05}), pd.Series({"x": 0.10, "y": -0.10})
    k = total_limit_scale(tilt, base, COV2, 0.03)
    assert 0 < k < 1
    assert _te(base + k * tilt) == pytest.approx(0.03)


def test_total_limit_no_room_when_saa_alone_breaches():
    base, tilt = pd.Series({"x": 0.20, "y": 0.0}), pd.Series({"x": 0.01, "y": -0.01})
    assert total_limit_scale(tilt, base, COV2, 0.03) == 0.0


def test_total_limit_offsetting_tilt_is_kept():
    base, tilt = pd.Series({"x": 0.16, "y": 0.0}), pd.Series({"x": -0.02, "y": 0.0})   # TE 3.2% -> 2.8%
    assert total_limit_scale(tilt, base, COV2, 0.03) == 1.0



# --------------------------------------------------------------------------------------------- value
def _fred(idx, **over):
    base = {"EXPINF10YR": 2.0, "DGS10": 4.0, "T10YIE": 2.2, "THREEFYTP10": 1.0}
    base |= {f"THREEFYTP{m}": 0.1 * m for m in range(1, 10)}
    base |= over
    return {k: (v if isinstance(v, pd.Series) else pd.Series(float(v), index=idx)) for k, v in base.items()}


def test_value_inputs_definitions_and_lag():
    idx = pd.date_range("2000-01-31", periods=24, freq="ME")
    cape = pd.Series(np.linspace(20, 43, 24), index=idx)
    dist = pd.DataFrame({"AAA|div": 0.25, "AAA|close": 50.0}, index=idx)
    v = sg.value_inputs(_fred(idx), cape, dist, lag=1)
    assert v["CAPE_EY"].iloc[-1] == pytest.approx(100 / cape.iloc[-2])        # lagged one month
    assert v["REAL_10Y"].iloc[-1] == pytest.approx(4.0 - 2.0)
    assert v["TP_8.5"].iloc[-1] == pytest.approx(0.85)                         # interpolated 8Y-9Y
    assert v["DY_AAA"].iloc[-1] == pytest.approx(100 * 3.0 / 50)              # 12 x 0.25 / 50
    assert np.isnan(v["DY_AAA"].iloc[10])                                     # needs 12 months


def test_value_signal_cheap_first_leg_is_positive():
    idx = pd.date_range("2000-01-31", periods=60, freq="ME")
    ey = pd.Series(np.r_[np.full(59, 5.0) + np.sin(np.arange(59)) * 0.1, 7.0], index=idx)   # jump: cheap
    inputs = {"EY": ey, "RY": pd.Series(2.0, index=idx), "A": pd.Series(1.0, index=idx),
              "B": pd.Series(3.0, index=idx)}
    cfg = {"decisions": {"x": {"plus": ["EY"], "minus": ["RY"]},
                         "y": {"plus": {"A": 1.0}, "minus": {"A": 0.5, "B": 0.5}}}}
    raw, z = sg.value(cfg, inputs, idx, ["x", "y", "z"], window=120, min_periods=36)
    assert raw["x"].iloc[-1] == pytest.approx(5.0)
    assert raw["y"].iloc[-1] == pytest.approx(1.0 - 2.0)                      # weighted leg average
    assert z["x"].iloc[-1] > 2                                                # cheap vs its own history
    assert raw["z"].isna().all()                                              # no value spec -> blank


# --------------------------------------------------------------------------------------------- macro themes
def test_macro_indicator_ffill_and_pct_change():
    idx = pd.date_range("2000-01-31", periods=7, freq="ME")
    q = pd.Series([10.0, np.nan, np.nan, 20.0, np.nan, np.nan, np.nan], index=idx)     # quarterly survey
    x = sg.macro_indicator(q, "level", lag=1, ffill=2)
    assert x.iloc[3] == 10 and x.iloc[4] == 20 and np.isnan(x.iloc[0])                   # carried, then lagged
    assert np.isnan(sg.macro_indicator(q, "level", lag=0, ffill=2).iloc[6])             # carried 2 months only
    s = pd.Series([100.0, 110, 121, 133.1], index=idx[:4])
    assert sg.macro_indicator(s, "pct_change_3m", 0).iloc[-1] == pytest.approx(33.1)


def test_macro_themes_orientation_and_partial_data():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1990-01-31", periods=200, freq="ME")
    a = pd.Series(rng.standard_normal(200), index=idx)
    b = pd.Series(rng.standard_normal(200), index=idx)
    b.iloc[:150] = np.nan                                                  # second indicator starts late
    fred = {"A": a, "B": b, "C": -a}
    cfg = {"indicators": {"a": {"series": "A", "transform": "level", "lag": 0, "theme": "g", "orient": 1},
                          "b": {"series": "B", "transform": "level", "lag": 0, "theme": "g", "orient": 1},
                          "c": {"series": "C", "transform": "level", "lag": 0, "theme": "p", "orient": -1}},
           "themes": ["g", "p"], "signs": {"x": [1, 0], "y": [0, -1]}}
    z, out = sg.macro(cfg, fred, idx, ["x", "y", "n"], window=120, min_periods=36)
    assert np.allclose(z["c"].dropna(), z["a"].dropna())                   # orient flips C back to A
    t = idx[100]                                                           # only A available
    assert out.loc[t, "x"] == pytest.approx(z.loc[t, "a"])
    t = idx[-1]                                                            # A and B: sum / sqrt(2)
    assert out.loc[t, "x"] == pytest.approx((z.loc[t, "a"] + z.loc[t, "b"]) / np.sqrt(2))
    assert out.loc[t, "y"] == pytest.approx(-z.loc[t, "c"])
    assert out["n"].isna().all()                                           # no signs -> blank
