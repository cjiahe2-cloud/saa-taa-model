import pandas as pd
import pytest

from saataa.saa.governance import drift, rebalance, rebalancing_ranges, review_triggers

CFG = {"wide_blocks": ["equities"], "wide_pp": 3.0, "band_pp": 2.0, "band_relative": 0.25,
       "zero_weight_max_pp": 1.0}
SAA = pd.Series({"equities": 0.53, "govt_bonds": 0.20, "credit": 0.14, "gold": 0.09, "commodities": 0.04,
                 "cash": 0.0})


def test_ranges():
    r = rebalancing_ranges(SAA, CFG)
    assert r.loc["equities", ["lower", "upper"]].tolist() == pytest.approx([50, 56])
    assert r.loc["govt_bonds", "band_pp"] == 2.0                      # 2pp < 25% of 20
    assert r.loc["commodities", "band_pp"] == pytest.approx(1.0)      # 25% of 4 < 2pp
    assert r.loc["cash", ["lower", "upper"]].tolist() == [0.0, 1.0]


def test_halfway_rebalance_after_equity_rally():
    target = SAA * 100
    r = rebalancing_ranges(SAA, CFG)
    cur = drift(target, "equities", 4.0)
    assert cur.sum() == pytest.approx(100) and cur["equities"] == pytest.approx(57)
    t = rebalance(cur, target, r, 0.5)
    assert t.sum() == pytest.approx(0, abs=1e-12)
    assert t["equities"] == pytest.approx(-2.0)                      # halfway: 57 -> 55
    under = (target - cur).drop("equities")
    assert (t.drop("equities") >= -1e-12).all()
    assert (t.drop("equities") <= under.clip(lower=0) + 1e-9).all()  # nobody pushed past target
    assert t["cash"] == 0


def test_no_trade_inside_range():
    target = SAA * 100
    cur = drift(target, "equities", 2.0)
    assert (rebalance(cur, target, rebalancing_ranges(SAA, CFG)) == 0).all()


def test_review_triggers():
    stats = {"tracking_error": 0.02, "te_budget": 0.02, "equity_beta": 0.63, "reference_beta": 0.68}
    t = review_triggers(SAA, SAA, stats, {"block_change_pp": 5.0})
    assert not t["triggered"].any()
    moved = SAA.copy()
    moved[["equities", "credit"]] += [-0.06, 0.06]
    t = review_triggers(SAA, moved, {**stats, "equity_beta": 0.70}, {"block_change_pp": 5.0})
    assert t["triggered"].tolist() == [True, False, True]
    assert not review_triggers(None, SAA, stats, {"block_change_pp": 5.0})["triggered"].any()
