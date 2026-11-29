"""Stage B2: equity building blocks (dividend yield, CAPE valuation change), Shiller date parsing, real CMAs."""
import numpy as np
import pandas as pd
import pytest

from saataa.data.sources import cape_from_table
from saataa.saa.cma import cape_valuation, conditional_returns, dividend_yields

VAL = {"anchor": "median", "anchor_years": 30, "reversion": 0.5, "horizon_years": 10, "cap_pp": 1.0}


def test_shiller_dates_parse_october_correctly():
    s = cape_from_table([2026.09, 2026.1, 2026.11], [38.0, 39.0, 40.0])
    assert [d.strftime("%Y-%m") for d in s.index] == ["2026-09", "2026-10", "2026-11"]


def test_cape_valuation_half_reversion_and_cap():
    idx = pd.date_range("1990-01-31", "2026-10-31", freq="ME")
    cape = pd.Series(25.0, index=idx)
    cape.iloc[-1] = 30.0                                          # anchor (30y median) stays 25
    v = cape_valuation(cape, "2026-10-31", VAL)
    target = np.sqrt(30 * 25)                                     # half-way in logs
    assert v["target"] == pytest.approx(target)
    assert v["value"] == pytest.approx(100 * ((target / 30) ** 0.1 - 1))
    assert not v["capped"]
    cape.iloc[-1] = 60.0                                          # very expensive -> capped at -1pp
    v = cape_valuation(cape, "2026-10-31", VAL)
    assert v["value"] == pytest.approx(-1.0) and v["capped"] and v["raw"] < -1.0


def test_cape_valuation_ignores_data_after_as_of():
    idx = pd.date_range("1990-01-31", "2026-11-30", freq="ME")
    cape = pd.Series(25.0, index=idx)
    cape.iloc[-1] = 99.0                                          # November value must not be used
    assert cape_valuation(cape, "2026-10-31", VAL)["cape"] == 25.0


def test_dividend_yield_averages_years_and_smooths_special():
    idx = pd.date_range("2023-01-31", "2026-10-31", freq="ME")
    div = pd.Series(0.0, index=idx)
    div[idx.month == 6] = 1.0
    div[(idx.month == 12) & (idx.year == 2025)] = 5.0            # one-off special
    dist = pd.DataFrame({"X|div": div, "X|close": 100.0})
    out = dividend_yields(dist, {"a": "X"}, "2026-10-31", 3)["a"]
    assert out["ttm"] == pytest.approx(6.0)                       # Jun-26 1.0 + Dec-25 5.0
    assert out["value"] == pytest.approx((3 * 1.0 + 5.0) / 3)    # 3 Junes + special, averaged over 3 years


def _cond_cfg():
    eq = {"dividend_years": 3,
          "net_buyback": {a: {"value": v} for a, v in dict(us_eq=1.0, eu_eq=0.0, jp_eq=0.5, em_eq=-1.0).items()},
          "real_growth": {a: {"value": v} for a, v in dict(us_eq=1.5, eu_eq=1.0, jp_eq=0.5, em_eq=2.0).items()},
          "valuation": {"us_eq": VAL}}
    return {"conditional": {
        "cash_rate_method": "tbill", "cash_rate_manual": 3.0, "long_cap_pp": 1.0,
        "bond_maturity_years": {"ust_short": 2, "ust_int": 8.5, "ust_long": 25, "tips": 7, "glb_agg": 8},
        "credit_losses": {"ig": 0.2, "hy": 2.0, "emd": 1.0}, "reits": {"real_growth": 0.5}, "equity": eq,
        "manual": {"glb_agg_hedged_yield": {"value": 4.5, "source": "x"},
                   "reits_dividend_yield": {"value": 3.6, "source": "x"}, "equity_pe_override": {}}}}


def test_equity_return_is_sum_of_building_blocks():
    fred = {**{f"term_premium_{m}y": 0.1 * m for m in range(1, 10)}, "term_premium_10y": 1.0,
            "ust_2y": 4.0, "ust_5y": 4.2, "ust_10y": 4.5, "ust_30y": 4.8, "real_10y": 2.0, "breakeven_10y": 2.3,
            "tbill_3m": 4.0, "ig_yield": 5.0, "hy_yield": 7.0, "em_yield": 6.5}
    pe = {a: 20.0 for a in ["us_eq", "eu_eq", "jp_eq", "em_eq"]}
    equity = {"dividend_yield": {a: {"value": 2.0, "ttm": 2.0, "date": "2026-10"} for a in pe},
              "valuation": {"us_eq": {"value": -1.0, "cape": 40, "target": 33, "anchor": 27, "capped": True}}}
    t = conditional_returns(_cond_cfg(), fred, {"x": "2026-10-31"}, pe, equity=equity)
    assert t.loc["us_eq", "conditional"] == pytest.approx(2.0 + 1.0 + 1.5 - 1.0 + 2.3)
    assert t.loc["em_eq", "conditional"] == pytest.approx(2.0 - 1.0 + 2.0 + 0.0 + 2.3)
    assert t.loc["us_eq", "valuation"] == -1.0 and t.loc["eu_eq", "valuation"] == 0.0
    legacy = conditional_returns(_cond_cfg(), fred, {"x": "2026-10-31"}, pe)
    assert legacy.loc["us_eq", "conditional"] == pytest.approx(100 / 20 + 2.3)   # earnings-yield fallback
