"""Build monthly total-return series per asset: ETF where available, documented proxy before inception."""
from __future__ import annotations

import numpy as np
import pandas as pd

from saataa.data import sources


def par_bond_price(coupon, yld, maturity):
    """Price (per 1 of face) of a semi-annual bond. Vectorised; handles near-zero yields."""
    coupon, yld = np.asarray(coupon, float), np.asarray(yld, float)
    n = 2.0 * maturity
    small = np.abs(yld) < 1e-8
    y = np.where(small, 1e-8, yld)
    disc = (1 + y / 2) ** (-n)
    price = coupon / y * (1 - disc) + disc
    return np.where(small, coupon * maturity + 1.0, price)


def constant_maturity_return(yields_pct: pd.Series, maturity: float) -> pd.Series:
    """Monthly total return of a constant-maturity par bond rolled each month.

    Buy a par bond at last month's yield, hold one month (accrue coupon, reprice at this month's yield).
    """
    y = yields_pct / 100.0
    y0 = y.shift(1)
    price = par_bond_price(y0, y, maturity - 1 / 12)
    r = pd.Series(price - 1.0 + y0.values / 12.0, index=y.index)
    return r.where(y0.notna())


def cash_return(irx_pct: pd.Series) -> pd.Series:
    """T-bill return earned over month t, using the yield at the end of t-1."""
    return (irx_pct / 100.0 / 12.0).shift(1)


def ust2y_yield(raw: pd.DataFrame) -> pd.Series:
    """2Y yield: FRED DGS2 if available, otherwise interpolated between 13-week bill and 5Y yields."""
    fred = sources.fred_series("DGS2")
    interp = raw["^IRX"] + (raw["^FVX"] - raw["^IRX"]) * (2 - 0.25) / (5 - 0.25)
    if fred is not None:
        return fred.reindex(raw.index).combine_first(interp)
    return interp


def build_asset_returns(universe: dict, raw: pd.DataFrame,
                        long_history: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (returns, source) where source marks each month as 'etf', 'proxy' or 'long_proxy'.

    long_history=True additionally fills months before the ETF/backfill with the asset's `long_history` fund
    (SAA long-window risk estimates and stress tests only; the TAA never uses it).
    """
    cash = cash_return(raw["^IRX"])
    yield_series = {"UST2Y": ust2y_yield(raw)}
    rets, src = {}, {}
    for a in universe["assets"]:
        etf = raw[a["ticker"]].pct_change(fill_method=None)
        etf = etf.where(raw[a["ticker"]].shift(1).notna())
        bf = a.get("backfill")
        proxy = pd.Series(np.nan, index=raw.index)
        if bf:
            if bf["type"] == "kf":
                kf = sources.ken_french_market(bf["region"])
                proxy = (kf["Mkt-RF"] + kf["RF"]).reindex(raw.index)
            elif bf["type"] == "bond":
                y = yield_series.get(bf["yield"], raw.get(bf["yield"]))
                proxy = constant_maturity_return(y, bf["maturity"])
            elif bf["type"] == "fred_bond":
                y = sources.fred_series(bf["series"])
                if y is not None:
                    proxy = constant_maturity_return(y.reindex(raw.index), bf["maturity"])
            elif bf["type"] == "ticker":
                proxy = raw[bf["ticker"]].pct_change(fill_method=None)
                if bf.get("add_cash"):
                    proxy = proxy + cash
            elif bf["type"] == "cash":
                proxy = cash
        first_etf = etf.first_valid_index()
        if first_etf is None:
            combined, is_etf = proxy, pd.Series(False, index=raw.index)
        else:
            combined = etf.copy()
            before = combined.index < first_etf
            combined[before] = proxy[before]
            is_etf = pd.Series(~before, index=raw.index)
        label = np.where(combined.isna(), "", np.where(is_etf, "etf", "proxy"))
        lh = a.get("long_history")
        if long_history and lh:
            if lh["ticker"] not in raw:
                raise KeyError(f"Long-history proxy {lh['ticker']} for {a['id']} is missing from the price data.")
            fund = raw[lh["ticker"]].pct_change(fill_method=None).where(raw[lh["ticker"]].shift(1).notna())
            gap = combined.isna() & fund.notna()
            first = combined.first_valid_index()
            gap &= combined.index < first if first is not None else gap
            combined = combined.where(~gap, fund)
            label = np.where(gap, "long_proxy", label)
        rets[a["id"]] = combined
        src[a["id"]] = label
    returns = pd.DataFrame(rets)
    source = pd.DataFrame(src, index=raw.index)
    return returns, source
