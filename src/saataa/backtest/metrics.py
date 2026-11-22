"""Performance metrics matched to objective (doc §2.8): Sharpe, Information, Sortino, Omega, drawdown."""
from __future__ import annotations

import numpy as np
import pandas as pd

CRISES = {
    "Dot-com bust (2000-02)": ("2000-04-01", "2002-09-30"),
    "Global Financial Crisis (2007-09)": ("2007-11-01", "2009-02-28"),
    "Euro crisis (2011)": ("2011-05-01", "2011-09-30"),
    "Taper tantrum (2013)": ("2013-05-01", "2013-06-30"),
    "COVID crash (2020)": ("2020-02-01", "2020-03-31"),
    "Inflation shock (2022)": ("2022-01-01", "2022-10-31"),
}


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def perf_stats(r: pd.Series, cash: pd.Series, bench: pd.Series | None = None) -> dict:
    r = r.dropna()
    ex = r - cash.reindex(r.index)
    n = len(r)
    ann_ret = (1 + r).prod() ** (12 / n) - 1
    vol = r.std() * np.sqrt(12)
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(12)
    gains, losses = ex[ex > 0].sum(), -ex[ex < 0].sum()
    out = {
        "Ann. return": ann_ret,
        "Volatility": vol,
        "Sharpe": ex.mean() * 12 / vol,
        "Sortino": ex.mean() * 12 / downside if downside > 0 else np.nan,
        "Omega (0% excess)": gains / losses if losses > 0 else np.nan,
        "Max drawdown": drawdown(r).min(),
        "Worst month": r.min(),
    }
    if bench is not None:
        act = r - bench.reindex(r.index)
        te = act.std() * np.sqrt(12)
        out["Tracking error"] = te
        out["Information ratio"] = act.mean() * 12 / te if te > 0 else np.nan
    return out


def crisis_returns(returns: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, (a, b) in CRISES.items():
        sub = returns.loc[a:b]
        if len(sub) and sub.index[0] <= pd.Timestamp(a) + pd.offsets.MonthEnd(1):
            rows[name] = (1 + sub).prod() - 1
    return pd.DataFrame(rows).T
