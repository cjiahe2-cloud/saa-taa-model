"""Information coefficients: correlation between a signal and the next month's risk-adjusted return.

Walk-forward: the IC used at month t is estimated only from signal/outcome pairs fully known by t, pooled across
decisions (one IC per signal is far more stable than one per signal and decision).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def walk_forward_ic(signal: pd.DataFrame, outcome: pd.DataFrame, min_months: int, min_obs: int) -> pd.Series:
    """IC usable at each month t: pooled Pearson correlation over all (decision, tau) with tau <= t-1."""
    x, y = signal.align(outcome, join="inner")
    m = x.notna() & y.notna()
    x, y = x.where(m, 0.0), y.where(m, 0.0)
    sums = pd.DataFrame({
        "n": m.sum(axis=1), "sx": x.sum(axis=1), "sy": y.sum(axis=1),
        "sxx": (x * x).sum(axis=1), "syy": (y * y).sum(axis=1), "sxy": (x * y).sum(axis=1),
        "months": (m.sum(axis=1) > 0).astype(int),
    })
    c = sums.cumsum().shift(1)           # outcome of tau is realised at tau+1 <= t
    num = c["n"] * c["sxy"] - c["sx"] * c["sy"]
    den = np.sqrt((c["n"] * c["sxx"] - c["sx"] ** 2) * (c["n"] * c["syy"] - c["sy"] ** 2))
    ic = num / den.replace(0, np.nan)
    return ic.where((c["months"] >= min_months) & (c["n"] >= min_obs))


def ic_table(signals: dict[str, pd.DataFrame], outcome: pd.DataFrame) -> pd.DataFrame:
    """Full-sample IC per signal x decision (plus pooled), with observation counts. Descriptive only."""
    rows = []
    for s, sig in signals.items():
        x, y = sig.align(outcome, join="inner")
        for k in list(x.columns) + ["All decisions"]:
            if k == "All decisions":
                xs, ys = x.stack(), y.stack()
                xs, ys = xs.align(ys, join="inner")
            else:
                xs, ys = x[k], y[k]
            ok = xs.notna() & ys.notna()
            n = int(ok.sum())
            ic = float(np.corrcoef(xs[ok], ys[ok])[0, 1]) if n > 24 else np.nan
            rows.append({"signal": s, "decision": k, "ic": ic, "n": n,
                         "t_stat": ic * np.sqrt(n) if n > 24 else np.nan})
    return pd.DataFrame(rows)
