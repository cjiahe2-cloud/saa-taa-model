"""Information coefficients: correlation between a signal and the next month's risk-adjusted return.

Walk-forward: the IC used at month t is estimated only from signal/outcome pairs fully known by t, pooled across
decisions (one IC per signal is far more stable than one per signal and decision).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def walk_forward_ic(signal: pd.DataFrame, outcome: pd.DataFrame, min_months: int, min_obs: int,
                    horizon: int = 1, with_months: bool = False):
    """IC usable at each month t: pooled Pearson correlation over all (decision, tau) with tau <= t-horizon.

    `outcome` at tau must be realised by tau + horizon. With `with_months`, also returns the number of months used.
    """
    x, y = signal.align(outcome, join="inner")
    m = x.notna() & y.notna()
    x, y = x.where(m, 0.0), y.where(m, 0.0)
    sums = pd.DataFrame({
        "n": m.sum(axis=1), "sx": x.sum(axis=1), "sy": y.sum(axis=1),
        "sxx": (x * x).sum(axis=1), "syy": (y * y).sum(axis=1), "sxy": (x * y).sum(axis=1),
        "months": (m.sum(axis=1) > 0).astype(int),
    })
    c = sums.cumsum().shift(horizon)     # outcome of tau is realised at tau+horizon <= t
    num = c["n"] * c["sxy"] - c["sx"] * c["sy"]
    den = np.sqrt((c["n"] * c["sxx"] - c["sx"] ** 2) * (c["n"] * c["syy"] - c["sy"] ** 2))
    ic = (num / den.replace(0, np.nan)).where((c["months"] >= min_months) & (c["n"] >= min_obs))
    return (ic, c["months"]) if with_months else ic


def shrink_ic(ic: pd.Series, months: pd.Series, prior: float, k: float) -> pd.Series:
    """IC shrunk toward a prior: (k x prior + T x IC) / (k + T), T = months of history, floored at zero."""
    T = months.reindex(ic.index).fillna(0.0)
    return ((k * prior + T * ic) / (k + T)).clip(lower=0.0).where(ic.notna())


def clustered_t(x: pd.DataFrame, y: pd.DataFrame, lags: int = 0) -> tuple[float, float, int]:
    """Pooled IC with a t-statistic clustered by month (Newey-West with `lags` across months).

    Each month's contribution u_t = sum over decisions of standardised x times standardised y; the pooled IC is
    sum(u) / N and its t-stat is mean(u) / se(mean(u)), so correlated decisions in one month count once.
    Returns (ic, t_stat, n).
    """
    x, y = x.align(y, join="inner")
    m = x.notna() & y.notna()
    n = int(m.values.sum())
    if n <= 24:
        return np.nan, np.nan, n
    xs, ys = x.where(m), y.where(m)
    xz = (xs - np.nanmean(xs.values)) / np.nanstd(xs.values)
    yz = (ys - np.nanmean(ys.values)) / np.nanstd(ys.values)
    u = (xz * yz).sum(axis=1, min_count=1).dropna()
    ic = float(u.sum() / n)
    T = len(u)
    e = (u - u.mean()).values
    var = e @ e / T
    for L in range(1, lags + 1):
        var += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / T
    t = float(u.mean() / np.sqrt(var / T)) if var > 0 else np.nan
    return ic, t, n


def ic_table(signals: dict[str, pd.DataFrame], outcome: pd.DataFrame) -> pd.DataFrame:
    """Full-sample IC per signal x decision (plus pooled), with observation counts. Descriptive only.

    t-stats: one decision = IC x sqrt(n); pooled = clustered by month (`clustered_t`).
    """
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
            t = ic * np.sqrt(n) if n > 24 else np.nan
            if k == "All decisions":
                t = clustered_t(x, y)[1]
            rows.append({"signal": s, "decision": k, "ic": ic, "n": n, "t_stat": t})
    return pd.DataFrame(rows)
