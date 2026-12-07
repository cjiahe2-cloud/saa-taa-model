"""Robustness checks for the TAA backtest (review item C, pre-registered 2026-12-07). Reported only: none of
these changes the model.

- cost_table:      net active return and IR at other trading costs, and the breakeven cost
- subperiods:      active return, tracking error and IR by sub-period
- static_timing:   each decision's active return split into a static tilt (average position x average return)
                   and timing (the covariance of position and return)
- te_bias:         realised vs ex-ante tracking error (bias statistic)
- ic_decay:        pooled IC at longer horizons, with month-clustered Newey-West t-stats
- carry_level:     carry as a level divided by pair volatility (not de-meaned), for a sensitivity run
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from saataa.taa.ic import clustered_t


def _ir(x: pd.Series) -> float:
    s = x.std()
    return float(x.mean() * 12 / (s * np.sqrt(12))) if s > 0 else np.nan


def cost_table(gross: pd.Series, turnover: pd.Series, costs_bps: list[float]) -> pd.DataFrame:
    """Net active return and IR at each cost (bp on every unit bought or sold). Breakeven in the last row."""
    tv = turnover.set_axis(gross.index)
    rows = [{"cost_bps": c, "active_net": float((gross - tv * c / 1e4).mean() * 12),
             "information_ratio": _ir(gross - tv * c / 1e4)} for c in costs_bps]
    rows.append({"cost_bps": float(gross.mean() / tv.mean() * 1e4), "active_net": 0.0, "information_ratio": 0.0,
                 "note": "breakeven"})
    return pd.DataFrame(rows)


def subperiods(net: pd.Series, periods: list[tuple[str, str]]) -> pd.DataFrame:
    """Active return, tracking error and IR of the net active return in each period."""
    rows = []
    for a, b in periods:
        x = net.loc[a:b]
        rows.append({"period": f"{a[:4]}–{b[:4]}", "months": len(x), "active_net": float(x.mean() * 12),
                     "tracking_error": float(x.std() * np.sqrt(12)), "information_ratio": _ir(x),
                     "hit_rate": float((x > 0).mean())})
    return pd.DataFrame(rows)


def static_timing(positions: pd.DataFrame, pair_ret: pd.DataFrame) -> pd.DataFrame:
    """Per decision: annual active return = static (mean position x mean return) + timing (their covariance).

    positions are set at t, pair returns earned over t+1. Shares are of all backtest months, so the totals add up
    to the backtest's gross active return.
    """
    p = positions.set_axis(pair_ret.index)
    N = len(p)
    rows = []
    for k in p.columns:
        ok = pair_ret[k].notna()
        pk, rk = p.loc[ok, k].fillna(0.0), pair_ret.loc[ok, k]
        n = int(ok.sum())
        if n == 0:
            continue
        total = float((pk * rk).sum() / N * 12)
        static = float(pk.mean() * rk.mean() * n / N * 12)
        rows.append({"decision": k, "total": total, "static": static, "timing": total - static,
                     "avg_position": float(pk.mean())})
    return pd.DataFrame(rows).set_index("decision")


def te_bias(gross: pd.Series, te_ex_ante: pd.Series) -> dict:
    """Bias statistic: std of (active return / ex-ante monthly TE). 1 = forecasts right on average."""
    te = te_ex_ante.set_axis(gross.index)
    z = (gross / (te / np.sqrt(12))).replace([np.inf, -np.inf], np.nan).dropna()
    return {"bias_statistic": float(z.std()),
            "realised_te": float(gross.std() * np.sqrt(12)),
            "ex_ante_te_rms": float(np.sqrt((te ** 2).mean()))}


def forward_outcome(pr: pd.DataFrame, vol: pd.DataFrame, h: int) -> pd.DataFrame:
    """Risk-adjusted pair return over the next h months, aligned to t (all h months required)."""
    fwd = sum(pr.shift(-j) for j in range(1, h + 1))
    return fwd / (vol / np.sqrt(12) * np.sqrt(h))


def ic_decay(signals: dict[str, pd.DataFrame], pr: pd.DataFrame, vol: pd.DataFrame,
             horizons: list[int]) -> pd.DataFrame:
    """Full-sample pooled IC per signal at each horizon; t-stat clustered by month, Newey-West lags h-1."""
    rows = []
    for h in horizons:
        out = forward_outcome(pr, vol, h)
        for s, sig in signals.items():
            ic, t, n = clustered_t(sig, out, lags=h - 1)
            rows.append({"signal": s, "horizon_months": h, "ic": ic, "t_stat": t, "n": n})
    return pd.DataFrame(rows)


def carry_level(raw: pd.DataFrame, vol: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    """Carry level / pair volatility, scaled by its own trailing RMS (not de-meaned, so the level is kept)."""
    x = (raw / 100) / vol.reindex(raw.index)
    rms = np.sqrt((x ** 2).rolling(window, min_periods=min_periods).mean())
    return x / rms
