"""Walk-forward TAA backtest: each month-end, size tilts with data known at that date, earn next month's return.

The SAA is held fixed at today's Phase 1 weights; the test measures the tilts only (active return vs the SAA),
so it does not need every SAA asset to have a long history.

`total` (optional) applies the total active-risk limit vs the reference: {"base": SAA - reference weights,
"cov": the SAA's CMA covariance, "limit": decimal}. Both are today's, like the SAA itself.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from saataa.saa.cma import covariance
from saataa.taa.sizing import Tilt, apply_total_limit, combine, size_positions
from saataa.taa.signals import pair_weights


@dataclass
class OverlayResult:
    positions: pd.DataFrame       # month x decision
    active: pd.DataFrame          # month x asset (active weights set at month-end t)
    te: pd.Series                 # ex-ante tracking error at t
    gross: pd.Series              # active return earned over t+1 (indexed by t+1)
    net: pd.Series
    turnover: pd.Series           # traded value at t: sum of |change in asset weight| (buys + sells)
    contrib: pd.DataFrame         # active return per decision over t+1 (gross)
    ics: pd.DataFrame             # IC used per signal at t
    total_te: pd.Series           # total active risk vs the reference at t (NaN without a total limit)
    scale: pd.Series              # factor applied by the total limit at t (1 = not binding)
    fallback: pd.Series           # True where the optimiser failed and positions fell back to zero
    capped: pd.Series             # decisions tightened by the risk-share cap at t
    pair_ret: pd.DataFrame        # realised pair return per decision over t+1 (indexed by t+1)


def pair_cov(pr: pd.DataFrame, t, candidates: list[str], window: int, min_months: int) -> pd.DataFrame | None:
    """Shrunk covariance of pair returns over the last `window` months to t, on complete months.

    Decisions are added in order of data length while at least `min_months` complete months remain.
    """
    hist = pr.loc[:t].iloc[-window:]
    counts = hist[candidates].notna().sum().sort_values(ascending=False)
    chosen = []
    for k in counts.index:
        if counts[k] < min_months:
            break
        if hist[chosen + [k]].dropna().shape[0] >= min_months:
            chosen.append(k)
    if not chosen:
        return None
    return covariance(hist[chosen], window)


def tilt_at(t, P: pd.DataFrame, returns: pd.DataFrame, pr: pd.DataFrame, signals: dict[str, pd.DataFrame],
            ics: dict[str, float], saa: pd.Series, block_of: pd.Series, cfg: dict,
            score_adjust: dict | None = None, total: dict | None = None) -> tuple[Tilt, pd.DataFrame]:
    """Tilt for month-end t. Returns the Tilt and the pair weights used at t."""
    Pt = pair_weights(P, returns.loc[t].notna())
    live = [k for k in P.index if Pt.loc[k].abs().sum() > 0]
    scores = {s: sig.loc[t, live] for s, sig in signals.items()}
    sz = cfg["sizing"]
    score, ic = combine(scores, ics, standardise=sz.get("standardise_score", False), clip=cfg["signals"]["clip"])
    for k, adj in (score_adjust or {}).items():
        if k in score.index:
            score[k] = (0.0 if pd.isna(score[k]) else score[k]) + adj
            if not np.isfinite(ic.get(k, np.nan)) or ic[k] <= 0:
                warnings.warn(f"overlay on {k} has no effect: none of its signals has a positive IC")
    cov = pair_cov(pr, t, [k for k in live if np.isfinite(score.get(k, np.nan))],
                   sz["cov_window_months"], sz["cov_min_months"])
    score, ic = score.reindex(P.index), ic.reindex(P.index)
    if cov is None:
        zero = pd.Series(0.0, index=P.index)
        tilt = Tilt(score, ic, zero, zero, pd.Series(0.0, index=P.columns), 0.0, zero)
    else:
        tilt = size_positions(score, ic, cov, Pt, saa, block_of, sz)
    if total is not None:
        tilt = apply_total_limit(tilt, total["base"], total["cov"], total["limit"])
    return tilt, Pt


def run_overlay(P: pd.DataFrame, returns: pd.DataFrame, pr: pd.DataFrame, signals: dict[str, pd.DataFrame],
                ic_series: dict[str, pd.Series], saa: pd.Series, block_of: pd.Series, cfg: dict,
                total: dict | None = None) -> OverlayResult:
    """Monthly walk-forward run. `ic_series` gives, per signal, the IC usable at each month (NaN = not yet)."""
    start = pd.Timestamp(cfg["backtest"]["start"])
    dates = [t for t in returns.index if t >= start][:-1]          # last month has no realised next return
    cost = cfg["backtest"]["cost_bps"] / 1e4
    pos, act, te, ics_used, tot, scl, fb, cp = {}, {}, {}, {}, {}, {}, {}, {}
    gross, contrib, prr = {}, {}, {}
    for i, t in enumerate(dates):
        ics = {s: float(v.get(t, np.nan)) for s, v in ic_series.items()}
        tilt, Pt = tilt_at(t, P, returns, pr, signals, ics, saa, block_of, cfg, total=total)
        nxt = returns.index[returns.index.get_loc(t) + 1]
        r_next = returns.loc[nxt].reindex(P.columns).fillna(0.0)
        pos[t], act[t], te[t], ics_used[t] = tilt.position, tilt.active, tilt.te, ics
        tot[t], scl[t], fb[t], cp[t] = tilt.total_te, tilt.scale, tilt.fallback, tilt.capped
        gross[nxt] = float(tilt.active @ r_next)
        prr[nxt] = (Pt @ r_next).where(Pt.abs().sum(axis=1) > 0)
        contrib[nxt] = tilt.position * prr[nxt].fillna(0.0)
    positions = pd.DataFrame(pos).T
    active = pd.DataFrame(act).T
    turnover = active.diff().abs().sum(axis=1)
    turnover.iloc[0] = active.iloc[0].abs().sum()
    g = pd.Series(gross)
    net = g - (turnover * cost).set_axis(g.index)              # every unit bought or sold pays the cost
    return OverlayResult(positions, active, pd.Series(te), g, net, turnover, pd.DataFrame(contrib).T,
                         pd.DataFrame(ics_used).T, pd.Series(tot), pd.Series(scl), pd.Series(fb), pd.Series(cp),
                         pd.DataFrame(prr).T)


def active_stats(net: pd.Series, gross: pd.Series, turnover: pd.Series, te_ex_ante: pd.Series) -> dict:
    """Active-return statistics vs the SAA (annualised)."""
    n = len(net)
    te = net.std() * np.sqrt(12)
    wealth = (1 + net).cumprod()
    return {
        "Start": f"{net.index[0]:%Y-%m}", "End": f"{net.index[-1]:%Y-%m}", "Months": n,
        "Active return (gross)": gross.mean() * 12,
        "Active return (net)": net.mean() * 12,
        "Tracking error (realised)": te,
        "Tracking error (ex-ante, avg)": float(te_ex_ante.mean()),
        "Information ratio (net)": net.mean() * 12 / te if te > 0 else np.nan,
        "t-stat (net)": net.mean() / net.std() * np.sqrt(n) if te > 0 else np.nan,
        "Hit rate": float((net > 0).mean()),
        "Max active drawdown": float((wealth / wealth.cummax() - 1).min()),
        "Turnover (one-way, annual)": float(turnover.mean() * 12 / 2),   # half of buys + sells
    }
