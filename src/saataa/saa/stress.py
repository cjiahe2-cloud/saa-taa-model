"""Stage D1: stress tests for the Reference and the SAA (reported, never used to set the SAA).

- historical_replay: total return and worst drawdown of fixed weights (rebalanced monthly) over a past crisis,
  using ETF returns, documented proxies and long-history mutual funds before ETF inception
- equity_crash: covariance-implied returns given an equity-block shock (conditional expectation)
- factor_scenario: macro scenario as factor moves in standard deviations, mapped to assets via factor betas
  (specific risk ignored)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def historical_replay(returns: pd.DataFrame, weights: pd.Series, start: str, end: str) -> dict:
    """Fixed weights rebalanced monthly over [start, end] (month-ends, inclusive). Every held asset must have a
    return in every month: missing history is an error, never silently dropped."""
    r = returns.loc[start:end]
    held = weights[weights.abs() > 1e-12]
    missing = [a for a in held.index if a not in r or r[a].isna().any()]
    if missing:
        raise ValueError(f"No return history for {missing} in {start}..{end}")
    port = r[held.index] @ held.values
    wealth = (1 + port).cumprod()
    dd = wealth / wealth.cummax().clip(lower=1.0) - 1
    return {"total_return": float(wealth.iloc[-1] - 1) * 100, "max_drawdown": float(dd.min()) * 100,
            "months": len(r)}


def equity_crash(cov: pd.DataFrame, weights: pd.Series, W: pd.DataFrame, shock: float,
                 block: str = "equities") -> float:
    """Expected portfolio excess return (%) given the equity block falls by `shock` (e.g. -0.30), using the
    covariance: E[r_i | r_eq] = cov(i, eq) / var(eq) x shock."""
    a = cov.index
    e = W[block].reindex(a).fillna(0.0)
    cov_ie = cov @ e
    beta = cov_ie / float(e @ cov @ e)
    return float(weights.reindex(a).fillna(0.0) @ beta) * shock * 100


def factor_scenario(betas: pd.DataFrame, factor_cov_monthly: pd.DataFrame, weights: pd.Series,
                    shocks_sd: dict) -> tuple[float, pd.Series]:
    """Portfolio excess return (%) for one-year factor moves of `shocks_sd` annual standard deviations.

    Returns (portfolio return, the factor moves in return units)."""
    sd = np.sqrt(np.diag(factor_cov_monthly) * 12)
    moves = pd.Series({f: shocks_sd.get(f, 0.0) for f in betas.columns}) * pd.Series(sd, index=factor_cov_monthly.index)
    asset = betas @ moves.reindex(betas.columns)
    return float(weights.reindex(asset.index).fillna(0.0) @ asset) * 100, moves * 100
