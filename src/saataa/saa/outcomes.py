"""Stage D2: 20-year outcome simulation in real (inflation-adjusted) terms. Reported only; never sets the SAA.

Method (one set of random draws shared by every portfolio, so comparisons are like-for-like):
- History: the last `history_months` of monthly asset excess returns (ETFs, proxies and long-history funds) and
  US CPI inflation, sampled together so their co-movement is kept.
- Re-centring: asset excess returns are demeaned and re-coloured so their covariance equals the CMA covariance
  (fat tails, crisis clustering and serial dependence of the history are kept); means are set to the CMAs.
  Inflation is demeaned and re-centred to expected inflation (10y breakeven); its historical volatility is kept.
- Stationary block bootstrap (Politis-Romano): blocks of random length, mean `mean_block_months`.
- Mean uncertainty: each path draws its own expected excess returns from N(CMA, cov / mean_uncertainty_years),
  the uncertainty of a sample mean estimated from that many years of data.
- Horizon: years 1..switch_year use the blended CMAs, later years the equilibrium returns; the cash rate is held
  at the CMA cash rate throughout. Portfolios are rebalanced monthly.
- Check: a parametric version with i.i.d. normal monthly returns (≈ lognormal over the horizon), same means and
  covariance, no fat tails or serial dependence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERCENTILES = (5, 25, 50, 75, 95)


def _sym_sqrt(S: np.ndarray, inverse: bool = False) -> np.ndarray:
    vals, vecs = np.linalg.eigh(S)
    vals = np.clip(vals, 1e-18, None)
    return (vecs * vals ** (-0.5 if inverse else 0.5)) @ vecs.T


def recolour(hist: np.ndarray, cov_monthly: np.ndarray) -> np.ndarray:
    """Demean `hist` (months x assets) and transform it so its sample covariance equals `cov_monthly` exactly.
    A symmetric (order-independent) transform: X0 S_hist^-1/2 S_target^1/2."""
    X0 = hist - hist.mean(axis=0)
    S_h = np.cov(X0, rowvar=False, ddof=1)
    return X0 @ _sym_sqrt(S_h, inverse=True) @ _sym_sqrt(cov_monthly)


def stationary_bootstrap(n_hist: int, n_paths: int, n_months: int, mean_block: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano indices (n_paths x n_months): each month starts a new block with probability 1/mean_block,
    otherwise continues the current block (wrapping around the end of the history)."""
    idx = np.empty((n_paths, n_months), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_hist, n_paths)
    new = rng.random((n_paths, n_months)) < 1.0 / mean_block
    starts = rng.integers(0, n_hist, (n_paths, n_months))
    for t in range(1, n_months):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n_hist)
    return idx


def simulate_real_returns(weights: dict[str, pd.Series], hist_excess: pd.DataFrame, hist_inflation: pd.Series,
                          mu_phases: list[tuple[int, pd.Series]], cov_annual: pd.DataFrame, cash: float,
                          inflation_mean: float, n_paths: int, mean_block: float, mean_uncertainty_years: float | None,
                          seed: int, method: str = "bootstrap", chunk: int = 1000) -> dict[str, np.ndarray]:
    """Monthly real returns (n_paths x months) for each portfolio in `weights` (asset ids incl. 'cash', sum 1).

    mu_phases: [(months, annual arithmetic expected excess returns), ...] in order, e.g. [(120, blended),
    (120, equilibrium)]. cash, inflation_mean: annual decimals. method: 'bootstrap' or 'parametric'.
    mean_uncertainty_years None or 0 switches off per-path mean uncertainty.
    """
    assets = list(cov_annual.index)
    if hist_excess[assets].isna().any().any() or hist_inflation.isna().any():
        raise ValueError("History for the outcome simulation has gaps")
    hist_inflation = hist_inflation.reindex(hist_excess.index)
    S_a = cov_annual.loc[assets, assets].values
    Z = recolour(hist_excess[assets].values, S_a / 12)
    I0 = hist_inflation.values - hist_inflation.values.mean()
    n_hist, n_assets = Z.shape
    months = sum(m for m, _ in mu_phases)
    M = np.vstack([np.repeat(mu.reindex(assets).values[None, :] / 12, m, axis=0) for m, mu in mu_phases])
    W = {}
    for name, w in weights.items():
        if abs(float(w.sum()) - 1) > 1e-6:
            raise ValueError(f"Weights for {name} sum to {w.sum():.4f}, not 1")
        W[name] = w.reindex(assets).fillna(0.0).values
    if method == "parametric":
        J = np.cov(np.column_stack([Z, I0]), rowvar=False, ddof=1)
        L = np.linalg.cholesky(J + 1e-14 * np.eye(len(J)))
    unc = np.linalg.cholesky(S_a + 1e-12 * np.eye(n_assets)) / np.sqrt(mean_uncertainty_years) \
        if mean_uncertainty_years else None
    rng = np.random.default_rng(seed)
    out = {name: np.empty((n_paths, months)) for name in weights}
    for s in range(0, n_paths, chunk):
        n = min(chunk, n_paths - s)
        delta = rng.standard_normal((n, n_assets))                       # drawn in both methods (same streams)
        if method == "bootstrap":
            idx = stationary_bootstrap(n_hist, n, months, mean_block, rng)
            shocks, infl = Z[idx], I0[idx]
        elif method == "parametric":
            draws = rng.standard_normal((n, months, n_assets + 1)) @ L.T
            shocks, infl = draws[..., :n_assets], draws[..., n_assets]
        else:
            raise ValueError(f"Unknown method {method}")
        excess = shocks + M[None, :, :]
        if unc is not None:
            excess = excess + (delta @ unc.T)[:, None, :] / 12
        infl = infl + inflation_mean / 12
        for name, w in W.items():
            nominal = cash / 12 + excess @ w
            out[name][s:s + n] = (1 + nominal) / (1 + infl) - 1
    return out


def max_drawdowns(real: np.ndarray) -> np.ndarray:
    """Worst peak-to-trough fall in real wealth along each path (negative decimals; starting wealth 1 is a peak)."""
    wealth = np.cumprod(1 + real, axis=1)
    peak = np.maximum.accumulate(np.maximum(wealth, 1.0), axis=1)
    return (wealth / peak - 1).min(axis=1)


def annualised(real: np.ndarray, years: int) -> np.ndarray:
    """Annualised real return over the first `years` years of each path (decimals)."""
    return np.prod(1 + real[:, :12 * years], axis=1) ** (1 / years) - 1


def outcome_summary(real: np.ndarray, horizons: list[int], target: float | None, dd_threshold: float,
                    benchmark: np.ndarray | None = None) -> dict:
    """Percentiles of annualised real returns per horizon, chance of a real loss, chance of missing `target`
    (annualised, decimal) at the longest horizon, drawdowns, and (pathwise) chance of beating `benchmark`."""
    row = {}
    for h in horizons:
        a = annualised(real, h)
        for p in PERCENTILES:
            row[f"{h}y real return p{p}"] = float(np.percentile(a, p)) * 100
        row[f"{h}y P(real loss)"] = float((a < 0).mean()) * 100
    H = max(horizons)
    aH = annualised(real, H)
    if target is not None:
        row[f"{H}y P(below target)"] = float((aH < target).mean()) * 100
    if benchmark is not None:
        row[f"{H}y P(beats reference)"] = float((aH > annualised(benchmark, H)).mean()) * 100
    dd = max_drawdowns(real[:, :12 * H])
    row["max drawdown median"] = float(np.median(dd)) * 100
    row["max drawdown p5"] = float(np.percentile(dd, 5)) * 100
    row[f"P(drawdown worse than {dd_threshold:.0%})"] = float((dd < dd_threshold).mean()) * 100
    return row


def wealth_fan(real: np.ndarray, years: int) -> pd.DataFrame:
    """Percentiles of real wealth (start = 1) at each year end, year 0..years."""
    wealth = np.cumprod(1 + real[:, :12 * years], axis=1)[:, 11::12]
    wealth = np.column_stack([np.ones(len(wealth)), wealth])
    return pd.DataFrame({f"p{p}": np.percentile(wealth, p, axis=0) for p in PERCENTILES},
                        index=pd.RangeIndex(years + 1, name="year"))
