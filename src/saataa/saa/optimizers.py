"""Strategic allocation engines.

- reference_portfolio: equities + government bonds matched to risk profile (doc §2.2 starting point)
- factor_space_saa:    target factor exposures (same risk as reference, rediversified across factors), then the
                       long-only asset mix that best delivers them
- mean_variance_saa:   classic max expected return at the reference portfolio's volatility (comparison)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from saataa.factors.exposures import FactorModel


def reference_portfolio(profile: dict, ref_cfg: dict) -> pd.Series:
    eq, bd = profile["equity"], 1 - profile["equity"]
    w = {k: eq * v for k, v in ref_cfg["equity_split"].items()}
    for k, v in ref_cfg["bond_split"].items():
        w[k] = w.get(k, 0) + bd * v
    return pd.Series(w)


def portfolio_stats(w: pd.Series, model: FactorModel) -> dict:
    w = w.reindex(model.assets).fillna(0.0)
    expo = model.betas.T @ w
    sys_var = float(expo @ model.factor_cov @ expo)
    idio_var = float((w ** 2) @ model.resid_var)
    return {"exposures": expo, "sys_var": sys_var, "idio_var": idio_var, "total_var": sys_var + idio_var}


def factor_risk_budget_exposures(factor_cov: pd.DataFrame, budget: dict, target_var: float) -> pd.Series:
    """Long-only factor exposures whose risk contributions match `budget`, scaled to `target_var`.

    Solves the convex risk-budgeting problem  min 0.5 x'Sx - sum(b_k ln x_k).
    """
    names = list(factor_cov.index)
    S = factor_cov.values
    b = np.array([budget[n] for n in names], float)
    b = b / b.sum()
    x0 = np.sqrt(b / np.diag(S))
    res = minimize(lambda x: 0.5 * x @ S @ x - b @ np.log(x), x0,
                   jac=lambda x: S @ x - b / x, bounds=[(1e-8, None)] * len(b), method="L-BFGS-B")
    x = res.x
    x = x * np.sqrt(target_var / (x @ S @ x))
    return pd.Series(x, index=names)


def _bounds(assets: list[str], cons: dict) -> list[tuple[float, float]]:
    over = cons.get("max_weight_overrides", {})
    return [(0.0, over.get(a, cons["max_weight"])) for a in assets]


def _solve(objective, n, bounds, extra_cons=(), x0=None):
    x0 = np.full(n, 1.0 / n) if x0 is None else x0
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra_cons]
    res = minimize(objective, x0, bounds=bounds, constraints=cons, method="SLSQP",
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def factor_space_saa(model: FactorModel, target_expo: pd.Series, cons: dict) -> pd.Series:
    """Asset weights minimising factor-exposure tracking error (in factor-risk units) plus specific risk."""
    assets = model.assets
    B = model.betas[target_expo.index].values
    S = model.factor_cov.loc[target_expo.index, target_expo.index].values
    D = model.resid_var.values
    t = target_expo.values
    lam = cons.get("idio_penalty", 1.0)
    scale = 1.0 / (t @ S @ t)

    def obj(w):
        d = B.T @ w - t
        return scale * (d @ S @ d + lam * (w ** 2) @ D)

    w = _solve(obj, len(assets), _bounds(assets, cons))
    return pd.Series(w, index=assets)


def mean_variance_saa(model: FactorModel, mu: pd.Series, target_var: float, cons: dict) -> pd.Series:
    """Maximise expected excess return subject to portfolio variance <= target (factor-model covariance)."""
    assets = model.assets
    m = mu.reindex(assets).values
    Sig = model.asset_cov.values
    vol_cons = [{"type": "ineq", "fun": lambda w: target_var - w @ Sig @ w}]
    w = _solve(lambda w: -m @ w * 100, len(assets), _bounds(assets, cons), vol_cons)
    return pd.Series(w, index=assets)


def naive_cma(excess: pd.DataFrame, model: FactorModel, cma_cfg: dict) -> pd.Series:
    """Phase 1 placeholder expected excess returns (monthly):
    blend of trailing mean excess return and an equal-Sharpe prior (mu = SR * vol)."""
    hist = excess.loc[: model.date, model.assets]
    vol = np.sqrt(np.diag(model.asset_cov.values))
    prior = cma_cfg["prior_sharpe"] / np.sqrt(12) * vol
    hw = cma_cfg["history_weight"]
    mu = hw * hist.mean().values + (1 - hw) * prior
    return pd.Series(mu, index=model.assets)
