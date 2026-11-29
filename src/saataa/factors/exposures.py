"""Factor risk model: asset betas to factors and covariance  Sigma = B Sigma_f B' + D  (monthly units)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FactorModel:
    date: pd.Timestamp
    betas: pd.DataFrame        # assets x factors
    alpha: pd.Series           # monthly intercept (not used for allocation)
    resid_var: pd.Series       # monthly idiosyncratic variance
    factor_cov: pd.DataFrame   # factors x factors
    r2: pd.Series

    @property
    def assets(self) -> list[str]:
        return list(self.betas.index)

    @property
    def asset_cov(self) -> pd.DataFrame:
        B = self.betas.values
        S = B @ self.factor_cov.values @ B.T + np.diag(self.resid_var.values)
        return pd.DataFrame(S, index=self.assets, columns=self.assets)


def ewma_weights(n: int, halflife: float | None) -> np.ndarray:
    """Exponentially decaying weights, most recent last; halflife=None gives equal weights."""
    if halflife is None:
        return np.full(n, 1.0 / n)
    w = 0.5 ** (np.arange(n)[::-1] / halflife)
    return w / w.sum()


def estimate_factor_model(excess: pd.DataFrame, factors: pd.DataFrame, end: pd.Timestamp,
                          window: int, halflife: float | None, min_obs: int) -> FactorModel:
    """Weighted least squares per asset using data up to and including `end`."""
    F = factors.loc[:end].iloc[-window:]
    wf = ewma_weights(len(F), halflife)
    fmean = wf @ F.values
    Fc = F.values - fmean
    factor_cov = pd.DataFrame((Fc * wf[:, None]).T @ Fc / (1 - (wf ** 2).sum()),
                              index=F.columns, columns=F.columns)

    rows, alphas, resid, r2 = {}, {}, {}, {}
    for a in excess.columns:
        y = excess[a].reindex(F.index)
        ok = y.notna().values
        if ok.sum() < min_obs:
            continue
        w = ewma_weights(len(F), halflife)[ok]
        w = w / w.sum()
        X = np.column_stack([np.ones(ok.sum()), F.values[ok]])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], y.values[ok] * sw, rcond=None)
        e = y.values[ok] - X @ coef
        ybar = w @ y.values[ok]
        rows[a] = coef[1:]
        alphas[a] = coef[0]
        resid[a] = max(w @ e ** 2, 1e-10)
        r2[a] = 1 - (w @ e ** 2) / max(w @ (y.values[ok] - ybar) ** 2, 1e-12)
    betas = pd.DataFrame(rows, index=F.columns).T
    return FactorModel(date=end, betas=betas, alpha=pd.Series(alphas), resid_var=pd.Series(resid),
                       factor_cov=factor_cov, r2=pd.Series(r2))


def factor_risk_contributions(exposures: pd.Series, factor_cov: pd.DataFrame,
                              resid_var: float = 0.0) -> pd.Series:
    """Share of total variance from each factor (Euler decomposition) plus 'specific'."""
    b = exposures.values
    Sb = factor_cov.values @ b
    total = b @ Sb + resid_var
    rc = pd.Series(b * Sb / total, index=exposures.index)
    rc["specific"] = resid_var / total
    return rc


def portfolio_factor_risk(weights: pd.Series, model: FactorModel) -> pd.Series:
    """Share of a portfolio's factor-model variance from each factor plus 'specific', and its annual vol.

    Assets outside the model (e.g. cash) carry no risk. Specific risk assumes uncorrelated residuals.
    """
    w = weights.reindex(model.assets).fillna(0.0)
    missing = [a for a, v in weights.items() if abs(v) > 1e-9 and a not in model.assets and a != "cash"]
    if missing:
        raise ValueError(f"Assets with weight but no factor model: {missing}")
    expo = model.betas.T @ w
    resid = float((w ** 2) @ model.resid_var)
    rc = factor_risk_contributions(expo, model.factor_cov, resid)
    rc["vol"] = float(np.sqrt((expo @ model.factor_cov @ expo + resid) * 12))
    return rc
