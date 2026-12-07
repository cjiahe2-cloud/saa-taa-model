"""Combine signals by confidence (IC) and size positions by risk budgeting (doc §2.2, Stage 2).

1. Combined score per decision: IC-weighted sum of its available signal scores, rescaled to unit variance
   (sum w z / sqrt(sum w^2), as if the signals were independent), so a decision with fewer signals does not get
   a larger score. Combined IC = IC-weighted average of the signal ICs (no diversification credit).
2. Expected active return (Grinold): alpha_k = sqrt(12) x IC_k x score_k x vol_k   (annual).
3. Positions: maximise alpha'a - (lambda/2) a'Ra  subject to tracking error <= budget, per-block and per-asset
   active limits, a cap per position, the sign of each position = the sign of its signal, and long-only
   total weights. lambda is calibrated once against a reference IC: at that IC and a typical score on every
   decision the full budget is used, so total risk rises and falls with measured IC.
   Risk cap: no decision may take more than `max_risk_share` of the tracking-error variance (1/n if fewer than
   three decisions are active); a decision above it gets a tighter bound and the problem is solved again.
   R is the risk model used for sizing:
     diagonal (default) = risk budgeting: each decision's stand-alone risk is proportional to IC x score,
                          so correlations do not turn one decision into a hedge for another;
     full               = full mean-variance (correlations used for sizing too).
   The tracking-error limit always uses the full covariance.
4. Total active-risk limit (governance): the SAA's own active risk (SAA - reference) plus the TAA tilts must stay
   within a total tracking-error limit vs the reference, measured on the SAA's CMA covariance. If the tilts
   would breach it, all of them are scaled down by the same factor (the SAA is never changed). Scaling towards
   zero keeps every other limit, the long-only rule and the sign of each view.

Long-only and unlevered throughout: a decision is an overweight of one leg funded by an underweight of the other,
never a short position, and no asset can be underweighted by more than its SAA weight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class Tilt:
    score: pd.Series          # combined score per decision (std-dev units)
    ic: pd.Series             # combined IC per decision
    alpha: pd.Series          # expected active return per unit position (annual, decimal)
    position: pd.Series       # active position per decision (overweight first leg +a, underweight second -a)
    active: pd.Series         # active asset weights = P' a
    te: float                 # ex-ante tracking error (annual, decimal)
    risk_share: pd.Series     # share of tracking-error variance per decision
    total_te: float = np.nan  # total active risk vs the reference (SAA + TAA), on the SAA's CMA covariance
    scale: float = 1.0        # factor applied to the tilts by the total active-risk limit (1 = not binding)
    fallback: bool = False    # the optimiser failed and positions fell back to zero
    capped: int = 0           # decisions whose bound was tightened by the risk-share cap


def combine(scores: dict[str, pd.Series], ics: dict[str, float], standardise: bool = False,
            clip: float | None = None) -> tuple[pd.Series, pd.Series]:
    """IC-weighted combined score and combined IC per decision. Signals with IC <= 0 get no weight.

    standardise: divide by sqrt(sum w^2) instead of sum w (unit variance for independent unit-variance signals).
    """
    S = pd.DataFrame(scores)
    w = pd.Series({s: max(float(ics.get(s, np.nan)), 0.0) if np.isfinite(ics.get(s, np.nan)) else 0.0
                   for s in S.columns})
    W = S.notna().astype(float) * w
    tot = W.sum(axis=1)
    norm = np.sqrt((W ** 2).sum(axis=1)) if standardise else tot
    score = (S.fillna(0.0) * W).sum(axis=1) / norm.replace(0, np.nan)
    if clip is not None:
        score = score.clip(-clip, clip)
    ic = (W * w).sum(axis=1) / tot.replace(0, np.nan)
    return score, ic


def size_positions(score: pd.Series, ic: pd.Series, cov: pd.DataFrame, P: pd.DataFrame, saa: pd.Series,
                   block_of: pd.Series, cfg: dict) -> Tilt:
    """Optimal active positions for the decisions in `cov` (others get zero)."""
    ks = [k for k in cov.index if np.isfinite(score.get(k, np.nan)) and np.isfinite(ic.get(k, np.nan))
          and ic[k] > 0]
    zero = pd.Series(0.0, index=P.index)
    if not ks:
        return Tilt(score, ic, zero, zero, pd.Series(0.0, index=P.columns), 0.0, zero)
    S = cov.loc[ks, ks].values
    vol = np.sqrt(np.diag(S))
    alpha = np.sqrt(12) * ic[ks].values * score[ks].values * vol
    te_max = cfg["tracking_error"]
    ic_level = cfg.get("ic_reference") or float(ic[ks].mean())
    lam = np.sqrt(12 * len(ks)) * ic_level * cfg["full_budget_score"] / te_max

    Pk = P.loc[ks].values                         # decision x asset
    blocks = block_of.reindex(P.columns)
    B = pd.get_dummies(blocks).T.reindex(columns=P.columns).fillna(0).astype(float).values   # block x asset
    w0 = saa.reindex(P.columns).fillna(0.0).values
    ma, mb = cfg["max_active_asset"], cfg["max_active_block"]
    # linear constraints G a <= h
    G = np.vstack([Pk.T, -Pk.T, B @ Pk.T, -(B @ Pk.T)])
    h = np.concatenate([np.full(Pk.shape[1], ma), np.minimum(ma, w0), np.full(B.shape[0], mb),
                        np.full(B.shape[0], mb)])
    R = np.diag(np.diag(S)) if cfg.get("risk_model", "diagonal") == "diagonal" else S
    sc = 1e4
    cons = [{"type": "ineq", "fun": lambda a: h - G @ a, "jac": lambda a: -G},
            {"type": "ineq", "fun": lambda a: sc * (te_max ** 2 - a @ S @ a), "jac": lambda a: -2 * sc * S @ a}]
    # each position follows its own signal (no hedging trades against the view) and is capped
    cap = np.full(len(ks), cfg["max_position"])

    def solve(cap):
        bounds = [(0.0, c) if x > 0 else (-c, 0.0) for x, c in zip(alpha, cap)]
        res = minimize(lambda a: -sc * (alpha @ a - lam / 2 * a @ R @ a), np.zeros(len(ks)),
                       jac=lambda a: -sc * (alpha - lam * R @ a), bounds=bounds, constraints=cons, method="SLSQP",
                       options={"ftol": 1e-12, "maxiter": 500})
        a = res.x
        # guard against constraint violations from the solver: fall back to no positions
        viol = max(0.0, float((G @ a - h).max()), float(a @ S @ a) - te_max ** 2 * (1 + 1e-4))
        if viol > 1e-6 or not np.isfinite(a).all():
            return np.zeros(len(ks)), True
        return a, False

    a, failed = solve(cap)
    capped = set()
    share_max = cfg.get("max_risk_share")
    if share_max and not failed:
        for _ in range(30):
            var = float(a @ S @ a)
            n = int((np.abs(a) > 1e-6).sum())
            if var <= 0 or n == 0:
                break
            rs = a * (S @ a) / var
            lim = max(share_max, 1.0 / n)
            over = np.where(rs > lim + 1e-3)[0]
            if not len(over):
                break
            for i in over:
                cap[i] = abs(a[i]) * np.sqrt(lim / rs[i]) * 0.99
                capped.add(i)
            a, failed = solve(cap)
            if failed:
                break
    pos = zero.copy()
    pos[ks] = a
    var = float(a @ S @ a)
    rs = zero.copy()
    if var > 0:
        rs[ks] = a * (S @ a) / var
    al = zero.copy()
    al[ks] = alpha
    return Tilt(score, ic, al, pos, pd.Series(Pk.T @ a, index=P.columns), float(np.sqrt(var)), rs,
                fallback=failed, capped=len(capped))


def total_limit_scale(tilt: pd.Series, base: pd.Series, cov: pd.DataFrame, limit: float) -> float:
    """Largest k in [0, 1] with TE(base + k x tilt) <= limit.

    tilt: TAA active asset weights (TAA - SAA); base: the SAA's active weights (SAA - reference); cov: the SAA's
    CMA covariance (annual decimals). k = 0 if the SAA alone is above the limit (no room for tilts).
    """
    x = tilt.reindex(cov.index).fillna(0.0).values
    d = base.reindex(cov.index).fillna(0.0).values
    S = cov.values
    a, b, c = x @ S @ x, 2 * d @ S @ x, d @ S @ d - limit ** 2
    if a + b + c <= 0:                       # k = 1 fits
        return 1.0
    if c >= 0 or a <= 0:
        return 0.0
    return float(min(1.0, max(0.0, (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a))))


def apply_total_limit(t: Tilt, base: pd.Series, cov: pd.DataFrame, limit: float) -> Tilt:
    """Scale the tilts so total active risk vs the reference stays within `limit` (see module docstring, 4)."""
    k = total_limit_scale(t.active, base, cov, limit)
    act = t.active * k
    tot = (base.reindex(cov.index).fillna(0.0) + act.reindex(cov.index).fillna(0.0)).values
    return Tilt(t.score, t.ic, t.alpha, t.position * k, act, t.te * k, t.risk_share,
                float(np.sqrt(tot @ cov.values @ tot)), k, t.fallback, t.capped)
