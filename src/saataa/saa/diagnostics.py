"""Stage C diagnostics for the SAA optimiser (reported, never used to set the SAA).

- simple_rule: reference + the same diversifiers, then re-risk bonds -> equities back to reference volatility
- near_optimal_range: how far each core block can move while giving up at most `tol` of utility
- resampled_weights: Michaud-style weight dispersion from re-estimated inputs (5th-95th percentiles)
- unanchored_mvo: what a plain max-return optimiser does with no anchor, bands or diversifier budgets
- te_frontier: expected return of the SAA as the tracking-error budget varies
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from saataa.saa.hierarchical import SAAResult, _Problem, _solved, build_saa, resolve_anchor, resolve_limits


def simple_rule(res: SAAResult, Sb: pd.DataFrame, mub: pd.Series, cash: float,
                risky: str = "equities", safe: str = "govt_bonds") -> dict:
    """Reference scaled down to make room for the SAA's diversifiers, then `safe` -> `risky` until volatility is
    back at the reference's. No optimiser: the benchmark the MVO has to beat."""
    ref = res.reference_blocks.reindex(Sb.index).fillna(0.0)
    div = res.diversifiers["weight"]
    base = ref * (1 - div.sum())
    base[div.index] = div.values
    target = float(np.sqrt(ref @ Sb @ ref))

    def port(s):
        w = base.copy()
        w[risky] += s
        w[safe] -= s
        return w

    vol = lambda s: float(np.sqrt(port(s) @ Sb @ port(s)))
    s = brentq(lambda s: vol(s) - target, 0.0, base[safe]) if vol(base[safe]) >= target > vol(0.0) else 0.0
    w = port(s)
    return {"weights": w, "expected_return": cash + float(w @ mub), "volatility": vol(s) * 100}


def near_optimal_range(res: SAAResult, Sb: pd.DataFrame, mub: pd.Series, stage2: dict, lam: float | None,
                       tol_bp: float = 5.0) -> pd.DataFrame:
    """Min and max weight of each core block among portfolios within `tol_bp` (basis points of utility, or of
    expected return without a risk aversion) of the SAA, under the same constraints and the SAA's diversifiers."""
    ref = res.reference_blocks.reindex(Sb.index).fillna(0.0)
    anchor = resolve_anchor(stage2.get("risk_anchor"), ref, Sb)
    prob = _Problem(Sb, mub, ref, anchor)
    div = res.diversifiers["weight"]
    core = [b for b in Sb.index if b not in div.index]
    ci = prob.idx(core)
    fixed = np.zeros(len(prob.blocks))
    fixed[prob.idx(list(div.index))] = div.values

    def full(x):
        w = fixed.copy()
        w[ci] = x
        return w

    S, target_var = prob.S, float(ref.values @ prob.S @ ref.values)
    util = lambda x: float(prob.mu[ci] @ x) - (0 if lam is None else 0.5 * lam * 100 * float(full(x) @ S @ full(x)))
    x_opt = res.blocks[core].values
    floor = util(x_opt) - tol_bp / 100
    limits = resolve_limits(stage2["block_limits"], ref)
    bounds = [tuple(limits.get(b, [0, 1])) for b in core]
    cons = [{"type": "eq", "fun": lambda x: x.sum() - x_opt.sum()},
            {"type": "ineq", "fun": lambda x: 1e4 / target_var * (target_var - float(full(x) @ S @ full(x)))},
            {"type": "ineq", "fun": lambda x: 100 * (util(x) - floor)}] + prob.constraints(full)
    rows = {}
    for i, b in enumerate(core):
        out = []
        for sign in (1, -1):
            r = minimize(lambda x: sign * x[i], x_opt, bounds=bounds, constraints=cons, method="SLSQP",
                         options={"ftol": 1e-10, "maxiter": 500})
            out.append(r.x[i] if _solved(r) and util(r.x) >= floor - 1e-6 else x_opt[i])
        rows[b] = {"saa": x_opt[i], "low": min(out[0], x_opt[i]), "high": max(out[1], x_opt[i])}
    return pd.DataFrame(rows).T


def resampled_weights(profile: dict, W: pd.DataFrame, cov: pd.DataFrame, mu: pd.Series, mu_eq: pd.Series,
                      cash: float, blocks_cfg: dict, stage2: dict, n_draws: int = 100, n_months: int = 240,
                      seed: int = 20261129) -> pd.DataFrame:
    """Michaud-style resampling: draw `n_months` of monthly excess returns from N(mu, cov), re-estimate the mean
    and covariance, re-run the full SAA, and collect block weights. The risk aversion stays fixed (from the
    original equilibrium returns). Returns one row per draw; draws that did not converge are flagged
    (converged=False) and should be excluded from the percentiles."""
    rng = np.random.default_rng(seed)
    assets = [a for a in cov.index if a != "cash"]
    m = mu.reindex(assets).values / 100 / 12
    C = cov.loc[assets, assets].values / 12
    rows = []
    for _ in range(n_draws):
        x = rng.multivariate_normal(m, C, size=n_months)
        mu_k = pd.Series(x.mean(0) * 12 * 100, index=assets).reindex(mu.index).fillna(0.0)
        cov_k = pd.DataFrame(np.cov(x, rowvar=False) * 12, index=assets, columns=assets)
        cov_k = cov_k.reindex(index=cov.index, columns=cov.index).fillna(0.0)
        try:
            with warnings.catch_warnings():          # noisy draws may not converge: recorded, not fatal
                warnings.simplefilter("ignore", RuntimeWarning)
                r = build_saa(profile, W, cov_k, mu_k, cash, blocks_cfg, stage2, mu_equilibrium=mu_eq)
        except RuntimeError:
            rows.append({"converged": False})
            continue
        rows.append({**r.blocks.to_dict(), "converged": r.converged})
    return pd.DataFrame(rows)


def unanchored_mvo(Sb: pd.DataFrame, mub: pd.Series, target_vol: float, max_weights: dict | None = None) -> pd.Series:
    """Max expected return at the target volatility over all blocks: long-only, fully invested, no bands,
    no tracking-error budget, no diversifier risk budgets (cash capped via max_weights)."""
    blocks = list(Sb.index)
    S, m = Sb.values, mub.reindex(blocks).values
    bounds = [(0.0, (max_weights or {}).get(b, 1.0)) for b in blocks]
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1},
            {"type": "ineq", "fun": lambda x: 1e4 * (target_vol ** 2 - x @ S @ x)}]
    best = None
    for x0 in [np.full(len(blocks), 1 / len(blocks)), np.eye(len(blocks))[int(np.argmin(np.diag(S)))]]:
        r = minimize(lambda x: -m @ x, x0, bounds=bounds, constraints=cons, method="SLSQP",
                     options={"ftol": 1e-12, "maxiter": 1000})
        if r.x @ S @ r.x <= target_vol ** 2 * (1 + 1e-4) and (best is None or m @ r.x > m @ best):
            best = r.x
    return pd.Series(best, index=blocks)


def te_frontier(profile: dict, W, cov, mu, mu_eq, cash, blocks_cfg, stage2,
                budgets=(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04)) -> pd.DataFrame:
    """The SAA at different tracking-error budgets: what each extra unit of TE buys."""
    rows = []
    for te in budgets:
        st2 = {**stage2, "risk_anchor": {**stage2["risk_anchor"], "max_tracking_error": te}}
        r = build_saa(profile, W, cov, mu, cash, blocks_cfg, st2, mu_equilibrium=mu_eq)
        rows.append({"te_budget": te * 100, "te_used": r.stats.loc["Tracking error vs reference", "SAA"],
                     "expected_return": r.stats.loc["Expected return", "SAA"],
                     "reference_return": r.stats.loc["Expected return", "Reference"],
                     "volatility": r.stats.loc["Volatility", "SAA"], "converged": r.converged,
                     **{f"w_{b}": v for b, v in r.blocks.items()}})
    return pd.DataFrame(rows)
