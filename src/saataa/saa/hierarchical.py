"""Two-stage hierarchical SAA (doc §2.2 and §2.6).

Stage 1: fixed within-block splits (market-cap, adjustable)  ->  each block is one building block.
Stage 2: diversifying alternatives sized by "maximise inclusion within a risk budget";
         core blocks by mean-variance at the reference portfolio's volatility. Iterate to convergence.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class SAAResult:
    blocks: pd.Series                 # block weights
    assets: pd.Series                 # asset weights = W @ blocks
    reference_blocks: pd.Series
    reference_assets: pd.Series
    stats: pd.DataFrame               # Reference vs SAA: exp. return, vol, Sharpe, ...
    risk_shares: pd.DataFrame         # block share of total variance, Reference vs SAA
    diversifiers: pd.DataFrame        # weight, cap, risk share, budget
    binding: list = field(default_factory=list)
    limits: dict = field(default_factory=dict)
    iterations: int = 0
    converged: bool = True            # every solver call succeeded and the stage-2 loop met its tolerance


def _solved(res) -> bool:
    """SLSQP finished at an optimum. Exit mode 8 ('positive directional derivative for linesearch') means it
    stalled at machine precision under the tight ftol used here; callers accept it only together with an explicit
    feasibility check of the returned point."""
    return bool(res.success) or getattr(res, "status", None) == 8


def block_inputs(W: pd.DataFrame, cov: pd.DataFrame, mu_excess: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Block covariance (W' S W) and block expected excess return (W' mu). Cash has zero risk/excess.

    Every asset with a Stage-1 weight must have a covariance row and an expected return: a missing input is an
    error, never silently treated as zero.
    """
    held = W.index[(W.abs() > 1e-12).any(axis=1)]
    no_cov = [a for a in held if a not in cov.index]
    mu = mu_excess.reindex(cov.index)
    no_mu = [a for a in held if a in cov.index and pd.isna(mu[a])]
    if no_cov or no_mu:
        raise ValueError(f"Missing inputs for held assets: no covariance {no_cov}, no expected return {no_mu}")
    Wa = W.reindex(cov.index).fillna(0.0)      # assets in cov but not in any block get zero weight
    Sb = Wa.T @ cov @ Wa
    mub = Wa.T @ mu.fillna(0.0)                # only unheld assets can be NaN here (checked above)
    return Sb, mub


def risk_shares(w: pd.Series, Sb: pd.DataFrame) -> pd.Series:
    v = float(w @ Sb @ w)
    return w * (Sb @ w) / v if v > 0 else w * 0


def _stats(w: pd.Series, Sb: pd.DataFrame, mub: pd.Series, cash: float) -> dict:
    vol = float(np.sqrt(w @ Sb @ w))
    ex = float(w @ mub)                     # percent
    return {"Expected return": cash + ex, "Expected excess return": ex, "Volatility": vol * 100,
            "Sharpe": ex / (vol * 100) if vol > 0 else np.nan}


def _size_diversifiers(core_mix: pd.Series, Sb, div_cfg: dict, div_ids: list[str]) -> tuple[pd.Series, bool]:
    """Largest diversifier weights whose risk shares stay within budgets and caps (core mix held fixed)."""
    caps = np.array([div_cfg[b]["max_weight"] for b in div_ids])
    budgets = np.array([div_cfg[b]["risk_budget"] for b in div_ids])
    total_budget = div_cfg["total_risk_budget"]

    def port(d):
        w = core_mix * (1 - d.sum())
        for i, b in enumerate(div_ids):
            w[b] = d[i]
        return w

    def shares(d):
        return risk_shares(port(d), Sb)[div_ids].values

    cons = [{"type": "ineq", "fun": lambda d: budgets - shares(d)},
            {"type": "ineq", "fun": lambda d: total_budget - shares(d).sum()}]
    res = minimize(lambda d: -d.sum(), np.full(len(div_ids), 0.01), bounds=[(0, c) for c in caps],
                   constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 300})
    d = np.clip(res.x, 0, caps)
    ok = _solved(res) and np.all(shares(d) <= budgets + 1e-6) and shares(d).sum() <= total_budget + 1e-6
    return pd.Series(d, index=div_ids), ok


def _core_mvo(d: pd.Series, Sb, mub, target_var: float, limits: dict, core_ids: list[str]) -> tuple[pd.Series, bool]:
    """Max expected excess return over core blocks with diversifiers fixed; total variance <= target."""
    blocks = list(Sb.index)
    budget = 1 - d.sum()

    def full(x):
        w = pd.Series(0.0, index=blocks)
        w[core_ids] = x
        w[d.index] = d.values
        return w

    scale = 1e4 / target_var            # variance constraint in comparable units to the objective
    cons = [{"type": "eq", "fun": lambda x: x.sum() - budget},
            {"type": "ineq", "fun": lambda x: scale * (target_var - float(full(x) @ Sb @ full(x)))}]
    bounds = [tuple(limits.get(b, [0, 1])) for b in core_ids]
    m = mub[core_ids].values

    def feasible(x):
        return (abs(x.sum() - budget) < 1e-6 and float(full(x) @ Sb @ full(x)) <= target_var * (1 + 1e-6)
                and all(lo - 1e-8 <= v <= hi + 1e-8 for v, (lo, hi) in zip(x, bounds)))

    # several starting points: equal split, lowest-risk corner, and the previous core mix shape
    starts = [np.array([max(lo, min(hi, budget / len(core_ids))) for lo, hi in bounds])]
    var_order = np.argsort(np.diag(Sb.loc[core_ids, core_ids].values))
    x = np.array([lo for lo, _ in bounds], float)
    for i in var_order:                 # fill lowest-variance blocks first
        x[i] = min(bounds[i][1], x[i] + max(0.0, budget - x.sum()))
    starts.append(x)
    best, best_ok = None, False
    for x0 in starts:
        res = minimize(lambda x: -m @ x, x0, bounds=bounds, constraints=cons, method="SLSQP",
                       options={"ftol": 1e-12, "maxiter": 1000})
        if feasible(res.x) and (best is None or m @ res.x > m @ best):
            best, best_ok = res.x, _solved(res)
    if best is None:
        raise RuntimeError("Core mean-variance found no feasible solution: check block limits vs risk target.")
    return pd.Series(best, index=core_ids), best_ok


def efficient_frontier(Sb: pd.DataFrame, mub: pd.Series, blocks: list[str], cash: float,
                       n_points: int = 40, max_vol: float | None = None,
                       max_weights: dict | None = None) -> pd.DataFrame:
    """Long-only, fully invested frontier over `blocks`: max expected return for each volatility level.

    Returns columns vol (%), expected_return (%), plus the block weights at each point.
    """
    S = Sb.loc[blocks, blocks].values
    m = mub[blocks].values
    n = len(blocks)
    bounds = [(0.0, (max_weights or {}).get(b, 1.0)) for b in blocks]
    budget = [{"type": "eq", "fun": lambda x: x.sum() - 1.0}]
    # minimum-variance portfolio = left end of the frontier
    res = minimize(lambda x: 1e4 * x @ S @ x, np.full(n, 1 / n), bounds=bounds, constraints=budget,
                   method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
    v_min = float(np.sqrt(res.x @ S @ res.x))
    v_max = max_vol if max_vol is not None else float(np.sqrt(np.max(np.diag(S)[np.argmax(m)])))
    rows, x0 = [], res.x
    for v in np.linspace(v_min, max(v_max, v_min), n_points):
        cons = budget + [{"type": "ineq", "fun": lambda x, v=v: 1e4 * (v ** 2 - x @ S @ x)}]
        r = minimize(lambda x: -m @ x, x0, bounds=bounds, constraints=cons, method="SLSQP",
                     options={"ftol": 1e-12, "maxiter": 1000})
        x = np.clip(r.x, 0, None)
        x = x / x.sum()
        within_caps = all(xi <= hi + 1e-6 for xi, (_, hi) in zip(x, bounds))
        if _solved(r) and within_caps and x @ S @ x <= v ** 2 * (1 + 1e-4):
            rows.append({"vol": float(np.sqrt(x @ S @ x)) * 100, "expected_return": cash + float(m @ x),
                         **dict(zip(blocks, x))})
            x0 = x
    df = pd.DataFrame(rows)
    # keep the efficient (upper) part only: return must not fall as volatility rises
    return df[df["expected_return"] >= df["expected_return"].cummax() - 1e-9].reset_index(drop=True)


def resolve_limits(limits_cfg: dict, ref: pd.Series) -> dict:
    """Turn {band: x, floor: f} entries into [max(floor, ref - x), ref + x]; lists pass through."""
    out = {}
    for b, spec in limits_cfg.items():
        if isinstance(spec, dict):
            lo = max(spec.get("floor", 0.0), ref.get(b, 0.0) - spec["band"])
            out[b] = [lo, min(1.0, ref.get(b, 0.0) + spec["band"])]
        else:
            out[b] = list(spec)
    return out


def build_saa(profile: dict, W: pd.DataFrame, cov: pd.DataFrame, mu_excess: pd.Series, cash: float,
              blocks_cfg: dict, stage2: dict) -> SAAResult:
    Sb, mub = block_inputs(W, cov, mu_excess)
    blocks = list(Sb.index)
    div_ids = [b for b in blocks if blocks_cfg[b]["role"] == "diversifier"]
    core_ids = [b for b in blocks if b not in div_ids]

    ref = pd.Series(0.0, index=blocks)
    for b, v in profile.items():
        ref[b] = v
    stage2 = {**stage2, "block_limits": resolve_limits(stage2["block_limits"], ref)}
    target_var = float(ref @ Sb @ ref)

    core_mix = ref[core_ids] / ref[core_ids].sum()
    w = ref.copy()
    it, done, solvers_ok = 0, False, True
    for it in range(1, stage2["max_iterations"] + 1):
        d, ok_d = _size_diversifiers(core_mix.reindex(blocks).fillna(0.0), Sb, stage2["diversifiers"], div_ids)
        x, ok_x = _core_mvo(d, Sb, mub, target_var, stage2["block_limits"], core_ids)
        new = pd.Series(0.0, index=blocks)
        new[core_ids], new[div_ids] = x.values, d.values
        done = float(np.abs(new - w).max()) < stage2["tolerance"]
        w, core_mix = new, x / x.sum()
        if done:
            solvers_ok = ok_d and ok_x          # judge the solvers on the final iteration
            break
    converged = done and solvers_ok
    if not converged:
        warnings.warn(f"Stage 2 did not converge (loop converged: {done}, solvers OK: {solvers_ok}); "
                      "risk budgets and limits are only guaranteed at convergence.", RuntimeWarning)

    # Reporting
    stats = pd.DataFrame({"Reference": _stats(ref, Sb, mub, cash), "SAA": _stats(w, Sb, mub, cash)})
    rs = pd.DataFrame({"Reference": risk_shares(ref, Sb), "SAA": risk_shares(w, Sb)})
    stats.loc["Diversifier share of risk"] = [rs.loc[div_ids, "Reference"].sum() * 100,
                                              rs.loc[div_ids, "SAA"].sum() * 100]
    div = pd.DataFrame({
        "weight": w[div_ids],
        "max_weight": [stage2["diversifiers"][b]["max_weight"] for b in div_ids],
        "risk_share": rs.loc[div_ids, "SAA"],
        "risk_budget": [stage2["diversifiers"][b]["risk_budget"] for b in div_ids],
    })
    binding = []
    for b in div_ids:
        r = div.loc[b]
        if r["weight"] >= r["max_weight"] - 1e-4:
            binding.append(f"{blocks_cfg[b]['name']}: weight cap ({r['max_weight']:.0%})")
        if r["risk_share"] >= r["risk_budget"] - 1e-4:
            binding.append(f"{blocks_cfg[b]['name']}: risk budget ({r['risk_budget']:.0%} of risk)")
    if div["risk_share"].sum() >= stage2["diversifiers"]["total_risk_budget"] - 1e-4:
        binding.append(f"Diversifiers: total risk budget ({stage2['diversifiers']['total_risk_budget']:.0%})")
    for b in core_ids:
        lo, hi = stage2["block_limits"].get(b, [0, 1])
        if w[b] <= lo + 1e-4 and lo > 0 or w[b] >= hi - 1e-4:
            binding.append(f"{blocks_cfg[b]['name']}: {'minimum' if w[b] <= lo + 1e-4 else 'maximum'} "
                           f"({lo if w[b] <= lo + 1e-4 else hi:.0%})")
    if float(w @ Sb @ w) >= target_var * (1 - 1e-4):
        binding.append("Volatility = reference portfolio volatility")

    Wa = W.reindex(columns=blocks).fillna(0.0)
    return SAAResult(blocks=w, assets=Wa @ w, reference_blocks=ref, reference_assets=Wa @ ref,
                     stats=stats, risk_shares=rs, diversifiers=div, binding=binding, iterations=it,
                     limits=stage2["block_limits"], converged=converged)
