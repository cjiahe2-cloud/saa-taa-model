"""Stage D3: risk budget by layer, Reference -> SAA -> TAA (reported only).

The live portfolio is split into three layers that add up exactly:
    total = reference + (SAA - reference) + (TAA - SAA)
Each layer's contribution to total volatility is w_layer' S w_total / vol_total (they sum to total volatility);
each active layer's contribution to active risk vs the reference is a_layer' S a_total / TE_total (they sum to
the total tracking error). One covariance (the SAA's CMA covariance) is used for every layer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAYERS = ["Reference (policy portfolio)", "SAA decisions (SAA - reference)", "TAA tilts (TAA - SAA)"]
TOTAL = "Total (live portfolio)"


def cma_covariance(cma: pd.DataFrame, corr: pd.DataFrame) -> pd.DataFrame:
    """The SAA's CMA covariance (annual decimals) from cma.csv and correlations.csv, with a zero-risk cash
    row/column. One risk model for every layer: also used for the TAA's total active-risk limit."""
    vol = cma["volatility"].reindex(corr.index) / 100
    cov = corr * np.outer(vol, vol)
    assets = list(corr.index) + (["cash"] if "cash" not in corr.index else [])
    return cov.reindex(index=assets, columns=assets).fillna(0.0)


def _q(a: pd.Series, S: pd.DataFrame, b: pd.Series) -> float:
    return float(a @ S @ b)


def layer_table(cov: pd.DataFrame, mu: pd.Series, ref: pd.Series, saa: pd.Series, taa: pd.Series,
                equity_weights: pd.Series, budgets: dict) -> pd.DataFrame:
    """One row per layer plus the total. cov: annual decimals over all assets (cash row/column zero);
    mu: expected returns (%), incl. cash; weights incl. cash, each summing to 1; equity_weights: the equity block
    (sums to 1), for equity beta; budgets: {layer name or TOTAL: tracking-error budget (decimal);
    TOTAL = the limit on total active risk vs the reference}. Outputs in %."""
    assets = cov.index
    ref, saa, taa = (w.reindex(assets).fillna(0.0) for w in (ref, saa, taa))
    e = equity_weights.reindex(assets).fillna(0.0)
    layers = dict(zip(LAYERS, [ref, saa - ref, taa - saa]))
    vol = np.sqrt(_q(taa, cov, taa))
    active = taa - ref
    te = np.sqrt(_q(active, cov, active))
    var_e = _q(e, cov, e)
    rows = []
    for name, w in layers.items():
        is_active = name != LAYERS[0]
        alone = np.sqrt(max(_q(w, cov, w), 0.0))
        row = {"layer": name,
               "net_weight_moved_pp": float(w.clip(lower=0).sum()) * 100 if is_active else np.nan,
               "expected_return": float(w @ mu.reindex(assets).fillna(0.0)),
               "standalone_risk": alone * 100,
               "contribution_to_total_vol": _q(w, cov, taa) / vol * 100,
               "share_of_total_variance": _q(w, cov, taa) / vol ** 2 * 100,
               "contribution_to_active_risk": _q(w, cov, active) / te * 100 if is_active else np.nan,
               "share_of_active_variance": _q(w, cov, active) / te ** 2 * 100 if is_active else np.nan,
               "equity_beta": _q(w, cov, e) / var_e,
               "te_budget": budgets.get(name, np.nan) * 100 if name in budgets else np.nan}
        row["budget_used"] = row["standalone_risk"] / row["te_budget"] * 100 if is_active and name in budgets \
            else np.nan
        rows.append(row)
    a1, a2 = layers[LAYERS[1]], layers[LAYERS[2]]
    s1, s2 = np.sqrt(_q(a1, cov, a1)), np.sqrt(_q(a2, cov, a2))
    rows.append({"layer": TOTAL, "expected_return": float(taa @ mu.reindex(assets).fillna(0.0)),
                 "standalone_risk": vol * 100, "contribution_to_total_vol": vol * 100,
                 "share_of_total_variance": 100.0, "contribution_to_active_risk": te * 100,
                 "share_of_active_variance": 100.0, "equity_beta": _q(taa, cov, e) / var_e,
                 "corr_saa_taa_layers": _q(a1, cov, a2) / (s1 * s2) if s1 > 0 and s2 > 0 else np.nan,
                 "te_budget": budgets[TOTAL] * 100 if TOTAL in budgets else np.nan,
                 "budget_used": te / budgets[TOTAL] * 100 if TOTAL in budgets else np.nan})
    return pd.DataFrame(rows).set_index("layer")


def block_active_risk(cov: pd.DataFrame, ref: pd.Series, saa: pd.Series, taa: pd.Series,
                      asset_block: pd.Series) -> pd.DataFrame:
    """Active weight (pp) and contribution to total active risk vs the reference (%) by block, per active layer.
    asset_block maps asset id -> block name. Contributions sum to the total tracking error."""
    assets = cov.index
    ref, saa, taa = (w.reindex(assets).fillna(0.0) for w in (ref, saa, taa))
    active = taa - ref
    te = np.sqrt(_q(active, cov, active))
    marg = cov @ active / te
    out = {}
    for name, a in [(LAYERS[1], saa - ref), (LAYERS[2], taa - saa)]:
        g = asset_block.reindex(assets)
        out[f"{name}: active weight (pp)"] = (a * 100).groupby(g).sum()
        out[f"{name}: contribution to active risk"] = (a * marg * 100).groupby(g).sum()
    return pd.DataFrame(out)
