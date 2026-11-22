"""Walk-forward backtest. At each annual review the model is re-estimated using only data up to that date;
portfolios are rebalanced monthly back to target, with transaction costs on turnover."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from saataa.factors.exposures import estimate_factor_model
from saataa.saa import optimizers as opt

STRATEGIES = ["Reference", "Factor SAA", "Mean-Variance"]


@dataclass
class BacktestResult:
    returns: pd.DataFrame                    # (profile, strategy) -> monthly net return
    weights: pd.DataFrame                    # long: date, profile, strategy, asset, weight
    targets: pd.DataFrame                    # long: date, profile, factor, target, achieved_fs, reference
    turnover: pd.DataFrame
    models: dict = field(default_factory=dict)


def target_weights(model, excess, cfg, profile_name):
    prof = cfg["profiles"][profile_name]
    cons = cfg["constraints"]
    ref = opt.reference_portfolio(prof, cfg["reference"])
    ref = ref[ref.index.isin(model.assets)]
    ref = ref / ref.sum()
    ref_stats = opt.portfolio_stats(ref, model)
    tgt = opt.factor_risk_budget_exposures(model.factor_cov, prof["factor_risk_budget"], ref_stats["sys_var"])
    w_fs = opt.factor_space_saa(model, tgt, cons)
    mu = opt.naive_cma(excess, model, cfg["cma"])
    w_mv = opt.mean_variance_saa(model, mu, ref_stats["total_var"], cons)
    weights = {"Reference": ref.reindex(model.assets).fillna(0), "Factor SAA": w_fs, "Mean-Variance": w_mv}
    expo = pd.DataFrame({"target": tgt,
                         "Factor SAA": opt.portfolio_stats(w_fs, model)["exposures"],
                         "Mean-Variance": opt.portfolio_stats(w_mv, model)["exposures"],
                         "Reference": ref_stats["exposures"]})
    return weights, expo


def run_backtest(returns: pd.DataFrame, cash: pd.Series, factors: pd.DataFrame, cfg: dict) -> BacktestResult:
    est, bt = cfg["estimation"], cfg["backtest"]
    excess = returns.sub(cash, axis=0)
    eligible = factors.index[est["min_obs"]:]          # need enough factor history for the first estimate
    dates = eligible[eligible >= pd.Timestamp(bt["start"])]
    cost = bt["cost_bps"] / 1e4
    profiles = list(cfg["profiles"])

    cur_target, held = {}, {}
    rets, wrows, trows, turns, models = {}, [], [], {}, {}
    for i, t in enumerate(dates[:-1]):
        nxt = dates[i + 1]
        if i == 0 or t.month == bt["rebalance_month"]:
            model = estimate_factor_model(excess, factors, t, est["window_months"],
                                          est["halflife_months"], est["min_obs"])
            models[t] = model
            for p in profiles:
                w, expo = target_weights(model, excess, cfg, p)
                for s in STRATEGIES:
                    cur_target[(p, s)] = w[s]
                    for a, v in w[s].items():
                        wrows.append((t, p, s, a, v))
                for f, row in expo.iterrows():
                    trows.append((t, p, f, *row.values))
        for key, w in cur_target.items():
            prev = held.get(key, pd.Series(0.0, index=w.index))
            idx = w.index.union(prev.index)
            prev, tw = prev.reindex(idx).fillna(0.0), w.reindex(idx).fillna(0.0)
            to = float(np.abs(tw - prev).sum())
            r_next = returns.loc[nxt, tw.index].fillna(0.0)
            gross = float(tw @ r_next)
            rets.setdefault(key, {})[nxt] = gross - cost * to
            turns.setdefault(key, {})[nxt] = to
            drift = tw * (1 + r_next)
            held[key] = drift / drift.sum() if drift.sum() != 0 else tw

    ret_df = pd.DataFrame(rets)
    ret_df.columns = pd.MultiIndex.from_tuples(ret_df.columns, names=["profile", "strategy"])
    to_df = pd.DataFrame(turns)
    to_df.columns = ret_df.columns
    weights = pd.DataFrame(wrows, columns=["date", "profile", "strategy", "asset", "weight"])
    targets = pd.DataFrame(trows, columns=["date", "profile", "factor", "target", "Factor SAA",
                                           "Mean-Variance", "Reference"])
    return BacktestResult(ret_df, weights, targets, to_df, models)
