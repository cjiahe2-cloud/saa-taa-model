"""End-to-end pipeline: data -> asset returns -> macro factors -> walk-forward SAA backtest -> outputs for dashboard.

Usage:  python scripts/run_pipeline.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from saataa.backtest.engine import run_backtest
from saataa.backtest.metrics import crisis_returns, perf_stats
from saataa.config import OUTPUT_DIR, load_model_config, load_universe
from saataa.data import sources
from saataa.data.returns import build_asset_returns, cash_return
from saataa.factors.exposures import estimate_factor_model, factor_risk_contributions
from saataa.factors.macro import build_macro_factors
from saataa.saa import optimizers as opt


def main(refresh: bool = False) -> None:
    uni, cfg = load_universe(), load_model_config()
    tickers = sorted({a["ticker"] for a in uni["assets"]} | set(uni["factor_series"]))
    print(f"FRED key: {'found' if os.environ.get('FRED_API_KEY') else 'not set (using Yahoo-only proxies)'}")

    raw = sources.yahoo_monthly(tickers, refresh=refresh)
    returns, source = build_asset_returns(uni, raw)
    cash = cash_return(raw["^IRX"])
    factors = build_macro_factors(raw, returns, cfg)
    print(f"Factors: {factors.index[0]:%Y-%m} to {factors.index[-1]:%Y-%m} ({len(factors)} months)")

    bt = run_backtest(returns, cash, factors, cfg)
    print(f"Backtest: {bt.returns.index[0]:%Y-%m} to {bt.returns.index[-1]:%Y-%m}")

    # Latest model (as of last available month) for the 'current allocation' view
    est = cfg["estimation"]
    excess = returns.sub(cash, axis=0)
    latest = estimate_factor_model(excess, factors, factors.index[-1], est["window_months"],
                                   est["halflife_months"], est["min_obs"])
    from saataa.backtest.engine import target_weights
    cur_w, cur_expo, cur_rc = {}, {}, {}
    for p in cfg["profiles"]:
        w, expo = target_weights(latest, excess, cfg, p)
        for s, ws in w.items():
            cur_w[(p, s)] = ws
            st = opt.portfolio_stats(ws, latest)
            cur_rc[(p, s)] = factor_risk_contributions(st["exposures"], latest.factor_cov, st["idio_var"])
            cur_rc[(p, s)]["vol"] = (st["total_var"] * 12) ** 0.5
        expo["profile"] = p
        cur_expo[p] = expo

    # Metrics
    stats, crises = [], []
    for p in cfg["profiles"]:
        ref = bt.returns[(p, "Reference")]
        for s in bt.returns[p].columns:
            r = bt.returns[(p, s)]
            row = perf_stats(r, cash, None if s == "Reference" else ref)
            row["Avg. annual turnover"] = bt.turnover[(p, s)].mean() * 12
            stats.append({"profile": p, "strategy": s, **row})
        c = crisis_returns(bt.returns[p])
        c["profile"] = p
        crises.append(c)

    out = OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    returns.to_csv(out / "asset_returns.csv")
    source.to_csv(out / "asset_source.csv")
    factors.to_csv(out / "factors.csv")
    bt.returns.to_csv(out / "backtest_returns.csv")
    bt.weights.to_csv(out / "backtest_weights.csv", index=False)
    bt.targets.to_csv(out / "backtest_exposures.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "metrics.csv", index=False)
    pd.concat(crises).rename_axis("crisis").to_csv(out / "crisis_returns.csv")
    latest.betas.assign(r2=latest.r2, resid_vol=(latest.resid_var * 12) ** 0.5).to_csv(out / "latest_betas.csv")
    (latest.factor_cov * 12).to_csv(out / "latest_factor_cov.csv")
    pd.DataFrame(cur_w).to_csv(out / "current_weights.csv")
    pd.concat(cur_expo.values()).rename_axis("factor").to_csv(out / "current_exposures.csv")
    pd.DataFrame(cur_rc).to_csv(out / "current_risk_contrib.csv")
    meta = {"as_of": f"{factors.index[-1]:%Y-%m-%d}", "fred": bool(os.environ.get("FRED_API_KEY")),
            "backtest_start": f"{bt.returns.index[0]:%Y-%m-%d}", "generated": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(pd.DataFrame(stats).set_index(["profile", "strategy"]).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="ignore cache and re-download data")
    main(ap.parse_args().refresh)
