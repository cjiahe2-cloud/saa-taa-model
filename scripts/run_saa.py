"""Phase 1 pipeline: data -> CMAs -> two-stage hierarchical SAA per risk profile -> outputs for the dashboard.

Usage:  python scripts/run_saa.py [--snapshot NAME]   (inputs: latest snapshot from scripts/snapshot_inputs.py)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from saataa.config import OUTPUT_DIR, load_universe, load_yaml
from saataa.data import snapshot, sources
from saataa.data.returns import build_asset_returns, cash_return
from saataa.factors.exposures import estimate_factor_model, portfolio_factor_risk
from saataa.factors.macro import build_macro_factors
from saataa.saa.cma import CASH_METHODS, build_cma, latest_fred, split_matrix, yahoo_trailing_pe
from saataa.saa.hierarchical import block_inputs, build_saa, efficient_frontier

OUT = OUTPUT_DIR / "saa"


def block_correlations(corr: pd.DataFrame, blocks: dict) -> pd.DataFrame:
    """Average pairwise correlation within each block (diagonal) and between blocks."""
    groups = {spec["name"]: [a for a in spec["assets"] if a in corr.index] for spec in blocks.values()}
    groups = {k: v for k, v in groups.items() if v and k != "Cash"}
    out = pd.DataFrame(index=groups, columns=groups, dtype=float)
    for a, ia in groups.items():
        for b, ib in groups.items():
            m = corr.loc[ia, ib].values
            if a == b:
                out.loc[a, b] = (m.sum() - len(ia)) / (m.size - len(ia)) if len(ia) > 1 else np.nan
            else:
                out.loc[a, b] = m.mean()
    return out


def main(snapshot_name: str | None = None) -> None:
    snap = snapshot.activate(snapshot_name)
    print(f"Inputs: snapshot {snap.name}")
    uni, cfg = load_universe(), load_yaml("saa.yaml")
    tickers = sorted({a["ticker"] for a in uni["assets"]} | set(uni["factor_series"]))
    raw = sources.yahoo_monthly(tickers)
    returns, _ = build_asset_returns(uni, raw)
    excess = returns.drop(columns="cash").sub(cash_return(raw["^IRX"]), axis=0)

    W = split_matrix(cfg["blocks"])
    W_mkt = split_matrix(cfg["blocks"], adjusted=False)    # equilibrium uses pure market-cap splits
    fred, fred_dates = latest_fred(cfg["cma"]["conditional"]["fred"])
    eq_tickers = {a["id"]: a["ticker"] for a in uni["assets"] if a["id"] in ("us_eq", "eu_eq", "jp_eq", "em_eq")}
    pe = yahoo_trailing_pe(eq_tickers)
    cma, cov, info = build_cma(excess, cfg["cma"], W_mkt, fred, fred_dates, pe)
    cov_full = cov.reindex(index=list(cov.index) + ["cash"], columns=list(cov.index) + ["cash"]).fillna(0.0)
    cash = info["cash_rate"]

    weights, blocks, stats, shares, divs, binding = {}, {}, [], [], [], {}
    for p, prof in cfg["profiles"].items():
        res = build_saa(prof, W, cov_full, cma["blended_excess"], cash, cfg["blocks"], cfg["stage2"])
        weights[(p, "Reference")], weights[(p, "SAA")] = res.reference_assets, res.assets
        blocks[(p, "Reference")], blocks[(p, "SAA")] = res.reference_blocks, res.blocks
        stats.append(res.stats.assign(profile=p))
        shares.append(res.risk_shares.assign(profile=p))
        divs.append(res.diversifiers.assign(profile=p))
        binding[p] = {"binding": res.binding, "iterations": res.iterations, "limits": res.limits,
                      "converged": res.converged}
        print(f"{p:13s} SAA vs ref: exp. return {res.stats.loc['Expected return', 'SAA']:.2f}% vs "
              f"{res.stats.loc['Expected return', 'Reference']:.2f}%, vol {res.stats.loc['Volatility', 'SAA']:.2f}%, "
              f"Sharpe {res.stats.loc['Sharpe', 'SAA']:.2f} vs {res.stats.loc['Sharpe', 'Reference']:.2f}")

    # Sensitivity of the SAA to the cash-rate assumption
    sens = []
    for method in ["yield_minus_term_premium", "tbill", "ust_2y"]:
        cma_m, _, info_m = build_cma(excess, cfg["cma"], W_mkt, fred, fred_dates, pe, cash_method=method)
        for p, prof in cfg["profiles"].items():
            r = build_saa(prof, W, cov_full, cma_m["blended_excess"], info_m["cash_rate"], cfg["blocks"],
                          cfg["stage2"])
            sens.append({"method": CASH_METHODS[method], "cash_rate": info_m["cash_rate"], "profile": p,
                         "reference_return": r.stats.loc["Expected return", "Reference"],
                         "saa_return": r.stats.loc["Expected return", "SAA"],
                         "govt_bonds_excess": float(cma_m.loc["ust_int", "blended_excess"]),
                         **{f"w_{b}": v for b, v in r.blocks.items()}})

    # Factor risk: where Reference and SAA risk comes from in macro-factor terms (diagnostic only)
    fr_cfg = cfg["factor_risk"]
    factors = build_macro_factors(raw, returns, {"factors": fr_cfg["factors"]})
    fmodel = estimate_factor_model(excess, factors, factors.index[-1], fr_cfg["window_months"],
                                   fr_cfg["halflife_months"], fr_cfg["min_obs"])
    frisk = pd.DataFrame({k: portfolio_factor_risk(w, fmodel) for k, w in weights.items()})
    for p in cfg["profiles"]:
        g = frisk[p]
        print(f"{p:13s} growth share of risk: {g.loc['growth', 'Reference']:.0%} -> {g.loc['growth', 'SAA']:.0%}")

    # Efficient frontiers (block level): reference universe vs expanded universe (cash capped as in the SAA)
    Sb, mub = block_inputs(W, cov_full, cma["blended_excess"])
    cash_cap = cfg["stage2"]["block_limits"]["cash"][1]
    fr = []
    for name, bl, caps in [("Equities + government bonds", ["equities", "govt_bonds"], None),
                           ("Expanded universe", list(Sb.index), {"cash": cash_cap})]:
        f = efficient_frontier(Sb, mub, bl, cash, n_points=50, max_vol=0.16, max_weights=caps)
        fr.append(f.assign(frontier=name))
    block_pts = pd.DataFrame({"vol": np.sqrt(np.diag(Sb.values)) * 100, "expected_return": cash + mub.values},
                             index=Sb.index)

    sd = np.sqrt(np.diag(cov))
    corr = pd.DataFrame(cov.values / np.outer(sd, sd), index=cov.index, columns=cov.index)
    OUT.mkdir(parents=True, exist_ok=True)
    cma.to_csv(OUT / "cma.csv")
    corr.to_csv(OUT / "correlations.csv")
    W.to_csv(OUT / "block_splits.csv")
    pd.DataFrame(weights).to_csv(OUT / "asset_weights.csv")
    pd.DataFrame(blocks).to_csv(OUT / "block_weights.csv")
    pd.concat(stats).rename_axis("metric").to_csv(OUT / "stats.csv")
    pd.concat(shares).rename_axis("block").to_csv(OUT / "risk_shares.csv")
    pd.concat(divs).rename_axis("block").to_csv(OUT / "diversifiers.csv")
    block_correlations(corr, cfg["blocks"]).to_csv(OUT / "block_correlations.csv")
    pd.concat(fr).to_csv(OUT / "frontier.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "cash_sensitivity.csv", index=False)
    frisk.to_csv(OUT / "factor_risk.csv")
    block_pts.rename_axis("block").to_csv(OUT / "block_points.csv")
    window = excess.dropna().iloc[-cfg["cma"]["covariance"]["window_months"]:]
    meta = {
        "as_of": max(fred_dates.values()),
        "inputs_snapshot": snap.name, "inputs_manifest": snapshot.manifest(snap),
        "cov_window": f"{window.index[0]:%Y-%m} to {window.index[-1]:%Y-%m}",
        "cash_rate": cash, "cash_method": info["cash_method"], "cash_inputs": info["cash_inputs"],
        "delta": info["delta"], "market_vol": info["market_vol"] * 100,
        "market_sharpe": cfg["cma"]["equilibrium"]["market_sharpe"],
        "blend_equilibrium_weight": info["blend_equilibrium_weight"],
        "factor_window": f"{factors.index[-fr_cfg['window_months']:][0]:%Y-%m} to {factors.index[-1]:%Y-%m}",
        "factor_r2": fmodel.r2.round(2).to_dict(),
        "binding": binding, "generated": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(cma[["equilibrium", "conditional", "blended", "volatility"]].round(2).to_string())
    print(json.dumps(binding, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=None, help="input snapshot name in data/inputs (default: latest)")
    main(ap.parse_args().snapshot)
