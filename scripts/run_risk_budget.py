"""Stage D3: risk budget by layer (Reference -> SAA -> TAA), from the SAA and TAA outputs.

Usage:  python scripts/run_risk_budget.py      (run after run_saa.py and run_taa.py)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from saataa.config import OUTPUT_DIR, load_saa_config, load_yaml
from saataa.saa.risk_budget import LAYERS, block_active_risk, layer_table

SAA, TAA = OUTPUT_DIR / "saa", OUTPUT_DIR / "taa"


def main() -> None:
    cfg, tcfg = load_saa_config(), load_yaml("taa.yaml")
    cma = pd.read_csv(SAA / "cma.csv", index_col=0)
    corr = pd.read_csv(SAA / "correlations.csv", index_col=0)
    vol = cma["volatility"].reindex(corr.index) / 100
    cov = corr * np.outer(vol, vol)
    assets = list(corr.index) + ["cash"]
    cov = cov.reindex(index=assets, columns=assets).fillna(0.0)
    W = pd.read_csv(SAA / "block_splits.csv", index_col=0)
    asset_block = W.idxmax(axis=1).map({k: v["name"] for k, v in cfg["blocks"].items()})
    saa_w = pd.read_csv(SAA / "asset_weights.csv", header=[0, 1], index_col=0)
    live = pd.read_csv(TAA / "live_weights.csv", header=[0, 1], index_col=0)
    dec = pd.read_csv(TAA / "live_decisions.csv")
    bt = pd.read_csv(TAA / "backtest_stats.csv")
    bt = bt[bt["variant"].str.startswith("IC-weighted")].set_index("profile")
    saa_meta = json.loads((SAA / "meta.json").read_text())
    taa_meta = json.loads((TAA / "meta.json").read_text())

    budgets = {LAYERS[1]: cfg["stage2"]["risk_anchor"]["max_tracking_error"],
               LAYERS[2]: tcfg["sizing"]["tracking_error"]}
    tables, blocks = [], []
    for p in cfg["profiles"]:
        ref, saa, taa = saa_w[(p, "Reference")], saa_w[(p, "SAA")], live[(p, "TAA")]
        gap = float((live[(p, "SAA")].reindex(saa.index) - saa).abs().max())
        if gap > 1e-6:
            raise RuntimeError(f"TAA outputs are stale for {p} (SAA weights differ by {gap:.4f}): rerun run_taa.py")
        t = layer_table(cov, cma["blended"], ref, saa, taa, W["equities"], budgets)
        d = dec[dec["profile"] == p]
        t.loc[LAYERS[2], "expected_return"] = float((d["alpha"] * d["position"]).sum()) * 100   # TAA signal view
        t.loc[LAYERS[2], "expected_return_basis"] = "TAA signals (IC x score), not CMAs"
        t.loc[LAYERS[2], "backtest_active_return_net"] = bt.loc[p, "Active return (net)"] * 100
        t.loc[LAYERS[2], "backtest_tracking_error"] = bt.loc[p, "Tracking error (realised)"] * 100
        t.loc[LAYERS[2], "backtest_information_ratio"] = bt.loc[p, "Information ratio (net)"]
        tables.append(t.assign(profile=p))
        blocks.append(block_active_risk(cov, ref, saa, taa, asset_block).assign(profile=p))
        print(f"{p:13s} vol {t.loc['Total (live portfolio)', 'standalone_risk']:.2f}%: reference "
              f"{t.loc[LAYERS[0], 'contribution_to_total_vol']:.2f} + SAA {t.loc[LAYERS[1], 'contribution_to_total_vol']:+.2f}"
              f" + TAA {t.loc[LAYERS[2], 'contribution_to_total_vol']:+.2f}; active risk "
              f"{t.loc['Total (live portfolio)', 'contribution_to_active_risk']:.2f}% = SAA "
              f"{t.loc[LAYERS[1], 'contribution_to_active_risk']:.2f} + TAA {t.loc[LAYERS[2], 'contribution_to_active_risk']:.2f}")
    pd.concat(tables).to_csv(SAA / "risk_budget.csv")
    pd.concat(blocks).rename_axis("block").to_csv(SAA / "risk_budget_blocks.csv")
    (SAA / "risk_budget_meta.json").write_text(json.dumps({
        "saa_generated": saa_meta["generated"], "taa_generated": taa_meta["generated"],
        "covariance": "SAA CMA covariance (" + saa_meta["cov_window"] + ")", "te_budgets": budgets}, indent=2))


if __name__ == "__main__":
    main()
