"""Phase 2 pipeline: signals -> walk-forward ICs -> live TAA tilts around the SAA -> walk-forward backtest.

Run scripts/run_saa.py first (the TAA tilts around its SAA weights).
Usage:  python scripts/run_taa.py [--refresh]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from saataa.config import OUTPUT_DIR, load_universe, load_yaml
from saataa.data import sources
from saataa.data.returns import build_asset_returns
from saataa.saa.cma import split_matrix
from saataa.taa import signals as sg
from saataa.taa.backtest import active_stats, run_overlay, tilt_at
from saataa.taa.ic import ic_table, walk_forward_ic

OUT = OUTPUT_DIR / "taa"
PROFILES = ["conservative", "balanced", "growth"]


def load_fred(cfg: dict, refresh: bool) -> dict[str, pd.Series]:
    ids = {s for spec in cfg["signals"]["carry"].values() for s in spec["plus"] + spec["minus"]}
    ids |= {spec["series"] for spec in cfg["signals"]["macro"]["indicators"].values()}
    ids |= {"CPIAUCSL"}
    ids.discard("CPI_YOY")
    fred = {}
    for s in sorted(ids):
        x = sources.fred_series(s, refresh=refresh)
        if x is None:
            raise SystemExit("FRED_API_KEY is not set: the TAA signals need FRED data (see README).")
        fred[s] = x
    # realised CPI inflation, lagged one month for publication delay
    fred["CPI_YOY"] = (fred["CPIAUCSL"].pct_change(12, fill_method=None) * 100).shift(1)
    return fred


def main(refresh: bool = False) -> None:
    uni, saa_cfg, cfg = load_universe(), load_yaml("saa.yaml"), load_yaml("taa.yaml")
    tickers = sorted({a["ticker"] for a in uni["assets"]} | set(uni["factor_series"]))
    raw = sources.yahoo_monthly(tickers, refresh=refresh)
    returns, _ = build_asset_returns(uni, raw)
    fred = load_fred(cfg, refresh)

    W = split_matrix(saa_cfg["blocks"])
    returns = returns.reindex(columns=W.index)
    block_of = pd.Series({a: b for b, spec in saa_cfg["blocks"].items() for a in spec["assets"]})
    P = sg.decision_matrix(cfg["decisions"], W)

    # ------------------------------------------------------------------ signals and confidence
    pr = sg.pair_returns(P, returns)
    vol = sg.pair_vol(pr, cfg["signals"]["pair_vol_window_months"])
    sigs = sg.build_signals(pr, fred, cfg)
    outc = sg.outcomes(pr, vol)
    icc = cfg["ic"]
    ic_wf = {s: walk_forward_ic(v, outc, icc["min_months"], icc["min_obs"]) for s, v in sigs.items()}
    ic_tab = ic_table(sigs, outc)
    macro_z, _ = sg.macro(cfg["signals"]["macro"], fred, pr.index, list(P.index),
                          cfg["signals"]["zscore_window_months"], cfg["signals"]["zscore_min_months"])
    carry_raw, _ = sg.carry(cfg["signals"]["carry"], fred, pr.index, list(P.index),
                            cfg["signals"]["zscore_window_months"], cfg["signals"]["zscore_min_months"])

    saa_w = pd.read_csv(OUTPUT_DIR / "saa" / "asset_weights.csv", header=[0, 1], index_col=0)
    t_last = returns.index[-1]
    ics_last = {s: float(v.iloc[-1]) for s, v in ic_wf.items()}
    overlay = {k: v["score_adjust"] for k, v in (cfg.get("overlay") or {}).items()}

    # ------------------------------------------------------------------ live tilts (latest month-end)
    live_rows, live_w, live_b, live_te = [], {}, {}, {}
    base = pd.DataFrame({s: sigs[s].loc[t_last] for s in sg.SIGNALS})
    for p in PROFILES:
        saa = saa_w[(p, "SAA")].reindex(P.columns).fillna(0.0)
        tilt, _ = tilt_at(t_last, P, returns, pr, sigs, ics_last, saa, block_of, cfg, score_adjust=overlay)
        taa = saa + tilt.active
        live_w[(p, "SAA")], live_w[(p, "TAA")] = saa, taa
        live_b[(p, "SAA")], live_b[(p, "TAA")] = saa.groupby(block_of).sum(), taa.groupby(block_of).sum()
        live_te[p] = tilt.te
        live_rows.append(pd.DataFrame({"profile": p, "score": tilt.score, "ic": tilt.ic, "alpha": tilt.alpha,
                                       "position": tilt.position, "risk_share": tilt.risk_share}))
    live = pd.concat(live_rows).rename_axis("decision").reset_index()
    live = live.merge(base.add_prefix("z_").rename_axis("decision").reset_index(), on="decision", how="left")
    live["name"] = live["decision"].map({k: d["name"] for k, d in cfg["decisions"].items()})
    live["level"] = live["decision"].map({k: d["level"] for k, d in cfg["decisions"].items()})
    live["overlay"] = live["decision"].map(overlay).fillna(0.0)

    # ------------------------------------------------------------------ backtests
    stats, rets, contrib, pos_long, te_hist = [], [], [], [], []
    for p in PROFILES:
        saa = saa_w[(p, "SAA")].reindex(P.columns).fillna(0.0)
        res = run_overlay(P, returns, pr, sigs, ic_wf, saa, block_of, cfg)
        stats.append({"profile": p, "variant": "IC-weighted (walk-forward)",
                      **active_stats(res.net, res.gross, res.turnover, res.te)})
        rets.append(pd.DataFrame({"gross": res.gross, "net": res.net}).assign(
            profile=p, variant="IC-weighted (walk-forward)"))
        contrib.append(res.contrib.sum().rename("total").to_frame().assign(
            profile=p, ann=res.contrib.mean() * 12))
        pos_long.append(res.positions.stack().rename("position").reset_index().assign(profile=p))
        te_hist.append(res.te.rename("te").to_frame().assign(profile=p))
        print(f"{p:13s} TAA: active {stats[-1]['Active return (net)']:.2%} net, TE "
              f"{stats[-1]['Tracking error (realised)']:.2%}, IR {stats[-1]['Information ratio (net)']:.2f}, "
              f"hit {stats[-1]['Hit rate']:.0%}  ({stats[-1]['Start']}..{stats[-1]['End']})")

    # signal comparison (Balanced): each signal alone and an equal-weight blend, all at a fixed IC
    saa = saa_w[("balanced", "SAA")].reindex(P.columns).fillna(0.0)
    fixed = icc["fixed_ic"]
    variants = {f"{s.title()} only": [s] for s in sg.SIGNALS} | {"Equal-weight blend": list(sg.SIGNALS)}
    variants["Full mean-variance sizing"] = None
    for name, use in variants.items():
        if use is None:   # same IC-weighted signals, but correlations also used for sizing
            ics, cfg_v = ic_wf, {**cfg, "sizing": {**cfg["sizing"], "risk_model": "full"}}
        else:
            ics = {s: pd.Series(fixed if s in use else 0.0, index=returns.index) for s in sg.SIGNALS}
            cfg_v = cfg
        res = run_overlay(P, returns, pr, sigs, ics, saa, block_of, cfg_v)
        stats.append({"profile": "balanced", "variant": name,
                      **active_stats(res.net, res.gross, res.turnover, res.te)})
        rets.append(pd.DataFrame({"gross": res.gross, "net": res.net}).assign(profile="balanced", variant=name))
        print(f"  balanced {name:22s} IR {stats[-1]['Information ratio (net)']:.2f}, "
              f"active {stats[-1]['Active return (net)']:.2%}")

    # ------------------------------------------------------------------ outputs
    OUT.mkdir(parents=True, exist_ok=True)
    live.to_csv(OUT / "live_decisions.csv", index=False)
    pd.DataFrame(live_w).to_csv(OUT / "live_weights.csv")
    pd.DataFrame(live_b).to_csv(OUT / "live_blocks.csv")
    ic_tab.to_csv(OUT / "ic_table.csv", index=False)
    pd.DataFrame(ic_wf).rename_axis("date").to_csv(OUT / "ic_history.csv")
    sl = pd.concat({s: v.stack() for s, v in sigs.items()}, names=["signal", "date", "decision"])
    sl.rename("score").reset_index().to_csv(OUT / "signal_history.csv", index=False)
    macro_z.rename_axis("date").to_csv(OUT / "macro_indicators.csv")
    carry_raw.rename_axis("date").to_csv(OUT / "carry_raw.csv")
    pd.DataFrame(stats).to_csv(OUT / "backtest_stats.csv", index=False)
    pd.concat(rets).rename_axis("date").to_csv(OUT / "backtest_returns.csv")
    pd.concat(contrib).rename_axis("decision").to_csv(OUT / "backtest_contrib.csv")
    pd.concat(pos_long).rename(columns={"level_0": "date", "level_1": "decision"}).to_csv(
        OUT / "backtest_positions.csv", index=False)
    pd.concat(te_hist).rename_axis("date").to_csv(OUT / "backtest_te.csv")
    P.to_csv(OUT / "pair_weights.csv")
    meta = {
        "as_of": f"{t_last:%Y-%m-%d}",
        "ic_used": ics_last,
        "te_budget": cfg["sizing"]["tracking_error"],
        "live_te": live_te,
        "overlay": cfg.get("overlay") or {},
        "carry_notes": {k: v["note"] for k, v in cfg["signals"]["carry"].items()},
        "macro_names": {k: v["name"] for k, v in cfg["signals"]["macro"]["indicators"].items()},
        "generated": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("ICs used now:", {k: round(v, 3) for k, v in ics_last.items()})
    print(live.query("profile == 'balanced'")[["decision", "score", "ic", "position", "risk_share"]]
          .round(3).to_string(index=False))
    print("Live ex-ante TE:", {k: f"{v:.2%}" for k, v in live_te.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="ignore cache and re-download data")
    main(ap.parse_args().refresh)
