"""Phase 2 pipeline: signals -> walk-forward ICs -> live TAA tilts around the SAA -> walk-forward backtest.

Run scripts/run_saa.py first (the TAA tilts around its SAA weights).
Usage:  python scripts/run_taa.py [--snapshot NAME]   (inputs: latest snapshot from scripts/snapshot_inputs.py)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from saataa.config import MAIN, OUTPUT_DIR, load_saa_config, load_universe, load_yaml
from saataa.data import snapshot, sources
from saataa.data.returns import build_asset_returns
from saataa.saa.cma import split_matrix
from saataa.saa.risk_budget import cma_covariance
from saataa.taa import sensitivity as sens
from saataa.taa import signals as sg
from saataa.taa.backtest import active_stats, run_overlay, tilt_at
from saataa.taa.ic import ic_table, shrink_ic, walk_forward_ic

OUT = OUTPUT_DIR / "taa"


def stats_row(res) -> dict:
    """Backtest statistics for one overlay run, with the limit and solver diagnostics."""
    return {**active_stats(res.net, res.gross, res.turnover, res.te),
            "Total limit binding (% of months)": float((res.scale < 1 - 1e-9).mean()),
            "Risk cap binding (% of months)": float((res.capped > 0).mean()),
            "Solver fallbacks (months)": int(res.fallback.sum())}


def main(snapshot_name: str | None = None) -> None:
    snap = snapshot.activate(snapshot_name)
    print(f"Inputs: snapshot {snap.name}")
    uni, saa_cfg, cfg = load_universe(), load_saa_config(), load_yaml("taa.yaml")
    tickers = sorted({a["ticker"] for a in uni["assets"]} | set(uni["factor_series"]))
    raw = sources.yahoo_monthly(tickers)
    returns, _ = build_asset_returns(uni, raw)
    fred = sg.load_fred(cfg)

    W = split_matrix(saa_cfg["blocks"])
    returns = returns.reindex(columns=W.index)
    block_of = pd.Series({a: b for b, spec in saa_cfg["blocks"].items() for a in spec["assets"]})
    P = sg.decision_matrix(cfg["decisions"], W)

    # ------------------------------------------------------------------ signals and confidence
    pr = sg.pair_returns(P, returns)
    vol = sg.pair_vol(pr, cfg["signals"]["pair_vol_window_months"])
    vin = sg.load_value_inputs(cfg, fred)
    sigs = sg.build_signals(pr, fred, cfg, vin)
    rev = sg.reversal_signal(pr, cfg)
    outc = sg.outcomes(pr, vol)
    icc = cfg["ic"]
    ic_wf = {s: walk_forward_ic(v, outc, icc["min_months"], icc["min_obs"]) for s, v in sigs.items()}
    ic_tab = ic_table(sigs, outc)
    zw_, zm_ = cfg["signals"]["zscore_window_months"], cfg["signals"]["zscore_min_months"]
    sent_z, _ = sg.macro(cfg["signals"]["sentiment"], fred, pr.index, list(P.index), zw_, zm_)
    macro_z, _ = sg.macro(cfg["signals"]["macro"], fred, pr.index, list(P.index),
                          cfg["signals"]["zscore_window_months"], cfg["signals"]["zscore_min_months"])
    value_raw, _ = sg.value(cfg["signals"]["value"], vin, pr.index, list(P.index),
                            cfg["signals"]["zscore_window_months"], cfg["signals"]["zscore_min_months"])
    carry_raw, _ = sg.carry(cfg["signals"]["carry"], fred, pr.index, list(P.index),
                            cfg["signals"]["zscore_window_months"], cfg["signals"]["zscore_min_months"])

    saa_w = pd.read_csv(OUTPUT_DIR / "saa" / "asset_weights.csv", header=[0, 1], index_col=0)
    t_last = returns.index[-1]
    ics_last = {s: float(v.iloc[-1]) for s, v in ic_wf.items()}
    overlay = {k: v["score_adjust"] for k, v in (cfg.get("overlay") or {}).items()}
    example = {k: v["score_adjust"] for k, v in (cfg.get("overlay_example") or {}).items()}

    # total active-risk limit vs the reference (SAA + TAA), on the SAA's CMA covariance
    cov_cma = cma_covariance(pd.read_csv(OUTPUT_DIR / "saa" / "cma.csv", index_col=0),
                             pd.read_csv(OUTPUT_DIR / "saa" / "correlations.csv", index_col=0))
    cov_cma = cov_cma.reindex(index=P.columns, columns=P.columns).fillna(0.0)
    limit = cfg["sizing"]["total_active_risk"]

    def total_for(p: str) -> dict:
        base = (saa_w[(p, "SAA")] - saa_w[(p, "Reference")]).reindex(P.columns).fillna(0.0)
        return {"base": base, "cov": cov_cma, "limit": limit}

    # ------------------------------------------------------------------ live tilts (latest month-end)
    live_rows, live_w, live_b, live_te, live_total, live_scale, ex_rows = [], {}, {}, {}, {}, {}, []
    base = pd.DataFrame({s: sigs[s].loc[t_last] for s in sg.SIGNALS})
    for p in saa_cfg["profiles"]:
        saa = saa_w[(p, "SAA")].reindex(P.columns).fillna(0.0)
        tilt, _ = tilt_at(t_last, P, returns, pr, sigs, ics_last, saa, block_of, cfg, score_adjust=overlay,
                          total=total_for(p))
        live_total[p], live_scale[p] = tilt.total_te, tilt.scale
        if example:   # illustrative overlay: what-if only, never applied to the live allocation
            ex, _ = tilt_at(t_last, P, returns, pr, sigs, ics_last, saa, block_of, cfg,
                            score_adjust={**overlay, **{k: overlay.get(k, 0.0) + v for k, v in example.items()}},
                            total=total_for(p))
            ex_rows.append(pd.DataFrame({
                "profile": p, "score_before": tilt.score, "score_after": ex.score,
                "position_before": tilt.position, "position_after": ex.position,
                "adjust": pd.Series(example).reindex(P.index).fillna(0.0)}))
            ex_blocks = pd.DataFrame({"before": (saa + tilt.active).groupby(block_of).sum(),
                                      "after": (saa + ex.active).groupby(block_of).sum()})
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
    for p in saa_cfg["profiles"]:
        saa = saa_w[(p, "SAA")].reindex(P.columns).fillna(0.0)
        res = run_overlay(P, returns, pr, sigs, ic_wf, saa, block_of, cfg, total=total_for(p))
        if p == MAIN:
            main_res = res
        stats.append({"profile": p, "variant": "IC-weighted (walk-forward)", **stats_row(res)})
        rets.append(pd.DataFrame({"gross": res.gross, "net": res.net}).assign(
            profile=p, variant="IC-weighted (walk-forward)"))
        contrib.append(res.contrib.sum().rename("total").to_frame().assign(
            profile=p, ann=res.contrib.mean() * 12))
        pos_long.append(res.positions.stack().rename("position").reset_index().assign(profile=p))
        te_hist.append(pd.DataFrame({"te": res.te, "te_total": res.total_te, "scale": res.scale}).assign(profile=p))
        print(f"{p:13s} TAA: active {stats[-1]['Active return (net)']:.2%} net, TE "
              f"{stats[-1]['Tracking error (realised)']:.2%}, IR {stats[-1]['Information ratio (net)']:.2f}, "
              f"hit {stats[-1]['Hit rate']:.0%}  ({stats[-1]['Start']}..{stats[-1]['End']})")

    # signal comparison (the policy portfolio): each signal alone and an equal-weight blend, all at a fixed IC
    saa = saa_w[(MAIN, "SAA")].reindex(P.columns).fillna(0.0)
    fixed = icc["fixed_ic"]
    variants = {f"{s.title()} only": [s] for s in sg.SIGNALS} | {"Equal-weight blend": list(sg.SIGNALS)}
    variants["Value, price reversal (old)"] = ["reversal"]
    variants["Full mean-variance sizing"] = None
    sigs_rev = {**sigs, "reversal": rev}
    for name, use in variants.items():
        if use is None:   # same IC-weighted signals, but correlations also used for sizing
            ics, cfg_v = ic_wf, {**cfg, "sizing": {**cfg["sizing"], "risk_model": "full"}}
        else:
            ics = {s: pd.Series(fixed if s in use else 0.0, index=returns.index) for s in sigs_rev}
            cfg_v = cfg
        res = run_overlay(P, returns, pr, sigs_rev, ics, saa, block_of, cfg_v, total=total_for(MAIN))
        stats.append({"profile": MAIN, "variant": name, **stats_row(res)})
        rets.append(pd.DataFrame({"gross": res.gross, "net": res.net}).assign(profile=MAIN, variant=name))
        print(f"  {name:22s} IR {stats[-1]['Information ratio (net)']:.2f}, "
              f"active {stats[-1]['Active return (net)']:.2%}")

    # ------------------------------------------------------------------ sensitivities (reported only; review C)
    sensitivities = {}
    months = {s: walk_forward_ic(v, outc, icc["min_months"], icc["min_obs"], with_months=True)[1]
              for s, v in sigs.items()}
    sensitivities["IC shrunk toward 0.05"] = (sigs, {s: shrink_ic(ic_wf[s], months[s], fixed, 120) for s in sigs})
    no_tips = {s: v.assign(tips_vs_nominal=np.nan) for s, v in sigs.items()}
    sensitivities["Without TIPS vs nominals"] = (no_tips, None)
    sensitivities["Without TIPS carry"] = ({**sigs, "carry": sigs["carry"].assign(tips_vs_nominal=np.nan)}, None)
    lvl = sens.carry_level(carry_raw, vol, zw_, zm_).clip(-cfg["signals"]["clip"], cfg["signals"]["clip"])
    sensitivities["Carry as level / volatility"] = ({**sigs, "carry": lvl}, None)
    for name, (sg_v, ics) in sensitivities.items():
        if ics is None:          # signals changed: their walk-forward ICs are re-estimated
            ics = {s: walk_forward_ic(v, outc, icc["min_months"], icc["min_obs"]) for s, v in sg_v.items()}
        res = run_overlay(P, returns, pr, sg_v, ics, saa, block_of, cfg, total=total_for(MAIN))
        stats.append({"profile": MAIN, "variant": name + " (sensitivity)", **stats_row(res)})
        rets.append(pd.DataFrame({"gross": res.gross, "net": res.net}).assign(profile=MAIN,
                                                                             variant=name + " (sensitivity)"))
        print(f"  {name:28s} IR {stats[-1]['Information ratio (net)']:.2f}, "
              f"active {stats[-1]['Active return (net)']:.2%}")
    # is each variant distinguishable from the main backtest? t-stat of the monthly net return difference
    rw = pd.concat(rets).query("profile == @MAIN").rename_axis("date").reset_index().pivot(
        index="date", columns="variant", values="net")
    dmain = rw.sub(rw["IC-weighted (walk-forward)"], axis=0)
    tdiff = dmain.mean() / dmain.std() * np.sqrt(dmain.count())
    for row in stats:
        if row["profile"] == MAIN:
            row["t-stat of difference vs main"] = float(tdiff.get(row["variant"], np.nan))
    r = main_res
    cost_tab = sens.cost_table(r.gross, r.turnover, [10, 20, 30])
    sub_tab = sens.subperiods(r.net, [("2000-01", "2008-12"), ("2009-01", "2019-12"), ("2020-01", "2026-12")])
    st_tab = sens.static_timing(r.positions, r.pair_ret)
    bias = sens.te_bias(r.gross, r.te)
    decay = sens.ic_decay(sigs, pr, vol, [1, 3, 6, 12])
    print("Costs:", cost_tab.round(4).to_dict("records"))
    print(sub_tab.round(3).to_string(index=False))
    print(st_tab.round(4).to_string())
    print("TE bias:", {k: round(v, 4) for k, v in bias.items()})
    print(decay.pivot(index="signal", columns="horizon_months", values="ic").round(3).to_string())

    # ------------------------------------------------------------------ outputs
    OUT.mkdir(parents=True, exist_ok=True)
    live.to_csv(OUT / "live_decisions.csv", index=False)
    pd.DataFrame(live_w).to_csv(OUT / "live_weights.csv")
    pd.DataFrame(live_b).to_csv(OUT / "live_blocks.csv")
    pd.DataFrame(ic_wf).rename_axis("date").to_csv(OUT / "ic_history.csv")
    sl = pd.concat({s: v.stack() for s, v in sigs.items()}, names=["signal", "date", "decision"])
    sl.rename("score").reset_index().to_csv(OUT / "signal_history.csv", index=False)
    macro_z.join(sent_z).rename_axis("date").to_csv(OUT / "macro_indicators.csv")
    carry_raw.rename_axis("date").to_csv(OUT / "carry_raw.csv")
    value_raw.rename_axis("date").to_csv(OUT / "value_raw.csv")
    rev_ic = ic_table({"reversal": rev}, outc)
    ic_tab = pd.concat([ic_tab, rev_ic.assign(signal="value (old: price reversal)")], ignore_index=True)
    ic_tab.to_csv(OUT / "ic_table.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "backtest_stats.csv", index=False)
    pd.concat(rets).rename_axis("date").to_csv(OUT / "backtest_returns.csv")
    pd.concat(contrib).rename_axis("decision").to_csv(OUT / "backtest_contrib.csv")
    pd.concat(pos_long).rename(columns={"level_0": "date", "level_1": "decision"}).to_csv(
        OUT / "backtest_positions.csv", index=False)
    pd.concat(te_hist).rename_axis("date").to_csv(OUT / "backtest_te.csv")
    P.to_csv(OUT / "pair_weights.csv")
    cost_tab.to_csv(OUT / "sens_costs.csv", index=False)
    sub_tab.to_csv(OUT / "sens_subperiods.csv", index=False)
    st_tab.to_csv(OUT / "sens_static_timing.csv")
    decay.to_csv(OUT / "sens_ic_decay.csv", index=False)
    if ex_rows:
        exo = pd.concat(ex_rows).rename_axis("decision").reset_index()
        exo["name"] = exo["decision"].map({k: d["name"] for k, d in cfg["decisions"].items()})
        exo.to_csv(OUT / "overlay_example.csv", index=False)
        ex_blocks.rename_axis("block").to_csv(OUT / "overlay_example_blocks.csv")
    meta = {
        "inputs_snapshot": snap.name,
        "as_of": f"{t_last:%Y-%m-%d}",
        "ic_used": ics_last,
        "te_budget": cfg["sizing"]["tracking_error"],
        "live_te": live_te,
        "total_active_risk_limit": limit,
        "live_total_te": live_total,
        "live_total_scale": live_scale,
        "total_risk_basis": "SAA CMA covariance; SAA active weights vs the reference plus the TAA tilts",
        "te_bias": bias,
        "overlay_example": cfg.get("overlay_example") or {},
        "overlay": cfg.get("overlay") or {},
        "carry_notes": {k: v["note"] for k, v in cfg["signals"]["carry"].items()},
        "value_notes": {k: v["note"] for k, v in cfg["signals"]["value"]["decisions"].items()},
        "macro_names": {k: v["name"] for sig in ("macro", "sentiment")
                        for k, v in cfg["signals"][sig]["indicators"].items()},
        "macro_themes": {k: v["theme"] for sig in ("macro", "sentiment")
                         for k, v in cfg["signals"][sig]["indicators"].items()},
        "generated": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print("ICs used now:", {k: round(v, 3) for k, v in ics_last.items()})
    print(live.query("profile == @MAIN")[["decision", "score", "ic", "position", "risk_share"]]
          .round(3).to_string(index=False))
    print("Live ex-ante TE:", {k: f"{v:.2%}" for k, v in live_te.items()},
          "| total vs reference:", {k: f"{v:.2%} (limit {limit:.0%}, scale {live_scale[k]:.2f})"
                                    for k, v in live_total.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=None, help="input snapshot name in data/inputs (default: latest)")
    main(ap.parse_args().snapshot)
