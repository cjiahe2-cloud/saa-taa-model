"""Phase 1 pipeline: data -> CMAs -> two-stage hierarchical SAA per risk profile -> outputs for the dashboard.

Usage:  python scripts/run_saa.py [--snapshot NAME]   (inputs: latest snapshot from scripts/snapshot_inputs.py)
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd

from saataa.config import OUTPUT_DIR, load_saa_config, load_universe, portfolio_label
from saataa.data import snapshot, sources
from saataa.data.returns import build_asset_returns, cash_return
from saataa.factors.exposures import estimate_factor_model, portfolio_factor_risk
from saataa.factors.macro import build_macro_factors
from saataa.saa.cma import (CASH_METHODS, build_cma, cape_valuation, covariance, dividend_yields, latest_fred,
                            shift_correlation, split_matrix, yahoo_trailing_pe)
from saataa.saa.diagnostics import near_optimal_range, resampled_weights, simple_rule, te_frontier, unanchored_mvo
from saataa.saa.governance import drift, rebalance, rebalancing_ranges, review_triggers
from saataa.saa.hierarchical import block_inputs, build_saa, efficient_frontier
from saataa.saa.outcomes import annualised, outcome_summary, simulate_real_returns, wealth_fan
from saataa.saa.stress import equity_crash, factor_scenario, historical_replay

OUT = OUTPUT_DIR / "saa"


def cma_lo_block_mu(W: pd.DataFrame, cov_full: pd.DataFrame, cma_lo: pd.DataFrame) -> pd.Series:
    """Block expected excess returns from valuation-only (conditional) CMAs, for the unanchored MVO."""
    return block_inputs(W, cov_full, cma_lo["blended_excess"])[1]


def tornado_cases(cfg: dict, covs: dict) -> list:
    """(input, setting, build kwargs, config modifier) for the assumption tornado; each moves ONE input."""
    eq = ["us_eq", "eu_eq", "jp_eq", "em_eq"]

    def setp(path, value):
        def f(c):
            d = c
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = value(d[path[-1]]) if callable(value) else value
        return f

    def growth(delta):
        def f(c):
            for a in eq:
                c["cma"]["conditional"]["equity"]["real_growth"][a]["value"] += delta
        return f

    def losses(mult):
        def f(c):
            for a, v in c["cma"]["conditional"]["credit_losses"].items():
                c["cma"]["conditional"]["credit_losses"][a] = v * mult
        return f

    none = lambda c: None
    cases = [
        ("Blend weight on equilibrium", "25%", {}, setp(["cma", "blend_equilibrium_weight"], 0.25)),
        ("Blend weight on equilibrium", "75%", {}, setp(["cma", "blend_equilibrium_weight"], 0.75)),
        ("Market Sharpe ratio", "0.20", {}, setp(["cma", "equilibrium", "market_sharpe"], 0.20)),
        ("Market Sharpe ratio", "0.40", {}, setp(["cma", "equilibrium", "market_sharpe"], 0.40)),
        ("Equity real growth (all regions)", "-0.5pp", {}, growth(-0.5)),
        ("Equity real growth (all regions)", "+0.5pp", {}, growth(+0.5)),
        ("US net buybacks", "0%", {}, setp(["cma", "conditional", "equity", "net_buyback", "us_eq", "value"], 0.0)),
        ("US net buybacks", "2%", {}, setp(["cma", "conditional", "equity", "net_buyback", "us_eq", "value"], 2.0)),
        ("US valuation change (CAPE)", "none", {}, setp(["cma", "conditional", "equity", "valuation"], {})),
        ("US valuation change (CAPE)", "cap 2pp", {},
         setp(["cma", "conditional", "equity", "valuation", "us_eq", "cap_pp"], 2.0)),
        ("Credit losses", "x0.5", {}, losses(0.5)),
        ("Credit losses", "x1.5", {}, losses(1.5)),
        ("Cash rate rule", "3M T-bill", {"cash_method": "tbill"}, none),
        ("Cash rate rule", "2Y yield", {"cash_method": "ust_2y"}, none),
        ("Tracking-error budget", "1.5%", {}, setp(["stage2", "risk_anchor", "max_tracking_error"], 0.015)),
        ("Tracking-error budget", "2.5%", {}, setp(["stage2", "risk_anchor", "max_tracking_error"], 0.025)),
    ]
    for label, cv in covs.items():
        if not label.startswith("Base"):
            cases.append(("Covariance", label, {"cov_x": cv}, none))
    return cases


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
    uni, cfg = load_universe(), load_saa_config()
    tickers = sorted({a["ticker"] for a in uni["assets"]} | set(uni["factor_series"])
                     | set(uni.get("long_history_series", [])))
    raw = sources.yahoo_monthly(tickers)
    returns, _ = build_asset_returns(uni, raw)
    excess = returns.drop(columns="cash").sub(cash_return(raw["^IRX"]), axis=0)
    # Long history (adds mutual-fund proxies before ETF inception) for the 20-year covariance window only
    returns_long, source_long = build_asset_returns(uni, raw, long_history=True)
    excess_long = returns_long.drop(columns="cash").sub(cash_return(raw["^IRX"]), axis=0)

    W = split_matrix(cfg["blocks"])
    W_mkt = split_matrix(cfg["blocks"], adjusted=False)    # equilibrium uses pure market-cap splits
    fred, fred_dates = latest_fred(cfg["cma"]["conditional"]["fred"])
    eq_tickers = {a["id"]: a["ticker"] for a in uni["assets"] if a["id"] in ("us_eq", "eu_eq", "jp_eq", "em_eq")}
    pe = yahoo_trailing_pe(eq_tickers)
    # Equity building blocks (Stage B2): dividend yields from ETF distributions, US CAPE valuation change
    as_of = max(fred_dates.values())
    eq_cfg = cfg["cma"]["conditional"]["equity"]
    equity = {"dividend_yield": dividend_yields(sources.yahoo_distributions(sorted(eq_tickers.values())),
                                                eq_tickers, as_of, eq_cfg["dividend_years"]),
              "valuation": {aid: cape_valuation(sources.shiller_cape(), as_of, v)
                            for aid, v in eq_cfg["valuation"].items()}}
    expinf = sources.fred_series(cfg["cma"]["conditional"]["expected_inflation_crosscheck"])
    expinf = float(expinf.loc[:as_of].dropna().iloc[-1]) if expinf is not None else None
    cma, cov, info = build_cma(excess_long, cfg["cma"], W_mkt, fred, fred_dates, pe, equity=equity)
    cov_full = cov.reindex(index=list(cov.index) + ["cash"], columns=list(cov.index) + ["cash"]).fillna(0.0)
    cash = info["cash_rate"]

    weights, blocks, stats, shares, divs, binding, results = {}, {}, [], [], [], {}, {}
    for p, prof in cfg["profiles"].items():
        res = build_saa(prof, W, cov_full, cma["blended_excess"], cash, cfg["blocks"], cfg["stage2"],
                        mu_equilibrium=cma["equilibrium_excess"])
        results[p] = res
        weights[(p, "Reference")], weights[(p, "SAA")] = res.reference_assets, res.assets
        blocks[(p, "Reference")], blocks[(p, "SAA")] = res.reference_blocks, res.blocks
        stats.append(res.stats.assign(profile=p))
        shares.append(res.risk_shares.assign(profile=p))
        divs.append(res.diversifiers.assign(profile=p))
        binding[p] = {"binding": res.binding, "iterations": res.iterations, "limits": res.limits,
                      "converged": res.converged, "anchor": res.anchor}
        print(f"{p:13s} SAA vs ref: exp. return {res.stats.loc['Expected return', 'SAA']:.2f}% vs "
              f"{res.stats.loc['Expected return', 'Reference']:.2f}%, vol {res.stats.loc['Volatility', 'SAA']:.2f}%, "
              f"Sharpe {res.stats.loc['Sharpe', 'SAA']:.2f} vs {res.stats.loc['Sharpe', 'Reference']:.2f}")

    # Reference sensitivity (Stage E): the same process anchored to other equity/bond references, in one table
    ref_sens = []
    for ref in [cfg["investor"]["reference"]] + cfg["investor"]["sensitivity_references"]:
        r = build_saa(dict(ref), W, cov_full, cma["blended_excess"], cash, cfg["blocks"], cfg["stage2"],
                      mu_equilibrium=cma["equilibrium_excess"])
        s_ = r.stats
        ref_sens.append({"reference": portfolio_label(ref), "policy": ref == cfg["investor"]["reference"],
                         "converged": r.converged,
                         **{f"{k}_{c.lower()}": s_.loc[m, c] for c in ("Reference", "SAA")
                            for k, m in [("expected_return", "Expected return"), ("volatility", "Volatility"),
                                         ("sharpe", "Sharpe"), ("equity_beta", "Equity beta")]},
                         "tracking_error": s_.loc["Tracking error vs reference", "SAA"],
                         "binding": "; ".join(r.binding), **{f"w_{b}": v for b, v in r.blocks.items()}})

    # Construction methods compared (Stage C): the adopted utility optimiser with the risk anchor vs the two
    # optimisers it replaces. "Responds to CMAs" = largest block-weight change between 0% and 100% equilibrium.
    st2_maxret = {**cfg["stage2"], "risk_anchor": {**cfg["stage2"]["risk_anchor"], "objective": "max_return"}}
    methods = {"Utility + risk anchor (adopted)": (cfg["stage2"], True),
               "Max return + risk anchor": (st2_maxret, True),
               "Max return + ±15pp bands (before Stage C)": (cfg["stage2"], False)}
    cma_lo, _, _ = build_cma(excess_long, cfg["cma"], W_mkt, fred, fred_dates, pe, cov=cov, equity=equity,
                             blend_weight=0.0)
    cma_hi, _, _ = build_cma(excess_long, cfg["cma"], W_mkt, fred, fred_dates, pe, cov=cov, equity=equity,
                             blend_weight=1.0)
    comp = []
    for label, (st2, anch) in methods.items():
        for p, prof in cfg["profiles"].items():
            runs = [build_saa(prof, W, cov_full, c["blended_excess"], cash, cfg["blocks"], st2, use_anchor=anch,
                              mu_equilibrium=c["equilibrium_excess"]) for c in (cma, cma_lo, cma_hi)]
            r = runs[0]
            comp.append({"method": label, "profile": p, "converged": all(x.converged for x in runs),
                         "expected_return": r.stats.loc["Expected return", "SAA"],
                         "reference_return": r.stats.loc["Expected return", "Reference"],
                         "volatility": r.stats.loc["Volatility", "SAA"],
                         "reference_volatility": r.stats.loc["Volatility", "Reference"],
                         "tracking_error": r.stats.loc["Tracking error vs reference", "SAA"],
                         "equity_beta": r.stats.loc["Equity beta", "SAA"],
                         "reference_beta": r.stats.loc["Equity beta", "Reference"],
                         "max_weight_change_0_to_100pct_equilibrium": float((runs[2].blocks - runs[1].blocks)
                                                                             .abs().max()),
                         "binding": "; ".join(r.binding), **{f"w_{b}": v for b, v in r.blocks.items()}})

    # Sensitivity of the SAA to the cash-rate assumption
    sens = []
    for method in ["yield_minus_term_premium", "tbill", "ust_2y"]:
        cma_m, _, info_m = build_cma(excess_long, cfg["cma"], W_mkt, fred, fred_dates, pe, cash_method=method,
                                     cov=cov, equity=equity)
        for p, prof in cfg["profiles"].items():
            r = build_saa(prof, W, cov_full, cma_m["blended_excess"], info_m["cash_rate"], cfg["blocks"],
                          cfg["stage2"], mu_equilibrium=cma_m["equilibrium_excess"])
            sens.append({"method": CASH_METHODS[method], "cash_rate": info_m["cash_rate"], "profile": p,
                         "reference_return": r.stats.loc["Expected return", "Reference"],
                         "saa_return": r.stats.loc["Expected return", "SAA"],
                         "govt_bonds_excess": float(cma_m.loc["ust_int", "blended_excess"]),
                         **{f"w_{b}": v for b, v in r.blocks.items()}})

    # Sensitivity of the SAA to the covariance (base: 10y/20y blend; each window alone; stock-bond corr +/- shift)
    cc = cfg["cma"]["covariance"]
    eq_ids = list(cfg["blocks"]["equities"]["assets"])
    bond_ids = list(cfg["blocks"]["govt_bonds"]["assets"])
    covs = {"Base (10y/20y blend)": cov}
    for wnd in cc["windows_months"]:
        covs[f"{wnd // 12}y window only"] = covariance(excess_long, wnd, require_full=True)
    for sgn in (+1, -1):
        d = sgn * cc["stock_bond_corr_shift"]
        covs[f"Stock-bond correlation {d:+.1f}"] = shift_correlation(cov, eq_ids, bond_ids, d)
    cov_sens = []
    for label, cv in covs.items():
        cma_c, _, _ = build_cma(excess_long, cfg["cma"], W_mkt, fred, fred_dates, pe, cov=cv, equity=equity)
        cv_full = cv.reindex(index=list(cv.index) + ["cash"], columns=list(cv.index) + ["cash"]).fillna(0.0)
        for p, prof in cfg["profiles"].items():
            r = build_saa(prof, W, cv_full, cma_c["blended_excess"], cash, cfg["blocks"], cfg["stage2"],
                          mu_equilibrium=cma_c["equilibrium_excess"])
            cov_sens.append({"case": label, "profile": p,
                             "reference_vol": r.stats.loc["Volatility", "Reference"],
                             "reference_return": r.stats.loc["Expected return", "Reference"],
                             "saa_return": r.stats.loc["Expected return", "SAA"],
                             "us_eq_excess": float(cma_c.loc["us_eq", "blended_excess"]),
                             "ust_int_excess": float(cma_c.loc["ust_int", "blended_excess"]),
                             "converged": r.converged, **{f"w_{b}": v for b, v in r.blocks.items()}})

    # Sensitivity to the blend weight on equilibrium (0% = valuations only, 100% = equilibrium only)
    blend_sens = []
    for bw in [0.0, 0.25, 0.5, 0.75, 1.0]:
        cma_b, _, _ = build_cma(excess_long, cfg["cma"], W_mkt, fred, fred_dates, pe, cov=cov, equity=equity,
                                blend_weight=bw)
        for p, prof in cfg["profiles"].items():
            r = build_saa(prof, W, cov_full, cma_b["blended_excess"], cash, cfg["blocks"], cfg["stage2"],
                          mu_equilibrium=cma_b["equilibrium_excess"])
            blend_sens.append({"equilibrium_weight": bw, "profile": p, "converged": r.converged,
                               "reference_return": r.stats.loc["Expected return", "Reference"],
                               "saa_return": r.stats.loc["Expected return", "SAA"],
                               **{f"er_{a}": float(cma_b.loc[a, "blended"]) for a in ["us_eq", "eu_eq", "jp_eq",
                                                                                      "em_eq", "ust_int", "ig"]},
                               **{f"w_{b}": v for b, v in r.blocks.items()}})

    # ---------------------------------------------------------------- Stage C diagnostics (reported only)
    Sb, mub = block_inputs(W, cov_full, cma["blended_excess"])
    cash_cap = cfg["stage2"]["block_limits"]["cash"][1]
    diag_rows, nor_rows, res_rows, unanch_rows, tef_rows = [], [], [], [], []
    for p, prof in cfg["profiles"].items():
        r = results[p]
        rule = simple_rule(r, Sb, mub, cash)
        diag_rows.append({"profile": p, "saa_return": r.stats.loc["Expected return", "SAA"],
                          "saa_volatility": r.stats.loc["Volatility", "SAA"],
                          "rule_return": rule["expected_return"], "rule_volatility": rule["volatility"],
                          "reference_return": r.stats.loc["Expected return", "Reference"],
                          **{f"rule_w_{b}": v for b, v in rule["weights"].items()},
                          **{f"saa_w_{b}": v for b, v in r.blocks.items()}})
        lam = r.anchor.get("risk_aversion")
        nor_rows.append(near_optimal_range(r, Sb, mub, cfg["stage2"], lam).assign(profile=p))
        rs = resampled_weights(prof, W, cov_full, cma["blended_excess"], cma["equilibrium_excess"], cash,
                               cfg["blocks"], cfg["stage2"], **cfg["diagnostics"]["resampling"])
        res_rows.append(rs.assign(profile=p))
        target = r.stats.loc["Volatility", "Reference"] / 100
        unanch = unanchored_mvo(Sb, cma_lo_block_mu(W, cov_full, cma_lo), target, {"cash": cash_cap})
        unanch_rows.append({"profile": p, **unanch.to_dict()})
        tef_rows.append(te_frontier(prof, W, cov_full, cma["blended_excess"], cma["equilibrium_excess"], cash,
                                    cfg["blocks"], cfg["stage2"]).assign(profile=p))
    near_opt = pd.concat(nor_rows).rename_axis("block")
    resampled = pd.concat(res_rows, ignore_index=True)
    ok = resampled["converged"].astype(bool)
    weight_unc = (resampled[ok].drop(columns="converged").groupby("profile")
                  .quantile([0.05, 0.5, 0.95]).rename_axis(["profile", "quantile"]))
    resampling_counts = {p: {"draws": int((resampled["profile"] == p).sum()),
                             "converged": int(((resampled["profile"] == p) & ok).sum())} for p in cfg["profiles"]}

    # Assumption tornado: one input at a time, change in each SAA block weight (flag > 2pp)
    shiller = sources.shiller_cape()

    def saa_for(c_cfg, cov_x=None, cash_method=None):
        val = {a: cape_valuation(shiller, as_of, v) for a, v in c_cfg["cma"]["conditional"]["equity"]["valuation"]
               .items()}
        c, cv, inf = build_cma(excess_long, c_cfg["cma"], W_mkt, fred, fred_dates, pe, cash_method=cash_method,
                               cov=cov if cov_x is None else cov_x,
                               equity={"dividend_yield": equity["dividend_yield"], "valuation": val})
        cvf = cv.reindex(index=list(cv.index) + ["cash"], columns=list(cv.index) + ["cash"]).fillna(0.0)
        return {p: build_saa(prof, W, cvf, c["blended_excess"], inf["cash_rate"], c_cfg["blocks"],
                             c_cfg["stage2"], mu_equilibrium=c["equilibrium_excess"])
                for p, prof in c_cfg["profiles"].items()}

    tornado = []
    for name, setting, kwargs, mod in tornado_cases(cfg, covs):
        cfg_x = copy.deepcopy(cfg)
        mod(cfg_x)
        out = saa_for(cfg_x, **kwargs)
        for p in cfg["profiles"]:
            d = (out[p].blocks - results[p].blocks) * 100
            tornado.append({"input": name, "setting": setting, "profile": p, "converged": out[p].converged,
                            "max_change_pp": float(d.abs().max()), "block": d.abs().idxmax(),
                            "return_change_bp": 100 * (out[p].stats.loc["Expected return", "SAA"]
                                                       - results[p].stats.loc["Expected return", "SAA"]),
                            **{f"d_{b}": v for b, v in d.items()}})
    tornado = pd.DataFrame(tornado)

    # Factor risk: where Reference and SAA risk comes from in macro-factor terms (diagnostic only)
    fr_cfg = cfg["factor_risk"]
    factors = build_macro_factors(raw, returns, {"factors": fr_cfg["factors"]})
    fmodel = estimate_factor_model(excess, factors, factors.index[-1], fr_cfg["window_months"],
                                   fr_cfg["halflife_months"], fr_cfg["min_obs"])
    frisk = pd.DataFrame({k: portfolio_factor_risk(w, fmodel) for k, w in weights.items()})

    # Stage D1 stress tests: Reference vs SAA (nominal USD total returns; hypothetical ones in excess of cash)
    stc = cfg["stress_tests"]
    stress = []
    Wb = W.reindex(columns=Sb.index).fillna(0.0)
    for p in cfg["profiles"]:
        rule_w = simple_rule(results[p], Sb, mub, cash)["weights"]
        ports = {"Reference": weights[(p, "Reference")], "SAA": weights[(p, "SAA")],
                 "Simple rule (reference volatility)": Wb @ rule_w}
        for port, w in ports.items():
            blk = {"Reference": results[p].reference_blocks, "SAA": results[p].blocks}.get(port, rule_w)
            row = {"profile": p, "portfolio": port,
                   "volatility": float(np.sqrt(blk @ Sb @ blk)) * 100,
                   "equity_beta": float((Sb @ blk)["equities"] / Sb.loc["equities", "equities"])}
            for h in stc["historical"]:
                out = historical_replay(returns_long, w, h["start"], h["end"])
                row[f"{h['name']}: return"] = out["total_return"]
                row[f"{h['name']}: max drawdown"] = out["max_drawdown"]
            row[f"Equity crash {stc['equity_crash']:.0%}"] = equity_crash(cov, w, W, stc["equity_crash"])
            for sc in stc["factor_scenarios"]:
                row[sc["name"]] = factor_scenario(fmodel.betas, fmodel.factor_cov, w, sc["shocks_sd"])[0]
            stress.append(row)
    stress = pd.DataFrame(stress)
    factor_moves = pd.DataFrame({sc["name"]: factor_scenario(fmodel.betas, fmodel.factor_cov,
                                                             weights[(p, "SAA")], sc["shocks_sd"])[1]
                                 for sc in stc["factor_scenarios"]})
    # Stage D2 outcome simulation: 20-year real outcomes, Reference vs SAA vs simple rule (common random numbers)
    oc = cfg["outcomes"]
    hist = excess_long[list(cov.index)].dropna().iloc[-oc["history_months"]:]
    cpi = sources.fred_series("CPIAUCSL")
    if cpi is None:
        raise RuntimeError("CPIAUCSL missing from the input snapshot (needed for real outcomes)")
    cpi_gaps = [f"{d:%Y-%m}" for d in cpi.loc[hist.index[0]:].index[cpi.loc[hist.index[0]:].isna()]]
    cpi = np.exp(np.log(cpi).interpolate(limit_area="inside"))   # e.g. Oct 2025 (not published: US shutdown)
    infl_hist = cpi.pct_change().reindex(hist.index)
    if len(hist) < oc["history_months"] or infl_hist.isna().any():
        raise RuntimeError("Outcome simulation needs a full history of excess returns and CPI")
    phases = [(12 * oc["switch_year"], cma["blended_excess"].drop("cash") / 100),
              (12 * (oc["years"] - oc["switch_year"]), cma["equilibrium_excess"].drop("cash") / 100)]
    sims = {"Bootstrap (adopted)": ("bootstrap", oc["mean_uncertainty_years"]),
            "Bootstrap, no mean uncertainty": ("bootstrap", None),
            "Parametric (normal, i.i.d.)": ("parametric", oc["mean_uncertainty_years"])}
    outcome_rows, fan_rows = [], []
    for p in cfg["profiles"]:
        rule_w = simple_rule(results[p], Sb, mub, cash)["weights"]
        ports = {"Reference": weights[(p, "Reference")], "SAA": weights[(p, "SAA")],
                 "Simple rule (reference volatility)": Wb @ rule_w}
        for sim_name, (method, unc_years) in sims.items():
            real = simulate_real_returns(ports, hist, infl_hist, phases, cov, cash / 100,
                                         info["expected_inflation"] / 100, oc["n_paths"], oc["mean_block_months"],
                                         unc_years, oc["seed"], method=method)
            target = float(np.median(annualised(real["Reference"], oc["years"])))
            for port, r in real.items():
                st = results[p].stats
                vol = st.loc["Volatility", "SAA" if port == "SAA" else "Reference"]
                ex_ante = (st.loc["Expected return", "SAA" if port == "SAA" else "Reference"] - vol ** 2 / 200
                           - info["expected_inflation"]) if port != "Simple rule (reference volatility)" else np.nan
                outcome_rows.append({"profile": p, "simulation": sim_name, "portfolio": port,
                                     "cma_geometric_real_10y": ex_ante,
                                     "target_reference_median_real": target * 100,
                                     **outcome_summary(r, oc["horizons"], target, oc["drawdown_threshold"],
                                                       None if port == "Reference" else real["Reference"])})
                if sim_name.startswith("Bootstrap (adopted)"):
                    fan_rows.append(wealth_fan(r, oc["years"]).assign(profile=p, portfolio=port))
    outcomes = pd.DataFrame(outcome_rows)
    outcome_fan = pd.concat(fan_rows).reset_index()
    for p in cfg["profiles"]:
        o = outcomes[(outcomes["profile"] == p) & (outcomes["simulation"] == "Bootstrap (adopted)")] \
            .set_index("portfolio")
        print(f"{p:13s} 20y real return median ref {o.loc['Reference', '20y real return p50']:.2f}% "
              f"SAA {o.loc['SAA', '20y real return p50']:.2f}%; p5 ref {o.loc['Reference', '20y real return p5']:.2f}% "
              f"SAA {o.loc['SAA', '20y real return p5']:.2f}%; P(SAA beats ref) {o.loc['SAA', '20y P(beats reference)']:.0f}%")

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

    # Stage E2 governance: rebalancing ranges, a worked rebalancing example, early-review triggers
    pol = cfg["investor"]["policies"]
    rb_cfg, main = pol["rebalancing"], next(iter(cfg["profiles"]))
    saa_b = results[main].blocks
    ranges = rebalancing_ranges(saa_b, rb_cfg)
    ex = rb_cfg["example_drift"]
    drifted = drift(saa_b * 100, ex["block"], ex["move_pp"])
    trades = rebalance(drifted, saa_b * 100, ranges, rb_cfg["trade_fraction"])
    rb_example = pd.DataFrame({"saa_weight": saa_b * 100, "lower": ranges["lower"], "upper": ranges["upper"],
                               "after_drift": drifted, "outside_range": (drifted < ranges["lower"] - 1e-9)
                               | (drifted > ranges["upper"] + 1e-9), "trade": trades,
                               "after_rebalance": drifted + trades}).rename_axis("block")
    prev_path = OUT / "block_weights.csv"
    previous = None
    if prev_path.exists():
        prev = pd.read_csv(prev_path, header=[0, 1], index_col=0)
        if (main, "SAA") in prev.columns:
            previous = prev[(main, "SAA")]
    st_m = results[main].stats
    triggers = review_triggers(previous, saa_b, {
        "tracking_error": st_m.loc["Tracking error vs reference", "SAA"] / 100,
        "te_budget": cfg["stage2"]["risk_anchor"]["max_tracking_error"],
        "equity_beta": st_m.loc["Equity beta", "SAA"], "reference_beta": st_m.loc["Equity beta", "Reference"]},
        pol["review"])
    print("Review triggers:", "; ".join(f"{r.trigger}: {r.value}{' TRIGGERED' if r.triggered else ''}"
                                        for r in triggers.itertuples()))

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
    pd.DataFrame(cov_sens).to_csv(OUT / "cov_sensitivity.csv", index=False)
    pd.DataFrame(blend_sens).to_csv(OUT / "blend_sensitivity.csv", index=False)
    pd.DataFrame(comp).to_csv(OUT / "construction_comparison.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(OUT / "simple_rule.csv", index=False)
    near_opt.to_csv(OUT / "near_optimal_range.csv")
    weight_unc.to_csv(OUT / "resampled_weights.csv")
    pd.DataFrame(unanch_rows).to_csv(OUT / "unanchored_mvo.csv", index=False)
    pd.concat(tef_rows).to_csv(OUT / "te_frontier.csv", index=False)
    tornado.to_csv(OUT / "tornado.csv", index=False)
    pd.DataFrame(ref_sens).to_csv(OUT / "reference_sensitivity.csv", index=False)
    ranges.to_csv(OUT / "rebalancing_ranges.csv")
    rb_example.to_csv(OUT / "rebalancing_example.csv")
    triggers.to_csv(OUT / "review_triggers.csv", index=False)
    stress.to_csv(OUT / "stress_tests.csv", index=False)
    factor_moves.rename_axis("factor").to_csv(OUT / "stress_factor_moves.csv")
    outcomes.to_csv(OUT / "outcomes.csv", index=False)
    outcome_fan.to_csv(OUT / "outcome_fan.csv", index=False)
    lp = (source_long == "long_proxy")
    long_proxy_months = {a: f"{lp.index[lp[a]][0]:%Y-%m} to {lp.index[lp[a]][-1]:%Y-%m}"
                         for a in lp.columns if lp[a].any()}
    frisk.to_csv(OUT / "factor_risk.csv")
    block_pts.rename_axis("block").to_csv(OUT / "block_points.csv")
    meta = {
        "as_of": max(fred_dates.values()),
        "portfolio": portfolio_label(cfg["investor"]["reference"]), "investor": cfg["investor"]["name"],
        "inputs_snapshot": snap.name, "inputs_manifest": snapshot.manifest(snap),
        "cov_window": " + ".join(f"{w['start']} to {w['end']} ({w['weight']:.0%})" for w in info["cov_windows"]),
        "cov_windows": info["cov_windows"], "long_proxy_months": long_proxy_months,
        "expected_inflation": info["expected_inflation"], "expected_inflation_crosscheck": expinf,
        "equity_inputs": {"dividend_yield": equity["dividend_yield"], "valuation": equity["valuation"]},
        "cash_rate": cash, "cash_method": info["cash_method"], "cash_inputs": info["cash_inputs"],
        "delta": info["delta"], "market_vol": info["market_vol"] * 100,
        "market_sharpe": cfg["cma"]["equilibrium"]["market_sharpe"],
        "blend_equilibrium_weight": info["blend_equilibrium_weight"],
        "factor_window": f"{factors.index[-fr_cfg['window_months']:][0]:%Y-%m} to {factors.index[-1]:%Y-%m}",
        "factor_r2": fmodel.r2.round(2).to_dict(),
        "resampling": {**cfg["diagnostics"]["resampling"], "counts": resampling_counts},
        "outcomes": {**oc, "history": f"{hist.index[0]:%Y-%m} to {hist.index[-1]:%Y-%m}",
                     "cpi_interpolated_months": cpi_gaps,
                     "history_inflation_mean": float(infl_hist.mean() * 12 * 100),
                     "history_inflation_vol": float(infl_hist.std() * np.sqrt(12) * 100)},
        "policies": pol, "binding": binding, "generated": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(cma[["equilibrium", "conditional", "arith_adjustment", "blended", "blended_real", "volatility"]].round(2)
          .to_string())
    print(json.dumps(binding, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=None, help="input snapshot name in data/inputs (default: latest)")
    main(ap.parse_args().snapshot)
