"""Generate the TAA paper (docs/taa-paper.md) from the model outputs, so every number is current.

Usage:  python scripts/make_taa_paper.py   (after run_saa.py, run_taa.py and run_risk_budget.py;
        Word version: python scripts/paper_to_docx.py taa)
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from saataa.config import MAIN, OUTPUT_DIR, ROOT, load_saa_config, load_universe, load_yaml, portfolio_label

TAA, SAA = OUTPUT_DIR / "taa", OUTPUT_DIR / "saa"
PAPER = ROOT / "docs" / "taa-paper.md"
SIGNALS = ["momentum", "value", "carry", "macro", "sentiment"]
MAINV = "IC-weighted (walk-forward)"
# Headline before the 2026-12-07 review fixes (docs/decisions.md, "Result: macro and sentiment"); kept for the record.
PRE_REVIEW = {"active": 0.64, "te": 1.36, "ir": 0.47, "t": 2.4, "hit": 58}
# Headline before the duration-matched pairs (docs/decisions.md, "Pair construction"); kept for the record.
PRE_DURATION = {"active": 0.77, "te": 1.46, "ir": 0.53, "t": 2.7, "hit": 57}
NUM = re.compile(r"^[+\-–]?[\d.]+(%|pp|bp|×)?( \([+\-–\d.]+\))?$|^–$|^\d+ of \d+$|^\d+% \(.*\)$")


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TAA / name, **kw)


def table(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table from already-formatted strings; numeric columns right-aligned, text left-aligned."""
    d = df.reset_index() if index else df
    right = [i > 0 and all(NUM.match(str(v)) for v in d.iloc[:, i]) for i in range(len(d.columns))]
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---:" if r else "---" for r in right) + "|"
    return "\n".join([head, sep, *("| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False))])


def pc(x, d=2, sign=False):
    return "–" if pd.isna(x) else (f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%")


def pp(x, d=1):
    return "–" if pd.isna(x) or abs(x) < 5e-4 else f"{x * 100:+.{d}f}pp"


def z(x, d=2):
    return "–" if pd.isna(x) else f"{x:+.{d}f}"


def leg_text(leg: dict, bname: dict, aname: dict) -> str:
    if "block" in leg:
        return bname[leg["block"]]
    if "blocks" in leg:
        return " + ".join(f"{w:.0%} {bname[b].lower()}" for b, w in leg["blocks"].items())
    return " + ".join(aname[a] for a in leg["assets"])


def main() -> None:
    cfg, saa_cfg, uni = load_yaml("taa.yaml"), load_saa_config(), load_universe()
    m = json.loads((TAA / "meta.json").read_text())
    sz, dec = cfg["sizing"], cfg["decisions"]
    bname = {k: v["name"] for k, v in saa_cfg["blocks"].items()}
    aname = {a["id"]: a["name"] for a in uni["assets"]}
    label = portfolio_label(saa_cfg["investor"]["reference"])
    names = {k: d["name"] for k, d in dec.items()}

    live = read("live_decisions.csv").query("profile == @MAIN").set_index("decision").reindex(list(dec))
    bw = read("live_blocks.csv", header=[0, 1], index_col=0)[MAIN]
    stats = read("backtest_stats.csv").query("profile == @MAIN").set_index("variant")
    bt = stats.loc[MAINV]
    contrib = read("backtest_contrib.csv").query("profile == @MAIN").set_index("decision")
    stt = read("sens_static_timing.csv", index_col=0)
    sub = read("sens_subperiods.csv")
    costs = read("sens_costs.csv")
    decay = read("sens_ic_decay.csv")
    ict = read("ic_table.csv")
    pooled = ict[ict["decision"] == "All decisions"].set_index("signal")
    rb = pd.read_csv(SAA / "risk_budget.csv", index_col=0)
    rb = rb[rb["profile"] == MAIN]
    macro = read("macro_indicators.csv", index_col=0, parse_dates=True).dropna(how="all")
    te_hist = read("backtest_te.csv").query("profile == @MAIN")
    ic_now = m["ic_used"]
    w_now = {s: max(ic_now[s], 0.0) for s in SIGNALS}
    wsum = sum(w_now.values())

    act_blocks = (bw["TAA"] - bw["SAA"])
    order_b = [b for b in saa_cfg["blocks"] if b in bw.index and abs(act_blocks.get(b, 0)) > 5e-4]
    be = float(costs.loc[costs["note"] == "breakeven", "cost_bps"].iloc[0])
    c30 = costs.set_index("cost_bps").loc[30.0]
    top3 = contrib["ann"].sort_values(ascending=False).head(3)
    share3 = float(top3.sum() / contrib["ann"].sum())
    sp = sub.set_index("period")
    weak = sp["information_ratio"].idxmin()
    te_live, te_bud = m["live_te"][MAIN], m["te_budget"]
    tot_live, tot_lim = m["live_total_te"][MAIN], m["total_active_risk_limit"]
    rs_max = live["risk_share"].idxmax()
    bias = m["te_bias"]
    taa_rb = rb.loc["TAA tilts (TAA - SAA)"]
    saa_rb = rb.loc["SAA decisions (SAA - reference)"]
    tot_rb = rb.loc["Total (live portfolio)"]

    # drivers of each live position: largest IC-weighted signal contributions
    def drivers(k: str) -> str:
        parts = []
        for s in SIGNALS:
            v = live.loc[k, f"z_{s}"]
            if np.isfinite(v) and w_now[s] > 0:
                parts.append((w_now[s] * v, s, v))
        parts.sort(key=lambda x: -abs(x[0]))
        agree = [f"{s} {v:+.1f}" for c, s, v in parts[:2] if np.sign(c) == np.sign(live.loc[k, "position"])]
        out = ", ".join(agree) if agree else "–"
        pz = live.loc[k, "position"]
        against = [f"{s} {live.loc[k, f'z_{s}']:+.1f}" for s in SIGNALS
                   if w_now[s] == 0 and abs(live.loc[k, f"z_{s}"]) >= 1 and np.sign(live.loc[k, f"z_{s}"]) != np.sign(pz)]
        return out + (f"; against it, with no weight: {', '.join(against)}" if against else "")

    L = []
    add = L.append
    add(f"# Tactical Asset Allocation Review — {saa_cfg['investor']['name']}\n")
    add(f"**As of:** {m['as_of']} (input snapshot `{m['inputs_snapshot']}`) · **Policy portfolio:** {label} "
        "reference · **Prepared for:** Investment Committee (illustrative)\n")
    add("*Generated by scripts/make_taa_paper.py from the model outputs; do not edit by hand. Hypothetical model for "
        "educational purposes; public data only; not investment advice. The backtest is hypothetical and was "
        "designed on the same history it is tested on.*\n")

    # ------------------------------------------------------------------ 1. summary
    add("## 1. Summary and recommendation\n")
    add("The committee is asked to approve the tactical asset allocation (TAA) process, its risk limits and the "
        f"current tilts around the approved SAA. The TAA is a long-only, unlevered overlay: it moves weight between "
        f"and within the SAA's blocks, within a {te_bud:.0%} tracking-error budget vs the SAA and a "
        f"{tot_lim:.0%} limit on total active risk vs the reference.\n")
    rows = pd.DataFrame({"SAA": [pc(bw.loc[b, "SAA"], 1) for b in order_b],
                         "SAA + TAA": [pc(bw.loc[b, "TAA"], 1) for b in order_b],
                         "Tilt": [pp(act_blocks[b]) for b in order_b]},
                        index=pd.Index([bname[b] for b in order_b], name="Block"))
    add(table(rows) + "\n")
    add(table(pd.DataFrame({
        "Value": [pc(te_live), pc(tot_live), f"{int((live['position'].abs() > 1e-4).sum())} of {len(live)}",
                  f"{live.loc[rs_max, 'risk_share']:.0%} ({names[rs_max]})"]},
        index=pd.Index(["TAA tracking error vs SAA (ex-ante)", "Total active risk vs reference (ex-ante)",
                        "Active decisions", "Largest share of TAA risk"], name="Live risk"))) + "\n")
    add("**Key points**\n")
    add(f"- **The tilts are modest.** The TAA uses {te_live / te_bud:.0%} of its tracking-error budget; total "
        f"active risk is {pc(tot_live)} against a {tot_lim:.0%} limit. The largest tilts are "
        + ", ".join(f"{bname[b].lower()} {pp(act_blocks[b])}" for b in act_blocks.abs().sort_values(
            ascending=False).index[:3]) + ".")
    add(f"- **The track record is positive but modest.** Walk-forward backtest {bt['Start']} to {bt['End']}: "
        f"active return {pc(bt['Active return (net)'], sign=True)} a year after costs, tracking error "
        f"{pc(bt['Tracking error (realised)'])}, information ratio {bt['Information ratio (net)']:.2f} "
        f"(t-stat {bt['t-stat (net)']:.1f}). The return comes from timing, not from a permanent tilt.")
    add(f"- **Momentum is the only signal with a statistically clear edge.** Value, carry, macro and "
        "risk/sentiment are kept because the source framework calls for them and they diversify, not because "
        "each has been proven on its own.")
    add(f"- **The weak spots are known.** {weak} added almost nothing (IR "
        f"{sp.loc[weak, 'information_ratio']:.2f}); {share3:.0%} of the return came from three decisions; the "
        f"edge disappears at about {be:.0f}bp of trading cost.")
    add("- **Recommendation:** adopt the process at its current limits. Do not raise the risk budget until a "
        "live track record confirms the backtest; review the signals annually alongside the SAA.\n")

    # ------------------------------------------------------------------ 2. mandate and limits
    add("## 2. Mandate and risk limits\n")
    add("| Limit | Setting |\n|---|---|")
    add(f"| TAA tracking error vs the SAA | ≤ {te_bud:.0%} a year (ex-ante, 60-month pair covariance) |")
    add(f"| Total active risk vs the reference (SAA + TAA) | ≤ {tot_lim:.0%} (SAA's CMA covariance); if breached, "
        "all tilts are scaled down pro rata and the SAA is never changed |")
    add(f"| Risk in any one decision | ≤ {sz['max_risk_share']:.0%} of the TAA's tracking-error variance |")
    add(f"| Position, block and asset limits | ±{sz['max_position'] * 100:.0f}pp per decision, "
        f"±{sz['max_active_block'] * 100:.0f}pp per block, ±{sz['max_active_asset'] * 100:.0f}pp per asset |")
    add("| Instruments | Physical ETFs only: long-only, no short positions or leverage; derivatives are for "
        "hedging only, so the tilts use none; every tilt is self-funded |")
    add("| Direction | A position never goes against its own signal |")
    add(f"| Trading | Monthly, at the month-end close; costs assumed {cfg['backtest']['cost_bps']}bp on every unit "
        "bought or sold |\n")
    add(f"The SAA's own active risk (its {saa_cfg['investor']['risk_anchor']['max_tracking_error']:.0%} budget vs "
        f"the reference) and the TAA's {te_bud:.0%} would add to about 3.1% if both were fully used and pointed "
        f"the same way; the {tot_lim:.0%} total limit caps that case.\n")

    # ------------------------------------------------------------------ 3. process
    add("## 3. Process\n")
    add("The process follows the source framework: systematic signals, confidence measured by the information "
        "coefficient (IC), positions sized by risk budgeting, and a documented discretionary overlay.\n")
    add("**Decisions.** Nine pairs: a positive position overweights the first leg, funded by underweighting the "
        "second. Block legs use the SAA's own within-block split.\n")
    add(table(pd.DataFrame({
        "Overweighted when positive": [leg_text(d["long"], bname, aname) for d in dec.values()],
        "Funded by": [leg_text(d["short"], bname, aname) for d in dec.values()],
        "Level": [d["level"] for d in dec.values()]},
        index=pd.Index(list(names.values()), name="Decision"))) + "\n")
    add("Commodities and gold are funded from the 65/35 reference mix, so they do not cancel the equities-vs-bonds "
        "view.\n")
    add("**Signals**, each scored in standard deviations and clipped at ±3:\n")
    cov = {s: int(live[f"z_{s}"].notna().sum()) for s in SIGNALS}
    sdef = {
        "momentum": "12-month relative return ÷ pair volatility",
        "value": "the SAA's building-block expected excess return (first leg − second) vs its own 10 years: "
                 "CAPE earnings yield − real yield, term premium, expected inflation − breakeven, dividend yields",
        "carry": "yield advantage vs its own 10 years (credit spread, curve slope, inflation vs breakeven, quality "
                 "spread)",
        "macro": "eight FRED indicators in four themes (growth, inflation, monetary policy, credit conditions), "
                 "signed per decision by economic prior",
        "sentiment": "3-month change in VIX (rising fear favours bonds, gold, the US and duration)",
    }
    add(table(pd.DataFrame({
        "Definition": [sdef[s] for s in SIGNALS],
        "Decisions": [f"{cov[s]} of {len(live)}" for s in SIGNALS],
        "IC now": [f"{ic_now[s]:+.3f}" for s in SIGNALS],
        "Weight now": [f"{w_now[s] / wsum:.0%}" if wsum else "–" for s in SIGNALS]},
        index=pd.Index([s.title() for s in SIGNALS], name="Signal"))) + "\n")
    add("**Confidence.** A signal's IC is its correlation with the next month's risk-adjusted pair return, "
        "estimated walk-forward (only data known at the time) and pooled across decisions. Signals are weighted "
        "by IC; a signal with IC ≤ 0 gets no weight. Each decision's combined score is rescaled to one standard "
        "deviation, so decisions with fewer signals do not get larger scores.\n")
    add(f"**Sizing.** Expected active return = √12 × IC × score × pair volatility (Grinold). Each decision's "
        f"stand-alone risk is proportional to IC × score, with the scale fixed at a reference IC of "
        f"{sz['ic_reference']}: if measured ICs fall, the TAA takes less risk. Positions are then held within the "
        "limits in Section 2.\n")
    add("**Discretionary overlay.** The committee may adjust a decision's score, with a written rationale and "
        f"date, applied to the live tilts only and never to the backtest. Entries in force: {len(m['overlay'])}.\n")

    # ------------------------------------------------------------------ 4. positioning
    add("## 4. Current positioning\n")
    pos = live.copy()
    add(table(pd.DataFrame({
        **{s.title(): [z(v, 1) for v in pos[f"z_{s}"]] for s in SIGNALS},
        "Combined": [z(v) for v in pos["score"]],
        "Position": [pp(v) for v in pos["position"]],
        "Risk share": [f"{v:.0%}" for v in pos["risk_share"].fillna(0)],
    }, index=pd.Index([names[k] for k in pos.index], name="Decision"))) + "\n")
    add(f"Signal scores in standard deviations (+ favours the first leg). "
        + ("Value currently has no weight (IC ≤ 0). " if ic_now["value"] <= 0 else ""))
    big = pos[pos["position"].abs() >= 0.01].sort_values("position", key=abs, ascending=False)
    add("\n**Main tilts and what drives them:**\n")
    for k, r in big.iterrows():
        add(f"- **{names[k]} {pp(r['position'])}** — {drivers(k)}.")
    lim_hit = [names[k] for k, r in pos.iterrows() if abs(r["position"]) >= sz["max_position"] - 1e-4]
    if lim_hit:
        add(f"\nAt the ±{sz['max_position'] * 100:.0f}pp limit: {', '.join(lim_hit)}. The limits bind before the risk budget, "
            "most of all for low-volatility pairs, which reach them on modest scores: this is why the TAA uses well "
            "under its risk budget.")
    add(f"\n**Net effect on blocks:** " + ", ".join(f"{bname[b]} {pp(act_blocks[b])}" for b in order_b)
        + ". Several decisions share a leg, so the committee should judge the portfolio by these net tilts as "
          "well as by the individual decisions.\n")
    last = macro.iloc[-1]
    th = pd.Series(m["macro_themes"])
    tl = {"growth": "Growth", "inflation": "Inflation", "policy": "Monetary policy (+ = tighter)",
          "credit": "Credit conditions (+ = tighter)", "fear": "Risk sentiment (+ = more fear)"}
    rows = []
    for t in dict.fromkeys(th.values):
        ks = [k for k in th.index if th[k] == t and k in last.index]
        v = last[ks].dropna()
        rows.append((tl.get(t, t), z(v.sum() / np.sqrt(len(v)) if len(v) else np.nan),
                     "; ".join(f"{m['macro_names'][k].split(' (')[1].split(';')[0].rstrip(')')} {z(last[k], 1)}"
                               for k in ks)))
    add(f"**Macro backdrop** ({macro.index[-1]:%B %Y}, z-scores vs the last 10 years):\n")
    add(table(pd.DataFrame(rows, columns=["Theme", "Score", "Indicators"]), index=False) + "\n")

    # ------------------------------------------------------------------ 5. track record
    add("## 5. Track record (walk-forward backtest)\n")
    add(f"Monthly from {bt['Start']} to {bt['End']} ({int(bt['Months'])} months), around today's SAA weights, so "
        "the test measures the tilts only. At each month-end the tilts are sized with data known at that date and "
        "earn the next month's return.\n")
    old = (PRE_DURATION, PRE_REVIEW)
    add(table(pd.DataFrame({
        "Active return (net)": [pc(bt["Active return (net)"], sign=True)] + [f"{o['active']:+.2f}%" for o in old],
        "Tracking error": [pc(bt["Tracking error (realised)"])] + [f"{o['te']:.2f}%" for o in old],
        "Information ratio": [f"{bt['Information ratio (net)']:.2f}"] + [f"{o['ir']:.2f}" for o in old],
        "t-stat": [f"{bt['t-stat (net)']:.1f}"] + [f"{o['t']:.1f}" for o in old],
        "Hit rate": [f"{bt['Hit rate']:.0%}"] + [f"{o['hit']}%" for o in old]},
        index=pd.Index(["Current model", "Before duration-matched pairs", "Before the independent review"],
                       name="65/35 SAA + TAA"))) + "\n")
    add(f"Other statistics: gross active return {pc(bt['Active return (gross)'], sign=True)}, one-way turnover "
        f"{bt['Turnover (one-way, annual)']:.2f}× a year, maximum active drawdown "
        f"{pc(bt['Max active drawdown'], 1)}. The review fixes and the duration-matched pairs (Section 7) each "
        "changed the result by less than one standard error: over 27 years the standard error of an information "
        "ratio is about 0.19.\n")
    add("**By decision** (annual gross active return, split into a static tilt and timing):\n")
    st_ = stt.reindex(list(dec))
    add(table(pd.DataFrame({
        "Total": [pc(v, sign=True) for v in st_["total"]],
        "Static tilt": [pc(v, sign=True) for v in st_["static"]],
        "Timing": [pc(v, sign=True) for v in st_["timing"]],
        "Average position": [pp(v) for v in st_["avg_position"]]},
        index=pd.Index([names[k] for k in st_.index], name="Decision"))) + "\n")
    add(f"Static tilt totals {pc(stt['static'].sum(), sign=True)} and timing {pc(stt['timing'].sum(), sign=True)}. "
        + ", ".join(names[k] for k in top3.index) + f" supply {share3:.0%} of the return.\n")
    add("**By period and cost:**\n")
    add(table(pd.DataFrame({
        "Active return (net)": [pc(v, sign=True) for v in sp["active_net"]],
        "Tracking error": [pc(v) for v in sp["tracking_error"]],
        "Information ratio": [f"{v:.2f}" for v in sp["information_ratio"]],
        "Hit rate": [f"{v:.0%}" for v in sp["hit_rate"]]}, index=sp.index.rename("Period"))) + "\n")
    cs = costs[costs["note"] != "breakeven"].set_index("cost_bps")
    add(table(pd.DataFrame({
        "Active return (net)": [pc(v, sign=True) for v in cs["active_net"]],
        "Information ratio": [f"{v:.2f}" for v in cs["information_ratio"]]},
        index=pd.Index([f"{c:.0f}bp" for c in cs.index], name="Trading cost"))) + "\n")
    add(f"Breakeven cost is about {be:.0f}bp per unit traded. 10bp is realistic for Treasuries and large-cap "
        "equity ETFs; high-yield, EM and commodity ETFs at sovereign-fund size cost more.\n")
    alts = ["Momentum only", "Equal-weight blend", "Full mean-variance sizing", "IC shrunk toward 0.05 (sensitivity)",
            "Carry as level / volatility (sensitivity)", "Without TIPS carry (sensitivity)",
            "Without TIPS vs nominals (sensitivity)"]
    a = stats.reindex(alts)
    clear = [i.replace(" (sensitivity)", "") for i, v in a["t-stat of difference vs main"].items() if abs(v) >= 1.95]
    add("**Alternatives.** The t-stat of each variant's monthly return difference from the current model shows "
        "whether the two can be told apart (about 2 or more in size). "
        + (f"Only the {' and '.join(c.lower().replace(' only', '-only') for c in clear)} variant reaches that threshold, and it does worse; the others cannot be "
           "distinguished from the chosen design.\n" if clear
           else "None of the alternatives can be distinguished from the chosen design.\n"))
    add(table(pd.DataFrame({
        "Active return (net)": [pc(v, sign=True) for v in a["Active return (net)"]],
        "Information ratio": [f"{v:.2f}" for v in a["Information ratio (net)"]],
        "t-stat vs current": [f"{v:+.1f}" for v in a["t-stat of difference vs main"]]},
        index=pd.Index([i.replace(" (sensitivity)", "") for i in alts], name="Variant"))) + "\n")
    add("IC weighting is kept because it was chosen before these comparisons, not because it won. Dropping TIPS "
        "vs nominals looks slightly better only because it was proposed after seeing its negative ICs.\n")

    # ------------------------------------------------------------------ 6. signal evidence
    add("## 6. Signal evidence\n")
    piv = decay.pivot(index="signal", columns="horizon_months", values="ic").reindex(SIGNALS)
    tv = decay.pivot(index="signal", columns="horizon_months", values="t_stat").reindex(SIGNALS)
    alone = {s: stats.loc[f"{s.title()} only", "Information ratio (net)"] for s in SIGNALS}
    add(table(pd.DataFrame({
        "IR alone": [f"{alone[s]:.2f}" for s in SIGNALS],
        **{f"IC {h}m (t)": [f"{piv.loc[s, h]:+.3f} ({tv.loc[s, h]:.1f})" for s in SIGNALS] for h in piv.columns}},
        index=pd.Index([s.title() for s in SIGNALS], name="Signal"))) + "\n")
    add("Full-sample pooled IC with the return measured over the next 1 to 12 months; t-stats clustered by month "
        "(Newey-West), so decisions moving together in one month count once. As a rule of thumb an IC of about 0.05 "
        "is useful in asset allocation. The model sizes on the one-month IC because it trades monthly.\n")
    sig = [s for s in SIGNALS if tv.loc[s, 1] >= 2]
    add(f"- **Momentum** is the only signal significant at one month"
        + ("" if sig == ["momentum"] else f" (significant: {', '.join(sig)})") + ", and it holds up over a year.")
    add("- **Value and carry** look stronger at 6–12 months than at one month, as expected of slow signals; "
        "value worked until 2007 and has been near zero since.")
    add(f"- **Risk/sentiment** has a positive one-month IC that fades within a quarter, and it trades too much "
        f"({stats.loc['Sentiment only', 'Turnover (one-way, annual)']:.1f}× a year one-way) to pay for its costs "
        "on its own.")
    add("- **Macro** is small but positive at every horizon once every published series is lagged a month.\n")

    # ------------------------------------------------------------------ 7. risk
    add("## 7. Risk and the review\n")
    add(f"**Risk by layer** (SAA's CMA covariance): total active risk vs the reference is "
        f"{tot_rb['contribution_to_active_risk']:.2f}%, of which the SAA contributes "
        f"{saa_rb['contribution_to_active_risk']:.2f}% and the TAA {taa_rb['contribution_to_active_risk']:.2f}%. "
        f"The two layers' active weights are {'negatively' if tot_rb['corr_saa_taa_layers'] < 0 else 'positively'} "
        f"correlated ({tot_rb['corr_saa_taa_layers']:+.2f}), so their risks partly offset.\n")
    yrs = pd.to_datetime(te_hist.loc[te_hist["scale"] < 1 - 1e-9, "date"]).dt.year
    span = f"{yrs.min()}–{yrs.max()}" if len(yrs) else "never"
    add(f"- **Total limit.** Binding in {bt['Total limit binding (% of months)']:.0%} of backtest months "
        f"({span}, when the tilts added to the SAA's own active risk); "
        + ("not binding today." if m["live_total_scale"][MAIN] >= 1 - 1e-9 else "binding today."))
    add(f"- **Concentration.** The {sz['max_risk_share']:.0%} cap per decision bound in "
        f"{bt['Risk cap binding (% of months)']:.0%} of months.")
    add(f"- **Risk forecast.** Realised tracking error {pc(bias['realised_te'])} vs ex-ante "
        f"{pc(bias['ex_ante_te_rms'])} (bias statistic {bias['bias_statistic']:.2f}, where 1 is accurate): the "
        "60-month covariance reacts late to crises.")
    add(f"- **Budget use.** The ex-ante tracking error averaged {pc(te_hist['te'].mean())} (peak "
        f"{pc(te_hist['te'].max())}) against the {te_bud:.0%} budget, because the ±5pp limits bind first.\n")
    add("**Independent review.** An independent review of the TAA (December 2026) found no look-ahead in the "
        "walk-forward core but problems in sizing and interpretation. Each fix was recorded in the decision log "
        "and committed before the run that tested it:\n")
    add("- weekly macro data (jobless claims, financial conditions) lagged one month: this removed macro's small "
        "apparent edge;")
    add("- risk concentration: before the fixes, 78% of live TAA risk sat in one decision and the equity view was "
        "cancelled by an overlapping pair. Fixed by rescaling combined scores, a 40% risk cap per decision, and "
        "funding commodities and gold from the reference mix;")
    add("- risk now scales with measured confidence (λ fixed at a reference IC);")
    add("- statistics restated: one-way turnover, month-clustered t-stats, and differences between variants "
        "described as noise where they are;")
    add("- robustness checks added (Sections 5 and 6), reported but not adopted.\n")
    add("**Duration-matched pairs (after the review).** Without matching, TIPS vs nominals and HY vs IG carried a "
        "hidden rate bet: on 2000–26 returns they behaved like −0.4 and −0.6 units of 7-10Y Treasuries. Their "
        "legs now include Treasuries so that both sides have the same duration (TIPS vs 0.88 UST 7-10Y + "
        "0.12 UST 1-3Y; 0.54 HY + 0.46 UST 7-10Y vs 0.54 IG + 0.46 UST 1-3Y), in line with how credit-quality "
        "and breakeven trades are usually set. The change was decided on exposure grounds and committed before "
        "its single run; the result is in Section 5. Three decisions now draw on UST 7-10Y, which the SAA holds "
        "at under 4%, so the long-only floor on that asset can stop one of them.\n")

    # ------------------------------------------------------------------ 8. limitations
    add("## 8. Limitations and deviations from practice\n")
    add("- **Same-history design.** The signals and the review fixes were designed on the history they are tested "
        "on; there is no out-of-sample hold-out. The decision log records every change before its run.")
    add("- **Today's SAA and data.** The backtest holds today's SAA weights; macro data are today's revised "
        "vintage (NFCI is re-estimated over its whole history every week).")
    add("- **Carry** is the yield gap compared with its own history, which measures whether a spread is unusually "
        "wide; most managers use the carry level. A level-carry version gives the same result.")
    add("- **Free data only.** US data stand in for global macro; US CAPE for global equity valuation; no "
        "valuation measure for commodities or gold; VIX alone for sentiment.")
    add("- **Breadth.** Nine decisions; practitioners run many more within asset classes. Planned for Phase 4.")
    add("- **Implementation.** Full monthly rebalance to target at a flat cost. Derivatives are for hedging only "
        "(investor policy), so the tilts use no futures overlay; option hedging is not modelled.\n")
    add("Full table: README, *Where the TAA deviates from industry practice*; design history: `docs/decisions.md`.\n")

    add("## Appendix: reproducibility\n")
    add(f"Inputs: snapshot `{m['inputs_snapshot']}` (frozen; data to {m['as_of']}). Outputs generated {m['generated']}. "
        "Rebuild: `python scripts/run_saa.py`, `python scripts/run_taa.py`, `python scripts/run_risk_budget.py`, "
        "`python scripts/make_taa_paper.py`. Settings: `config/taa.yaml`.")
    PAPER.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {PAPER}")


if __name__ == "__main__":
    main()
