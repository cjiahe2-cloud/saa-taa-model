"""Tactical Asset Allocation: live tilts around the SAA from momentum, value, carry, macro and sentiment signals."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import SIGNALS, color_map, header, load_taa, pal, style

d = header("Tactical Asset Allocation",
           "Tilts around the SAA: momentum, value, carry, macro and risk/sentiment signals, weighted by their information "
           "coefficient and sized within a 2% tracking-error budget. Model output is hypothetical.")
st.info("**Work in progress.** The TAA follows the source framework and has been independently reviewed; the review fixes are applied. A write-up is next. The SAA pages are complete.", icon=":material/construction:")
t = load_taa()
if t is None:
    st.info("Run `python scripts/run_taa.py` to build the TAA outputs.")
    st.stop()
p, m, cfg = d["profile"], t["meta"], t["cfg"]
names, order = t["names"], t["order"]
live = t["live"].query("profile == @p").set_index("decision").reindex(order)
P = pal()
scm = color_map(SIGNALS)
sz = cfg["sizing"]

# ---------------------------------------------------------------- KPI row
bt = t["stats"].query("profile == @p and variant == 'IC-weighted (walk-forward)'").iloc[0]
c = st.columns(5)
c[0].metric("TAA tracking error vs SAA", f"{m['live_te'][p]:.2%}", delta=f"budget {m['te_budget']:.0%}",
            delta_color="off", delta_arrow="off")
c[1].metric("Total active risk vs reference", f"{m['live_total_te'][p]:.2%}",
            delta=f"limit {m['total_active_risk_limit']:.0%}" + ("" if m["live_total_scale"][p] >= 1 - 1e-9
                                                               else f", tilts scaled ×{m['live_total_scale'][p]:.2f}"),
            delta_color="off", delta_arrow="off")
c[2].metric("Active positions", f"{int((live['position'].abs() > 1e-4).sum())} of {len(order)}")
c[3].metric("Backtest active return (net)", f"{bt['Active return (net)']:+.2%}",
            delta=f"{bt['Start']} to {bt['End']}", delta_color="off", delta_arrow="off")
c[4].metric("Backtest information ratio", f"{bt['Information ratio (net)']:.2f}",
            delta=f"hit rate {bt['Hit rate']:.0%}", delta_color="off", delta_arrow="off")
st.caption(f"Signals as of **{m['as_of']}**. Backtest: walk-forward, net of {cfg['backtest']['cost_bps']}bp "
           "on every unit bought or sold; see *TAA Backtest*.")

with st.expander("How the TAA works", expanded=False):
    st.markdown(f"""
**1. Decisions.** Nine pairs: overweight one leg, funded by underweighting the other. The portfolio stays
long-only and unlevered (no short positions, derivatives or leverage). Four move weight *between* blocks (equities vs government bonds,
credit vs government bonds, commodities vs the 65/35 mix, gold vs the 65/35 mix). Five move weight *within* blocks
(US vs developed ex-US, EM vs developed, duration, TIPS vs nominals, high yield vs investment grade).
Each leg uses the SAA's own within-block split. The diversifiers are funded from the reference mix so that they do
not cancel the equities-vs-bonds view.

**2. Signals**, each scored in standard deviations:
- *Momentum:* the pair's 12-month relative return divided by its volatility.
- *Value:* how cheap the first leg looks vs the second on the SAA's own building blocks (rebuilt each month),
  compared with its own last 10 years. Equities vs bonds: CAPE earnings yield − real bond yield; duration:
  term premium; TIPS: expected inflation − breakeven; US vs ex-US and EM vs developed: dividend yields. Blank
  where there is no valuation measure (commodities, gold) or where it equals carry (credit spreads).
- *Carry:* the first leg's yield advantage, compared with its own last 10 years. Available only where there
  is free history, e.g. the credit spread or the 10Y-2Y slope. Because it is compared with its own history, it
  measures whether the spread is unusually wide, which is closer to value than to carry as most managers define it.
- *Macro:* eight FRED indicators, two per theme: growth, inflation, monetary policy and credit conditions.
  Each decision maps the themes with an economic sign. Data are lagged for publication delay.
- *Risk/sentiment:* the 3-month change in VIX. Rising fear favours government bonds, gold, the US and
  duration.

**3. Confidence = information coefficient (IC).** The IC is the correlation between a signal and the next month's
risk-adjusted return. It is estimated walk-forward, pooled across decisions. Signals with IC ≤ 0 get no weight.
A decision's combined score is the IC-weighted sum of its signals, rescaled to one standard deviation, so a
decision with fewer signals does not get a larger score.

**4. Sizing = risk budgeting.** Expected active return = √12 × IC × score × pair volatility (Grinold).
Each decision gets risk in proportion to IC × score, so stronger and more reliable views get more risk. The
scale is set once at a reference IC of {sz['ic_reference']}: if measured ICs fall, the TAA takes less risk.
Limits: {sz['tracking_error']:.0%} tracking error vs the SAA, at most {sz['max_risk_share']:.0%} of that risk in any one
decision, ±{sz['max_position']:.0%} per position, block and asset, long-only. A position never goes against its own
signal. In practice the ±{sz['max_position']:.0%} limits bind first on the low-volatility pairs, so the TAA uses well
under its {sz['tracking_error']:.0%} budget.

**5. Risk limits by layer.** SAA: {sz['tracking_error']:.0%} tracking error vs the reference. TAA:
{sz['tracking_error']:.0%} vs the SAA. Total (SAA + TAA) vs the reference: at most {sz['total_active_risk']:.0%},
on the SAA's CMA covariance. If the tilts would breach it, they are all scaled down by the same factor; the SAA
is never changed.

**6. Discretionary overlay.** Investment-committee adjustments to a decision's score (`config/taa.yaml`),
applied to the live tilts only, never to the backtest. Entries in force: {len(m['overlay'])}. A worked,
illustrative example is shown below the block weights.
""")

st.divider()
left, right = st.columns([3, 2], gap="large")

# ---------------------------------------------------------------- positions
with left:
    st.subheader("Current tilts")
    pos = live["position"].fillna(0.0)
    labels = [names[k] for k in order]
    colors = [P["div"][2] if v > 0 else P["div"][0] for v in pos]
    fig = go.Figure()
    fig.add_bar(y=labels, x=pos, orientation="h", marker_color=colors, marker=dict(cornerradius=4),
                customdata=live[["score", "ic", "risk_share"]].fillna(0).values,
                hovertemplate="<b>%{y}</b><br>Position %{x:+.1%}<br>Combined score %{customdata[0]:+.2f}"
                              "<br>Combined IC %{customdata[1]:.3f}<br>Share of active risk %{customdata[2]:.0%}"
                              "<extra></extra>")
    fig.add_vline(x=0, line_color=P["muted"], line_width=1)
    style(fig, height=380)
    lim = sz["max_position"]
    fig.update_xaxes(tickformat="+.0%", range=[-lim * 1.15, lim * 1.15], title="Overweight first leg / underweight second")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Positive = overweight the first-named leg and underweight the second by the same amount. "
               f"Positions are capped at ±{lim:.0%}, and no decision takes more than {sz['max_risk_share']:.0%} "
               "of the TAA's risk.")
    # net block exposures: what the overlapping pairs add up to
    bn, border = d["block_names"], d["blocks_order"]
    net = (t["bw"][p]["TAA"] - t["bw"][p]["SAA"]).reindex(border).fillna(0.0)
    net = net[net.abs() > 0.0005]
    fig = go.Figure()
    fig.add_bar(y=[bn[b] for b in net.index], x=net, orientation="h", marker=dict(cornerradius=4),
                marker_color=[P["div"][2] if v > 0 else P["div"][0] for v in net],
                hovertemplate="%{y}: %{x:+.1%}<extra></extra>")
    fig.add_vline(x=0, line_color=P["muted"], line_width=1)
    style(fig, height=220)
    fig.update_xaxes(tickformat="+.0%", range=[-lim * 1.15, lim * 1.15], title="Net block tilt vs the SAA")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("What the pairs add up to. Several decisions share a leg, so the committee should judge the "
               "portfolio by these net block tilts as well as by the individual decisions.")

# ---------------------------------------------------------------- signal scores heatmap
with right:
    st.subheader("Signal scores")
    z = live[[f"z_{s}" for s in SIGNALS] + ["score"]]
    cols = [s.title() for s in SIGNALS] + ["Combined"]
    text = [[("" if pd.isna(v) else f"{v:+.1f}") for v in row] for row in z.values]
    fig = go.Figure(go.Heatmap(
        z=z.values, x=cols, y=labels, zmin=-2.5, zmax=2.5, text=text, texttemplate="%{text}",
        colorscale=[[0, P["div"][0]], [0.5, P["div"][1]], [1, P["div"][2]]],
        xgap=2, ygap=2, colorbar=dict(thickness=10, len=0.8, tickfont=dict(color=P["muted"])),
        hovertemplate="%{y}<br>%{x}: %{z:+.2f} sd<extra></extra>", textfont=dict(color=P["text"], size=11)))
    style(fig, height=380)
    fig.update_yaxes(autorange="reversed", showticklabels=False, showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    st.plotly_chart(fig, width="stretch")
    ic = m["ic_used"]
    st.caption("Standard-deviation units, positive = favours the first leg. Blank = no data for that signal. "
               "IC weights now: " + " · ".join(f"{s.title()} {ic[s]:.3f}" + (" (no weight)" if ic[s] <= 0 else "")
                                              for s in SIGNALS) + ".")

st.divider()
c1, c2 = st.columns(2, gap="large")

# ---------------------------------------------------------------- block weights SAA vs TAA
with c1:
    st.subheader("Block weights: SAA vs TAA")
    bn, border = d["block_names"], d["blocks_order"]
    bw = t["bw"][p].reindex(border).clip(lower=0)
    pcm = color_map(["SAA", "TAA"])
    fig = go.Figure()
    for s in ["SAA", "TAA"]:
        fig.add_bar(y=[bn[b] for b in border], x=bw[s], name=s, orientation="h", marker_color=pcm[s],
                    marker=dict(cornerradius=4), hovertemplate="%{y}<br>" + s + ": %{x:.1%}<extra></extra>")
    style(fig, height=340)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    act = (bw["TAA"] - bw["SAA"])
    st.caption("Active block weights: " + " · ".join(f"{bn[b]} {v:+.1%}" for b, v in act.items()
                                                     if abs(v) > 0.0005) + ".")

# ---------------------------------------------------------------- active asset weights
with c2:
    st.subheader("Active asset weights")
    w = t["w"][p].join(d["assets"])
    w["active"] = w["TAA"] - w["SAA"]
    w = w[w["active"].abs() > 0.0005].sort_values("active")
    fig = go.Figure()
    fig.add_bar(y=w["name"], x=w["active"], orientation="h", marker=dict(cornerradius=4),
                marker_color=[P["div"][2] if v > 0 else P["div"][0] for v in w["active"]],
                customdata=w[["SAA", "TAA"]].values,
                hovertemplate="<b>%{y}</b><br>Active %{x:+.1%}<br>SAA %{customdata[0]:.1%} → "
                              "TAA %{customdata[1]:.1%}<extra></extra>")
    fig.add_vline(x=0, line_color=P["muted"], line_width=1)
    style(fig, height=340)
    fig.update_xaxes(tickformat="+.0%")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Each asset stays within ±{sz['max_active_asset']:.0%} of the SAA and never goes below zero: "
               "an asset cannot be underweighted by more than the SAA holds.")

# ---------------------------------------------------------------- overlay worked example (what-if only)
ex, exb = t.get("overlay_ex"), t.get("overlay_ex_blocks")
if ex is not None and exb is not None:
    st.divider()
    st.subheader("Discretionary overlay: worked example")
    st.caption("Illustrative only. This shows how an investment-committee adjustment would flow through the "
               "sizing. It is **not** applied to the live tilts above or to the backtest.")
    exo = ex.query("profile == @p").set_index("decision")
    spec = m.get("overlay_example") or {}
    for k, v in spec.items():
        st.markdown(f"**{names[k]}: score {v['score_adjust']:+.1f} sd** ({v['date']}). {v['rationale']}")
    ch = exo[(exo["adjust"] != 0) | ((exo["position_after"] - exo["position_before"]).abs() > 0.0005)]
    e1, e2 = st.columns(2, gap="large")
    with e1:
        tb = pd.DataFrame({"Score before": ch["score_before"], "Score after": ch["score_after"],
                           "Position before": ch["position_before"], "Position after": ch["position_after"]})
        tb.index = [names[k] for k in ch.index]
        st.dataframe(tb.style.format({"Score before": "{:+.2f}", "Score after": "{:+.2f}",
                                      "Position before": "{:+.1%}", "Position after": "{:+.1%}"}), width="stretch")
        st.caption("Other positions move slightly because the risk freed up is re-used within the same limits.")
    with e2:
        bn = d["block_names"]
        bd = (exb["after"] - exb["before"])
        bd = bd[bd.abs() > 0.0005]
        tb = pd.DataFrame({"Before": exb.loc[bd.index, "before"], "After": exb.loc[bd.index, "after"],
                           "Change": bd})
        tb.index = [bn[b] for b in bd.index]
        st.dataframe(tb.style.format({"Before": "{:.1%}", "After": "{:.1%}", "Change": "{:+.1%}"}),
                     width="stretch")
        st.caption("Block weights, TAA before and after the illustrative adjustment.")

st.divider()
st.subheader("Macro and risk/sentiment indicators")
mz = t["macro"].dropna(how="all")
last = mz.iloc[-1]
mn, mt = m["macro_names"], m.get("macro_themes", {})
theme_label = {"growth": "Growth", "inflation": "Inflation", "policy": "Monetary policy (+ = tighter)",
               "credit": "Credit conditions (+ = tighter)", "fear": "Risk sentiment (+ = more fear)"}
themes = list(dict.fromkeys(mt.get(k, k) for k in last.index))
c = st.columns(len(themes))
for col, th in zip(c, themes):
    col.markdown(f"**{theme_label.get(th, th)}**")
    for k in [k for k in last.index if mt.get(k, k) == th]:
        col.metric(mn[k].split(" (", 1)[1].split(";")[0].rstrip(")") if " (" in mn[k] else mn[k],
                   "–" if pd.isna(last[k]) else f"{last[k]:+.2f} sd")
st.caption(f"Latest z-scores vs their own last 10 years ({mz.index[-1]:%b %Y}), oriented so that + means stronger "
           "growth, rising inflation, tighter policy, tighter credit or more fear. Each decision combines the themes "
           "with an economic sign, e.g. stronger growth favours equities over government bonds, while tighter "
           "credit and rising fear favour duration and gold.")

with st.expander("Table view"):
    tbl = live[["score", "ic", "position", "risk_share", *[f"z_{s}" for s in SIGNALS]]].copy()
    tbl.index = labels
    tbl.columns = ["Combined score", "Combined IC", "Position", "Share of active risk",
                   *[s.title() for s in SIGNALS]]
    st.dataframe(tbl.style.format({"Combined score": "{:+.2f}", "Combined IC": "{:.3f}", "Position": "{:+.1%}",
                                   "Share of active risk": "{:.0%}",
                                   **{s.title(): "{:+.2f}" for s in SIGNALS}}, na_rep="–"), width="stretch")
    notes = m["carry_notes"]
    st.caption("Carry definitions: " + " · ".join(f"{names[k]}: {v}" for k, v in notes.items()) + ".")
    vnotes = m.get("value_notes", {})
    if vnotes:
        st.caption("Value definitions: " + " · ".join(f"{names[k]}: {v}" for k, v in vnotes.items()) + ".")
