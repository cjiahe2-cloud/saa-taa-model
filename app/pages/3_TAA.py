"""Tactical Asset Allocation: live tilts around the SAA from momentum, value, carry and macro signals."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import SIGNALS, color_map, header, load_taa, pal, style

d = header("Tactical Asset Allocation",
           "Tilts around the SAA: momentum, value, carry and macro signals, weighted by their information "
           "coefficient and sized within a 2% tracking-error budget. Model output is hypothetical.")
st.info("**Work in progress.** The TAA signals and backtest are built; the total active-risk budget and an independent review are still to come. The SAA pages are complete.", icon=":material/construction:")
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
c = st.columns(4)
c[0].metric("Ex-ante tracking error", f"{m['live_te'][p]:.2%}", delta=f"budget {m['te_budget']:.0%}",
            delta_color="off", delta_arrow="off")
c[1].metric("Active positions", f"{int((live['position'].abs() > 1e-4).sum())} of {len(order)}")
c[2].metric("Backtest active return (net)", f"{bt['Active return (net)']:+.2%}",
            delta=f"{bt['Start']} to {bt['End']}", delta_color="off", delta_arrow="off")
c[3].metric("Backtest information ratio", f"{bt['Information ratio (net)']:.2f}",
            delta=f"hit rate {bt['Hit rate']:.0%}", delta_color="off", delta_arrow="off")
st.caption(f"Signals as of **{m['as_of']}**. Backtest: walk-forward, net of {cfg['backtest']['cost_bps']}bp "
           "one-way costs; see *TAA Backtest*.")

with st.expander("How the TAA works", expanded=False):
    st.markdown(f"""
**1. Decisions.** Nine long/short pairs. Four move weight *between* blocks (equities vs government bonds,
credit vs government bonds, commodities vs equities, gold vs government bonds). Five move weight *within* blocks
(US vs developed ex-US, EM vs developed, duration, TIPS vs nominals, high yield vs investment grade).
Each leg uses the SAA's own within-block split.

**2. Signals**, each scored in standard deviations:
- *Momentum:* the pair's 12-month relative return divided by its volatility.
- *Value:* 5-year reversal, i.e. minus the relative return from 5 years ago to 1 year ago. Long-run losers
  are treated as cheap.
- *Carry:* the long leg's yield advantage, compared with its own last 10 years. Available only where there
  is free history, e.g. the credit spread or the 10Y-2Y slope.
- *Macro:* four FRED indicators (growth, inflation momentum, financial conditions, VIX). Each decision maps
  them with an economic sign. Macro data is lagged one month for its publication delay.

**3. Confidence = information coefficient (IC).** The IC is the correlation between a signal and the next month's
risk-adjusted return. It is estimated walk-forward, pooled across decisions. Signals with IC ≤ 0 get no weight.
A decision's combined score is the IC-weighted average of its signals.

**4. Sizing = risk budgeting.** Expected active return = √12 × IC × score × pair volatility (Grinold).
Each decision gets risk in proportion to IC × score, so stronger and more reliable views get more risk.
Limits: {sz['tracking_error']:.0%} tracking error vs the SAA, at most ±{sz['max_position']:.0%} per position,
±{sz['max_active_block']:.0%} per block and asset, long-only. A position never goes against its own signal.

**5. Discretionary overlay.** Investment-committee adjustments to a decision's score (`config/taa.yaml`),
applied to the live tilts only, never to the backtest. Current entries: {len(m['overlay'])}.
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
    fig.update_xaxes(tickformat="+.0%", range=[-lim * 1.15, lim * 1.15], title="Long first asset / short second")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Positive = overweight the first-named leg and underweight the second by the same amount. "
               f"Positions are capped at ±{lim:.0%}.")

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
    st.caption(f"Each asset stays within ±{sz['max_active_asset']:.0%} of the SAA and never goes below zero. "
               "Credit tilts are small because the SAA holds little credit: you cannot underweight what you do "
               "not own.")

st.divider()
st.subheader("Macro indicators")
mz = t["macro"].dropna(how="all")
last = mz.iloc[-1]
mn = m["macro_names"]
c = st.columns(len(last))
for col, (k, v) in zip(c, last.items()):
    col.metric(mn[k].split(" (")[0], f"{v:+.2f} sd")
    col.caption(mn[k].split(" (", 1)[1].rstrip(")") if " (" in mn[k] else "")
st.caption(f"Latest z-scores vs their own last 10 years ({mz.index[-1]:%b %Y}). Each decision combines them with "
           "an economic sign, e.g. rising growth favours equities over government bonds, while tightening "
           "financial conditions and rising VIX favour duration and gold.")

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
