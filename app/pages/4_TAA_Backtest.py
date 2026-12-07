"""TAA backtest: walk-forward active return vs the SAA, signal comparison, and how reliable each signal has been."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import SIGNALS, color_map, header, load_taa, pal, style

d = header("TAA Backtest",
           "Walk-forward: each month-end the tilts are sized only with data known at that date and earn the next "
           "month's return. Active return vs the SAA, net of costs. Hypothetical.")
st.info("**Work in progress.** The TAA follows the source framework and has been independently reviewed; the review fixes are applied. A write-up is next. The SAA pages are complete.", icon=":material/construction:")
t = load_taa()
if t is None:
    st.info("Run `python scripts/run_taa.py` to build the TAA outputs.")
    st.stop()
p, m, cfg = d["profile"], t["meta"], t["cfg"]
names, order = t["names"], t["order"]
P = pal()
MAIN = "IC-weighted (walk-forward)"
stats = t["stats"]
bt = stats.query("profile == @p and variant == @MAIN").iloc[0]

c = st.columns(5)
c[0].metric("Active return (net, annual)", f"{bt['Active return (net)']:+.2%}",
            delta=f"gross {bt['Active return (gross)']:+.2%}", delta_color="off", delta_arrow="off")
c[1].metric("Tracking error (realised)", f"{bt['Tracking error (realised)']:.2%}",
            delta=f"ex-ante avg {bt['Tracking error (ex-ante, avg)']:.2%}", delta_color="off", delta_arrow="off")
c[2].metric("Information ratio", f"{bt['Information ratio (net)']:.2f}", delta=f"t-stat {bt['t-stat (net)']:.1f}",
            delta_color="off", delta_arrow="off")
c[3].metric("Hit rate", f"{bt['Hit rate']:.0%}", delta="months beating the SAA", delta_color="off", delta_arrow="off")
c[4].metric("Turnover (one-way, annual)", f"{bt['Turnover (one-way, annual)']:.0%}",
            delta=f"max drawdown {bt['Max active drawdown']:.1%}", delta_color="off", delta_arrow="off")
st.caption(f"SAA for the {d['label']} reference, {bt['Start']} to {bt['End']} ({int(bt['Months'])} months). The SAA is held at "
           f"today's weights, so the test measures the tilts only. Costs: {cfg['backtest']['cost_bps']}bp on every "
           "unit bought or sold. Signals and trades both use the month-end close.")

# ---------------------------------------------------------------- cumulative active return
st.subheader("Cumulative active return vs the SAA")
r = t["rets"].query("profile == @p and variant == @MAIN").set_index("date")
fig = go.Figure()
cm = color_map(["net", "gross"])
for col, label in [("gross", "Before costs"), ("net", "After costs")]:
    cum = (1 + r[col]).cumprod() - 1
    fig.add_scatter(x=cum.index, y=cum, mode="lines", name=label, line=dict(width=2, color=cm[col]),
                    hovertemplate=label + "<br>%{x|%b %Y}: %{y:+.1%}<extra></extra>")
style(fig, height=360, yfmt="+.0%")
fig.update_layout(hovermode="x unified")
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- signal comparison
st.divider()
st.subheader("Do the signals diversify each other?")
VARIANTS = [f"{s.title()} only" for s in SIGNALS] + ["Value, price reversal (old)", "Equal-weight blend",
                                                    "Full mean-variance sizing", MAIN]
OLD = "Value, price reversal (old)"
vcm = color_map([v for v in VARIANTS if v != OLD])
vcm[OLD] = P["muted"]
left, right = st.columns([1, 1], gap="large")
with left:
    fig = go.Figure()
    rb = t["rets"].query("profile == @p")
    for v in VARIANTS:
        g = rb[rb["variant"] == v].set_index("date")["net"]
        if g.empty:
            continue
        cum = (1 + g).cumprod() - 1
        main = v == MAIN
        fig.add_scatter(x=cum.index, y=cum, mode="lines", name=v,
                        line=dict(width=3 if main else 1.5, color=vcm[v], dash="dot" if v == OLD else None),
                        opacity=1 if main else 0.85,
                        hovertemplate=v + "<br>%{x|%b %Y}: %{y:+.1%}<extra></extra>")
    style(fig, height=400, yfmt="+.0%")
    st.plotly_chart(fig, width="stretch")
with right:
    sv = stats.query("profile == @p").set_index("variant").reindex(VARIANTS)
    tcol = "t-stat of difference vs main"
    tbl = sv[["Active return (net)", "Information ratio (net)", "Hit rate"]
             + ([tcol] if tcol in sv else [])].rename_axis(None)
    tbl.columns = ["Active return", "IR", "Hit rate"] + (["t vs main"] if tcol in sv else [])
    st.dataframe(tbl.style.format({"Active return": "{:+.2%}", "IR": "{:.2f}", "Hit rate": "{:.0%}",
                                   "t vs main": "{:+.1f}"}, na_rep="–"), width="stretch")
    rw = t["rets"].query("profile == @p").pivot(index="date", columns="variant", values="net")
    sig_only = [f"{s.title()} only" for s in SIGNALS]
    cc = rw[sig_only].corr().values
    avg_corr = cc[np.triu_indices_from(cc, 1)].mean()
    st.caption(
        f"Single-signal and equal-weight variants use a fixed IC of {cfg['ic']['fixed_ic']}, so every signal "
        f"trades. Average correlation between the single-signal active returns: **{avg_corr:.2f}**. "
        "*Full mean-variance sizing* uses the same signals but also lets correlations set the positions. "
        "*Value* is valuation-based (the SAA's building blocks vs their own 10-year norm); the old 5-year price "
        "reversal is shown for comparison. *t vs main* is the t-stat of the monthly return difference from the "
        "IC-weighted backtest: below about 2 in size, the two cannot be told apart. Over 27 years the standard "
        "error of an IR is about 0.19, so gaps of 0.05–0.10 between the blends are noise.")

# ---------------------------------------------------------------- confidence (IC)
st.divider()
st.subheader("How reliable is each signal? Information coefficient")
c1, c2 = st.columns(2, gap="large")
scm = color_map(SIGNALS)
with c1:
    ich = t["ic_hist"].dropna(how="all")
    fig = go.Figure()
    for s in SIGNALS:
        fig.add_scatter(x=ich.index, y=ich[s], mode="lines", name=s.title(), line=dict(width=2, color=scm[s]),
                        hovertemplate=s.title() + "<br>%{x|%b %Y}: IC %{y:.3f}<extra></extra>")
    fig.add_hline(y=0, line_color=P["muted"], line_width=1)
    style(fig, height=360, yfmt=".2f")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    st.caption("Walk-forward IC used at each date, estimated only from earlier months and pooled across decisions. "
               "Below zero means the signal gets no weight. As a rule of thumb, an IC of about 0.05 is useful for "
               "asset allocation.")
with c2:
    it = t["ic_table"]
    cols = order + ["All decisions"]
    rows = SIGNALS + [r for r in it["signal"].unique() if r not in SIGNALS]
    piv = it.pivot(index="signal", columns="decision", values="ic").reindex(index=rows, columns=cols)
    n = it.pivot(index="signal", columns="decision", values="n").reindex(index=rows, columns=cols)
    xl = [names.get(k, k) for k in cols]
    text = [[("" if pd.isna(v) else f"{v:+.2f}") for v in row] for row in piv.values]
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=xl, y=[r[0].upper() + r[1:] for r in rows], zmin=-0.15, zmax=0.15, text=text,
        texttemplate="%{text}", customdata=n.values, xgap=2, ygap=2,
        colorscale=[[0, P["div"][0]], [0.5, P["div"][1]], [1, P["div"][2]]],
        colorbar=dict(thickness=10, len=0.8, tickfont=dict(color=P["muted"])),
        textfont=dict(color=P["text"], size=11),
        hovertemplate="%{y} · %{x}<br>IC %{z:+.3f} (%{customdata} months)<extra></extra>"))
    style(fig, height=360)
    fig.update_xaxes(tickangle=-40, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Full-sample IC by signal and decision. This is descriptive and uses hindsight; the backtest uses "
               "the walk-forward pooled IC on the left. Blank = no data.")

# ---------------------------------------------------------------- attribution and positions
st.divider()
c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Where the active return came from")
    ctb = t["contrib"].query("profile == @p").set_index("decision").reindex(order)
    fig = go.Figure()
    fig.add_bar(y=[names[k] for k in order], x=ctb["ann"], orientation="h", marker=dict(cornerradius=4),
                marker_color=[P["div"][2] if v > 0 else P["div"][0] for v in ctb["ann"]],
                hovertemplate="%{y}<br>%{x:+.2%} a year (gross)<extra></extra>")
    fig.add_vline(x=0, line_color=P["muted"], line_width=1)
    style(fig, height=360)
    fig.update_xaxes(tickformat="+.2%")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Average annual active return from each decision, before costs.")
with c2:
    st.subheader("Positions over time")
    pos = t["pos"].query("profile == @p").pivot(index="decision", columns="date", values="position").reindex(order)
    fig = go.Figure(go.Heatmap(
        z=pos.values, x=pos.columns, y=[names[k] for k in order], zmin=-0.05, zmax=0.05,
        colorscale=[[0, P["div"][0]], [0.5, P["div"][1]], [1, P["div"][2]]],
        colorbar=dict(thickness=10, len=0.8, tickformat="+.0%", tickfont=dict(color=P["muted"])),
        hovertemplate="%{y}<br>%{x|%b %Y}: %{z:+.1%}<extra></extra>"))
    style(fig, height=360)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Blue = overweight the first leg, red = overweight the second. Decisions start when both legs have data "
               "(e.g. TIPS 2004, high yield 2007).")

st.subheader("Risk used vs budget")
tt = t["te"].query("profile == @p").set_index("date")
te = tt["te"]
fig = go.Figure()
fig.add_scatter(x=te.index, y=te, mode="lines", name="TAA vs SAA", line=dict(width=2, color=cm["net"]),
                hovertemplate="%{x|%b %Y}: %{y:.2%}<extra></extra>")
if "te_total" in tt:
    fig.add_scatter(x=tt.index, y=tt["te_total"], mode="lines", name="Total (SAA + TAA) vs reference",
                    line=dict(width=2, color=P["muted"]), hovertemplate="%{x|%b %Y}: %{y:.2%}<extra></extra>")
    fig.add_hline(y=m["total_active_risk_limit"], line_dash="dot", line_color=P["muted"],
                  annotation_text=f"Total limit {m['total_active_risk_limit']:.0%}",
                  annotation_font_color=P["muted"])
fig.add_hline(y=m["te_budget"], line_dash="dot", line_color=P["muted"],
              annotation_text=f"TAA budget {m['te_budget']:.0%}", annotation_font_color=P["muted"])
style(fig, height=260, yfmt=".1%")
fig.update_yaxes(rangemode="tozero")
st.plotly_chart(fig, width="stretch")
st.caption(f"Tracking error rises with signal strength and confidence. It averaged {te.mean():.1%} (peak "
           f"{te.max():.1%}): the {m['te_budget']:.0%} budget is a ceiling. The ±5pp limits bind first on the "
           "low-volatility pairs, and the 40% cap per decision limits the most volatile ones." + (
               f" The total limit binds in {(tt['scale'] < 1 - 1e-9).mean():.0%} of months, when the tilts point the "
               "same way as the SAA's own active bets; the tilts are then scaled down." if "scale" in tt else ""))

# ---------------------------------------------------------------- robustness (review C: reported, none adopted)
if t.get("costs") is not None:
    st.divider()
    st.subheader("Robustness checks")
    st.caption("Fixed in the decision log before they were run, and reported only: none of them changes the model.")
    r1, r2 = st.columns(2, gap="large")
    with r1:
        ct = t["costs"]
        be = ct[ct["note"] == "breakeven"]["cost_bps"].iloc[0]
        ct = ct[ct["note"] != "breakeven"].set_index("cost_bps")[["active_net", "information_ratio"]]
        ct.index = [f"{c:.0f}bp" for c in ct.index]
        ct.columns = ["Active return (net)", "IR"]
        st.markdown("**Trading costs**")
        st.dataframe(ct.style.format({"Active return (net)": "{:+.2%}", "IR": "{:.2f}"}), width="stretch")
        st.caption(f"Cost per unit bought or sold. Breakeven: about **{be:.0f}bp**. 10bp suits Treasuries and "
                   "large-cap equity ETFs; high yield, EM and commodity ETFs at sovereign-fund size cost more.")
    with r2:
        sp = t["subperiods"].set_index("period")[["active_net", "tracking_error", "information_ratio", "hit_rate"]]
        sp.columns = ["Active return (net)", "Tracking error", "IR", "Hit rate"]
        st.markdown("**Sub-periods**")
        st.dataframe(sp.rename_axis(None).style.format({"Active return (net)": "{:+.2%}", "Tracking error": "{:.2%}",
                                                        "IR": "{:.2f}", "Hit rate": "{:.0%}"}), width="stretch")
        st.caption("Most of the return came in 2000–08 and since 2020; 2009–19 added almost nothing.")
    r1, r2 = st.columns(2, gap="large")
    with r1:
        stt = t["static_timing"].set_index("decision").reindex(order)
        st.markdown("**Static tilt or timing?**")
        fig = go.Figure()
        tcm = color_map(["Static tilt", "Timing"])
        for col, lab in [("static", "Static tilt"), ("timing", "Timing")]:
            fig.add_bar(y=[names[k] for k in order], x=stt[col], name=lab, orientation="h",
                        marker=dict(cornerradius=4, color=tcm[lab], line=dict(width=2, color=P["surface"])),
                        hovertemplate="%{y}<br>" + lab + ": %{x:+.2%} a year<extra></extra>")
        fig.add_vline(x=0, line_color=P["muted"], line_width=1)
        style(fig, height=340)
        fig.update_layout(barmode="relative")
        fig.update_xaxes(tickformat="+.2%")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Annual gross active return per decision = average position × average return (static) + "
                   f"timing. Static total {stt['static'].sum():+.2%}, timing {stt['timing'].sum():+.2%}: the "
                   "return comes from changing positions, not from a permanent tilt.")
    with r2:
        dc = t["ic_decay"]
        piv = dc.pivot(index="signal", columns="horizon_months", values="ic").reindex(SIGNALS)
        tv = dc.pivot(index="signal", columns="horizon_months", values="t_stat").reindex(SIGNALS)
        st.markdown("**Information coefficient by horizon**")
        text = [[f"{v:+.2f}<br>t {tt:.1f}" for v, tt in zip(r, rt)] for r, rt in zip(piv.values, tv.values)]
        fig = go.Figure(go.Heatmap(
            z=piv.values, x=[f"{h}m" for h in piv.columns], y=[s.title() for s in piv.index], zmin=-0.15,
            zmax=0.15, text=text, texttemplate="%{text}", xgap=2, ygap=2,
            colorscale=[[0, P["div"][0]], [0.5, P["div"][1]], [1, P["div"][2]]],
            colorbar=dict(thickness=10, len=0.8, tickfont=dict(color=P["muted"])),
            textfont=dict(color=P["text"], size=11),
            hovertemplate="%{y}, %{x} ahead<br>IC %{z:+.3f}<extra></extra>"))
        style(fig, height=340)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Full-sample pooled IC with the return measured over the next 1–12 months; t-stats clustered "
                   "by month (Newey-West). Momentum holds up, carry and value strengthen at longer horizons, "
                   "sentiment fades within a quarter. The model sizes on the 1-month IC because it trades monthly.")
    sens = stats.query("profile == @p and variant.str.endswith('(sensitivity)')", engine="python")
    if not sens.empty:
        tb = sens.set_index("variant")[["Active return (net)", "Information ratio (net)",
                                        "t-stat of difference vs main"]]
        tb.index = [i.replace(" (sensitivity)", "") for i in tb.index]
        tb.columns = ["Active return (net)", "IR", "t vs main"]
        st.markdown("**Design sensitivities**")
        st.dataframe(tb.style.format({"Active return (net)": "{:+.2%}", "IR": "{:.2f}", "t vs main": "{:+.1f}"}),
                     width="stretch")
        b = m.get("te_bias", {})
        st.caption(f"Main backtest: IR {bt['Information ratio (net)']:.2f}. None of the differences is "
                   "distinguishable from noise. Dropping TIPS looks better only because it was chosen after seeing "
                   "TIPS's negative ICs. " + (f"Risk model check: realised tracking error {b['realised_te']:.2%} vs "
                   f"ex-ante {b['ex_ante_te_rms']:.2%}; bias statistic {b['bias_statistic']:.2f} (1 = accurate), "
                   "so the 60-month covariance understates risk by about "
                   f"{b['bias_statistic'] - 1:.0%}, mostly in crises." if b else ""))

with st.expander("Full statistics table"):
    tb = stats.set_index(["profile", "variant"]).drop(columns=["Start", "End"])
    pct = [c for c in tb.columns if c not in ("Months", "Information ratio (net)", "t-stat (net)",
                                              "Solver fallbacks (months)", "t-stat of difference vs main")]
    st.dataframe(tb.style.format({**{c: "{:.2%}" for c in pct}, "Information ratio (net)": "{:.2f}",
                                  "t-stat (net)": "{:.2f}", "Months": "{:.0f}", "Solver fallbacks (months)": "{:.0f}",
                                  "t-stat of difference vs main": "{:+.2f}"}, na_rep="–"), width="stretch")
