"""Overview: hypothetical model output for the selected risk profile."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ASSET_CLASSES, FACTORS, STRATEGIES, color_map, header, label, pal, style

d = header("Factor-Based Multi-Asset Allocation",
           "Strategic allocation built in factor space (growth, duration, inflation, defensiveness), "
           "compared with a 60/40-style reference and classic mean-variance. Model output is hypothetical.")
p = d["profile"]
m = d["metrics"].query("profile == @p").set_index("strategy")
cm = color_map(STRATEGIES)

# KPI row: Factor SAA vs Reference
st.subheader("Backtest summary — Factor SAA vs Reference")
cols = st.columns(5)
kpis = [("Ann. return", "{:.1%}"), ("Volatility", "{:.1%}"), ("Sharpe", "{:.2f}"),
        ("Max drawdown", "{:.1%}"), ("Worst month", "{:.1%}")]
for c, (k, fmt) in zip(cols, kpis):
    fs, ref = m.loc["Factor SAA", k], m.loc["Reference", k]
    delta = fs - ref
    c.metric(k, fmt.format(fs), delta=(f"{delta:+.2f}" if k == "Sharpe" else f"{delta:+.1%}") + " vs ref",
             delta_color="off")
st.caption("Walk-forward backtest, after 10 bps transaction costs, annual SAA review, monthly rebalancing. "
           "See *SAA Backtest* for all strategies and crisis periods.")

st.divider()
left, right = st.columns([3, 2], gap="large")

# Current hypothetical allocation
with left:
    st.subheader("Model output: current strategic weights")
    w = d["cur_w"][p].copy()
    w = w.join(d["assets"])
    w = w[(w[STRATEGIES] > 0.001).any(axis=1)]
    w["cls_order"] = w["asset_class"].map({c: i for i, c in enumerate(ASSET_CLASSES)})
    w = w.sort_values(["cls_order", "name"], ascending=[False, False])
    fig = go.Figure()
    for s in STRATEGIES:
        fig.add_bar(y=w["name"], x=w[s], name=s, orientation="h", marker_color=cm[s],
                    marker=dict(cornerradius=4, line=dict(width=0)),
                    customdata=w[["asset_class", "ticker"]],
                    hovertemplate="<b>%{y}</b> (%{customdata[1]})<br>%{customdata[0]}<br>"
                                  + s + ": %{x:.1%}<extra></extra>")
    style(fig, height=560, yfmt=None)
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Table view"):
        st.dataframe(w.set_index("name")[["ticker", "asset_class", *STRATEGIES]]
                     .sort_values("asset_class").style.format({s: "{:.1%}" for s in STRATEGIES}),
                     width="stretch")

# Where the risk comes from
with right:
    st.subheader("Where the risk comes from")
    rc = d["cur_rc"][p]
    parts = FACTORS + ["specific"]
    fcm = color_map(FACTORS)
    fcm["specific"] = pal()["neutral"]
    fig = go.Figure()
    for f in parts:
        fig.add_bar(x=STRATEGIES, y=rc.loc[f, STRATEGIES], name=label(f), marker_color=fcm[f],
                    marker=dict(line=dict(width=2, color=pal()["surface"])),
                    hovertemplate="%{x}<br>" + label(f) + ": %{y:.0%} of risk<extra></extra>")
    fig.update_layout(barmode="relative")
    style(fig, height=420, yfmt=".0%")
    st.plotly_chart(fig, width="stretch")
    vols = rc.loc["vol", STRATEGIES]
    st.caption("Share of ex-ante variance by factor (Euler decomposition). Ex-ante volatility: "
               + " · ".join(f"{s} {v:.1%}" for s, v in vols.items())
               + ". Negative shares mean that exposure offsets other risks.")
    st.markdown(
        "**How to read this.** The reference portfolio's risk is mostly one bet: *growth* (equities). "
        "The factor SAA keeps similar total risk but targets a budget across all four factors — "
        "the diversification idea of the source framework (doc §2.3): think in factors, not asset labels."
    )
