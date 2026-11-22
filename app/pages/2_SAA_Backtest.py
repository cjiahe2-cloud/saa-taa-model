"""SAA Backtest: walk-forward comparison of Reference, Factor SAA and Mean-Variance."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ASSET_CLASSES, STRATEGIES, color_map, header, pal, style

d = header("SAA Backtest", "Walk-forward: each December the model is re-estimated with data available at the time "
                           "and new strategic weights are set. Monthly rebalancing, 10 bps costs.")
p = d["profile"]
r = d["bt"][p][STRATEGIES]
cm = color_map(STRATEGIES)

st.subheader("Growth of $100")
wealth = 100 * (1 + r).cumprod()
fig = go.Figure()
for s in STRATEGIES:
    fig.add_scatter(x=wealth.index, y=wealth[s], name=s, mode="lines", line=dict(width=2, color=cm[s]),
                    hovertemplate=s + ": $%{y:.0f}<extra></extra>")
style(fig, height=400)
fig.update_layout(hovermode="x unified")
st.plotly_chart(fig, width="stretch")

st.subheader("Drawdown")
dd = wealth / wealth.cummax() - 1
fig = go.Figure()
for s in STRATEGIES:
    fig.add_scatter(x=dd.index, y=dd[s], name=s, mode="lines", line=dict(width=2, color=cm[s]),
                    hovertemplate=s + ": %{y:.1%}<extra></extra>")
style(fig, height=280, yfmt=".0%")
fig.update_layout(hovermode="x unified")
st.plotly_chart(fig, width="stretch")

st.subheader("Performance metrics")
m = d["metrics"].query("profile == @p").set_index("strategy").drop(columns="profile").loc[STRATEGIES]
pct = ["Ann. return", "Volatility", "Max drawdown", "Worst month", "Avg. annual turnover", "Tracking error"]
mt = m.T.astype(float)
shown = mt.apply(lambda row: row.map(lambda v: "—" if pd.isna(v) else (f"{v:.1%}" if row.name in pct else f"{v:.2f}")),
                 axis=1)
st.dataframe(shown,
             width="stretch")
st.caption("Information ratio and tracking error are measured against the reference portfolio. "
           "Omega uses a 0% excess-return threshold. Sortino uses downside deviation of excess returns.")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Crisis periods")
    cr = d["crises"].query("profile == @p")[STRATEGIES]
    fig = go.Figure()
    for s in STRATEGIES:
        fig.add_bar(y=cr.index, x=cr[s], name=s, orientation="h", marker_color=cm[s],
                    marker=dict(cornerradius=4), hovertemplate="%{y}<br>" + s + ": %{x:.1%}<extra></extra>")
    style(fig, height=420)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Cumulative return over each stress window. Crises before the backtest start are omitted.")
with c2:
    st.subheader("Strategic weights over time")
    strat = st.selectbox("Strategy", STRATEGIES, index=1)
    w = d["bt_weights"].query("profile == @p and strategy == @strat")
    w = w.join(d["assets"]["asset_class"], on="asset")
    wc = w.groupby(["date", "asset_class"])["weight"].sum().unstack().reindex(columns=ASSET_CLASSES).fillna(0)
    acm = color_map(ASSET_CLASSES)
    fig = go.Figure()
    for c in ASSET_CLASSES:
        fig.add_bar(x=wc.index.strftime("%Y-%m"), y=wc[c], name=c, marker_color=acm[c],
                    marker=dict(line=dict(width=1, color=pal()["surface"])),
                    hovertemplate="%{x}<br>" + c + ": %{y:.0%}<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.15, legend_traceorder="normal")
    fig.update_xaxes(type="category", nticks=8)
    style(fig, height=380, yfmt=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption("Weights set at each annual review, grouped by asset class.")

with st.expander("Data coverage: ETF vs proxy history"):
    src = d["source"].loc[r.index[0]:]
    cov = pd.DataFrame({
        "ETF data from": {a: (src.index[src[a] == "etf"].min()) for a in src.columns},
        "Proxy months in backtest": {a: int((src[a] == "proxy").sum()) for a in src.columns},
    }).join(d["assets"][["name", "ticker"]])
    cov["ETF data from"] = cov["ETF data from"].dt.strftime("%Y-%m")
    st.dataframe(cov.set_index("name")[["ticker", "ETF data from", "Proxy months in backtest"]],
                 width="stretch")
    st.caption("Before ETF inception, returns come from documented proxies (Ken French regional equity returns, "
               "synthetic Treasuries from yields, gold futures, S&P GSCI + T-bills, older REIT ETF). "
               "Assets without a credible proxy enter the model once they have 3 years of ETF history.")
