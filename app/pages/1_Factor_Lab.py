"""Factor Lab: the four macro factors, asset sensitivities, and target vs achieved exposures."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import FACTORS, STRATEGIES, color_map, header, label, pal, style

d = header("Factor Lab", "Four investable macro factors built from market prices (doc §2.3), "
                         "each a monthly excess return of a tradeable portfolio.")
p = d["profile"]
f = d["factors"]
fcm = color_map(FACTORS)

with st.expander("How each factor is built", expanded=False):
    st.markdown("""
| Factor | Construction | Interpretation |
|---|---|---|
| **Growth** | Global equity excess return (ACWI; Ken French developed markets before 2008) | Exposure to economic growth / risk appetite |
| **Duration** | 10Y constant-maturity US Treasury excess return, built from yields | Exposure to falling interest rates |
| **Inflation** | Breakeven (TIPS − nominal Treasuries) + commodities, equal-vol, orthogonalised to growth & duration | Exposure to inflation surprises beyond what equities and bonds already carry |
| **Defensiveness** | Gold, JPY, CHF basket, equal-vol, orthogonalised to growth, duration and the broad USD | Safe-haven protection *beyond* the bond hedge (doc §2.7: bonds stopped being a reliable hedge in 2022) |

Orthogonalisation uses only past data (expanding-window regressions to t−1), so the factors contain no look-ahead.
""")

# Cumulative factor returns
st.subheader("Cumulative factor returns")
cum = (1 + f).cumprod() - 1
fig = go.Figure()
for k in FACTORS:
    fig.add_scatter(x=cum.index, y=cum[k], name=label(k), mode="lines", line=dict(width=2, color=fcm[k]),
                    hovertemplate=label(k) + ": %{y:.0%}<extra></extra>")
style(fig, height=380, yfmt=".0%")
fig.update_layout(hovermode="x unified")
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Factor statistics")
    g = f["growth"]
    bad = g < g.quantile(0.10)
    stats = pd.DataFrame({
        "Excess ret.": f.mean() * 12,
        "Volatility": f.std() * np.sqrt(12),
        "Sharpe": f.mean() / f.std() * np.sqrt(12),
        "Sell-off avg.": f[bad].mean(),
    }).rename(index=label)
    st.dataframe(stats.style.format({"Excess ret.": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                     "Sell-off avg.": "{:+.2%}"}), width="stretch")
    st.caption(f"Sample {f.index[0]:%b %Y} – {f.index[-1]:%b %Y}. Sell-off avg. = average monthly return in the worst 10% of equity months, the crisis test: "
               "a defensive factor should make money when equities fall hardest.")
with c2:
    st.subheader("Factor correlations")
    corr = f.corr().rename(index=label, columns=label)
    dv = pal()["div"]
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, dv[0]], [0.5, dv[1]], [1, dv[2]]], xgap=2, ygap=2,
                               text=corr.round(2).values, texttemplate="%{text}",
                               hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    style(fig, height=300)
    fig.update_yaxes(autorange="reversed", zeroline=False)
    st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("Asset sensitivities to factors (latest estimate)")
b = d["betas"].join(d["assets"]).sort_values("asset_class")
z = b[FACTORS]
scaled = z * np.sqrt(np.diag(d["fcov"].loc[FACTORS, FACTORS].values))  # beta x factor vol = vol from factor
show = st.radio("Show", ["Risk-scaled (beta × factor vol)", "Raw betas"], horizontal=True, key="beta_mode")
mat = scaled if show.startswith("Risk") else z
lim = float(np.nanmax(np.abs(mat.values)))
dv = pal()["div"]
fig = go.Figure(go.Heatmap(
    z=mat.values, x=[label(c) for c in FACTORS], y=b["name"], zmin=-lim, zmax=lim,
    colorscale=[[0, dv[0]], [0.5, dv[1]], [1, dv[2]]], xgap=2, ygap=2,
    text=mat.values, texttemplate="%{text:.2f}" if show == "Raw betas" else "%{text:.1%}",
    hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>"))
style(fig, height=560)
fig.update_yaxes(autorange="reversed", zeroline=False)
st.plotly_chart(fig, width="stretch")
st.caption("EWMA-weighted regressions (10-year window, 3-year half-life). Risk-scaled view shows how much "
           "annual volatility each asset takes from each factor, which makes assets comparable. "
           "R² and specific (non-factor) volatility:")
st.dataframe(b.set_index("name")[["ticker", "asset_class", "r2", "resid_vol"]]
             .rename(columns={"r2": "R²", "resid_vol": "Specific vol"})
             .style.format({"R²": "{:.2f}", "Specific vol": "{:.1%}"}), width="stretch")

st.divider()
st.subheader("Target vs achieved factor exposures")
e = d["cur_expo"].query("profile == @p")
cm = color_map(STRATEGIES)
fig = go.Figure()
fig.add_bar(x=[label(i) for i in e.index], y=e["target"], name="Factor target",
            marker=dict(color="rgba(0,0,0,0)", line=dict(color=pal()["text"], width=2)),
            hovertemplate="%{x} target: %{y:.2f}<extra></extra>")
for s in STRATEGIES:
    fig.add_bar(x=[label(i) for i in e.index], y=e[s], name=s, marker_color=cm[s],
                marker=dict(cornerradius=4), hovertemplate="%{x} · " + s + ": %{y:.2f}<extra></extra>")
style(fig, height=380)
st.plotly_chart(fig, width="stretch")
st.caption("Targets come from a factor risk budget "
           f"({', '.join(f'{label(k)} {v:.0%}' for k, v in d['cfg']['profiles'][p]['factor_risk_budget'].items())}) "
           "scaled to the reference portfolio's systematic risk. The long-only ETF portfolio cannot hit every "
           "target exactly; the gap is the cost of the constraints.")
