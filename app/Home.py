"""Strategic Asset Allocation: reference portfolio vs diversified SAA for the selected risk profile."""
import plotly.graph_objects as go
import streamlit as st

from common import PORTFOLIOS, color_map, header, pal, style

d = header("Strategic Asset Allocation",
           "Reference portfolio (equities + government bonds) → expanded universe → capital market assumptions → "
           "two-stage hierarchical optimisation. Model output is hypothetical.")
p = d["profile"]
st_ = d["stats"].query("profile == @p")
bn, order = d["block_names"], d["blocks_order"]
pcm = color_map(PORTFOLIOS)
bcm = color_map(order)

# ---------------------------------------------------------------- KPI row
cols = st.columns(4)
kpis = [("Expected return", "{:.2f}%", "pp"), ("Volatility", "{:.2f}%", "pp"),
        ("Sharpe", "{:.2f}", ""), ("Diversifier share of risk", "{:.0f}%", "pp")]
for c, (k, fmt, unit) in zip(cols, kpis):
    saa, ref = st_.loc[k, "SAA"], st_.loc[k, "Reference"]
    delta = f"{saa - ref:+.2f}{unit} vs reference" if unit else f"{saa - ref:+.2f} vs reference"
    c.metric(f"SAA {k.lower()}" if k != "Sharpe" else "SAA Sharpe ratio", fmt.format(saa), delta=delta,
             delta_color="off")
st.caption("Expected returns from blended capital market assumptions (see *CMAs*). "
           "The SAA is built at the same volatility as the reference portfolio.")

with st.expander("How the SAA is built (four steps)", expanded=False):
    st.markdown("""
1. **Reference portfolio.** Only equities and government bonds, matched to the investor's risk tolerance.
   Its volatility becomes the risk target.
2. **Expanded universe.** Assets grouped into building blocks that move together (see *Building Blocks*):
   equities, government bonds, credit, gold, commodities, cash.
3. **Capital market assumptions.** Long-term expected returns blending equilibrium (implied by market weights)
   with conditional (current valuations).
4. **Two-stage hierarchical optimisation.**
   *Stage 1:* inside each block, market-cap splits.
   *Stage 2:* gold and commodities are *diversifying alternatives*, sized by the largest weight that keeps them
   within a risk budget. Equities, government bonds, credit and cash are set by mean-variance at the reference
   portfolio's volatility, within limits that keep the SAA anchored to the reference.
""")

st.divider()
left, right = st.columns(2, gap="large")

with left:
    st.subheader("Block weights")
    bw = d["bw"][p].reindex(order)
    fig = go.Figure()
    for s in PORTFOLIOS:
        fig.add_bar(y=[bn[b] for b in order], x=bw[s], name=s, orientation="h", marker_color=pcm[s],
                    marker=dict(cornerradius=4),
                    hovertemplate="%{y}<br>" + s + ": %{x:.1%}<extra></extra>")
    style(fig, height=360)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Where the risk comes from")
    rs = d["rs"].query("profile == @p").reindex(order)
    fig = go.Figure()
    for b in order:
        if rs.loc[b, PORTFOLIOS].abs().max() < 1e-4:
            continue
        fig.add_bar(x=PORTFOLIOS, y=rs.loc[b, PORTFOLIOS], name=bn[b], marker_color=bcm[b],
                    marker=dict(line=dict(width=2, color=pal()["surface"])),
                    hovertemplate="%{x}<br>" + bn[b] + ": %{y:.0%} of risk<extra></extra>")
    fig.update_layout(barmode="relative")
    style(fig, height=360, yfmt=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption("Share of total portfolio variance from each block. The reference portfolio's risk is almost all "
               "equity risk; the SAA spreads part of it to gold and commodities at the same total volatility.")

st.divider()
st.subheader("Asset weights")
w = d["w"][p].join(d["assets"])
w["order"] = w["block"].map({b: i for i, b in enumerate(order)})
w = w.sort_values(["order", "SAA"], ascending=[True, False])
fig = go.Figure()
for s in PORTFOLIOS:
    fig.add_bar(x=w["name"], y=w[s], name=s, marker_color=pcm[s], marker=dict(cornerradius=4),
                customdata=w[["ticker", "block_name"]],
                hovertemplate="<b>%{x}</b> (%{customdata[0]})<br>%{customdata[1]}<br>"
                              + s + ": %{y:.1%}<extra></extra>")
style(fig, height=380, yfmt=".0%")
fig.update_xaxes(tickangle=-35)
st.plotly_chart(fig, width="stretch")
with st.expander("Table view"):
    st.dataframe(w.set_index("name")[["ticker", "block_name", *PORTFOLIOS]]
                 .rename(columns={"block_name": "Block"})
                 .style.format({s: "{:.1%}" for s in PORTFOLIOS}), width="stretch")

st.divider()
c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Diversifying alternatives")
    dv = d["div"].query("profile == @p").drop(columns="profile")
    dv.index = [bn[b] for b in dv.index]
    st.dataframe(dv.rename(columns={"weight": "Weight", "max_weight": "Weight cap", "risk_share": "Share of risk",
                                    "risk_budget": "Risk budget"}).style.format("{:.1%}"), width="stretch")
    total = d["cfg"]["stage2"]["diversifiers"]["total_risk_budget"]
    st.caption(f"Sized by *maximise inclusion within a risk budget* (doc §2.6): the largest weight such that each "
               f"one's share of total risk stays within its budget (combined at most {total:.0%}) and its weight "
               "within its cap. No return forecast is used for sizing.")
with c2:
    st.subheader("Constraints that bind")
    meta_p = d["meta"]["binding"][p]
    for b in meta_p["binding"]:
        st.markdown(f"- {b}")
    lim = meta_p["limits"]
    st.caption("Block limits for this profile: " + " · ".join(
        f"{bn[b]} {lo:.0%}–{hi:.0%}" for b, (lo, hi) in lim.items()) +
        ". Equities and government bonds may move ±15pp from the reference.")
