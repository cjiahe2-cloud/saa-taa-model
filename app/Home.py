"""Strategic Asset Allocation: the 65/35 reference portfolio vs the diversified SAA."""
import numpy as np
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
    c.metric(f"SAA {k.lower()}" if k != "Sharpe" else "SAA Sharpe ratio", fmt.format(saa),
             delta=f"Reference: {fmt.format(ref)}" + ("¹" if k == "Expected return" else ""),
             delta_color="off", delta_arrow="off")
gap_bp = (st_.loc["Expected return", "Reference"] - st_.loc["Expected return", "SAA"]) * 100
st.caption(f"¹ {gap_bp:.0f}bp lower by design: to make room for gold, commodities and credit within its risk "
           f"limits, the SAA holds less equity ({d['bw'][p].loc['equities', 'SAA']:.0%} vs "
           f"{d['bw'][p].loc['equities', 'Reference']:.0%}), and gold is held for diversification, not return. In "
           "exchange it is less volatile and loses less in crises.  \n"
           "Expected returns from blended capital market assumptions (see *CMAs*). The SAA's risk is anchored to the "
           "reference portfolio: volatility and equity beta no higher, tracking error at most 2%.")

with st.expander("How the SAA is built (four steps)", expanded=False):
    st.markdown("""
1. **Reference portfolio.** Only equities and government bonds (65/35), stating the fund's risk appetite.
   The SAA must stay close to it: volatility and equity beta no higher, tracking error at most 2%.
2. **Expanded universe.** Assets grouped into building blocks that move together (see *Building Blocks*):
   equities, government bonds, credit, gold, commodities, cash.
3. **Capital market assumptions.** Long-term expected returns blending equilibrium (implied by market weights)
   with conditional (current valuations).
4. **Two-stage hierarchical optimisation.**
   *Stage 1:* inside each block, market-cap splits.
   *Stage 2:* gold and commodities are *diversifying alternatives*, sized by risk, not return forecasts: each has
   a risk budget and a weight cap, and the 2% tracking-error budget also limits them. Equities, government bonds, credit and cash are set by mean-variance utility at the
   reference's own implied risk aversion, within the limits above.
""")

with st.expander("Why no private markets?", expanded=False):
    st.markdown("""
Large funds diversify mainly through **private markets** (private equity, real estate, infrastructure). They are
excluded here for the two reasons below, so gold and commodities stand in as the diversifiers.

- **No reliable free data.** Private-market returns are appraisal-based and smoothed, so their volatility and
  correlations look artificially low, and an optimiser would over-allocate to them.
- **They need a different framework:** illiquidity, commitment pacing and a liquidity budget.

**How I would add them:** de-smooth the returns, then treat each private asset as its public equivalent plus an
illiquidity premium (e.g. private equity ≈ levered equities). This is how reference-portfolio funds such as CPP
Investments fund private investments from the reference.
""")

st.divider()
st.subheader("Efficient frontier")
fr, stats_all = d["frontier"], d["stats"]
FRONTIERS = ["Equities + government bonds", "Expanded universe"]
fcm = {"Equities + government bonds": pcm["Reference"], "Expanded universe": pcm["SAA"]}
fig = go.Figure()
MIX = [("equities", "Equities"), ("govt_bonds", "Govt bonds"), ("credit", "Credit"), ("gold", "Gold"),
       ("commodities", "Commodities")]
for name in FRONTIERS:
    g = fr[fr["frontier"] == name]
    mix = g[[c for c, _ in MIX]].fillna(0.0)
    hover_mix = ["<br>".join(f"{lab} {r[c]:.0%}" for c, lab in MIX if r[c] > 0.005) for _, r in mix.iterrows()]
    fig.add_scatter(x=g["vol"], y=g["expected_return"], mode="lines", name=name,
                    line=dict(width=2, color=fcm[name]), customdata=hover_mix,
                    hovertemplate=name + "<br>Volatility %{x:.2f}%<br>Expected return %{y:.2f}%<br><br>"
                                         "%{customdata}<extra></extra>")
bp = d["block_pts"].drop(index="cash", errors="ignore")
fig.add_scatter(x=bp["vol"], y=bp["expected_return"], mode="markers+text", name="Asset blocks",
                text=[bn[b] for b in bp.index],
                textposition=["middle left" if v > 14 else "middle right" for v in bp["vol"]],
                textfont=dict(color=pal()["muted"], size=11),
                marker=dict(size=9, color=pal()["neutral"], line=dict(width=2, color=pal()["surface"])),
                hovertemplate="%{text}<br>Volatility %{x:.2f}%<br>Expected return %{y:.2f}%<extra></extra>")
for prof in d["cfg"]["profiles"]:
    sp = stats_all.query("profile == @prof")
    sel = prof == p
    bw_ = d["bw"][prof].astype(float)
    for s_ in PORTFOLIOS:
        mix_ = "<br>".join(f"{lab} {bw_.loc[c, s_]:.0%}" for c, lab in MIX
                           if c in bw_.index and bw_.loc[c, s_] > 0.005)
        fig.add_scatter(x=[sp.loc["Volatility", s_]], y=[sp.loc["Expected return", s_]], mode="markers",
                        name=s_, legendgroup=s_, showlegend=sel, customdata=[mix_],
                        marker=dict(size=13 if sel else 8, color=pcm[s_], opacity=1 if sel else 0.35,
                                    symbol="circle" if s_ == "Reference" else "diamond",
                                    line=dict(width=2, color=pal()["surface"])),
                        hovertemplate=(s_ if s_ == "SAA" else f"{s_} ({d['label']})") + "<br>Volatility %{x:.2f}%<br>"
                                      "Expected return %{y:.2f}%<br><br>%{customdata}<extra></extra>")
sp = stats_all.query("profile == @p")
fig.add_annotation(x=sp.loc["Volatility", "SAA"], y=sp.loc["Expected return", "SAA"],
                   text="SAA", showarrow=True, arrowhead=0, ax=-60, ay=-30,
                   font=dict(color=pal()["text"], size=12), arrowcolor=pal()["muted"])
fig.add_annotation(x=sp.loc["Volatility", "Reference"], y=sp.loc["Expected return", "Reference"],
                   text=f"Reference ({d['label']})", showarrow=True, arrowhead=0, ax=50, ay=35,
                   font=dict(color=pal()["text"], size=12), arrowcolor=pal()["muted"])
v = sp.loc["Volatility", "SAA"]
ex = fr[fr["frontier"] == "Expanded universe"]
top = ex.iloc[(ex["vol"] - v).abs().argmin()].fillna(0.0)      # frontier portfolio at the SAA's risk level
fig.add_annotation(x=top["vol"], y=top["expected_return"],
                   text=f"{top['credit']:.0%} credit, {top['govt_bonds']:.0%} bonds, {top['gold']:.0%} gold",
                   showarrow=True, arrowhead=0, ax=-30, ay=-75,
                   font=dict(color=pal()["muted"], size=11), arrowcolor=pal()["muted"])
style(fig, height=480)
fig.update_xaxes(title="Volatility (annual)", ticksuffix="%", range=[0, 18.5])
fig.update_yaxes(title="Expected return (annual)", ticksuffix="%")
st.plotly_chart(fig, width="stretch")

gap = (float(np.interp(v, ex["vol"], ex["expected_return"])) - sp.loc["Expected return", "SAA"]) * 100
lo = fr.groupby("frontier")["vol"].min()
st.caption(
    f"Best return for each level of risk if the forecasts were exactly right (long-only, cash ≤ 5%). At the SAA's "
    f"risk, the expanded universe needs {top['credit']:.0%} credit and {top['govt_bonds']:.0%} government bonds. "
    f"The SAA sits **{gap:.0f} bp** below it by design: its guardrails trade a little return for smaller crisis "
    f"losses. Hover over a line to see its mix. Adding asset classes also lowers minimum risk "
    f"({lo['Expanded universe']:.1f}% vs {lo['Equities + government bonds']:.1f}% volatility).")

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
               "equity risk; the SAA spreads part of it to credit, gold and commodities, at slightly lower "
               "total volatility.")

st.divider()
st.subheader("Risk by macro factor")
FACTORS = {"growth": "Growth", "duration": "Duration", "inflation": "Inflation",
           "defensiveness": "Defensiveness", "specific": "Asset-specific"}
fk = d["frisk"][p].reindex(list(FACTORS))
fcm_ = color_map(list(FACTORS))
fig = go.Figure()
for f, label in FACTORS.items():
    fig.add_bar(y=PORTFOLIOS, x=fk.loc[f, PORTFOLIOS], name=label, orientation="h", marker_color=fcm_[f],
                marker=dict(line=dict(width=2, color=pal()["surface"])),
                hovertemplate="%{y}<br>" + label + ": %{x:.0%} of risk<extra></extra>")
fig.update_layout(barmode="relative")
style(fig, height=240)
fig.update_xaxes(tickformat=".0%")
fig.update_yaxes(autorange="reversed")
st.plotly_chart(fig, width="stretch")
g_ref, g_saa = fk.loc["growth", "Reference"], fk.loc["growth", "SAA"]
st.caption(
    f"Share of portfolio variance from four macro factors (growth, duration, inflation, defensiveness), estimated "
    f"by regressing each asset on the factors over {d['meta']['factor_window']}. Block shares above treat credit "
    f"and REITs as separate from equities, but in factor terms they are largely growth risk. Growth's share of "
    f"risk moves from **{g_ref:.0%}** in the reference to **{g_saa:.0%}** in the SAA. This is a diagnostic: the "
    f"SAA is optimised at block level and does not target factor exposures.")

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
                                    "risk_budget": "Risk budget"}).style.format("{:.2%}"), width="stretch")
    total = d["cfg"]["stage2"]["diversifiers"]["total_risk_budget"]
    st.caption(f"Each has a risk budget (combined at most {total:.0%}) and a weight cap; no return forecast is used "
               "for sizing. Commodities stop at their risk budget. Gold stops just under its cap, where the 2% "
               "tracking-error budget binds.")
with c2:
    st.subheader("Constraints that bind")
    meta_p = d["meta"]["binding"][p]
    for b in meta_p["binding"]:
        st.markdown(f"- {b}")
    lim = meta_p["limits"]
    st.caption("Block limits: " + " · ".join(
        f"{bn[b]} {lo:.0%}–{hi:.0%}" for b, (lo, hi) in lim.items()) +
        ". These are wide backstops; the 2% tracking-error budget vs the reference does the anchoring.")
