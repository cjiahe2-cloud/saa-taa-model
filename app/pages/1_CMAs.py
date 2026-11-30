"""Capital market assumptions: equilibrium, conditional and blended expected returns per asset."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import color_map, header, pal, style

d = header("Capital Market Assumptions",
           "Long-term (about 10-year) expected returns in USD: unconditional (equilibrium) blended with conditional "
           "(current valuations).")
m, cma = d["meta"], d["cma"].join(d["assets"])
cma = cma[cma.index != "cash"].copy()
order = {b: i for i, b in enumerate(d["blocks_order"])}
cma = cma.sort_values(by="block", key=lambda s: s.map(order))
cma["conditional"] = m["cash_rate"] + cma["conditional_excess_arith"]   # arithmetic, as blended (compound + σ²/2)

c1, c2, c3 = st.columns(3)
c1.metric("Cash rate (10-year average)", f"{m['cash_rate']:.2f}%", help=m.get("cash_method"))
c2.metric("Market Sharpe ratio (assumed)", f"{m['market_sharpe']:.2f}")
c3.metric("Blend weight on equilibrium", f"{m['blend_equilibrium_weight']:.0%}")
st.caption(f"Cash rate: {m.get('cash_method', '')} ({m.get('cash_inputs', '')}). "
           f"Risk (volatility, correlation) estimated on monthly data {m['cov_window']}.")

with st.expander("How the expected returns are built", expanded=False):
    st.markdown(f"""
**Unconditional (equilibrium).** If investors collectively hold the global market portfolio
(about 50% equities, 33% government bonds, 17% credit), which expected returns make that mix optimal?
Reverse optimisation answers this: expected excess return = risk aversion × covariance × market weights.
Risk aversion is set so the market portfolio earns a Sharpe ratio of {m['market_sharpe']:.2f}
(market volatility {m['market_vol']:.1f}%).

**Conditional (valuation building blocks).**
Government bonds and TIPS: expected cash + the Kim-Wright term premium at each fund's maturity.
Credit: expected cash + term premium + option-adjusted spread − expected default losses.
Equities: dividend yield + net buybacks + real earnings growth + valuation change (US only, Shiller CAPE)
+ expected inflation. REITs: dividend yield + inflation + real growth.
These are compound returns; half the variance (σ²/2) is added to make them arithmetic, like the equilibrium.

**Blended.** {m['blend_equilibrium_weight']:.0%} equilibrium + {1 - m['blend_equilibrium_weight']:.0%} conditional
(both arithmetic).
Gold and commodities pay no income, so there is no valuation anchor: they use the equilibrium return only
(and their SAA weights do not depend on it).

**Cash rate.** Every expected return is cash + expected excess return, so the cash rate is the anchor.
The CMAs cover about 10 years, so the model needs the *average* cash rate expected over 10 years, not today's.
It uses the 10-year Treasury yield minus the 10-year term premium (Federal Reserve Kim-Wright estimate): what is
left is the market's own expectation of average short rates over the decade. See the sensitivity table below.

**Risk.** Volatilities and correlations from monthly excess returns over {m['cov_window']},
with Ledoit-Wolf shrinkage to reduce estimation noise.
""")

st.subheader("Expected returns by asset")
series = {"equilibrium": "Equilibrium", "conditional": "Conditional", "blended": "Blended"}
cm = color_map(list(series.values()))
fig = go.Figure()
for col, lab in series.items():
    fig.add_bar(x=cma["name"], y=cma[col] / 100, name=lab, marker_color=cm[lab], marker=dict(cornerradius=4),
                hovertemplate="<b>%{x}</b><br>" + lab + ": %{y:.2%}<extra></extra>")
fig.add_hline(y=m["cash_rate"] / 100, line=dict(width=1, dash="dot"),
              annotation_text=f"Cash {m['cash_rate']:.2f}%", annotation_position="top right")
style(fig, height=420, yfmt=".0%")
fig.update_xaxes(tickangle=-35)
st.plotly_chart(fig, width="stretch")

st.subheader("Expected return vs risk (blended)")
fig = go.Figure(go.Scatter(
    x=cma["volatility"] / 100, y=cma["blended"] / 100, mode="markers+text", text=cma["ticker"],
    textposition="top center", marker=dict(size=10, color=cm["Blended"], line=dict(width=2, color=pal()["surface"])),
    customdata=cma[["name"]], hovertemplate="<b>%{customdata[0]}</b><br>Volatility %{x:.1%}<br>"
                                            "Expected return %{y:.2%}<extra></extra>"))
style(fig, height=420, yfmt=".1%")
fig.update_xaxes(tickformat=".0%", title="Volatility")
fig.update_yaxes(title="Expected return")
st.plotly_chart(fig, width="stretch")

st.subheader("Inputs and sources")
tbl = cma.set_index("name")[["ticker", "block_name", "equilibrium", "conditional", "blended", "volatility",
                             "blend_rule", "method", "inputs", "source", "verify"]].copy()
tbl["verify"] = tbl["verify"].map(lambda v: "⚠ verify" if str(v) == "True" else "✓")
tbl = tbl.rename(columns={"block_name": "Block", "equilibrium": "Equilibrium %", "conditional": "Conditional %",
                          "blended": "Blended %", "volatility": "Volatility %", "blend_rule": "Blend",
                          "method": "Conditional method", "inputs": "Inputs", "source": "Source",
                          "verify": "Check"})
st.dataframe(tbl.style.format({c: "{:.2f}" for c in ["Equilibrium %", "Conditional %", "Blended %",
                                                      "Volatility %"]}), width="stretch")
st.caption("Conditional returns are shown in arithmetic terms, so the blend lies between the two. "
           "⚠ verify = approximate data source to check before relying on it. Market data come from FRED, Yahoo "
           "and Shiller at the snapshot date; equity buybacks, real growth and credit losses are judgement inputs "
           "set in config/saa.yaml.")

st.divider()
st.subheader("Sensitivity to the cash-rate assumption")
cs = d["cash_sens"]
prof = d["profile"]
t = cs[cs["profile"] == prof].copy()
tbl = pd.DataFrame({
    "Cash rate method": t["method"].map(lambda x: "10Y yield − term premium (default)" if "term premium" in x
                                        else "3M T-bill today" if "T-bill" in x else "2Y yield" if "2-year" in x else x),
    "Cash rate": t["cash_rate"].map("{:.2f}%".format),
    "7-10Y Treasury excess": t["govt_bonds_excess"].map("{:.2f}%".format),
    "Return: ref → SAA": [f"{a:.2f}% → {b:.2f}%" for a, b in zip(t["reference_return"], t["saa_return"])],
    "SAA vs reference": ((t["saa_return"] - t["reference_return"]) * 100).map("{:+.0f}bp".format),
    "Equities": t["w_equities"].map("{:.0%}".format),
    "Govt bonds": t["w_govt_bonds"].map("{:.0%}".format),
    "Credit": t["w_credit"].map("{:.0%}".format),
    "Gold + commodities": (t["w_gold"] + t["w_commodities"]).map("{:.1%}".format),
    "Cash": t["w_cash"].map("{:.1%}".format),
}).set_index("Cash rate method")
st.dataframe(tbl, width="stretch")
st.caption(
    f"SAA for the {d['label']} reference. The cash rate shifts every expected return up or down by about the same "
    "amount and leaves the weights almost unchanged (bond returns are built as cash + term premium, so bonds' "
    "excess return does not depend on it). The default (first row) is the market-implied 10-year average.")
