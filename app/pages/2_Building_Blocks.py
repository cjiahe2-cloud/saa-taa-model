"""Building blocks: Stage-1 market-cap splits and the correlations that justify the grouping."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import header, pal, style

d = header("Building Blocks",
           "Stage 1 of the hierarchical optimisation: assets that move together form one block, with market-cap "
           "splits inside. Stage 2 then only chooses between blocks.")
cfg, assets, splits = d["cfg"], d["assets"], d["splits"]

st.subheader("Within-block splits (Stage 1)")
cols = st.columns(3, gap="large")
core = [b for b in d["blocks_order"] if len(cfg["blocks"][b]["assets"]) > 1]
for c, b in zip(cols, core):
    spec = cfg["blocks"][b]
    s = splits[b][splits[b] > 0].sort_values(ascending=False)
    t = pd.DataFrame({"Asset": assets.loc[s.index, "name"], "ETF": assets.loc[s.index, "ticker"], "Split": s})
    with c:
        st.markdown(f"**{spec['name']}**")
        st.dataframe(t.set_index("Asset").style.format({"Split": "{:.0%}"}), width="stretch")
        st.caption(spec.get("source", ""))
st.caption("Splits are approximate market-cap weights. Each can be adjusted for liquidity, qualitative views or "
           "client preferences with an `adjustment` multiplier in config/saa.yaml. Gold, commodities and cash are "
           "single-asset blocks.")

st.divider()
st.subheader("Why these groups: average correlations")
bc = d["block_corr"]
dv = pal()["div"]
fig = go.Figure(go.Heatmap(z=bc.values, x=bc.columns, y=bc.index, zmin=-1, zmax=1,
                           colorscale=[[0, dv[0]], [0.5, dv[1]], [1, dv[2]]], xgap=2, ygap=2,
                           text=bc.map(lambda v: "—" if pd.isna(v) else f"{v:.2f}").values, texttemplate="%{text}",
                           hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
style(fig, height=380)
fig.update_yaxes(autorange="reversed", zeroline=False)
st.plotly_chart(fig, width="stretch")
st.caption(f"Diagonal = average correlation between assets inside the block (— = single-asset block); off-diagonal = average correlation "
           f"between blocks. Monthly excess returns, {d['meta']['cov_window']}. High values on the diagonal mean "
           "the block behaves as one unit, so fixing its internal mix loses little.")

st.markdown("""
**Grouping decisions**
- **REITs are in equities**: they move with US equities (correlation about 0.7), not with other real assets.
- **TIPS are in government bonds**: they move with Treasuries (about 0.7–0.8).
- **Asia ex-Japan is not held separately**: it is about 0.97 correlated with EM equities and largely contained in
  that index, so holding both would double-count it.
- **Gold and commodities are separate**: they barely move with each other (about 0.1) and are treated as
  diversifying alternatives, sized by a risk budget rather than by a return forecast.
""")
