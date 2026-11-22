"""Shared helpers for the dashboard: data loading, palette (light/dark), chart styling, disclaimer."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "output"

DISCLAIMER = (
    "Hypothetical model for educational and research purposes only. Not investment advice or a recommendation. "
    "Backtested results are simulated, use proxy data before ETF inception, and do not represent actual trading. "
    "Personal project using public data only; views are not those of any employer."
)

# Reference palette (dataviz skill, references/palette.md). Categorical order is fixed, never cycled.
PALETTE = {
    "light": {
        "cat": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
        "text": "#0b0b0b", "muted": "#52514e", "grid": "#e6e5e1", "surface": "#fcfcfb",
        "div": ["#e34948", "#f0efec", "#2a78d6"], "neutral": "#a3a29c",
    },
    "dark": {
        "cat": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
        "text": "#f0efec", "muted": "#c3c2b7", "grid": "#333331", "surface": "#1a1a19",
        "div": ["#e66767", "#383835", "#3987e5"], "neutral": "#6b6a64",
    },
}

STRATEGIES = ["Reference", "Factor SAA", "Mean-Variance"]
FACTORS = ["growth", "duration", "inflation", "defensiveness"]
ASSET_CLASSES = ["Equity", "Govt Bonds", "Inflation-Linked", "Credit", "Real Assets", "Cash"]
PROFILES = ["conservative", "balanced", "growth"]


def mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def pal() -> dict:
    return PALETTE[mode()]


def color_map(keys: list[str]) -> dict:
    """Fixed slot per entity: color follows the entity, never its rank or the current filter."""
    cat = pal()["cat"]
    return {k: cat[i] for i, k in enumerate(keys)}


def style(fig: go.Figure, height: int = 380, title: str | None = None, yfmt: str | None = None) -> go.Figure:
    p = pal()
    fig.update_layout(
        height=height, title=dict(text=title, font=dict(size=15, color=p["text"])) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["muted"], size=12), margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=p["text"])),
        hoverlabel=dict(font_size=12), bargap=0.25, bargroupgap=0.08,
    )
    fig.update_xaxes(gridcolor=p["grid"], zeroline=False, linecolor=p["grid"])
    fig.update_yaxes(gridcolor=p["grid"], zeroline=True, zerolinecolor=p["grid"], tickformat=yfmt)
    return fig


@st.cache_data(show_spinner=False)
def load():
    rd = lambda f, **k: pd.read_csv(OUT / f, **k)  # noqa: E731
    uni = yaml.safe_load(open(ROOT / "config" / "universe.yaml", encoding="utf-8"))
    cfg = yaml.safe_load(open(ROOT / "config" / "model.yaml", encoding="utf-8"))
    assets = pd.DataFrame(uni["assets"]).set_index("id")
    return {
        "meta": json.loads((OUT / "meta.json").read_text()),
        "assets": assets[["ticker", "name", "asset_class"]],
        "cfg": cfg,
        "returns": rd("asset_returns.csv", index_col=0, parse_dates=True),
        "source": rd("asset_source.csv", index_col=0, parse_dates=True),
        "factors": rd("factors.csv", index_col=0, parse_dates=True),
        "bt": rd("backtest_returns.csv", header=[0, 1], index_col=0, parse_dates=True),
        "bt_weights": rd("backtest_weights.csv", parse_dates=["date"]),
        "bt_expo": rd("backtest_exposures.csv", parse_dates=["date"]),
        "metrics": rd("metrics.csv"),
        "crises": rd("crisis_returns.csv", index_col=0),
        "betas": rd("latest_betas.csv", index_col=0),
        "fcov": rd("latest_factor_cov.csv", index_col=0),
        "cur_w": rd("current_weights.csv", header=[0, 1], index_col=0),
        "cur_expo": rd("current_exposures.csv", index_col=0),
        "cur_rc": rd("current_risk_contrib.csv", header=[0, 1], index_col=0),
    }


def header(title: str, subtitle: str) -> dict:
    st.set_page_config(page_title="Factor SAA Model", layout="wide")
    d = load()
    st.title(title)
    st.caption(subtitle)
    with st.sidebar:
        profile = st.radio("Risk profile", PROFILES, index=1, format_func=str.title, key="profile")
        prof = d["cfg"]["profiles"][profile]
        st.caption(f"Reference portfolio: {prof['equity']:.0%} global equities / "
                   f"{1 - prof['equity']:.0%} US Treasuries 7-10Y")
        st.divider()
        st.caption(f"Data as of **{d['meta']['as_of']}** · backtest from {d['meta']['backtest_start'][:7]}")
        if not d["meta"].get("fred"):
            st.caption("FRED data not connected: long FX and credit backfills unavailable, sample starts later.")
        st.divider()
        st.caption(DISCLAIMER)
    d["profile"] = profile
    return d


def label(x: str) -> str:
    return x.replace("_", " ").title() if x.islower() else x
