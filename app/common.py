"""Shared helpers for the dashboard: data loading, palette (light/dark), chart styling, disclaimer."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

MAIN = "main"   # key of the single policy portfolio in outputs (matches saataa.config.MAIN)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "output" / "saa"

DISCLAIMER = ("Hypothetical model using public data. Not investment advice. "
              "Personal project; views are not those of any employer.")

# Reference palette (dataviz skill, references/palette.md). Categorical order is fixed, never cycled.
PALETTE = {
    "light": {
        "cat": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
        "text": "#1f1d1a", "muted": "#5e5a52", "grid": "#e4dfd5", "surface": "#f8f6f1",
        "div": ["#e34948", "#ece8e0", "#2a78d6"], "neutral": "#a39e94",
    },
    "dark": {
        "cat": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
        "text": "#ece9e2", "muted": "#bdb8ae", "grid": "#33312d", "surface": "#1c1b19",
        "div": ["#e66767", "#3a3733", "#3987e5"], "neutral": "#6e6a62",
    },
}

PORTFOLIOS = ["Reference", "SAA"]


LIGHT_ONLY = True   # .streamlit/config.toml defines the light theme only; the dark palette is kept for reuse


def mode() -> str:
    if LIGHT_ONLY:
        return "light"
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


def style(fig: go.Figure, height: int = 380, yfmt: str | None = None) -> go.Figure:
    p = pal()
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["muted"], size=12, family="Inter, system-ui, sans-serif"),
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=p["text"])),
        hoverlabel=dict(font_size=12), bargap=0.25, bargroupgap=0.08,
    )
    fig.update_xaxes(gridcolor=p["grid"], zeroline=False, linecolor=p["grid"])
    fig.update_yaxes(gridcolor=p["grid"], zeroline=True, zerolinecolor=p["grid"], tickformat=yfmt)
    return fig


@st.cache_data(show_spinner=False)
def _load(stamp: float):
    rd = lambda f, **k: pd.read_csv(OUT / f, **k)  # noqa: E731
    uni = yaml.safe_load(open(ROOT / "config" / "universe.yaml", encoding="utf-8"))
    cfg = yaml.safe_load(open(ROOT / "config" / "saa.yaml", encoding="utf-8"))
    cfg["profiles"] = {MAIN: dict(cfg["investor"]["reference"])}      # one policy portfolio (Stage E)
    names = {a["id"]: a["name"] for a in uni["assets"]}
    tickers = {a["id"]: a["ticker"] for a in uni["assets"]}
    block_of = {a: b for b, spec in cfg["blocks"].items() for a in spec["assets"]}
    block_names = {b: spec["name"] for b, spec in cfg["blocks"].items()}
    assets = pd.DataFrame({"name": names, "ticker": tickers}).loc[list(block_of)]
    assets["block"] = assets.index.map(block_of)
    assets["block_name"] = assets["block"].map(block_names)
    return {
        "cfg": cfg,
        "meta": json.loads((OUT / "meta.json").read_text()),
        "assets": assets,
        "block_names": block_names,
        "blocks_order": list(cfg["blocks"]),
        "cma": rd("cma.csv", index_col=0),
        "corr": rd("correlations.csv", index_col=0),
        "splits": rd("block_splits.csv", index_col=0),
        "w": rd("asset_weights.csv", header=[0, 1], index_col=0),
        "bw": rd("block_weights.csv", header=[0, 1], index_col=0),
        "stats": rd("stats.csv", index_col=0),
        "rs": rd("risk_shares.csv", index_col=0),
        "div": rd("diversifiers.csv", index_col=0),
        "block_corr": rd("block_correlations.csv", index_col=0),
        "frontier": rd("frontier.csv"),
        "cash_sens": rd("cash_sensitivity.csv"),
        "block_pts": rd("block_points.csv", index_col=0),
        "frisk": rd("factor_risk.csv", header=[0, 1], index_col=0),
    }


def load():
    """Cached by the pipeline's output timestamp, so a pipeline rerun shows up without restarting the app."""
    return _load((OUT / "meta.json").stat().st_mtime)


def header(title: str, subtitle: str) -> dict:
    st.set_page_config(page_title="Multi-Asset SAA Model", layout="wide")
    d = load()
    st.title(title)
    st.caption(subtitle)
    with st.sidebar:
        profile = MAIN
        prof = d["cfg"]["profiles"][profile]
        as_of = pd.Timestamp(d["meta"]["as_of"]).strftime("%d %b %Y").lstrip("0")
        st.caption(f"**{d['cfg']['investor']['name']}**  \n"
                   f"Reference: {prof['equities'] * 100:.0f}/{prof['govt_bonds'] * 100:.0f} equities/bonds  \n"
                   f"Data as of {as_of}")
        st.divider()
        st.caption(DISCLAIMER)
    d["profile"] = profile
    d["label"] = f"{prof['equities'] * 100:.0f}/{prof['govt_bonds'] * 100:.0f}"
    return d


# ------------------------------------------------------------------ Phase 2 (TAA) outputs
TAA_OUT = ROOT / "data" / "output" / "taa"
SIGNALS = ["momentum", "value", "carry", "macro", "sentiment"]


@st.cache_data(show_spinner=False)
def _load_taa(stamp: float):
    rd = lambda f, **k: pd.read_csv(TAA_OUT / f, **k)  # noqa: E731
    cfg = yaml.safe_load(open(ROOT / "config" / "taa.yaml", encoding="utf-8"))
    return {
        "cfg": cfg,
        "meta": json.loads((TAA_OUT / "meta.json").read_text()),
        "names": {k: d["name"] for k, d in cfg["decisions"].items()},
        "order": list(cfg["decisions"]),
        "live": rd("live_decisions.csv"),
        "w": rd("live_weights.csv", header=[0, 1], index_col=0),
        "bw": rd("live_blocks.csv", header=[0, 1], index_col=0),
        "ic_table": rd("ic_table.csv"),
        "ic_hist": rd("ic_history.csv", index_col=0, parse_dates=True),
        "sig_hist": rd("signal_history.csv", parse_dates=["date"]),
        "macro": rd("macro_indicators.csv", index_col=0, parse_dates=True),
        "stats": rd("backtest_stats.csv"),
        "rets": rd("backtest_returns.csv", parse_dates=["date"]),
        "contrib": rd("backtest_contrib.csv"),
        "pos": rd("backtest_positions.csv", parse_dates=["date"]),
        "te": rd("backtest_te.csv", parse_dates=["date"]),
        "overlay_ex": rd("overlay_example.csv") if (TAA_OUT / "overlay_example.csv").exists() else None,
        **{k: (rd(f"sens_{k}.csv") if (TAA_OUT / f"sens_{k}.csv").exists() else None)
           for k in ("costs", "subperiods", "static_timing", "ic_decay")},
        "overlay_ex_blocks": (rd("overlay_example_blocks.csv", index_col=0)
                              if (TAA_OUT / "overlay_example_blocks.csv").exists() else None),
    }


def load_taa():
    """None if the Phase 2 pipeline has not been run yet."""
    f = TAA_OUT / "meta.json"
    return _load_taa(f.stat().st_mtime) if f.exists() else None
