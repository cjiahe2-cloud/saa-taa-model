"""Capital market assumptions (doc §2.2): unconditional (equilibrium) + conditional (valuation) expected returns.

Units: annual, in percent for yields/returns tables; covariance is annual in decimal^2.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from saataa.data import sources


# --------------------------------------------------------------------------------------------- blocks
def split_matrix(blocks: dict, adjusted: bool = True) -> pd.DataFrame:
    """Assets x blocks matrix of Stage-1 weights (market-cap split x adjustment, renormalised per block).

    adjusted=False gives pure market-cap splits: used for the equilibrium market portfolio, so that liquidity or
    client-preference adjustments change what is held but not the market's implied returns.
    """
    cols = {}
    for b, spec in blocks.items():
        s = pd.Series({a: v["split"] * (v.get("adjustment", 1.0) if adjusted else 1.0)
                       for a, v in spec["assets"].items()})
        cols[b] = s / s.sum()
    return pd.DataFrame(cols).fillna(0.0)


# --------------------------------------------------------------------------------------------- risk
def covariance(excess: pd.DataFrame, window: int) -> pd.DataFrame:
    """Annualised covariance of monthly excess returns over the last `window` months.

    Ledoit-Wolf shrinkage is applied to the *correlation* matrix (standardised returns), then each asset's own
    volatility is restored. Shrinking the raw covariance toward a common variance would distort low-volatility
    assets (e.g. short Treasuries) and understate their correlations.
    """
    x = excess.dropna().iloc[-window:]
    sd = x.std(ddof=1).values
    z = (x - x.mean()) / sd
    lw = LedoitWolf(assume_centered=True).fit(z.values)
    c = lw.covariance_
    d = np.sqrt(np.diag(c))
    corr = c / np.outer(d, d)
    return pd.DataFrame(corr * np.outer(sd, sd) * 12, index=x.columns, columns=x.columns)


# --------------------------------------------------------------------------------------------- equilibrium
def equilibrium_excess(cov: pd.DataFrame, W: pd.DataFrame, market_block_weights: dict,
                       market_sharpe: float) -> tuple[pd.Series, dict]:
    """Reverse optimisation: pi = delta * Sigma * w_mkt, with delta set so the market earns `market_sharpe`."""
    wb = pd.Series(market_block_weights).reindex(W.columns).fillna(0.0)
    w_mkt = (W @ wb).reindex(cov.index).fillna(0.0)
    var_m = float(w_mkt @ cov @ w_mkt)
    delta = market_sharpe / np.sqrt(var_m)
    pi = delta * (cov @ w_mkt)
    info = {"delta": delta, "market_vol": np.sqrt(var_m), "market_excess": float(w_mkt @ pi)}
    return pi * 100, info


# --------------------------------------------------------------------------------------------- conditional
def latest_fred(series: dict) -> tuple[dict, dict]:
    """Month-end values of the CMA input series, all taken at ONE common date.

    The common as-of date is the earliest of the series' last month-ends, so a series published with a lag
    (e.g. the term premium) is never combined with fresher yields. Returns ({key: value}, {key: date}); every
    date equals the common as-of date. Each series' own last date is available via fred_last_dates().
    """
    data = {}
    for k, sid in series.items():
        s = sources.fred_series(sid)
        if s is None:
            raise RuntimeError("FRED_API_KEY not set: conditional CMAs need FRED yields (see .env.example).")
        data[k] = s.dropna()
    as_of = min(s.index[-1] for s in data.values())
    vals = {k: float(s.loc[:as_of].iloc[-1]) for k, s in data.items()}
    return vals, {k: f"{as_of:%Y-%m-%d}" for k in data}


def fred_last_dates(series: dict) -> dict:
    """Each FRED series' own last available month-end (for the snapshot manifest)."""
    out = {}
    for k, sid in series.items():
        s = sources.fred_series(sid)
        out[sid] = None if s is None else f"{s.dropna().index[-1]:%Y-%m-%d}"
    return out


def yahoo_trailing_pe(tickers: dict, max_age_hours: float = 24) -> dict:
    """Trailing P/E per asset id from Yahoo (cached). Missing values are returned as None."""
    path = sources.cache_dir() / "yahoo_pe.json"
    if sources.is_frozen():
        cached = json.loads(path.read_text()) if path.exists() else {}
        if not set(tickers) <= set(cached):
            raise FileNotFoundError(f"P/E ratios missing from input snapshot {sources.cache_dir()}.")
        return cached
    fresh = (time.time() - path.stat().st_mtime) / 3600 < max_age_hours if path.exists() else False
    if not sources.force_refresh() and path.exists() and (fresh or sources._STATE["ignore_expiry"]):
        cached = json.loads(path.read_text())
        if set(tickers) <= set(cached):
            return cached
    import yfinance as yf

    out = {}
    for aid, t in tickers.items():
        try:
            pe = yf.Ticker(t).info.get("trailingPE")
            out[aid] = float(pe) if pe and 3 < pe < 80 else None
        except Exception:
            out[aid] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


CASH_METHODS = {
    "yield_minus_term_premium": "10Y yield − 10Y term premium (market-implied 10Y average)",
    "tbill": "Today's 3-month T-bill",
    "ust_2y": "2-year Treasury yield",
    "manual": "Manual assumption",
}


def cash_rate(cfg_cond: dict, fred: dict, method: str | None = None) -> tuple[float, str, str]:
    """Expected average cash rate over the horizon (%), with a description of inputs and the method label."""
    method = method or cfg_cond.get("cash_rate_method", "yield_minus_term_premium")
    if method == "yield_minus_term_premium":
        v = fred["ust_10y"] - fred["term_premium_10y"]
        inputs = f"10Y {fred['ust_10y']:.2f}% − term premium {fred['term_premium_10y']:.2f}%"
    elif method == "tbill":
        v, inputs = fred["tbill_3m"], f"3M T-bill {fred['tbill_3m']:.2f}%"
    elif method == "ust_2y":
        v, inputs = fred["ust_2y"], f"2Y {fred['ust_2y']:.2f}%"
    elif method == "manual":
        v = float(cfg_cond["cash_rate_manual"])
        inputs = f"manual {v:.2f}%"
    else:
        raise ValueError(f"Unknown cash_rate_method '{method}'. Options: {list(CASH_METHODS)}")
    return v, inputs, CASH_METHODS[method]


def conditional_returns(cfg: dict, fred: dict, fred_dates: dict, pe: dict,
                        cash_method: str | None = None) -> pd.DataFrame:
    """Building-block expected nominal returns (%), with method, inputs and source per asset."""
    c = cfg["conditional"]
    man, loss = c["manual"], c["credit_losses"]
    y2, y5, y10, y30 = fred["ust_2y"], fred["ust_5y"], fred["ust_10y"], fred["ust_30y"]
    be = fred["breakeven_10y"]
    cash, cash_inputs, cash_label = cash_rate(c, fred, cash_method)
    asof = max(fred_dates.values())
    src_fred = f"FRED, {asof}"
    rows = {}

    def add(aid, value, method, inputs, source, verify=False):
        rows[aid] = {"conditional": value, "method": method, "inputs": inputs, "source": source, "verify": verify}

    add("cash", cash, f"Expected average cash rate: {cash_label}", cash_inputs,
        src_fred + (" (Kim-Wright term premium)" if "term premium" in cash_label else ""))
    add("ust_short", y2, "Yield at matching maturity", f"2Y = {y2:.2f}%", src_fred)
    y85 = y5 + (y10 - y5) * (8.5 - 5) / 5
    add("ust_int", y85, "Yield at matching maturity (8.5Y, interpolated)", f"5Y {y5:.2f}%, 10Y {y10:.2f}%", src_fred)
    y25 = y10 + (y30 - y10) * (25 - 10) / 20
    add("ust_long", y25, "Yield at matching maturity (25Y, interpolated)", f"10Y {y10:.2f}%, 30Y {y30:.2f}%", src_fred)
    add("tips", fred["real_10y"] + be, "Real yield + breakeven inflation",
        f"10Y real {fred['real_10y']:.2f}% + breakeven {be:.2f}%", src_fred)
    g = man["glb_agg_hedged_yield"]
    add("glb_agg", g["value"], "USD-hedged yield (manual)", f"{g['value']:.2f}%", g["source"], g.get("verify", False))
    for aid, key in (("ig", "ig_yield"), ("hy", "hy_yield"), ("emd", "em_yield")):
        add(aid, fred[key] - loss[aid], "Effective yield − expected credit losses",
            f"yield {fred[key]:.2f}% − losses {loss[aid]:.2f}%", f"ICE BofA via {src_fred}")
    overrides = man.get("equity_pe_override") or {}
    for aid in ("us_eq", "eu_eq", "jp_eq", "em_eq"):
        if aid in overrides:
            p, src, ver = overrides[aid], "Manual override (config)", False
        elif pe.get(aid):
            p, src, ver = pe[aid], "Yahoo trailing P/E (approximate)", True
        else:
            raise RuntimeError(f"No P/E for {aid}: add it under cma.conditional.manual.equity_pe_override")
        add(aid, 100 / p + be, "Earnings yield (1/PE) + expected inflation",
            f"P/E {p:.1f} → EY {100 / p:.2f}% + infl. {be:.2f}%", src, ver)
    dy, rg = man["reits_dividend_yield"], c["reits"]["real_growth"]
    add("reits", dy["value"] + be + rg, "Dividend yield + inflation + real growth",
        f"DY {dy['value']:.2f}% + infl. {be:.2f}% + growth {rg:.2f}%", dy["source"], dy.get("verify", False))
    add("gold", be, "No income: expected inflation (display only)", f"infl. {be:.2f}%", src_fred)
    add("commod", cash, "Collateral (cash) + zero roll yield (display only)", f"cash {cash:.2f}%", src_fred)
    df = pd.DataFrame(rows).T
    df["conditional"] = df["conditional"].astype(float)
    df["conditional_excess"] = df["conditional"] - cash
    return df


def build_cma(excess: pd.DataFrame, cfg_cma: dict, W_mkt: pd.DataFrame, fred: dict, fred_dates: dict,
              pe: dict, cash_method: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """W_mkt: market-cap (unadjusted) split matrix, used to build the equilibrium market portfolio."""
    cov = covariance(excess, cfg_cma["covariance"]["window_months"])
    eq = cfg_cma["equilibrium"]
    pi, info = equilibrium_excess(cov, W_mkt, eq["market_block_weights"], eq["market_sharpe"])
    cond = conditional_returns(cfg_cma, fred, fred_dates, pe, cash_method)
    w = cfg_cma["blend_equilibrium_weight"]
    cash = float(cond.loc["cash", "conditional"])
    t = cond.reindex(cov.index).copy()
    t["equilibrium_excess"] = pi
    t["blended_excess"] = w * pi + (1 - w) * t["conditional_excess"]
    eq_only = [a for a in cfg_cma.get("equilibrium_only", []) if a in t.index]
    t.loc[eq_only, "blended_excess"] = pi[eq_only]
    t["blend_rule"] = np.where(t.index.isin(eq_only), "Equilibrium only (no valuation anchor)",
                               f"{w:.0%} equilibrium + {1 - w:.0%} conditional")
    t["equilibrium"] = cash + pi
    t["blended"] = cash + t["blended_excess"]
    t["volatility"] = np.sqrt(np.diag(cov)) * 100
    cash_row = cond.loc[["cash"]].assign(equilibrium_excess=0.0, blended_excess=0.0, equilibrium=cash,
                                          blended=cash, volatility=0.0, conditional_excess=0.0,
                                          blend_rule="Cash rate")
    t = pd.concat([t, cash_row])
    method = cash_method or cfg_cma["conditional"].get("cash_rate_method", "yield_minus_term_premium")
    info.update({"cash_rate": cash, "cash_method": CASH_METHODS[method], "cash_inputs": cond.loc["cash", "inputs"],
                 "blend_equilibrium_weight": w, "fred_dates": fred_dates})
    return t, cov, info
