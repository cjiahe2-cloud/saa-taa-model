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
def covariance_with_info(excess: pd.DataFrame, window: int,
                         require_full: bool = False) -> tuple[pd.DataFrame, dict]:
    """Annualised covariance of monthly excess returns over the last `window` months, plus window details.

    Ledoit-Wolf shrinkage is applied to the *correlation* matrix (standardised returns), then each asset's own
    volatility is restored. Shrinking the raw covariance toward a common variance would distort low-volatility
    assets (e.g. short Treasuries) and understate their correlations. require_full: raise if fewer than `window`
    months of common history (SAA windows); the TAA passes shorter histories on purpose.
    """
    x = excess.dropna().iloc[-window:]
    if require_full and len(x) < window:
        raise ValueError(f"Only {len(x)} months of common history for a {window}-month covariance window.")
    sd = x.std(ddof=1).values
    z = (x - x.mean()) / sd
    lw = LedoitWolf(assume_centered=True).fit(z.values)
    c = lw.covariance_
    d = np.sqrt(np.diag(c))
    corr = c / np.outer(d, d)
    cov = pd.DataFrame(corr * np.outer(sd, sd) * 12, index=x.columns, columns=x.columns)
    fmt = lambda d: f"{d:%Y-%m}" if hasattr(d, "strftime") else str(d)
    return cov, {"window_months": window, "start": fmt(x.index[0]), "end": fmt(x.index[-1]),
                 "shrinkage_intensity": float(lw.shrinkage_)}


def covariance(excess: pd.DataFrame, window: int, require_full: bool = False) -> pd.DataFrame:
    return covariance_with_info(excess, window, require_full)[0]


def blended_covariance(excess: pd.DataFrame, windows: list[int],
                       weights: list[float]) -> tuple[pd.DataFrame, list[dict]]:
    """Weighted average of covariances estimated over several look-back windows (e.g. 10y and 20y)."""
    if len(windows) != len(weights) or abs(sum(weights) - 1) > 1e-9:
        raise ValueError("covariance windows and weights must have equal length and weights must sum to 1.")
    parts = [covariance_with_info(excess, w, require_full=True) for w in windows]
    cov = sum(wt * c for wt, (c, _) in zip(weights, parts))
    return cov, [dict(info, weight=wt) for wt, (_, info) in zip(weights, parts)]


def shift_correlation(cov: pd.DataFrame, group_a: list[str], group_b: list[str], delta: float) -> pd.DataFrame:
    """Sensitivity: add `delta` to every correlation between group_a and group_b (e.g. equities vs government
    bonds), keep volatilities, and repair positive definiteness by clipping eigenvalues."""
    sd = np.sqrt(np.diag(cov.values))
    corr = pd.DataFrame(cov.values / np.outer(sd, sd), index=cov.index, columns=cov.columns)
    for a in group_a:
        for b in group_b:
            if a in corr.index and b in corr.index:
                corr.loc[a, b] = corr.loc[b, a] = float(np.clip(corr.loc[a, b] + delta, -0.99, 0.99))
    vals, vecs = np.linalg.eigh(corr.values)
    c = vecs @ np.diag(np.clip(vals, 1e-6, None)) @ vecs.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    return pd.DataFrame(c * np.outer(sd, sd), index=cov.index, columns=cov.columns)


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


def dividend_yields(dist: pd.DataFrame, tickers: dict, as_of: str, years: int) -> dict:
    """Dividend yield (%) per asset = average annual distributions over `years` / unadjusted price at as_of.

    Averaging smooths one-off special or capital-gains distributions. Also returns the trailing 12-month yield.
    """
    end = pd.Timestamp(as_of) + pd.offsets.MonthEnd(0)
    out = {}
    for aid, t in tickers.items():
        d, px = dist[f"{t}|div"].loc[:end], dist[f"{t}|close"].loc[:end].dropna()
        if px.empty or len(d) < 12 * years:
            raise ValueError(f"Not enough distribution history for {t} ({aid}).")
        price = float(px.iloc[-1])
        avg = float(d.iloc[-12 * years:].sum()) / years
        ttm = float(d.iloc[-12:].sum())
        out[aid] = {"value": 100 * avg / price, "ttm": 100 * ttm / price, "price": price, "date": f"{px.index[-1]:%Y-%m}"}
    return out


def cape_valuation(cape: pd.Series, as_of: str, cfg: dict) -> dict:
    """Annual valuation change (%) from partial CAPE reversion.

    CAPE is assumed to move `reversion` of the way (in logs) from today's level to the anchor (median of the last
    `anchor_years`) over `horizon_years`; the annual effect is capped at +/- cap_pp.
    """
    end = pd.Timestamp(as_of) + pd.offsets.MonthEnd(0)
    s = cape.loc[:end].dropna()
    now = float(s.iloc[-1])
    anchor = float(s.iloc[-12 * cfg["anchor_years"]:].median())
    target = np.exp(np.log(now) + cfg["reversion"] * (np.log(anchor) - np.log(now)))
    raw = 100 * ((target / now) ** (1 / cfg["horizon_years"]) - 1)
    cap = cfg["cap_pp"]
    val = float(np.clip(raw, -cap, cap))
    return {"value": val, "raw": raw, "cape": now, "anchor": anchor, "target": float(target),
            "date": f"{s.index[-1]:%Y-%m}", "capped": bool(abs(raw) > cap)}


def _modified_duration(yield_pct: float, maturity: float) -> float:
    """Modified duration of a semi-annual par bond (numerical)."""
    from saataa.data.returns import par_bond_price
    y, h = yield_pct / 100, 1e-4
    up, dn = par_bond_price(y, y + h, maturity), par_bond_price(y, y - h, maturity)
    return float(-(up - dn) / (2 * h))


def term_premium(fred: dict, maturity: float, long_cap_pp: float) -> tuple[float, str]:
    """Kim-Wright term premium (%) at `maturity` years, with a description of how it was obtained.

    1-10Y: linear interpolation of the published 1..10-year premia. Beyond 10Y: the 10Y premium scaled by modified
    duration relative to a 10Y bond (compensation per unit of duration risk), capped at 10Y premium + long_cap_pp.
    """
    curve = {m: fred[f"term_premium_{m}y"] for m in range(1, 10)}
    curve[10] = fred["term_premium_10y"]
    if maturity <= 1:
        return curve[1], f"1Y term premium {curve[1]:.2f}%"
    if maturity <= 10:
        lo, hi = int(np.floor(maturity)), int(np.ceil(maturity))
        tp = curve[lo] if lo == hi else curve[lo] + (curve[hi] - curve[lo]) * (maturity - lo)
        how = f"{maturity:g}Y term premium {tp:.2f}%" + ("" if lo == hi else f" (interp. {lo}Y {curve[lo]:.2f}%, {hi}Y {curve[hi]:.2f}%)")
        return tp, how
    y_m = fred["ust_10y"] + (fred["ust_30y"] - fred["ust_10y"]) * (maturity - 10) / 20
    ratio = _modified_duration(y_m, maturity) / _modified_duration(fred["ust_10y"], 10)
    raw = curve[10] * ratio
    tp = min(raw, curve[10] + long_cap_pp)
    capped = " capped" if tp < raw else ""
    return tp, (f"{maturity:g}Y term premium {tp:.2f}% = 10Y {curve[10]:.2f}% x duration ratio {ratio:.2f}{capped} "
                "(extrapolated, flag)")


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
                        cash_method: str | None = None, equity: dict | None = None) -> pd.DataFrame:
    """Building-block expected nominal returns (%), with method, inputs and source per asset.

    equity: {"dividend_yield": {aid: {...}}, "valuation": {aid: {...}}} from dividend_yields / cape_valuation.
    If None, equities fall back to the earnings-yield method (used before Stage B2).
    """
    c = cfg["conditional"]
    man, loss = c["manual"], c["credit_losses"]
    y2, y5, y10, y30 = fred["ust_2y"], fred["ust_5y"], fred["ust_10y"], fred["ust_30y"]
    be = fred["breakeven_10y"]
    cash, cash_inputs, cash_label = cash_rate(c, fred, cash_method)
    asof = max(fred_dates.values())
    src_fred = f"FRED, {asof}"
    rows = {}

    def add(aid, value, method, inputs, source, verify=False, cross_check="", valuation=0.0):
        rows[aid] = {"conditional": value, "method": method, "inputs": inputs, "source": source, "verify": verify,
                     "cross_check": cross_check, "valuation": valuation}

    add("cash", cash, f"Expected average cash rate: {cash_label}", cash_inputs,
        src_fred + (" (Kim-Wright term premium)" if "term premium" in cash_label else ""))
    # Government bonds: expected cash + term premium at the bond's maturity (consistent with the cash rule).
    mats, cap = c["bond_maturity_years"], c["long_cap_pp"]
    mat = {k: (v["value"] if isinstance(v, dict) else v) for k, v in mats.items()}
    src_tp = src_fred + " (Kim-Wright term premia)"
    yields = {"ust_short": y2, "ust_int": y5 + (y10 - y5) * (8.5 - 5) / 5, "ust_long": y10 + (y30 - y10) * (25 - 10) / 20}
    for aid, label in (("ust_short", "Treasury"), ("ust_int", "Treasury"), ("ust_long", "Treasury")):
        tp, how = term_premium(fred, mat[aid], cap)
        add(aid, cash + tp, "Expected cash + term premium at maturity", how, src_tp,
            cross_check=f"yield − cash = {yields[aid] - cash:+.2f}%")
    tp, how = term_premium(fred, mat["tips"], cap)
    add("tips", cash + tp, "Expected cash + term premium (zero inflation risk premium assumed)", how, src_tp,
        verify=mats["tips"].get("verify", False) if isinstance(mats["tips"], dict) else False,
        cross_check=f"real yield + breakeven − cash = {fred['real_10y'] + be - cash:+.2f}%")
    tp, how = term_premium(fred, mat["glb_agg"], cap)
    g = man["glb_agg_hedged_yield"]
    add("glb_agg", cash + tp, "USD cash + term premium at duration (foreign term premium = US, assumed)", how,
        src_tp, verify=mats["glb_agg"].get("verify", False) if isinstance(mats["glb_agg"], dict) else False,
        cross_check=f"previous manual hedged yield {g['value']:.2f}% − cash = {g['value'] - cash:+.2f}%")
    # Credit: government-bond return at the same duration (cash + term premium) + spread − expected losses
    cdur = c.get("credit_duration_years")
    for aid, key, oas in (("ig", "ig_yield", "ig_oas"), ("hy", "hy_yield", "hy_oas"), ("emd", "em_yield", "em_oas")):
        old = f"effective yield − losses = {fred[key] - loss[aid]:.2f}%"
        if cdur is None or oas not in fred:              # pre-Stage-C method
            add(aid, fred[key] - loss[aid], "Effective yield − expected credit losses",
                f"yield {fred[key]:.2f}% − losses {loss[aid]:.2f}%", f"ICE BofA via {src_fred}")
            continue
        dur = cdur[aid]["value"] if isinstance(cdur[aid], dict) else cdur[aid]
        tp, _ = term_premium(fred, dur, cap)
        add(aid, cash + tp + fred[oas] - loss[aid],
            "Expected cash + term premium at duration + spread − expected losses",
            f"cash {cash:.2f}% + {dur:g}Y term premium {tp:.2f}% + OAS {fred[oas]:.2f}% − losses {loss[aid]:.2f}%",
            f"ICE BofA OAS, Kim-Wright via {src_fred}",
            verify=cdur[aid].get("verify", False) if isinstance(cdur[aid], dict) else False, cross_check=old)
    overrides = man.get("equity_pe_override") or {}
    for aid in ("us_eq", "eu_eq", "jp_eq", "em_eq"):
        if aid in overrides:
            p, src, ver = overrides[aid], "Manual override (config)", False
        elif pe.get(aid):
            p, src, ver = pe[aid], "Yahoo trailing P/E (approximate)", True
        else:
            raise RuntimeError(f"No P/E for {aid}: add it under cma.conditional.manual.equity_pe_override")
        ey = 100 / p + be
        if equity is None:
            add(aid, ey, "Earnings yield (1/PE) + expected inflation",
                f"P/E {p:.1f} → EY {100 / p:.2f}% + infl. {be:.2f}%", src, ver)
            continue
        e = c["equity"]
        dy = equity["dividend_yield"][aid]
        bb, g = e["net_buyback"][aid], e["real_growth"][aid]
        v = equity.get("valuation", {}).get(aid)
        val = v["value"] if v else 0.0
        val_txt = (f" + valuation {val:+.2f}% (CAPE {v['cape']:.1f} → {v['target']:.1f}, half-way to "
                   f"{v['anchor']:.1f}{', capped' if v['capped'] else ''})") if v else " + valuation 0"
        add(aid, dy["value"] + bb["value"] + g["value"] + val + be,
            "Dividend yield + net buybacks + real growth + valuation change + US expected inflation "
            "(constant real FX)",
            f"DY {dy['value']:.2f}% ({e['dividend_years']}y avg) + buybacks {bb['value']:+.2f}% + growth "
            f"{g['value']:.2f}%{val_txt} + infl. {be:.2f}%",
            f"Yahoo ETF distributions {dy['date']}; " + ("Shiller CAPE; " if v else "") + "manual (config)",
            verify=bb.get("verify", False) or g.get("verify", False),
            cross_check=f"earnings yield + inflation = {ey:.2f}% (P/E {p:.1f}); trailing 12m DY {dy['ttm']:.2f}%",
            valuation=val)
    dy, rg = man["reits_dividend_yield"], c["reits"]["real_growth"]
    add("reits", dy["value"] + be + rg, "Dividend yield + inflation + real growth",
        f"DY {dy['value']:.2f}% + infl. {be:.2f}% + growth {rg:.2f}%", dy["source"], dy.get("verify", False))
    add("gold", be, "No income: expected inflation (display only)", f"infl. {be:.2f}%", src_fred)
    add("commod", cash, "Collateral (cash) + zero roll yield (display only)", f"cash {cash:.2f}%", src_fred)
    df = pd.DataFrame(rows).T
    df["conditional"] = df["conditional"].astype(float)
    df["valuation"] = df["valuation"].astype(float)
    df["conditional_excess"] = df["conditional"] - cash
    return df


def build_cma(excess: pd.DataFrame, cfg_cma: dict, W_mkt: pd.DataFrame, fred: dict, fred_dates: dict,
              pe: dict, cash_method: str | None = None, cov: pd.DataFrame | None = None,
              equity: dict | None = None,
              blend_weight: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Blend equilibrium and conditional expected excess returns (both arithmetic) and return (cma, cov, info).

    W_mkt: market-cap (unadjusted) split matrix for the equilibrium market portfolio. `excess` should include the
    long-history proxies so the 20-year window is available. `cov` overrides the covariance (sensitivities).
    Conditional returns from yields and earnings yields are compound (geometric) returns; they are converted to
    arithmetic by adding half the variance before blending with the (arithmetic) equilibrium returns.
    """
    cc = cfg_cma["covariance"]
    cov_windows = None
    if cov is None:
        cov, cov_windows = blended_covariance(excess, cc["windows_months"], cc["window_weights"])
    eq = cfg_cma["equilibrium"]
    pi, info = equilibrium_excess(cov, W_mkt, eq["market_block_weights"], eq["market_sharpe"])
    cond = conditional_returns(cfg_cma, fred, fred_dates, pe, cash_method, equity)
    if "valuation" not in cond:
        cond = cond.assign(valuation=0.0)
    w = cfg_cma["blend_equilibrium_weight"] if blend_weight is None else blend_weight
    cash = float(cond.loc["cash", "conditional"])
    t = cond.reindex(cov.index).copy()
    t["equilibrium_excess"] = pi
    half_var = pd.Series(np.diag(cov) / 2 * 100, index=cov.index)          # sigma^2 / 2, in percent
    eq_only = [a for a in cfg_cma.get("equilibrium_only", []) if a in t.index]
    t["arith_adjustment"] = half_var.where(~t.index.isin(eq_only), 0.0)
    t["conditional_excess_arith"] = t["conditional_excess"] + t["arith_adjustment"]
    t["blended_excess"] = w * pi + (1 - w) * t["conditional_excess_arith"]
    t.loc[eq_only, "blended_excess"] = pi[eq_only]
    t["blend_rule"] = np.where(t.index.isin(eq_only), "Equilibrium only (no valuation anchor)",
                               f"{w:.0%} equilibrium + {1 - w:.0%} conditional")
    t["equilibrium"] = cash + pi
    t["blended"] = cash + t["blended_excess"]
    t["volatility"] = np.sqrt(np.diag(cov)) * 100
    t["blended_geometric"] = t["blended"] - half_var                         # compound-return equivalent
    t["blended_ex_valuation"] = t["blended"] - np.where(t.index.isin(eq_only), 0.0, (1 - w) * t["valuation"])
    cash_row = cond.loc[["cash"]].assign(equilibrium_excess=0.0, blended_excess=0.0, equilibrium=cash,
                                          blended=cash, volatility=0.0, conditional_excess=0.0,
                                          arith_adjustment=0.0, conditional_excess_arith=0.0,
                                          blended_geometric=cash, blended_ex_valuation=cash, valuation=0.0,
                                          blend_rule="Cash rate")
    t = pd.concat([t, cash_row])
    infl = fred.get("breakeven_10y")
    if infl is not None:                                                  # real = nominal − expected US CPI
        for col in ("blended", "blended_geometric", "equilibrium", "conditional"):
            t[f"{col}_real"] = t[col] - infl
    method = cash_method or cfg_cma["conditional"].get("cash_rate_method", "yield_minus_term_premium")
    info.update({"cash_rate": cash, "cash_method": CASH_METHODS[method], "cash_inputs": cond.loc["cash", "inputs"],
                 "blend_equilibrium_weight": w, "fred_dates": fred_dates, "cov_windows": cov_windows,
                 "expected_inflation": infl})
    return t, cov, info
