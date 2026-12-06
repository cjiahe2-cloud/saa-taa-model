"""TAA decisions and signals: momentum, value, carry and a macro composite, each scored in standard-deviation units.

Every signal at month-end t uses only data available at t (macro and valuation data lagged by their publication
delay). Value is valuation-based (doc §2.5): the SAA's building-block expected excess return of the first leg minus
the second, rebuilt each month, compared with its own last 10 years. The old 5-year price reversal (`reversal`)
is kept only as a backtest comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from saataa.data import sources

SIGNALS = ["momentum", "value", "carry", "macro"]


# --------------------------------------------------------------------------------------------- decisions
def decision_matrix(decisions: dict, W: pd.DataFrame) -> pd.DataFrame:
    """Pair weights P (decision x asset): +long leg, -short leg, each leg summing to 1.

    A {block: b} leg uses the SAA's within-block split (Stage 1); an {assets: {...}} leg uses the given weights.
    """
    P = pd.DataFrame(0.0, index=list(decisions), columns=W.index)
    for k, d in decisions.items():
        for side, sign in (("long", 1.0), ("short", -1.0)):
            leg = d[side]
            w = W[leg["block"]] if "block" in leg else pd.Series(leg["assets"], dtype=float)
            w = w[w > 0] / w[w > 0].sum()
            P.loc[k, w.index] += sign * w.values
    return P


def pair_weights(P: pd.DataFrame, available: pd.Series, min_coverage: float = 0.5) -> pd.DataFrame:
    """Pair weights using only assets with data: each leg is renormalised over its available members.

    A decision is switched off (row of zeros) if either leg has less than `min_coverage` of its weight available
    (e.g. before 2013 the government bond leg runs without the ex-US hedged ETF).
    """
    avail = available.reindex(P.columns).fillna(False).astype(float)
    out = P * 0.0
    for k, p in P.iterrows():
        row = pd.Series(0.0, index=P.columns)
        ok = True
        for sign in (1.0, -1.0):
            leg = (p * sign).clip(lower=0)
            cov = float((leg * avail).sum())
            if cov < min_coverage:
                ok = False
                break
            row += sign * leg * avail / cov
        if ok:
            out.loc[k] = row
    return out


def pair_returns(P: pd.DataFrame, returns: pd.DataFrame, min_coverage: float = 0.5) -> pd.DataFrame:
    """Monthly long-minus-short return per decision, legs renormalised over the assets with data that month."""
    r = returns.reindex(columns=P.columns)
    rows = {}
    for t, rt in r.iterrows():
        Pt = pair_weights(P, rt.notna(), min_coverage)
        val = Pt @ rt.fillna(0.0)
        rows[t] = val.where(Pt.abs().sum(axis=1) > 0)
    return pd.DataFrame(rows).T.reindex(columns=P.index)


def pair_vol(pr: pd.DataFrame, window: int) -> pd.DataFrame:
    """Annualised rolling volatility of each pair (needs at least two thirds of the window)."""
    return pr.rolling(window, min_periods=int(window * 2 / 3)).std() * np.sqrt(12)


# --------------------------------------------------------------------------------------------- helpers
def zscore(x: pd.DataFrame | pd.Series, window: int, min_periods: int):
    """Z-score vs the trailing window (inclusive of t: data known at t)."""
    m = x.rolling(window, min_periods=min_periods).mean()
    s = x.rolling(window, min_periods=min_periods).std()
    return (x - m) / s


def _sum_window(pr: pd.DataFrame, start_lag: int, end_lag: int) -> pd.DataFrame:
    """Sum of returns from t-end_lag+1 .. t-start_lag (all observations required)."""
    n = end_lag - start_lag
    return pr.shift(start_lag).rolling(n, min_periods=n).sum()


# --------------------------------------------------------------------------------------------- signals
def momentum(pr: pd.DataFrame, vol: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Relative return over the last `lookback` months, divided by its expected volatility."""
    return _sum_window(pr, 0, lookback) / (vol * np.sqrt(lookback / 12))


def reversal(pr: pd.DataFrame, vol: pd.DataFrame, long_months: int, skip_months: int) -> pd.DataFrame:
    """Old value proxy, 5-year reversal: minus the risk-adjusted relative return over t-long+1 .. t-skip."""
    n = long_months - skip_months
    return -_sum_window(pr, skip_months, long_months) / (vol * np.sqrt(n / 12))


def _leg(spec, inputs: dict[str, pd.Series], index: pd.DatetimeIndex) -> pd.Series:
    """Weighted average of input series for one leg; a list means equal weights. NaN unless all are available."""
    w = {k: 1.0 for k in spec} if isinstance(spec, list) else {k: float(v) for k, v in spec.items()}
    if not w:
        return pd.Series(0.0, index=index)
    x = sum(inputs[k].reindex(index) * v for k, v in w.items())
    return x / sum(w.values())


def value_inputs(fred: dict[str, pd.Series], cape: pd.Series, dist: pd.DataFrame, lag: int) -> dict[str, pd.Series]:
    """Valuation building blocks (%, month-end), as known at each month-end.

    CAPE_EY: Shiller CAPE earnings yield (100 / CAPE); REAL_10Y: 10Y Treasury - Cleveland Fed 10Y expected inflation;
    EXPINF_10Y: expected inflation; BREAKEVEN_10Y: 10Y breakeven; TP_<m>: Kim-Wright term premium at m years
    (linear interpolation, as in the SAA); DY_<ticker>: trailing 12-month distribution yield (unadjusted price).
    CAPE, expected inflation and term premia are lagged `lag` months for publication delay.
    """
    me = lambda x: x.resample("ME").last()      # noqa: E731
    expinf = me(fred["EXPINF10YR"]).shift(lag)
    out = {"CAPE_EY": (100 / me(cape)).shift(lag),
           "REAL_10Y": me(fred["DGS10"]) - expinf,
           "EXPINF_10Y": expinf,
           "BREAKEVEN_10Y": me(fred["T10YIE"])}
    tp = {m: me(fred["THREEFYTP10" if m == 10 else f"THREEFYTP{m}"]).shift(lag) for m in range(1, 11)}
    for m in (2, 8.5):
        lo, hi = int(np.floor(m)), int(np.ceil(m))
        out[f"TP_{m:g}"] = tp[lo] if lo == hi else tp[lo] + (tp[hi] - tp[lo]) * (m - lo)
    for t in sorted({c.split("|")[0] for c in dist.columns}):
        div, px = dist[f"{t}|div"], dist[f"{t}|close"]
        ttm = div.rolling(12, min_periods=12).sum().where(px.notna().rolling(12, min_periods=12).sum() == 12)
        out[f"DY_{t}"] = 100 * ttm / px
    return out


def value(value_cfg: dict, inputs: dict[str, pd.Series], index: pd.DatetimeIndex, decisions: list[str],
          window: int, min_periods: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Valuation gap of first over second leg (expected excess return, %), and its z-score vs its own history."""
    raw = pd.DataFrame(np.nan, index=index, columns=decisions)
    for k, spec in value_cfg["decisions"].items():
        if k in decisions:
            raw[k] = _leg(spec["plus"], inputs, index) - _leg(spec["minus"], inputs, index)
    return raw, zscore(raw, window, min_periods)


def carry(carry_cfg: dict, fred: dict[str, pd.Series], index: pd.DatetimeIndex, decisions: list[str],
          window: int, min_periods: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yield advantage of long over short leg (%), and its z-score vs its own history."""
    raw = pd.DataFrame(np.nan, index=index, columns=decisions)
    for k, spec in carry_cfg.items():
        if k not in decisions:
            continue
        x = pd.Series(0.0, index=index)
        for s in spec.get("plus", []):
            x = x + fred[s].reindex(index)
        for s in spec.get("minus", []):
            x = x - fred[s].reindex(index)
        raw[k] = x
    return raw, zscore(raw, window, min_periods)


def macro_indicator(series: pd.Series, transform: str, lag: int) -> pd.Series:
    if transform == "level":
        x = series
    elif transform == "yoy_change_6m":
        yoy = series.pct_change(12, fill_method=None) * 100
        x = yoy - yoy.shift(6)
    elif transform.startswith("change_"):
        x = series.diff(int(transform.split("_")[1].rstrip("m")))
    else:
        raise ValueError(f"unknown transform {transform}")
    return x.shift(lag)


def macro(macro_cfg: dict, fred: dict[str, pd.Series], index: pd.DatetimeIndex, decisions: list[str],
          window: int, min_periods: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Indicator z-scores (month x indicator) and the macro score per decision = mean of sign x z.

    The score is rescaled to unit variance by the number of indicators it uses, assuming they are independent.
    """
    ind = macro_cfg["indicators"]
    z = pd.DataFrame({i: zscore(macro_indicator(fred[spec["series"]], spec["transform"], spec["lag"])
                                .reindex(index), window, min_periods) for i, spec in ind.items()})
    names = list(ind)
    out = pd.DataFrame(np.nan, index=index, columns=decisions)
    for k in decisions:
        signs = np.array(macro_cfg["signs"].get(k, [0] * len(names)), float)
        used = signs != 0
        if not used.any():
            continue
        out[k] = (z[names].values[:, used] * signs[used]).sum(axis=1) / np.sqrt(used.sum())
        out.loc[z[np.array(names)[used]].isna().any(axis=1), k] = np.nan
    return z, out


def build_signals(pr: pd.DataFrame, fred: dict[str, pd.Series], cfg: dict,
                  vinputs: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    """All four signal panels (month x decision), clipped to +/- clip."""
    s = cfg["signals"]
    vol = pair_vol(pr, s["pair_vol_window_months"])
    decisions = list(pr.columns)
    zw, zm = s["zscore_window_months"], s["zscore_min_months"]
    out = {
        "momentum": momentum(pr, vol, s["momentum"]["lookback_months"]),
        "value": value(s["value"], vinputs, pr.index, decisions, zw, zm)[1],
        "carry": carry(s["carry"], fred, pr.index, decisions, zw, zm)[1],
        "macro": macro(s["macro"], fred, pr.index, decisions, zw, zm)[1],
    }
    return {k: v.clip(-s["clip"], s["clip"]) for k, v in out.items()}


def reversal_signal(pr: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The old value proxy (5-year reversal), clipped: backtest comparison only."""
    s = cfg["signals"]
    vol = pair_vol(pr, s["pair_vol_window_months"])
    r = s["reversal"]
    return reversal(pr, vol, r["long_months"], r["skip_months"]).clip(-s["clip"], s["clip"])


def outcomes(pr: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    """Next month's risk-adjusted pair return, aligned to the signal date t (known at t+1)."""
    return pr.shift(-1) / (vol / np.sqrt(12))


def load_value_inputs(cfg: dict, fred: dict[str, pd.Series], refresh: bool = False) -> dict[str, pd.Series]:
    """Valuation inputs for the value signal: FRED (already loaded), Shiller CAPE and ETF distributions."""
    tickers = sorted({k[3:] for spec in cfg["signals"]["value"]["decisions"].values()
                      for leg in (spec["plus"], spec["minus"]) for k in leg if k.startswith("DY_")})
    dist = sources.yahoo_distributions(tickers, refresh=refresh)
    dist = dist[[c for c in dist.columns if c.split("|")[0] in tickers]]
    return value_inputs(fred, sources.shiller_cape(refresh=refresh), dist, cfg["signals"]["value"]["lag_months"])


def load_fred(cfg: dict, refresh: bool = False) -> dict[str, pd.Series]:
    """FRED series used by the TAA signals (carry, macro and value), plus realised CPI inflation lagged one month."""
    ids = {s for spec in cfg["signals"]["carry"].values() for s in spec["plus"] + spec["minus"]}
    ids |= {spec["series"] for spec in cfg["signals"]["macro"]["indicators"].values()}
    ids |= {"CPIAUCSL", "DGS10", "EXPINF10YR", "T10YIE", "THREEFYTP10"} | {f"THREEFYTP{m}" for m in range(1, 10)}
    ids.discard("CPI_YOY")
    fred = {}
    for s in sorted(ids):
        x = sources.fred_series(s, refresh=refresh)
        if x is None:
            raise SystemExit("FRED_API_KEY is not set: the TAA signals need FRED data (see README).")
        fred[s] = x
    # realised CPI inflation, lagged one month for publication delay
    fred["CPI_YOY"] = (fred["CPIAUCSL"].pct_change(12, fill_method=None) * 100).shift(1)
    return fred
