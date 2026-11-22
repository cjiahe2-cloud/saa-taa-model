"""Four investable macro factors (doc §2.3): growth, duration, inflation, defensiveness.

All factors are monthly excess returns of tradeable long/short portfolios. Composite factors are built from
legs that are vol-scaled and orthogonalised using only information available at the time (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from saataa.data import sources
from saataa.data.returns import cash_return, constant_maturity_return


def _vol_scale(leg: pd.Series, target_annual_vol: float, min_obs: int = 24) -> pd.Series:
    """Scale a return series to a target vol using trailing (lagged) 36m volatility."""
    vol = leg.rolling(36, min_periods=min_obs).std().shift(1) * np.sqrt(12)
    return leg * (target_annual_vol / vol)


def _composite(legs: dict[str, pd.Series], target_vol: float) -> pd.Series:
    scaled = pd.DataFrame({k: _vol_scale(v, target_vol) for k, v in legs.items()})
    return scaled.mean(axis=1, skipna=True).where(scaled.notna().any(axis=1))


def orthogonalise(y: pd.Series, X: pd.DataFrame, min_obs: int = 24) -> pd.Series:
    """Residual of y on X using expanding-window betas estimated up to t-1 (no look-ahead)."""
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    out = pd.Series(np.nan, index=y.index)
    for i in range(min_obs, len(df)):
        hist = df.iloc[:i]
        Xh = hist[X.columns].values
        beta, *_ = np.linalg.lstsq(Xh - Xh.mean(0), hist["y"].values - hist["y"].mean(), rcond=None)
        row = df.iloc[i]
        out[df.index[i]] = row["y"] - row[X.columns].values @ beta
    return out


def _fx_return(fx_per_usd: pd.Series) -> pd.Series:
    """Return to a USD investor holding the foreign currency (spot only; carry ignored in Phase 1)."""
    return fx_per_usd.shift(1) / fx_per_usd - 1.0


def build_macro_factors(raw: pd.DataFrame, asset_returns: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fc = cfg["factors"]
    tv, mo = fc["leg_vol_target"], fc["orth_min_obs"]
    cash = cash_return(raw["^IRX"])

    # Growth: global equity excess return (ACWI ETF, Ken French developed markets before 2008)
    kf_dev = sources.ken_french_market("Developed")["Mkt-RF"].reindex(raw.index)
    acwi = raw["ACWI"].pct_change(fill_method=None) - cash
    growth = acwi.combine_first(kf_dev)

    # Duration: 10Y constant-maturity Treasury excess return
    duration = constant_maturity_return(raw["^TNX"], 10) - cash

    # Inflation: breakeven (TIPS minus nominal Treasuries) + commodities, orthogonalised to growth & duration
    breakeven = asset_returns["tips"] - asset_returns["ust_int"]
    commodities = asset_returns["commod"] - cash
    infl_raw = _composite({"breakeven": breakeven, "commodities": commodities}, tv)

    # Defensiveness: safe-haven basket (gold, JPY, CHF), orthogonalised to growth, duration and the broad USD.
    # Without the USD control the basket mostly measures dollar weakness (EM equities would look "defensive");
    # without the duration control it double-counts the bond hedge.
    jpy, chf = raw["JPY=X"], raw["CHF=X"]
    for col, fred_id in (("jpy", "DEXJPUS"), ("chf", "DEXSZUS")):
        f = sources.fred_series(fred_id)
        if f is not None:
            if col == "jpy":
                jpy = jpy.combine_first(f.reindex(raw.index))
            else:
                chf = chf.combine_first(f.reindex(raw.index))
    defn_raw = _composite({
        "gold": asset_returns["gold"] - cash,
        "jpy": _fx_return(jpy),
        "chf": _fx_return(chf),
    }, tv)

    base = pd.DataFrame({"growth": growth, "duration": duration})
    inflation = orthogonalise(infl_raw, base, mo)
    usd = raw["DX-Y.NYB"].pct_change(fill_method=None).rename("usd")
    defensiveness = orthogonalise(defn_raw, pd.concat([base, usd], axis=1), mo)

    factors = pd.DataFrame({"growth": growth, "duration": duration,
                            "inflation": inflation, "defensiveness": defensiveness})
    return factors.dropna()
