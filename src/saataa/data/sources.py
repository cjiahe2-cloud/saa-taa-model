"""Raw data loaders: Yahoo Finance, Ken French data library, FRED (optional, needs FRED_API_KEY).

All loaders return month-end indexed DataFrames and cache to data/cache as CSV.
"""
from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from saataa.config import CACHE_DIR

CACHE_MAX_AGE_HOURS = 24

KF_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
KF_FILES = {
    "US": "F-F_Research_Data_Factors_CSV.zip",
    "Developed": "Developed_3_Factors_CSV.zip",
    "Europe": "Europe_3_Factors_CSV.zip",
    "Japan": "Japan_3_Factors_CSV.zip",
    "AsiaPacExJapan": "Asia_Pacific_ex_Japan_3_Factors_CSV.zip",
    "Emerging": "Emerging_5_Factors_CSV.zip",
}


def _cache_path(name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return CACHE_DIR / f"{safe}.csv"


def _read_cache(name: str, refresh: bool) -> pd.DataFrame | None:
    p = _cache_path(name)
    if refresh or not p.exists():
        return None
    if (time.time() - p.stat().st_mtime) / 3600 > CACHE_MAX_AGE_HOURS:
        return None
    return pd.read_csv(p, index_col=0, parse_dates=True)


def _write_cache(name: str, df: pd.DataFrame) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(_cache_path(name))


def _drop_incomplete_month(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the current calendar month: its 'month-end' value is not final yet."""
    current = pd.Timestamp.today().to_period("M").to_timestamp("M")
    return df[df.index < current]


def yahoo_monthly(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Month-end adjusted close (total return for ETFs; level for indices/yields/FX)."""
    cached = _read_cache("yahoo_monthly", refresh)
    if cached is not None and set(tickers) <= set(cached.columns):
        return cached[tickers]
    import yfinance as yf

    raw = yf.download(tickers, start="1985-01-01", interval="1d", auto_adjust=True,
                      progress=False, threads=True)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(tickers[0])
    monthly = raw.resample("ME").last()
    monthly = _drop_incomplete_month(monthly)
    _write_cache("yahoo_monthly", monthly)
    return monthly[tickers]


def ken_french_market(region: str, refresh: bool = False) -> pd.DataFrame:
    """Monthly market excess return (Mkt-RF) and RF, in decimals, USD."""
    name = f"kf_{region}"
    cached = _read_cache(name, refresh)
    if cached is not None:
        return cached
    resp = requests.get(KF_BASE + KF_FILES[region], timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    rows, header = [], None
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if header is None and len(parts) > 1 and parts[1].replace("-", "").lower().startswith("mkt"):
            header = parts
            continue
        if header is not None:
            if len(parts[0]) == 6 and parts[0].isdigit():
                rows.append(parts)
            elif rows:  # first monthly block finished (annual block follows)
                break
    df = pd.DataFrame(rows, columns=["date"] + header[1:])
    df.index = pd.to_datetime(df.pop("date"), format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.astype(float) / 100.0
    df = df.rename(columns={c: "Mkt-RF" for c in df.columns if c.replace("-", "").lower() == "mktrf"})
    out = df[["Mkt-RF", "RF"]]
    _write_cache(name, out)
    return out


def fred_series(series_id: str, refresh: bool = False) -> pd.Series | None:
    """Month-end FRED series via the official API. Returns None if FRED_API_KEY is not set."""
    key = os.environ.get("FRED_API_KEY")
    if not key:
        return None
    name = f"fred_{series_id}"
    cached = _read_cache(name, refresh)
    if cached is not None:
        return cached.iloc[:, 0]
    resp = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={"series_id": series_id, "api_key": key, "file_type": "json"},
        timeout=60,
    )
    resp.raise_for_status()
    obs = pd.DataFrame(resp.json()["observations"])
    s = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values,
                  index=pd.to_datetime(obs["date"]), name=series_id).dropna()
    s = s.resample("ME").last()
    s = _drop_incomplete_month(s.to_frame()).iloc[:, 0]
    _write_cache(name, s.to_frame())
    return s
