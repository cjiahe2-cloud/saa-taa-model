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

# Where cached downloads are read from. A frozen snapshot (see saataa.data.snapshot) never expires and never
# downloads: a missing series is an error, so a rerun from the same snapshot gives identical results.
_STATE = {"dir": CACHE_DIR, "frozen": False, "force_refresh": False, "ignore_expiry": False}


def cache_dir() -> Path:
    return _STATE["dir"]


def use_cache(path: Path, frozen: bool, force_refresh: bool = False, ignore_expiry: bool = False) -> None:
    """Point loaders at a cache folder.

    frozen: read-only snapshot. force_refresh: re-download everything. ignore_expiry: use cached files however old
    (download only what is missing), so an existing cache can be snapshotted as it is.
    """
    if frozen and force_refresh:
        raise ValueError("A frozen snapshot cannot be refreshed.")
    if force_refresh and ignore_expiry:
        raise ValueError("force_refresh and ignore_expiry are mutually exclusive.")
    _STATE.update(dir=Path(path), frozen=frozen, force_refresh=force_refresh, ignore_expiry=ignore_expiry)


def force_refresh() -> bool:
    return _STATE["force_refresh"]


def is_frozen() -> bool:
    return _STATE["frozen"]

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
    return cache_dir() / f"{safe}.csv"


def _read_cache(name: str, refresh: bool) -> pd.DataFrame | None:
    p = _cache_path(name)
    if is_frozen():
        if not p.exists():
            raise FileNotFoundError(f"'{name}' is not in input snapshot {cache_dir()}. "
                                    "Create a new snapshot: python scripts/snapshot_inputs.py")
        return pd.read_csv(p, index_col=0, parse_dates=True)
    if refresh or force_refresh() or not p.exists():
        return None
    if not _STATE["ignore_expiry"] and (time.time() - p.stat().st_mtime) / 3600 > CACHE_MAX_AGE_HOURS:
        return None
    return pd.read_csv(p, index_col=0, parse_dates=True)


def _write_cache(name: str, df: pd.DataFrame) -> None:
    if is_frozen():
        raise RuntimeError(f"Input snapshot {cache_dir()} is frozen: refusing to write '{name}'.")
    cache_dir().mkdir(parents=True, exist_ok=True)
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
    if is_frozen():
        missing = sorted(set(tickers) - set(cached.columns)) if cached is not None else tickers
        raise FileNotFoundError(f"Snapshot has no Yahoo prices for {missing}. "
                                "Create a new snapshot: python scripts/snapshot_inputs.py")
    if cached is not None:
        # Add only the missing tickers and cut them at the cached last month, so existing prices stay unchanged.
        missing = sorted(set(tickers) - set(cached.columns))
        new = _yahoo_download(missing).reindex(cached.index)
        monthly = pd.concat([cached, new], axis=1)
    else:
        monthly = _yahoo_download(tickers)
    _write_cache("yahoo_monthly", monthly)
    return monthly[tickers]


def _yahoo_download(tickers: list[str]) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, start="1985-01-01", interval="1d", auto_adjust=True,
                      progress=False, threads=True)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(tickers[0])
    return _drop_incomplete_month(raw.resample("ME").last())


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
    name = f"fred_{series_id}"
    cached = _read_cache(name, refresh)
    if cached is not None:
        return cached.iloc[:, 0]
    key = os.environ.get("FRED_API_KEY")
    if not key:
        return None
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
