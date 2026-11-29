"""Dated input snapshots: every SAA/TAA run reads a frozen copy of its inputs, so reruns are identical.

A snapshot is a folder `data/inputs/<as_of>/` holding every cached download (Yahoo prices, FRED series,
Ken French data, Yahoo P/E) plus `manifest.json` (as-of date, creation time, last date of each FRED series).
Snapshots contain third-party data and stay local (git-ignored); the manifest is copied into model outputs.

    python scripts/snapshot_inputs.py      # download fresh data and create a new snapshot
    python scripts/run_saa.py              # rerun from the latest snapshot (no downloads)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from saataa.config import CACHE_DIR, ROOT
from saataa.data import sources

INPUTS_DIR = ROOT / "data" / "inputs"


def list_snapshots(base: Path = INPUTS_DIR) -> list[Path]:
    return sorted(p for p in base.glob("*") if (p / "manifest.json").exists()) if base.exists() else []


def manifest(snapshot: Path) -> dict:
    return json.loads((snapshot / "manifest.json").read_text())


def create_snapshot(as_of: str, series_dates: dict, base: Path = INPUTS_DIR, cache: Path = CACHE_DIR) -> Path:
    """Copy the live download cache into a new snapshot folder. Never overwrites an existing snapshot."""
    target, n = base / as_of, 2
    while target.exists():
        target, n = base / f"{as_of}_{n}", n + 1
    shutil.copytree(cache, target, ignore=shutil.ignore_patterns("shots"))
    meta = {"as_of": as_of, "created": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "fred_last_dates": series_dates,
            "note": "Yahoo P/E values are as of the creation date (no history is available)."}
    (target / "manifest.json").write_text(json.dumps(meta, indent=2))
    return target


def activate(name: str | None = None, base: Path = INPUTS_DIR) -> Path:
    """Freeze data loading on a snapshot (latest by default). Raises if none exists."""
    snaps = list_snapshots(base)
    if not snaps:
        raise FileNotFoundError(f"No input snapshot in {base}. Create one with: python scripts/snapshot_inputs.py")
    snap = base / name if name else snaps[-1]
    if not (snap / "manifest.json").exists():
        raise FileNotFoundError(f"Snapshot {snap} not found. Available: {[p.name for p in snaps]}")
    sources.use_cache(snap, frozen=True)
    return snap

