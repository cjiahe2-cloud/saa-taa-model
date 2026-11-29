"""Download every input the SAA and TAA need and freeze it as a dated snapshot in data/inputs/<as_of>/.

Usage:
    python scripts/snapshot_inputs.py               # re-download everything, then snapshot
    python scripts/snapshot_inputs.py --from-cache  # snapshot the current download cache without downloading
    python scripts/snapshot_inputs.py --extend NAME # copy snapshot NAME, add only inputs it lacks (new series)

The as-of date is the common month-end of the CMA's FRED series (the earliest of their last dates).
run_saa.py and run_taa.py then read only from the latest snapshot (or --snapshot NAME), so reruns are identical.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from saataa.config import CACHE_DIR, load_universe, load_yaml
from saataa.data import snapshot, sources
from saataa.data.returns import build_asset_returns
from saataa.factors.macro import build_macro_factors
from saataa.saa.cma import fred_last_dates, latest_fred, yahoo_trailing_pe
from saataa.taa.signals import load_fred


def main(from_cache: bool = False, extend: str | None = None) -> None:
    # --from-cache: keep cached files however old (download only what is missing); otherwise re-download all.
    # --extend NAME: copy snapshot NAME and add only the inputs it lacks (existing data unchanged).
    cache, note = CACHE_DIR, None
    if extend:
        cache = Path(tempfile.mkdtemp(prefix="snap_extend_"))
        shutil.copytree(snapshot.INPUTS_DIR / extend, cache, dirs_exist_ok=True)
        (cache / "manifest.json").unlink(missing_ok=True)
        from_cache, note = True, f"Extension of snapshot {extend}: same data, plus inputs added since."
    sources.use_cache(cache, frozen=False, force_refresh=not from_cache, ignore_expiry=from_cache)
    uni, saa_cfg, taa_cfg = load_universe(), load_yaml("saa.yaml"), load_yaml("taa.yaml")
    tickers = sorted({a["ticker"] for a in uni["assets"]} | set(uni["factor_series"])
                     | set(uni.get("long_history_series", [])))

    # Touch every loader both pipelines use, so the cache holds a complete, consistent set.
    raw = sources.yahoo_monthly(tickers)
    returns, _ = build_asset_returns(uni, raw)                        # Ken French + FRED backfills
    build_macro_factors(raw, returns, {"factors": saa_cfg["factor_risk"]["factors"]})
    cma_series = saa_cfg["cma"]["conditional"]["fred"]
    _, dates = latest_fred(cma_series)
    eq = {a["id"]: a["ticker"] for a in uni["assets"] if a["id"] in ("us_eq", "eu_eq", "jp_eq", "em_eq")}
    yahoo_trailing_pe(eq)
    sources.yahoo_distributions(sorted(eq.values()))                  # equity dividend yields (Stage B2)
    sources.shiller_cape()                                            # US CAPE (Stage B2)
    sources.fred_series(saa_cfg["cma"]["conditional"]["expected_inflation_crosscheck"])
    load_fred(taa_cfg)

    as_of = next(iter(dates.values()))
    snap = snapshot.create_snapshot(as_of, fred_last_dates(cma_series), cache=cache)
    if note:
        m = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        m["note"] = note
        (snap / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"Snapshot created: {snap}  (as of {as_of}; "
          f"{'from existing cache' if from_cache else 'freshly downloaded'})")
    print("Next: python scripts/run_saa.py && python scripts/run_taa.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-cache", action="store_true",
                    help="snapshot the current download cache without re-downloading")
    ap.add_argument("--extend", metavar="NAME", help="copy snapshot NAME and add only the inputs it lacks")
    a = ap.parse_args()
    main(a.from_cache, a.extend)
