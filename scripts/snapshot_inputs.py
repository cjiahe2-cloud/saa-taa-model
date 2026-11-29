"""Download every input the SAA and TAA need and freeze it as a dated snapshot in data/inputs/<as_of>/.

Usage:
    python scripts/snapshot_inputs.py               # re-download everything, then snapshot
    python scripts/snapshot_inputs.py --from-cache  # snapshot the current download cache without downloading

The as-of date is the common month-end of the CMA's FRED series (the earliest of their last dates).
run_saa.py and run_taa.py then read only from the latest snapshot (or --snapshot NAME), so reruns are identical.
"""
from __future__ import annotations

import argparse

from saataa.config import CACHE_DIR, load_universe, load_yaml
from saataa.data import snapshot, sources
from saataa.data.returns import build_asset_returns
from saataa.factors.macro import build_macro_factors
from saataa.saa.cma import fred_last_dates, latest_fred, yahoo_trailing_pe
from saataa.taa.signals import load_fred


def main(from_cache: bool = False) -> None:
    # --from-cache: keep cached files however old (download only what is missing); otherwise re-download all.
    sources.use_cache(CACHE_DIR, frozen=False, force_refresh=not from_cache, ignore_expiry=from_cache)
    uni, saa_cfg, taa_cfg = load_universe(), load_yaml("saa.yaml"), load_yaml("taa.yaml")
    tickers = sorted({a["ticker"] for a in uni["assets"]} | set(uni["factor_series"]))

    # Touch every loader both pipelines use, so the cache holds a complete, consistent set.
    raw = sources.yahoo_monthly(tickers)
    returns, _ = build_asset_returns(uni, raw)                        # Ken French + FRED backfills
    build_macro_factors(raw, returns, {"factors": saa_cfg["factor_risk"]["factors"]})
    cma_series = saa_cfg["cma"]["conditional"]["fred"]
    _, dates = latest_fred(cma_series)
    yahoo_trailing_pe({a["id"]: a["ticker"] for a in uni["assets"] if a["id"] in ("us_eq", "eu_eq", "jp_eq", "em_eq")})
    load_fred(taa_cfg)

    as_of = next(iter(dates.values()))
    snap = snapshot.create_snapshot(as_of, fred_last_dates(cma_series))
    print(f"Snapshot created: {snap}  (as of {as_of}; "
          f"{'from existing cache' if from_cache else 'freshly downloaded'})")
    print("Next: python scripts/run_saa.py && python scripts/run_taa.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-cache", action="store_true",
                    help="snapshot the current download cache without re-downloading")
    main(ap.parse_args().from_cache)
