"""Stage A: reproducible input snapshots, common as-of date, convergence flags, no silent zeros, market-cap
splits for equilibrium."""
import json

import numpy as np
import pandas as pd
import pytest

from saataa.data import snapshot, sources
from saataa.saa import cma
from saataa.saa.cma import split_matrix
from saataa.saa.hierarchical import block_inputs


@pytest.fixture
def restore_sources():
    state = dict(sources._STATE)
    yield
    sources._STATE.update(state)


def _write_series(folder, sid, dates, values):
    folder.mkdir(parents=True, exist_ok=True)
    pd.Series(values, index=pd.to_datetime(dates), name=sid).to_frame().to_csv(folder / f"fred_{sid}.csv")


def test_frozen_snapshot_reads_without_expiry_and_never_downloads(tmp_path, restore_sources, monkeypatch):
    cache = tmp_path / "cache"
    _write_series(cache, "X", ["2026-09-30", "2026-10-31"], [1.0, 2.0])
    snap = snapshot.create_snapshot("2026-10-31", {"X": "2026-10-31"}, base=tmp_path / "inputs", cache=cache)
    assert snapshot.manifest(snap)["as_of"] == "2026-10-31"

    monkeypatch.delenv("FRED_API_KEY", raising=False)          # no key needed: nothing is downloaded
    snapshot.activate(base=tmp_path / "inputs")
    first = sources.fred_series("X")
    assert first.iloc[-1] == 2.0
    assert sources.fred_series("X").equals(first)               # identical on rerun
    with pytest.raises(FileNotFoundError):
        sources.fred_series("MISSING")                         # missing series is an error, not a download
    with pytest.raises(RuntimeError):
        sources._write_cache("Y", first.to_frame())            # a snapshot is read-only


def test_create_snapshot_never_overwrites(tmp_path):
    cache = tmp_path / "cache"
    _write_series(cache, "X", ["2026-10-31"], [1.0])
    a = snapshot.create_snapshot("2026-10-31", {}, base=tmp_path / "inputs", cache=cache)
    b = snapshot.create_snapshot("2026-10-31", {}, base=tmp_path / "inputs", cache=cache)
    assert a != b and a.exists() and b.exists()
    assert snapshot.list_snapshots(tmp_path / "inputs")[-1] == b


def test_latest_fred_uses_one_common_date(tmp_path, restore_sources):
    folder = tmp_path / "snap"
    _write_series(folder, "FAST", ["2026-09-30", "2026-10-31"], [4.0, 5.0])
    _write_series(folder, "LAGGED", ["2026-08-31", "2026-09-30"], [0.5, 0.6])
    (folder / "manifest.json").write_text(json.dumps({"as_of": "x"}))
    sources.use_cache(folder, frozen=True)
    vals, dates = cma.latest_fred({"fast": "FAST", "lagged": "LAGGED"})
    assert set(dates.values()) == {"2026-09-30"}               # the lagged series sets the common date
    assert vals == {"fast": 4.0, "lagged": 0.6}                # FAST taken at Sep, not its newer Oct value


def test_equilibrium_splits_ignore_adjustments():
    blocks = {"eq": {"assets": {"a": {"split": 0.5, "adjustment": 0.5}, "b": {"split": 0.5}}}}
    assert split_matrix(blocks).loc["a", "eq"] == pytest.approx(1 / 3)
    assert split_matrix(blocks, adjusted=False).loc["a", "eq"] == pytest.approx(0.5)


def test_block_inputs_rejects_missing_expected_return():
    ids = ["a", "b"]
    W = pd.DataFrame({"eq": [0.5, 0.5]}, index=ids)
    cov = pd.DataFrame(np.eye(2) * 0.04, index=ids, columns=ids)
    with pytest.raises(ValueError, match="no expected return"):
        block_inputs(W, cov, pd.Series({"a": 3.0}))            # 'b' is held but has no expected return
    with pytest.raises(ValueError, match="no covariance"):
        block_inputs(pd.DataFrame({"eq": [1.0]}, index=["c"]), cov, pd.Series({"c": 1.0}))


def test_ignore_expiry_uses_old_cache_without_downloading(tmp_path, restore_sources, monkeypatch):
    import os, time
    cache = tmp_path / "cache"
    _write_series(cache, "OLD", ["2026-10-31"], [7.0])
    old = time.time() - 30 * 24 * 3600                          # 30 days old: past the 24h expiry
    os.utime(cache / "fred_OLD.csv", (old, old))
    monkeypatch.delenv("FRED_API_KEY", raising=False)           # a download attempt would return None
    sources.use_cache(cache, frozen=False, ignore_expiry=True)
    assert sources.fred_series("OLD").iloc[-1] == 7.0
    sources.use_cache(cache, frozen=False)                      # normal mode: expired, would re-download
    assert sources.fred_series("OLD") is None
