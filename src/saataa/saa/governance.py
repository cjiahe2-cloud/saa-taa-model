"""Stage E2: governance rules for the SAA (stated policy; rebalancing is not simulated in the risk analysis).

- rebalancing_ranges: the allowed range around each block's SAA weight
- rebalance: the trades the rule prescribes for a drifted portfolio (halfway back for blocks outside their range)
- review_triggers: whether a refreshed run calls for an early SAA review
"""
from __future__ import annotations

import pandas as pd


def rebalancing_ranges(saa_blocks: pd.Series, cfg: dict) -> pd.DataFrame:
    """Range per block: `wide_blocks` get ±wide_pp; other blocks ±min(band_pp, band_relative × SAA weight);
    blocks with zero SAA weight may hold up to zero_weight_max_pp (operational). Weights and output in %."""
    rows = {}
    for b, w in saa_blocks.items():
        w = float(w) * 100
        if w <= 1e-9:
            band, lo, hi, rule = cfg["zero_weight_max_pp"], 0.0, cfg["zero_weight_max_pp"], "zero SAA weight"
        elif b in cfg["wide_blocks"]:
            band, rule = cfg["wide_pp"], f"±{cfg['wide_pp']:g}pp"
            lo, hi = w - band, w + band
        else:
            band = min(cfg["band_pp"], cfg["band_relative"] * w)
            rule = f"±{cfg['band_pp']:g}pp" if band == cfg["band_pp"] else f"±{cfg['band_relative']:.0%} of weight"
            lo, hi = w - band, w + band
        rows[b] = {"saa_weight": w, "band_pp": band, "lower": max(lo, 0.0), "upper": hi, "rule": rule}
    return pd.DataFrame(rows).T.rename_axis("block")


def rebalance(current: pd.Series, target: pd.Series, ranges: pd.DataFrame, fraction: float = 0.5) -> pd.Series:
    """Trades (in %, summing to zero) that move each block outside its range `fraction` of the way back to target.
    The net amount is taken from / given to the in-range blocks in proportion to their own gap to target (only
    blocks on the side that needs it), capped at that gap; any remainder is spread by target weight."""
    cur, tgt = current.astype(float), target.reindex(current.index).astype(float)
    lo, hi = ranges["lower"].reindex(cur.index).astype(float), ranges["upper"].reindex(cur.index).astype(float)
    out = (cur < lo - 1e-9) | (cur > hi + 1e-9)
    trade = pd.Series(0.0, index=cur.index)
    trade[out] = fraction * (tgt[out] - cur[out])
    net = -trade.sum()                         # > 0: in-range blocks must receive this much
    if abs(net) > 1e-12:
        gap = (tgt - cur)[~out]
        side = gap.clip(lower=0) if net > 0 else (-gap).clip(lower=0)
        take = min(abs(net), side.sum())
        if take > 0:
            trade[~out] += (side / side.sum() * take) * (1 if net > 0 else -1)
        rest = abs(net) - take
        if rest > 1e-12:
            share = tgt[~out] / tgt[~out].sum() if tgt[~out].sum() > 0 else pd.Series(1 / (~out).sum(), gap.index)
            trade[~out] += share * rest * (1 if net > 0 else -1)
    return trade


def drift(target: pd.Series, block: str, move_pp: float) -> pd.Series:
    """A drifted portfolio (in %): `block` moves by move_pp, the other blocks shrink or grow in proportion."""
    t = target.astype(float).copy()
    others = t.drop(block)
    t[block] += move_pp
    t[others.index] = others * (100 - t[block]) / others.sum()
    return t


def review_triggers(previous: pd.Series | None, proposed: pd.Series, stats: dict, cfg: dict) -> pd.DataFrame:
    """Early-review triggers. previous/proposed: block weights (decimals); stats: tracking_error (decimal),
    te_budget, equity_beta, reference_beta. A missing previous run means no comparison."""
    rows = []
    if previous is not None:
        ch = (proposed - previous.reindex(proposed.index).fillna(0.0)).abs() * 100
        rows.append({"trigger": f"Any block weight moves > {cfg['block_change_pp']:g}pp vs the previous run",
                     "value": f"{ch.max():.1f}pp ({ch.idxmax()})", "triggered": bool(ch.max() > cfg["block_change_pp"])})
    else:
        rows.append({"trigger": f"Any block weight moves > {cfg['block_change_pp']:g}pp vs the previous run",
                     "value": "no previous run", "triggered": False})
    rows.append({"trigger": "Tracking error vs reference above budget",
                 "value": f"{stats['tracking_error'] * 100:.2f}% vs {stats['te_budget'] * 100:.1f}%",
                 "triggered": bool(stats["tracking_error"] > stats["te_budget"] + 1e-6)})
    rows.append({"trigger": "Equity beta above the reference's",
                 "value": f"{stats['equity_beta']:.3f} vs {stats['reference_beta']:.3f}",
                 "triggered": bool(stats["equity_beta"] > stats["reference_beta"] + 1e-6)})
    return pd.DataFrame(rows)
