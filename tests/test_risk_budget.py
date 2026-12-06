import numpy as np
import pandas as pd
import pytest

from saataa.saa.risk_budget import LAYERS, block_active_risk, layer_table

A = ["eq", "bd", "gold", "cash"]
TOTAL = "Total (live portfolio)"


def _cov():
    vol = np.array([0.16, 0.06, 0.15, 0.0])
    corr = np.array([[1, -0.2, 0.1, 0], [-0.2, 1, 0.2, 0], [0.1, 0.2, 1, 0], [0, 0, 0, 1]])
    return pd.DataFrame(corr * np.outer(vol, vol), index=A, columns=A)


def _s(*w):
    return pd.Series(w, index=A)


REF, SAA, TAA = _s(0.6, 0.4, 0, 0), _s(0.5, 0.35, 0.1, 0.05), _s(0.55, 0.3, 0.1, 0.05)
MU = _s(7.0, 4.5, 5.0, 4.0)
EQ = _s(1, 0, 0, 0)
BUD = {LAYERS[1]: 0.02, LAYERS[2]: 0.02}


def test_layers_add_up():
    t = layer_table(_cov(), MU, REF, SAA, TAA, EQ, BUD)
    S = _cov()
    assert t.loc[LAYERS, "contribution_to_total_vol"].sum() == pytest.approx(np.sqrt(TAA @ S @ TAA) * 100)
    te = np.sqrt((TAA - REF) @ S @ (TAA - REF)) * 100
    assert t.loc[LAYERS[1:], "contribution_to_active_risk"].sum() == pytest.approx(te)
    assert t.loc[TOTAL, "contribution_to_active_risk"] == pytest.approx(te)
    assert t.loc[LAYERS, "expected_return"].sum() == pytest.approx(t.loc[TOTAL, "expected_return"])
    assert t.loc[LAYERS, "equity_beta"].sum() == pytest.approx(t.loc[TOTAL, "equity_beta"])
    assert t.loc[LAYERS[0], "equity_beta"] == pytest.approx((REF @ S @ EQ) / (EQ @ S @ EQ))
    a1 = SAA - REF
    assert t.loc[LAYERS[1], "standalone_risk"] == pytest.approx(np.sqrt(a1 @ S @ a1) * 100)
    assert t.loc[LAYERS[1], "budget_used"] == pytest.approx(t.loc[LAYERS[1], "standalone_risk"] / 2 * 100)


def test_no_taa_tilt_means_no_taa_risk():
    t = layer_table(_cov(), MU, REF, SAA, SAA, EQ, BUD)
    assert t.loc[LAYERS[2], "standalone_risk"] == pytest.approx(0, abs=1e-12)
    assert t.loc[LAYERS[2], "contribution_to_active_risk"] == pytest.approx(0, abs=1e-12)
    assert t.loc[LAYERS[1], "share_of_active_variance"] == pytest.approx(100)
    assert np.isnan(t.loc[TOTAL, "corr_saa_taa_layers"])


def test_block_contributions_sum_to_te():
    blocks = pd.Series({"eq": "Equities", "bd": "Bonds", "gold": "Gold", "cash": "Cash"})
    b = block_active_risk(_cov(), REF, SAA, TAA, blocks)
    S = _cov()
    te = np.sqrt((TAA - REF) @ S @ (TAA - REF)) * 100
    contrib = [c for c in b.columns if c.endswith("contribution to active risk")]
    assert b[contrib].values.sum() == pytest.approx(te)
    assert b[f"{LAYERS[1]}: active weight (pp)"].sum() == pytest.approx(0, abs=1e-9)
    assert b.loc["Gold", f"{LAYERS[1]}: active weight (pp)"] == pytest.approx(10)


def test_total_budget_row():
    t = layer_table(_cov(), MU, REF, SAA, TAA, EQ, {**BUD, TOTAL: 0.03})
    assert t.loc[TOTAL, "te_budget"] == pytest.approx(3.0)
    assert t.loc[TOTAL, "budget_used"] == pytest.approx(t.loc[TOTAL, "contribution_to_active_risk"] / 3 * 100)
