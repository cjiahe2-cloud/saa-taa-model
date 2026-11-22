# Multi-Asset Allocation Model — Design Spec

*Status: v0.2 (2026-11-22). Source framework: `Multi-Asset_Summary.docx` (local only, not published), sections 2.2–2.9.*

## Objective
A working, tangible asset-allocation model for an asset-manager audience: a **Global Multi-Asset Strategy (USD)**
built the way the source framework describes — SAA first, then TAA, with factor-based analysis of correlations
and diversification. Output = interactive dashboard + clean repo. Not an academic paper; no insurance ALM.

## Phases
| Phase | Scope | Status |
|---|---|---|
| **1. SAA** | Reference portfolio → expanded universe → CMAs → 2-stage hierarchical optimisation | **in progress** |
| 2. TAA | Momentum, carry, value signals + macro and risk-sentiment; risk budgeting; discretionary overlay | later |
| 3. Correlation & diversification | Hierarchical clustering; four macro factors (growth, duration, inflation, defensiveness) explaining correlations; crisis correlations; backtest | later (factor code prototyped in `src/saataa/factors`) |
| 4. Implementation & monitoring | Trade list, rebalancing, attribution, reporting | later |

---

## Phase 1 — Strategic Asset Allocation (doc §2.2)

### Step 1. Reference portfolio (2 blocks only)
Equities + government bonds, matched to risk tolerance. Each block uses its own Stage-1 market-cap split, so the
reference and the SAA are built from the same building blocks.

| Profile | Equities | Government bonds |
|---|---|---|
| Conservative | 30% | 70% |
| Balanced | 60% | 40% |
| Growth | 80% | 20% |

The reference portfolio's volatility sets the **risk target** for the diversified SAA.

### Step 2. Expanded universe and building blocks
Grouping follows "do not mix highly correlated asset classes": each block holds assets that move together
(average within-block correlation, monthly excess returns over the last 10 years: equities 0.67,
government bonds 0.72, credit 0.77; between blocks mostly 0.2–0.65).

| Block | Assets (ETF) | Role in Stage 2 |
|---|---|---|
| Equities | US (SPY), Europe (VGK), Japan (EWJ), EM (EEM), US REITs (VNQ) | Mean-variance |
| Government bonds | UST 1-3Y (SHY), 7-10Y (IEF), 20Y+ (TLT), Global ex-US hedged (BNDX), TIPS (TIP) | Mean-variance |
| Credit | USD IG (LQD), USD HY (HYG), EM debt (EMB) | Mean-variance |
| Gold | GLD | Diversifying alternative — risk budget |
| Commodities | DBC | Diversifying alternative — risk budget |
| Cash | BIL | Mean-variance (capped) |

Design decisions (agreed 2026-11-22):
- REITs sit in equities (correlation with US equities 0.71); TIPS sit in government bonds (0.74).
- Asia ex-Japan (AAXJ) dropped: 0.97 correlated with EM and largely contained in it (would double-count market cap).
- Gold and commodities are not grouped: they are uncorrelated with each other (0.12) and treated as
  *diversifying alternatives* (doc §2.6).

### Step 3. Capital market assumptions (unconditional + conditional)
Long-term (~10-year) expected returns in USD, per asset. Inputs in `config/saa.yaml`; every input carries a source.

- **Unconditional (equilibrium):** reverse optimisation, π = δ Σ w<sub>mkt</sub>, where w<sub>mkt</sub> is an
  approximate global market portfolio of the blocks and δ is set by an assumed market Sharpe ratio.
- **Conditional (building blocks from current valuations):**
  | Asset type | Conditional expected return |
  |---|---|
  | Treasuries | Current yield at matching maturity (FRED) |
  | TIPS | 10Y real yield + 10Y breakeven inflation (FRED) |
  | IG / HY / EM credit | Effective yield (ICE BofA via FRED) − expected credit losses |
  | Global ex-US hedged | Manual input (hedged yield), flagged for verification |
  | Equities | Earnings yield (1 / trailing P/E) + expected inflation; Yahoo values with manual override |
  | REITs | Dividend yield + inflation + real growth |
  | Cash | Expected 10-year average cash rate = 10Y Treasury yield − 10Y term premium (Kim-Wright, FRED THREEFYTP10); alternatives in config: 3M T-bill, 2Y yield, manual |
  | Gold / commodities | No valuation anchor: conditional shown for reference (inflation / cash), blended = equilibrium only |
- **Blend:** expected return = w × equilibrium + (1 − w) × conditional (default w = 0.5).
- **Risk:** monthly excess returns over the last 10 years; Ledoit-Wolf shrinkage applied to the *correlation*
  matrix, then each asset's own volatility restored (shrinking raw covariance distorts low-volatility assets).

### Step 4. Two-stage hierarchical optimisation
**Stage 1 — within blocks:** market-cap splits (approximate public figures, documented with source/date),
adjustable for liquidity, qualitative views or client preferences via config overrides.

**Stage 2 — across blocks:**
1. *Diversifying alternatives* (gold, commodities): **maximise inclusion within a risk budget** (doc §2.6) —
   the largest weights such that each one's share of total portfolio risk stays within its budget and its weight
   within its cap. Default: total diversifier risk budget 10% (gold 7%, commodities 3%); caps gold 10%,
   commodities 5%. No return forecast is used for sizing.
2. *Core blocks* (equities, government bonds, credit, cash): **mean-variance** — maximise expected return subject
   to total portfolio volatility ≤ reference volatility, with block limits that keep the SAA anchored to the
   reference: equities and government bonds within ±15pp of the reference (bonds at least 5%), credit ≤ 20%,
   cash ≤ 5%.
3. Iterate 1–2 until weights converge (diversifier risk shares depend on the core mix).

**Final asset weight = block weight × within-block split.**

### Outputs (dashboard, Phase 1)
1. **SAA:** reference vs diversified SAA per profile — expected return, volatility, Sharpe; **efficient frontier**
   (equities + government bonds vs expanded universe with cash capped at 5%, reference and SAA points);
   block and asset weights;
   diversifier risk share vs budget; which constraints bind.
2. **CMAs:** per-asset equilibrium, conditional and blended returns, volatility, inputs and their sources
   (auto from FRED / auto from Yahoo / manual — verify).
3. **Building blocks:** Stage-1 splits and the within/between-block correlations that justify the grouping.

No backtest and no factor pages in Phase 1 (they return in Phase 3).

### Decisions made during the build (2026-11-22)
- **Gold/commodities use equilibrium returns only.** Their first conditional estimate (inflation for gold) sat
  below cash, making them a guaranteed drag; with no valuation anchor, equilibrium is the principled input.
- **Relative block limits (±15pp).** With absolute limits, mean-variance cut Balanced government bonds from 40%
  to 13% and held 10% cash (bonds yield about the same as cash today) — no longer anchored to the reference.
- **Correlation shrinkage** instead of covariance shrinkage (see Step 3).
- **Cash rate = 10Y yield − term premium** (was the 2Y yield). The 2Y yield covers only 2 of the 10 years and
  includes a term premium; it overstated cash by about 0.5pp, which made bonds look unattractive (Balanced held
  25% bonds + 3.5% cash; now 28% bonds, no cash). A sensitivity table across methods is on the CMAs page.
- **Finding:** the expanded universe adds little *expected* return because equilibrium-anchored CMAs make the
  market mix near-optimal by construction. Re-optimising the core blocks adds ~0bp; the risk-budgeted diversifiers
  cost ~3bp a year (Balanced 6.70% → 6.67%). The SAA's benefit is how risk is spread
  (Balanced: equity share of risk 90% → 83%, diversifiers ~10%).

---

## Discipline
Public data only; every manual input documented with source and date; results labelled hypothetical;
no employer information.

## Stack
Python · pandas/numpy · scipy · scikit-learn · Streamlit · Plotly · pytest
