# Multi-Asset Allocation Model — Design Spec

*Status: v0.3 (2026-11-23). Source framework: `Multi-Asset_Summary.docx` (local only, not published), sections 2.2–2.9.*

## Objective
A working, tangible asset-allocation model for an asset-manager audience: a **Global Multi-Asset Strategy (USD)**
built the way the source framework describes — SAA first, then TAA, with factor-based analysis of correlations
and diversification. Output = interactive dashboard + clean repo. Not an academic paper; no insurance ALM.

## Phases
| Phase | Scope | Status |
|---|---|---|
| **1. SAA** | Reference portfolio → expanded universe → CMAs → 2-stage hierarchical optimisation | done |
| **2. TAA** | Momentum, carry, value signals + macro and risk-sentiment; risk budgeting; discretionary overlay | done |
| 3. Correlation & diversification | Hierarchical clustering; four macro factors (growth, duration, inflation, defensiveness) explaining correlations; crisis correlations; backtest | later (factor model in `src/saataa/factors`, already used for the SAA's factor risk report) |
| 4. Implementation & monitoring | Trade list, rebalancing, attribution, reporting | later |

---

## Phase 1 — Strategic Asset Allocation (doc §2.2)

### Step 1. Reference portfolio (2 blocks only)
One policy portfolio for a sovereign-style fund (USD base, objective: real returns above inflation over 20
years): **65% equities / 35% government bonds** (`investor.reference` in `config/saa.yaml`), the mix GIC has
publicly disclosed for its Reference Portfolio. Each block uses its own Stage-1 market-cap split, so the reference
and the SAA are built from the same building blocks.

The reference's volatility, equity beta and a 2% tracking-error budget anchor the diversified SAA. 50/50 and
80/20 references are run through the same process and reported in one table (`reference_sensitivity.csv`). Until
Stage E the model ran three client profiles (Conservative 30/70, Balanced 60/40, Growth 80/20); dated notes below
that quote "Balanced" refer to that version.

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
  | Treasuries | Expected cash + Kim-Wright term premium at the bond's maturity (FRED THREEFYTP1..10, interpolated; 25Y extrapolated by duration, capped, flagged). "Yield − cash" shown as cross-check |
  | TIPS | Expected cash + term premium at ~7Y duration (zero inflation risk premium); real yield + breakeven as cross-check |
  | IG / HY / EM credit | Expected cash + term premium at the fund's duration + option-adjusted spread (ICE BofA via FRED) − expected credit losses; effective yield − losses as cross-check |
  | Global ex-US hedged | USD expected cash + term premium at ~8Y duration (foreign term premium = US, assumed); the old manual hedged yield shown as cross-check |
  | Equities | Dividend yield (3-year average ETF distributions) + net buybacks + real growth per share + valuation change (US: partial Shiller CAPE reversion, capped ±1pp a year; others 0) + US expected inflation (constant real FX). Earnings yield + inflation shown as cross-check |
  | REITs | Dividend yield + inflation + real growth |
  | Cash | Expected 10-year average cash rate = 10Y Treasury yield − 10Y term premium (Kim-Wright, FRED THREEFYTP10); alternatives in config: 3M T-bill, 2Y yield, manual |
  | Gold / commodities | No valuation anchor: conditional shown for reference (inflation / cash), blended = equilibrium only |
- **Arithmetic vs geometric:** conditional returns are compound returns; half the variance is added before
  blending with the (arithmetic) equilibrium returns. Both versions are reported.
- **Blend:** expected return = w × equilibrium + (1 − w) × conditional (default w = 0.5); SAA shown at w = 0, 25,
  50, 75 and 100% (`blend_sensitivity.csv`).
- **Real returns:** nominal − 10Y breakeven inflation (US CPI as proxy for global inflation); Cleveland Fed
  EXPINF10YR reported as cross-check.
- **Risk:** equal-weight average of the covariances over the last 10 and 20 years of monthly excess returns; before
  ETF inception the 20-year window uses documented long-running mutual funds (SAA only). Ledoit-Wolf shrinkage on
  the *correlation* matrix, then each asset's own volatility restored (fitted intensity reported). Sensitivities:
  each window alone and stock-bond correlation ±0.3 (`cov_sensitivity.csv`).

### Step 4. Two-stage hierarchical optimisation
**Stage 1 — within blocks:** market-cap splits (approximate public figures, documented with source/date),
adjustable for liquidity, qualitative views or client preferences via config overrides.

**Stage 2 — across blocks:**
1. *Diversifying alternatives* (gold, commodities): **maximise inclusion within a risk budget** (doc §2.6) —
   the largest weights such that each one's share of total portfolio risk stays within its budget and its weight
   within its cap. Default: total diversifier risk budget 10% (gold 7%, commodities 3%); caps gold 10%,
   commodities 5%. No return forecast is used for sizing.
2. *Core blocks* (equities, government bonds, credit, cash): **mean-variance utility** — maximise expected
   return − (λ/2) × variance, where λ is the reference's implied risk aversion (the λ at which its equity/bond
   split is optimal under equilibrium returns). **Risk anchor:** volatility ≤ reference, ex-ante tracking error vs
   the reference ≤ 2%, equity beta ≤ reference (whole SAA, diversifiers included). Equity and government-bond
   bands of ±25pp are backstops only; credit ≤ 20% and government bonds ≥ 5% are policy limits; cash ≤ 5%.
3. Iterate 1–2 until weights converge (diversifier risk shares depend on the core mix).

**Final asset weight = block weight × within-block split.**

**Diagnostics (reported, never used to set the SAA):** the two optimisers the utility form replaces (max return
with the risk anchor; max return with ±15pp bands), a simple "re-risk bonds into equities" rule, near-optimal
ranges (portfolios within 5bp of utility), Michaud resampled weights (5th–95th percentiles), an unanchored MVO, the
SAA at tracking-error budgets from 0.5% to 4%, and an assumption tornado (inputs that move any block weight by
more than 2pp).

**Stress tests (Stage D1, reported only):** the Reference, the SAA and the simple rule through four historical
crises (2000–02, 2008, 2020, 2022; long-history funds before ETF inception, fixed weights rebalanced monthly), an
equity −30% shock via the covariance, and three macro scenarios (stagflation, deflationary recession, rates up) as
one-year factor moves in standard deviations (`stress_tests.csv`).

**Outcome simulation (Stage D2, reported only):** 10,000 paths of 20 years of real (CPI-adjusted) returns for the
Reference, the SAA and the simple rule, using one set of random draws for all three. A stationary block bootstrap
(mean block 18 months) samples monthly asset excess returns and CPI inflation together from the last 20 years;
returns are re-coloured to the CMA covariance and re-centred to the CMA means, inflation to the 10y breakeven.
Years 1–10 use the blended CMAs, years 11–20 equilibrium; cash stays at the CMA cash rate. Each path draws its own
expected returns from N(CMA, covariance / 20) (mean uncertainty). Checks: the same bootstrap without mean
uncertainty, and i.i.d. normal monthly returns. Outputs: real-return percentiles at 10 and 20 years, chance of a
real loss, chance of missing the reference's median, chance of beating the reference, and real drawdowns
(`outcomes.csv`, `outcome_fan.csv`).

**Risk budget by layer (Stage D3, reported only; `scripts/run_risk_budget.py` after the TAA):** the live
portfolio split into reference + SAA decisions (SAA − reference) + TAA tilts (TAA − SAA), all on the SAA's CMA
covariance. Per layer: expected return (CMAs; TAA from its signals), stand-alone risk, contribution to total
volatility and to active risk vs the reference (both add up exactly), equity beta, TE budget and budget used; the
TAA row adds its backtest active return, tracking error and IR. By block: active weights and contributions to
active risk (`risk_budget.csv`, `risk_budget_blocks.csv`).

**Governance (Stage E2, stated policy):** currency (equities unhedged; non-USD bonds hedged), rebalancing ranges
(equities ±3pp; others ±2pp or ±25% of weight; halfway back when breached; cash flows first) and the review
cycle (annual; full every 5 years; early-review triggers checked each run). Outputs: `rebalancing_ranges.csv`,
`rebalancing_example.csv`, `review_triggers.csv`. Rebalancing is not simulated: risk analysis resets monthly.

### Outputs (dashboard, Phase 1)
1. **SAA:** the 65/35 reference vs the diversified SAA — expected return, volatility, Sharpe; **efficient frontier**
   (equities + government bonds vs expanded universe with cash capped at 5%, reference and SAA points);
   block and asset weights;
   diversifier risk share vs budget; which constraints bind.
2. **CMAs:** per-asset equilibrium, conditional and blended returns, volatility, inputs and their sources
   (auto from FRED / auto from Yahoo / manual — verify).
3. **Building blocks:** Stage-1 splits and the within/between-block correlations that justify the grouping.
4. **Factor risk (diagnostic):** Reference vs SAA risk decomposed into the four macro factors, from a regression of
   each asset on the factors over the same 10-year window (`factor_risk` in `config/saa.yaml`). Not used in the
   optimisation.

No backtest in Phase 1: the SAA is ex-ante only. Its inputs (trailing P/E, ICE BofA yields, market-cap splits)
have no free point-in-time history.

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

### Follow-ups (2026-11-29)
- **Factor risk report added.** Block shares overstate the diversification: in factor terms growth's share of risk
  falls 90% → 85% (Balanced) and 94% → 90% (Growth), and *rises* 66% → 69% in Conservative, where credit replaces
  government bonds. Gold and commodities' ~10% block risk share is only ~4–5% inflation and defensiveness risk.
  Candidate next step: cap growth's share of risk in Stage 2.
- **SAA labelled ex-ante only.** The early prototype (factor-space and mean-variance strategies with a walk-forward
  backtest: `optimizers.py`, `backtest/engine.py`, `run_pipeline.py`, `model.yaml`) was removed. It tested a
  different model and could be mistaken for a backtest of this SAA. It remains in git history.

---

## Phase 2 — Tactical Asset Allocation (doc §2.2 Stage 2, §2.5)

Settings: `config/taa.yaml`. Pipeline: `scripts/run_taa.py` (after `run_saa.py`). Code: `src/saataa/taa`.

### Design choices (agreed 2026-11-23)
1. **Tilts between and within blocks**: nine pair decisions (overweight one leg, funded by underweighting the
   other). Long-only and unlevered: no short positions or leverage (confirmed 2026-12-06); derivatives for hedging
   only (clarified 2026-12-07), so none in the TAA.
2. **Macro composite**: four FRED indicators at first; eight (two per theme, as in the doc) since 2026-12-06,
   with risk/sentiment (VIX) as a separate fifth signal.
3. **Walk-forward IC estimation and a TAA backtest.**
4. **Risk limits**: 2% tracking error around the SAA, ±5pp per block, monthly rebalancing.

### Decisions
| Decision | First leg (overweighted when positive) | Second leg (funds it) | Level |
|---|---|---|---|
| Equities vs government bonds | Equities block | Government bonds block | between |
| Credit vs government bonds | Credit block | Government bonds block | between |
| Commodities vs 65/35 mix | Commodities | 65% equities + 35% government bonds | between |
| Gold vs 65/35 mix | Gold | 65% equities + 35% government bonds | between |
| US vs developed ex-US | US | Europe + Japan | within |
| EM vs developed | EM | US + Europe + Japan | within |
| Duration | UST 7-10Y | UST 1-3Y | within |
| TIPS vs nominals | TIPS | UST 7-10Y | within |
| High yield vs IG | HY | IG | within |

Block legs use the Stage 1 split. The diversifiers were funded from equities and government bonds respectively
until the 2026-12-07 review: "commodities vs equities" cancelled the equities-vs-bonds view, so both are now
funded from the reference mix. No pair is funded from cash: the SAA holds almost none, and the portfolio is
long-only. Before an ETF or its proxy exists, a leg is renormalised over its available members (≥ 50% of the
leg's weight must be available).

### Signals (scores in standard deviations, clipped ±3)
| Signal | Definition | Coverage |
|---|---|---|
| Momentum | 12-month relative return / pair volatility (36m) | all |
| Value (since 2026-12-06) | Building-block expected excess return, first leg − second, z-scored vs its own 10 years (doc §2.5: CMAs drive value). Equities vs bonds: CAPE earnings yield − (10Y − Cleveland Fed expected inflation); duration: Kim-Wright term premium 8.5Y − 2Y; TIPS: expected inflation − 10Y breakeven; US vs ex-US, EM vs DM: trailing 12-month dividend yields (SPY, VGK, EWJ, EEM). CAPE, expected inflation and term premia lagged 1 month | 5 of 9 |
| Value, old (comparison only) | Minus the relative return over months t-59..t-12, risk-adjusted (5-year reversal, Asness-Moskowitz-Pedersen) | all |
| Carry | Yield advantage of the first leg, z-scored vs its own 10 years: Baa−10Y (credit), 10Y−2Y (duration), CPI YoY−breakeven (TIPS), Baa−Aaa (HY vs IG). Because the level is removed, this is closer to spread value than to carry as practitioners define it | 4 of 9 |
| Macro (since 2026-12-06) | Four themes, two FRED indicators each, z-scored vs 10 years: growth (CFNAI 3m avg, lag 1m; jobless claims IC4WSA 3m % change, inverted, lag 1m), inflation (6m change in CPI and in PPI-all-commodities inflation, lag 1m), monetary policy (2Y yield 6m change; 10Y−3M curve, inverted), credit conditions (NFCI 3m change, lag 1m; loan officer survey DRTSCILM, quarterly, lag 1m). Theme = sum / √n of available indicators; score = sign-weighted sum / √n of available themes | 8 of 9 (not US vs ex-US) |
| Risk/sentiment (since 2026-12-06) | VIX 3m change, signed per decision (fear favours bonds, gold, US, duration) | 7 of 9 |

ICE BofA HY/IG yields have only 3 years of history on FRED, so Moody's Baa/Aaa yields stand in for the credit
carry signals.

### Confidence and sizing
- **IC** = correlation between a signal and the next month's risk-adjusted pair return. It is pooled across
  decisions and estimated walk-forward: at month t it uses only outcomes realised by t (minimum 36 months and 120
  observations).
- **Combined score** = IC-weighted sum of the available signals, rescaled to unit variance (Σwz / √Σw²), clipped
  ±3. Signals with IC ≤ 0 get no weight. Combined IC = IC-weighted average of the signal ICs.
- **Expected active return** (Grinold) = √12 × IC × score × pair volatility.
- **Sizing (risk budgeting)**: maximise α'a − (λ/2)·a'Da, where D is the diagonal of the pair covariance, so each
  decision's stand-alone risk ∝ IC × score. Constraints:
  - ex-ante tracking error (full covariance, 60 months, correlation shrinkage) ≤ 2%;
  - |position| ≤ 5pp, and the sign must match the signal;
  - no decision above 40% of the TAA's tracking-error variance (1/n with fewer than three active decisions),
    enforced by re-solving with a tighter bound;
  - |active| ≤ 5pp per block and per asset;
  - SAA + active ≥ 0 (long-only).
  λ is set once at a reference IC of 0.05: at that IC, a combined score of 0.75 on every decision would use the
  full budget. Total risk therefore rises and falls with the measured IC.
- **Total active-risk limit** (2026-12-06): ex-ante tracking error of SAA + TAA vs the reference ≤ 3%, on the SAA's
  CMA covariance (the same risk model as the risk budget by layer). If breached, all tilts are scaled by one factor
  k ∈ [0, 1], the largest that fits; the SAA is never changed. Scaling towards zero keeps every other limit, the
  long-only rule and each position's sign. Applied live and in every backtest month (with today's covariance, as
  the SAA weights are today's).
- **Discretionary overlay**: score adjustments in `config/taa.yaml` with a rationale and date. Applied to the live
  tilts only. `overlay_example` holds an illustrative entry, reported as a what-if (`overlay_example.csv`) and
  never applied.

### Backtest
- Monthly, Feb 2000 – Oct 2026, around today's SAA weights (the test measures the tilts, not the SAA).
- Costs: 10bp on every unit bought or sold; turnover reported one-way. Signals and trades both use the
  month-end close.
- Comparison variants (on the policy portfolio): each signal alone, an equal-weight blend (fixed IC 0.05), and full
  mean-variance sizing, each with the t-stat of its return difference from the main backtest.
- Robustness checks (2026-12-07 review, reported only): IC shrinkage, TIPS without the decision or its carry, carry
  as level ÷ volatility, costs at 10/20/30bp, sub-periods, static-vs-timing split, TE forecast bias, IC decay at
  1–12 months.

### Decisions made during the build (2026-11-23)
- **Sign rule and 5pp position cap.** Without them, full mean-variance held 8.7pp equities vs bonds, offset by
  commodities vs equities, and took negative positions in TIPS and HY despite positive scores (as hedges). This is hard to explain,
  so positions now follow their signal's sign.
- **Diagonal risk model for sizing** (risk budgeting) instead of full mean-variance: similar IR (0.43 vs 0.48),
  but it spreads risk across views instead of concentrating in two. Full mean-variance is kept as a variant.
- **Finding:** momentum carries the TAA. Value (5-year reversal) has had a negative IC since the 1990s, and IC
  weighting drops it without hindsight. An equal-weight blend of all four signals earns an IR of only about 0.08.
- **Value rebuilt from valuations (2026-12-06, design fixed before the run):** IR −0.03 alone (old reversal
  −0.34). Walk-forward IC about +0.07 until 2007, then near zero after 2008; slightly negative today, so no live
  weight. Equal-weight blend 0.48 = IC-weighted 0.48: the signals no longer conflict.
- **Known limitations:** macro data is today's vintage (revisions are not modelled); the sign map is a prior; the
  design was chosen on the same history it is tested on.

### Outputs (dashboard)
1. **TAA:**
   - current tilts and signal-score heatmap;
   - block and active asset weights, SAA vs TAA;
   - macro indicators;
   - IC weights in use.
2. **TAA Backtest:**
   - cumulative active return before and after costs, with IR, tracking error, hit rate and turnover;
   - signal comparison;
   - walk-forward IC history and a full-sample IC heatmap;
   - contribution by decision, positions over time, and risk used vs budget.

---

## Discipline
Public data only; every manual input documented with source and date; results labelled hypothetical;
no employer information.

## Stack
Python · pandas/numpy · scipy · scikit-learn · Streamlit · Plotly · pytest
