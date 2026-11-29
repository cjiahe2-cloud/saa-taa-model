# Institutional SAA upgrade — design plan (v2, revised after design review, 2026-11-29)

Design review: `docs/reviews/2026-11-29-institutional-plan-design-review.md`. Parameters: `docs/decisions.md`.

## Goal
Upgrade the Phase 1 SAA from a three-profile model to a **simplified institutional SAA for a Singapore
sovereign-style fund**, using public data only. It should be recognisable to institutional investors as a
credible reference-portfolio SAA process, and it is a CV showcase (asset-manager / sovereign-fund roles).

## Investor and policy (decided)
| Item | Decision |
|---|---|
| Investor | Sovereign-style fund ("inspired by reference-portfolio frameworks used by sovereign funds"; does not replicate any real fund) |
| Base currency | USD |
| Portfolio | **One** portfolio (replaces Conservative / Balanced / Growth) |
| Reference portfolio | **65% global equities / 35% global government bonds**, the mix GIC has publicly disclosed for its Reference Portfolio (cited openly) |
| Objective | Good long-term real returns above global inflation over a 20-year horizon, with risk anchored to the reference portfolio |
| Risk anchor | SAA volatility ≤ reference; ex-ante tracking error vs reference ≤ 2%; equity beta ≤ reference; ±15pp bands as wide backstops only |
| Inflation | US CPI as proxy for global inflation; breakevens as base, Cleveland Fed EXPINF10YR as cross-check |
| Horizon | Objective 20 years; CMAs 10 years; years 11–20 use equilibrium returns |
| Sensitivity cases | 50/50 and 80/20 references, reported alongside, not as client profiles |
| Out of scope | Private markets (PE, private credit, private real estate), liabilities / ALM, leverage, shorting |
| Data | Public only (Yahoo, FRED, Ken French, Shiller, US Treasury); every manual input dated and sourced |

## Current state (see README.md, SPEC.md, docs/reviews/2026-11-29-saa-review.md)
Reference → expanded universe (6 blocks) → CMAs (50% equilibrium via reverse optimisation + 50% conditional from
yields / earnings yields) → Stage 1 fixed market-cap splits → Stage 2 diversifiers by risk budget + core MVO at
reference volatility within ±15pp bands. Factor risk decomposition as a diagnostic. TAA (Phase 2) tilts around
the SAA. Known finding: core MVO gives the same result as a simple "re-risk bonds→equities to reference vol"
rule; expected-return gain vs reference is −3 to +7bp at every risk level.

The author wants to **keep MVO** (to demonstrate MVO skill) but make its behaviour transparent with diagnostics.

## Roadmap (v2; one branch, tests and commit per stage)

### Stage A — Foundations
1. `investor` section in `config/saa.yaml` (IPS: objective, horizon, currency, reference, risk anchor, constraints,
   review cycle). The three legacy profiles keep running until Stage E.
2. **Dated input snapshots (I4):** `scripts/snapshot_inputs.py` freezes all inputs in `data/inputs/<as_of>/` with a
   manifest; `run_saa.py` / `run_taa.py` read only from a snapshot. CMA FRED series taken at one common month-end.
3. Convergence checks (M1), errors instead of silent zero-fills (M7), market-cap splits for equilibrium (M5).
4. `docs/decisions.md` (ex-ante decision log) and `docs/saa-paper.md` (SAA paper skeleton).

### Stage B — Capital market assumptions
1. **Covariance first** (it sets reference volatility and π): base case = equal-weight 10y and 20y windows;
   sensitivities each window alone and stock-bond correlation ±0.3; identity-on-correlation shrinkage, fitted
   intensity reported.
2. **Government bonds:** excess return = maturity-matched Kim-Wright term premium (interpolated; 25Y extrapolated,
   capped, flagged); "yield − cash" and ACM as cross-checks (I2).
3. **Arithmetic vs geometric (I1):** conditional leg converted to arithmetic before blending; both reported.
4. **Equity building blocks** in real terms + inflation: dividend yield (ETF distributions), net buybacks (US
   manual, dated), long-run real growth (one sourced number per region), valuation change (US CAPE partial
   reversion to a pre-declared anchor; ex-US zero). Block return shown with and without valuation change.
5. **Currency:** unhedged equities at constant real FX (stated); hedged ex-US bonds = USD cash + term premium at the
   fund's duration, spot-carry version shown (replaces manual 4.50%, I3); `glb_agg` labelled as aggregate.
6. **Nominal and real** CMAs; ranges from input scenarios; blend-weight sensitivity (0–100%).
7. Fixed-income splits from one dated index factsheet plus a duration check; TIPS note (M3).

### Stage C — Portfolio construction
1. Core MVO with the risk anchor: vol ≤ reference, TE vs reference ≤ 2%, equity beta ≤ reference
   (`stage2.risk_anchor`); bands as backstops. Outputs: binding constraints, TE used, SAA − reference.
2. Diagnostics: MVO vs simple re-risk rule; **weight uncertainty** (near-optimal range + Michaud resampled 5th–95th
   percentile weights, one exhibit); MVO without anchoring (conditional-only CMAs, no TE/bands).
3. Frontier under the SAA's own constraints (I7); assumption tornado (inputs moving any block weight > 2pp).
4. Stress tests from Stage D1 run before finalising (validates the beta constraint).

### Stage D — Risk and outcomes
1. **Stress tests:** 2000–02, 2008, 2020, 2022 replays using long-history mutual funds where available; hypothetical
   scenarios via the factor model, **including stagflation**.
2. **Outcome simulation:** stationary block bootstrap (12–24m blocks) of excess returns and CPI, re-centred to CMA
   means and rescaled to CMA vols; per-path means drawn from CMA uncertainty; years 1–10 blended, 11–20
   equilibrium; parametric lognormal as check; common random numbers, stored seed. Outputs: median and 5th
   percentile real return, probability of a real loss and of missing the reference's expected real return,
   drawdown distribution.
3. Risk budget by layer: Reference → SAA → TAA attribution table.

### Stage E — Governance, single portfolio and reporting
1. Switch pipeline, TAA and dashboard to the single 65/35 portfolio (sensitivity references in one table);
   re-run the TAA backtest.
2. Currency hedging policy; rebalancing policy (stated, not modelled); review cycle; valuation horizons per layer
   (SAA 10-year valuation vs TAA signals).
3. **SAA paper** (main deliverable) generated from outputs; dashboard secondary.

## Questions sent to the reviewer (answered in the design review)
1. Is the overall process recognisable and credible for a sovereign-style reference-portfolio SAA? What is
   missing that an institutional reviewer would expect, given public data only and no private markets?
2. Is 65/35 a sensible reference, and is "same volatility as the reference" the right risk anchor for a
   sovereign fund, versus e.g. a tracking-error budget vs the reference or a drawdown-based tolerance?
3. Stage A I2 fix: which horizon-consistent bond return approach is most defensible with free data?
4. Stage B equities: is the building-block decomposition with partial CAPE mean reversion appropriate, given only
   US has free CAPE history? How should the conditional/equilibrium blend weight be set or justified?
5. Currency: zero expected FX return vs PPP for unhedged equities; hedged bonds via rate differential — sound?
6. Stage C: is keeping MVO + diagnostics + resampling a credible way to show MVO competence while being honest
   about its limits? Anything better (e.g. Black-Litterman proper with explicit views and confidence)?
7. Stage D: Monte Carlo design (parametric vs bootstrap, fat tails, regime correlations) given the horizon.
8. Sequencing and scope: anything to cut, merge or reorder? Biggest risks to credibility?
