# Decision log

Every judgement parameter of the institutional SAA is recorded here, with a date, **before** the results that
depend on it are produced. Changing a parameter after seeing results requires a new dated entry that says so and
why. This answers the question "were the assumptions tuned to get the desired answer?".

Status: **Decided** = fixed and in use. **Proposed** = to be confirmed before the stage that uses it runs.

## Investor and policy

| Date | Parameter | Decision | Rationale | Status |
|---|---|---|---|---|
| 2026-11-29 | Investor | Sovereign-style fund, reference-portfolio framework | Target audience: sovereign funds and asset managers | Decided |
| 2026-11-29 | Base currency | USD | Global sovereign funds commonly measure returns in USD; current data and CMAs are USD | Decided |
| 2026-11-29 | Portfolio | One portfolio (three legacy profiles retired in Stage E) | A sovereign fund runs one portfolio | Decided |
| 2026-11-29 | Reference portfolio | 65% global equities / 35% global government bonds | Follows the mix GIC has publicly disclosed for its Reference Portfolio; cited openly | Decided |
| 2026-11-29 | Sensitivity references | 50/50 and 80/20, in one table | Shows dependence on risk tolerance without extra exhibits | Decided |
| 2026-11-29 | Objective | Good long-term real returns above global inflation over 20 years, risk anchored to the reference | Typical sovereign-fund objective | Decided |
| 2026-11-29 | Inflation measure | US CPI as proxy for global inflation; expected inflation from 10Y breakevens, Cleveland Fed EXPINF10YR as cross-check | Breakevens include an inflation risk premium; the cross-check shows its size | Decided |
| 2026-11-29 | Out of scope | Private markets, liabilities/ALM, leverage, shorting | Free data too poor for private markets; no liabilities for this investor | Decided |

## Risk anchor (Stage C)

| Date | Parameter | Decision | Rationale | Status |
|---|---|---|---|---|
| 2026-11-29 | Volatility | SAA volatility ≤ reference volatility | Risk tolerance is expressed by the reference | Decided |
| 2026-11-29 | Tracking-error budget | Ex-ante TE of SAA vs reference ≤ **2%** | Slightly above the 1.7% the current design uses, so it binds; mirrors the TAA's 2% vs the SAA ("2% per layer") | Decided |
| 2026-11-29 | Equity beta | SAA equity beta ≤ reference equity beta | Equal volatility is not equal crash risk | Decided |
| 2026-11-29 | ±15pp block bands | Kept only as wide backstops; the TE budget is the operative limit | Bands made the optimiser land on its limits | Decided |

## Capital market assumptions (Stage B)

| Date | Parameter | Decision | Rationale | Status |
|---|---|---|---|---|
| 2026-11-22 | CMA horizon | 10 years | Industry norm for CMAs | Decided |
| 2026-11-29 | Years 11–20 (outcome simulation) | Equilibrium returns | Valuation views are 10-year views; beyond that, assume equilibrium | Decided |
| 2026-11-22 | Blend weight | 50% equilibrium / 50% conditional, **not fitted** | Equal confidence in prior and views (a simple Black-Litterman posterior); weights at 0/25/50/75/100% shown as sensitivity | Decided |
| 2026-11-22 | Market Sharpe ratio | 0.30 | Sets risk aversion in reverse optimisation | Decided |
| 2026-11-22 | Market portfolio | Equities 50%, government bonds 33%, credit 17% | Approximate investable global market | Decided |
| 2026-11-22 | Cash rate | 10Y Treasury yield − 10Y Kim-Wright term premium (expected 10-year average) | Horizon-consistent cash | Decided |
| 2026-11-29 | Market-cap splits for equilibrium | Unadjusted (pure market-cap); `adjustment` changes holdings only | Equilibrium returns must reflect the actual market portfolio | Decided |
| 2026-11-29 | Government bond excess return | Maturity-matched Kim-Wright term premium (THREEFYTP1..10), interpolated; 25Y extrapolated from 10Y with a cap and flagged; "yield − cash" shown as cross-check (ACM: not yet) | Consistent with the cash rule; avoids double counting (design review Q3) | Decided (2026-11-29) |
| 2026-11-29 | Arithmetic vs geometric | Conditional (compound) leg converted to arithmetic (+σ²/2) before blending | Equilibrium returns are arithmetic; compound returns are about σ²/2 lower | Decided (2026-11-29) |
| 2026-11-29 | Unhedged foreign equities | Constant real exchange rates (relative PPP) | Already implied by adding US inflation to foreign earnings yields | Decided (2026-11-29) |
| 2026-11-29 | Hedged foreign bonds | USD expected cash + term premium at the fund's duration (foreign term premium = US, disclosed); spot hedge carry shown beside it | Spot carry is a 1-year number, not a 10-year one | Decided (2026-11-29) |
| 2026-11-29 | US equity valuation change | Partial CAPE reversion to a pre-declared anchor (30-year median, half reversion over 10 years, capped at ±1pp a year); ex-US zero | Only the US has free CAPE history | Decided (2026-11-29) |
| 2026-11-29 | Covariance base case | Equal-weight average of 10-year and 20-year windows; sensitivities: each window alone, stock-bond correlation ±0.3 | One 10-year regime is fragile | Decided (2026-11-29) |
| 2026-11-29 | Covariance shrinkage | Ledoit-Wolf on correlations toward identity (unchanged); report fitted intensity | Constant-correlation target is wrong for stock-bond pairs | Decided |
| 2026-11-29 | 25Y bond term premium | 10Y premium × (25Y / 10Y modified duration), capped at 10Y premium + 1pp; flagged as extrapolation | Kim-Wright stops at 10Y; compensation per unit of duration risk | Decided |
| 2026-11-29 | TIPS expected return | USD cash + term premium at ~7Y duration (zero inflation risk premium); "real yield + breakeven" as cross-check | Consistent with nominal bonds; breakevens include a risk premium | Decided |
| 2026-11-29 | Bond durations | TIPS ~7Y, BNDX ~8Y (approximate, verify against factsheets) | Needed for the term premium | Decided (values verified 2026-11-30: TIPS 6.3, BNDX 6.5) |
| 2026-11-29 | 20-year covariance history | Long-running mutual funds before ETF inception, SAA risk only (never TAA): PFORX (glb_agg), VIPSX (TIPS), VWEHX (HY), FNMIX (EM debt). Actively managed and net of fees: approximations | Needed for 20 years of common history (BNDX starts 2013) | Decided |
| 2026-11-29 | Stage B1 inputs | Snapshot `2026-10-31_2` = `2026-10-31` plus the new series only (term premia 1–9Y, the four funds); all existing data unchanged | Separates method changes from data changes | Decided |
| 2026-11-29 | Credit weight | Left to the optimiser (no minimum). After B1 it is 0%: credit ≈ 0.27 equities + 1.08 government bonds + own risk, and that equity/bond copy is expected to earn ~0.2% more. Weight is fragile (5% with stock-bond correlation +0.3); Stage C weight-uncertainty exhibit to show it | No policy override without a stated reason | Decided |
| 2026-11-29 | Equity expected return | Dividend yield + net buybacks + real growth + valuation change + US expected inflation (constant real FX); earnings yield + inflation kept as cross-check | Standard building-block method; per-share, so dilution is explicit | Decided |
| 2026-11-29 | Dividend yield | ETF distributions over the last 3 years ÷ unadjusted price at the as-of date (Yahoo) | EWJ paid a one-off $3.06 in Dec 2025; 12 months alone shows Japan at 3.83% instead of 2.37% | Decided |
| 2026-11-29 | Net buybacks | US +1.0%, Europe 0.0%, Japan +0.5%, EM −1.0% a year | Judgement from general knowledge of S&P buyback data and EM issuance; now labelled judgement (see 2026-11-30 entry) | Decided (judgement) |
| 2026-11-29 | Real growth per share | US 1.5%, Europe 1.0%, Japan 0.5%, EM 2.0% a year | Judgement in line with long-run real EPS growth; now labelled judgement (see 2026-11-30 entry) | Decided (judgement) |
| 2026-11-29 | US CAPE input | Shiller `ie_data.xls` (shillerdata.com), frozen in the snapshot; Oct 2026 CAPE 40.1 vs 30-year median 27.7 → raw drag −1.8% a year, capped at −1.0% | Pre-declared rule; cap binds today | Decided |
| 2026-11-29 | Real returns | Nominal − 10Y breakeven (2.34%); Cleveland Fed EXPINF10YR (2.74%) reported as cross-check (real returns ~0.4pp lower on that measure) | As decided for the inflation measure | Decided |
| 2026-11-29 | Stage B2 inputs | Snapshot `2026-10-31_3` = `2026-10-31_2` plus ETF distributions, Shiller CAPE and EXPINF10YR only | Separates method changes from data changes | Decided |
| 2026-11-29 | Core optimiser objective | Mean-variance utility: expected return − (λ/2) × variance, with λ = risk aversion at which the reference's equity/bond split is optimal under equilibrium returns (Conservative 6.2, Balanced 3.0, Growth 2.2). Limits: volatility ≤ reference, tracking error ≤ 2%, equity beta ≤ reference | "Max return at reference volatility" pins the weights on its limits (3 core blocks, 3 binding conditions), so the CMAs do not affect the allocation; shown as a diagnostic | Decided |
| 2026-11-29 | Block limits | Equity and government-bond bands widened to ±25pp backstops; credit ≤ 20% (liquidity) and government bonds ≥ 5% (safe, liquid assets) kept as policy limits; cash ≤ 5% | The tracking-error budget does the anchoring | Decided |
| 2026-11-29 | Diversifiers and the TE budget | Diversifier sizing must also fit within the TE and beta limits | The TE budget covers the whole SAA | Decided |
| 2026-11-29 | Stage C diagnostics | Simple re-risk rule; near-optimal range (within 5bp of utility); Michaud resampling (100 draws of 240 months, seed 20261129, risk aversion fixed); unanchored MVO (valuation-only CMAs, no anchor/bands/budgets); SAA at TE budgets 0.5–4%; tornado (one input at a time, flag block moves > 2pp) | Show how much the result depends on method and inputs | Decided |
| 2026-11-29 | Credit expected return | Expected cash + term premium at the fund's duration (LQD 7.6Y, HYG 3.2Y, EMB 6.3Y; verified 2026-11-30) + ICE BofA option-adjusted spread − expected losses; "effective yield − losses" as cross-check | Credit was priced in absolute terms and bonds relative to cash, so the cash-rate rule moved Balanced by 12pp; now 0.3pp | Decided |
| 2026-11-29 | Stage C inputs | Snapshot `2026-10-31_4` = `2026-10-31_3` plus the three OAS series only | Separates method changes from data changes | Decided |
| 2026-11-29 | Stress tests (D1) | Historical: dot-com (2000-09 to 2002-09), GFC (2007-11 to 2009-02), Covid (2020-01 to 2020-03), 2022 (2022-01 to 2022-10); fixed weights rebalanced monthly; long-history funds before ETF inception. Hypothetical: equity −30% via covariance; stagflation, deflationary recession and rates-up scenarios as one-year factor moves in standard deviations. Reference, SAA and the simple rule (same volatility as the reference) compared | Reported only; windows are equity peak-to-trough, so chosen with hindsight | Decided |
| 2026-11-30 | Outcome simulation (D2) | 10,000 paths × 20 years, real (CPI) terms, monthly rebalancing, common random numbers (seed 20261130). Stationary block bootstrap (mean block 18m) of the last 240 months of excess returns and CPI, re-coloured to the CMA covariance (symmetric transform) and re-centred to CMA means and the 10y breakeven; years 1–10 blended CMAs, 11–20 equilibrium; cash fixed at the CMA cash rate; per-path means ~ N(CMA, cov / 20). Checks: no mean uncertainty; i.i.d. normal. Target for "missing" = the reference's simulated median 20-year real return | Bootstrap keeps fat tails, crisis clustering and the stock-bond-inflation link that a normal model misses; mean uncertainty because CMAs are estimates | Decided |
| 2026-11-30 | Risk budget by layer (D3) | Live portfolio = reference + (SAA − reference) + (TAA − SAA); contributions to total volatility and to active risk vs the reference by Euler decomposition on the SAA CMA covariance (layers add up exactly); TAA expected return from its signals, not CMAs. Separate step after the TAA; stops if the TAA outputs were built on different SAA weights | One covariance for every layer, so the layers are comparable | Decided |
| 2026-11-30 | Total active-risk budget | One budget vs the reference covering SAA + TAA (proposed 3%; combined today 2.5%) | TAA work is deferred; the SAA keeps its own 2% TE budget | Superseded 2026-12-06 (see TAA section) |
| 2026-11-30 | Missing CPI month | October 2025 CPI was not published (US government shutdown); filled by log-linear interpolation, so Oct and Nov share the Sep→Nov change equally. Listed in `meta.json` | Only gap in the 20-year window | Decided |
| 2026-11-30 | Single policy portfolio (E1) | The pipeline, TAA and dashboard run one portfolio, the 65/35 reference (`investor.reference`); the three client profiles are retired (`profiles` in `saa.yaml` now raises an error). 50/50 and 80/20 references run through the same SAA process in one table (`reference_sensitivity.csv`). TAA backtest re-run around the 65/35 SAA: IR 0.46 | Matches the sovereign-fund framing: one reference, one SAA, one TAA | Decided |
| 2026-11-30 | Currency policy (E2) | Foreign equities unhedged; non-USD government bonds hedged to USD (BNDX); credit USD-denominated; gold and commodities USD-priced | Unhedged equity FX diversifies a USD investor and the CMAs assume no expected FX return; hedging keeps bonds defensive | Decided |
| 2026-11-30 | Rebalancing policy (E2) | Check monthly. Equities ±3pp; other blocks ±2pp or ±25% of SAA weight, whichever is smaller; zero-weight blocks (cash) ≤ 1pp. Outside the range: trade halfway back to the SAA weight, funded by the in-range blocks furthest from their targets (in proportion to their gap). Cash flows first. Stated policy, not simulated: stress tests and the outcome simulation reset to SAA weights monthly | Halfway limits trading cost and whipsaw while keeping risk close to the SAA; relative bands stop small blocks drifting by half their weight | Decided |
| 2026-11-30 | Review cycle (E2) | Annual SAA review with refreshed CMAs (new dated snapshot); full review of reference, universe and method every 5 years. Early review if a refreshed run moves any block > 5pp, TE exceeds budget, equity beta exceeds the reference's, or the objective changes. Checked automatically each run (`review_triggers.csv`) | Rules-based, so reviews are not driven by recent performance | Decided |
| 2026-11-30 | Horizons per layer (E2) | SAA: 10-year CMAs (equilibrium thereafter); TAA: 1–12 month signals (out of scope for now) | Keeps valuation views in the SAA's CMAs, not in tactical tilts | Decided |
| 2026-11-30 | SAA paper (E3) | `docs/saa-paper.md` generated by `scripts/make_saa_paper.py` from the outputs and config only (no hand-typed numbers); Word version via `scripts/paper_to_docx.py` (optional `python-docx`). Covers the SAA only; the TAA is noted as out of scope. Risk budget shown reference → SAA | Numbers can never drift from the model; one command after each refresh | Decided |
| 2026-11-30 | Fund durations verified | TIPS 7.0 → 6.3, IG 8.0 → 7.6, HY 3.5 → 3.2, EMD 7.0 → 6.3 (iShares TIP/LQD/HYG/EMB, 25 Nov 2026); global agg 8.0 → 6.5 (Vanguard BNDX, 31 Oct 2026); REIT yield 3.6 confirmed (VNQ 3.54%). Effect: bond/credit expected returns −2 to −4bp; govt bonds 19.5% → 19.3%, credit 13.7% → 13.9%; volatility and 20-year median real return unchanged (9.8%, 3.91%) | Replace estimates with published figures | Decided |
| 2026-11-30 | Equity judgement inputs | Net buybacks and real earnings growth (8 values) relabelled from "verify" to `judgement: true`: they are views, not checkable facts. Values kept (Japan buybacks +0.5% kept as cautious; +1.0% also defensible). The tornado tests them: growth ±0.5pp or US buybacks 0%/2% move no block by more than 0.5pp | Separates opinions from facts; sensitivity shows they barely matter for the SAA | Decided |

## Construction (Stage C)

| Date | Parameter | Decision | Rationale | Status |
|---|---|---|---|---|
| 2026-11-29 | Core optimiser | Mean-variance kept, with risk anchor above | Demonstrates MVO with a real trade-off | Decided |
| 2026-11-29 | Resampling | Michaud resampling as a weight-dispersion diagnostic, not the adopted portfolio | Averaging corner solutions produces artificial interior weights | Decided |
| 2026-11-22 | Diversifier risk budgets | Gold 7%, commodities 3% of risk; caps 10% and 5% | "Maximise inclusion within a risk budget"; note: the 10% total never binds on its own | Decided |
| 2026-11-30 | Gold size reviewed (F2) | Kept: gold risk budget 7%, cap 10% (SAA weight 9.96%). Gold stops just under the cap, where the 2% TE budget binds (risk share 6.6% vs 7% budget); the cap is stated as a deliberate policy limit (paper footnote) | 10% is above what mainstream sovereign funds disclose and gold uses about two-thirds of the 2% TE. Accepted because private real assets, peers' main inflation hedge, are out of scope. Alternatives tested in scratch runs: caps 5%/7.5%, risk budgets 4%/5%, gold correlations +0.2/+0.3. Each cut gold to 5.6–7.7% but cost 4–12bp of expected return (the freed TE is spent de-risking) and pushed credit to its 20% limit; inflation-scenario losses changed by ≤ 0.4pp. A 5% risk budget (gold 7.7%, credit 20%) was built and rejected because credit sat on its limit | Decided |

## Data and reproducibility (Stage A)

| Date | Parameter | Decision | Rationale | Status |
|---|---|---|---|---|
| 2026-11-29 | Input snapshots | Every run reads a frozen, dated snapshot in `data/inputs/<as_of>/` | Results changed when a cache refreshed | Decided |
| 2026-11-29 | As-of date | Common month-end of the CMA FRED series (earliest last date) | No mixing of fresh and lagged series | Decided |
| 2026-11-29 | First snapshot | `2026-10-31`, made from the existing cache; P/Es are those behind the committed Phase 1 results | Keeps published results reproducible | Decided |
| 2026-11-29 | TAA data in first snapshot | Five TAA series (CFNAI, NFCI, VIX, CPI, Moody's Aaa) were re-downloaded when the snapshot was made (a since-fixed bug in `--from-cache`), so they include FRED revisions after 2026-11-23. TAA results moved slightly (Balanced unchanged at IR 0.47; Conservative 0.45 → 0.48, Growth 0.48 → 0.45); README updated. The older data versions could not be recovered | Documented, not hidden | Decided |

## TAA (Phase 2)

Recorded before the results that depend on them were produced (2026-12-06). Build plan: governance first, then a
valuation-based value signal and an eight-indicator macro signal, following the source framework (§2.2, §2.5).

| Date | Parameter | Decision | Rationale | Status |
|---|---|---|---|---|
| 2026-12-06 | Long-only | Portfolio is long-only and unlevered: no short positions, derivatives or leverage. Each decision overweights one leg funded by underweighting the other; no asset below zero; weights sum to 100%. Wording changed from "long/short pairs" to overweight/underweight | Investor policy; "long/short" read as shorting | Decided |
| 2026-12-06 | Total active-risk limit | Ex-ante TE of the live portfolio (SAA + TAA) vs the reference ≤ **3%**, on the SAA's CMA covariance. Layer budgets unchanged: SAA 2% vs reference, TAA 2% vs SAA. If breached, all TAA tilts are scaled down by one factor; the SAA is never changed. Applied live and in the backtest (today's covariance) | The SAA is the long-term policy and is not traded away for tactical views. At full use of both 2% budgets and the layers' 0.2 correlation, the total would be about 3.1%, so 3% caps the case where both layers point the same way. A limit below 2% would force the SAA to be re-optimised | Decided |
| 2026-12-06 | Result: total limit | Live total 2.47% (not binding). Backtest: binds in 7% of months (mostly 2005–08), smallest scale 0.72; IR 0.46 unchanged, net active return 0.66% → 0.65%, TE 1.43% → 1.40% | Reported after the decision above | Recorded |
| 2026-12-06 | Overlay example | One illustrative entry (`overlay_example` in `taa.yaml`): equities vs government bonds score −0.5 sd, citing the unweighted value signal. Reported as a what-if only; never applied to the live tilts or the backtest | Shows how the committee step works without presenting a hypothetical view as the model's allocation | Decided |
| 2026-12-06 | Open: horizons per layer | The E2 row "keeps valuation views in the SAA's CMAs, not in tactical tilts" conflicts with the planned valuation-based value signal (doc §2.5: CMAs drive value signals). To be settled before the value signal is built | Flagged, not yet decided | Proposed |
