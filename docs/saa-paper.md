# Strategic Asset Allocation Review — Sovereign-Style Fund (USD)

*Skeleton (Stage A). Each section is filled from model outputs as the stages are built; the bracketed note says
which stage. Hypothetical model for educational purposes; public data only; not investment advice.*

**As of:** [inputs snapshot date] · **Prepared for:** Investment Committee (illustrative)

## 1. Summary and recommendation
[Stage E] Proposed policy portfolio vs the 65/35 reference: weights, expected real return, risk, tracking error,
key changes since the last review, and the decision requested.

## 2. Objective and risk appetite
[Stage A — from `investor` in `config/saa.yaml`]
- Objective: good long-term real returns above global inflation over a 20-year horizon, with risk anchored to the
  reference portfolio.
- Reference portfolio: 65% global equities / 35% global government bonds (the mix GIC has publicly disclosed for its
  Reference Portfolio).
- Risk anchor: volatility ≤ reference; tracking error vs reference ≤ 2%; equity beta ≤ reference.
- Constraints: long-only, no leverage, public markets only, no liabilities.
- Scope note: reference-portfolio frameworks exist mainly to benchmark private-market and active risk. Private
  markets are out of scope here, so this paper covers the public-markets policy portfolio only.

## 3. Capital market assumptions
[Stage B] 10-year expected returns (nominal and real) by asset class, built from blocks (income, growth, inflation,
valuation change), blended 50/50 with equilibrium returns. Uncertainty ranges from input scenarios. Covariance
base case and sensitivities. Currency assumptions. Comparison with the previous review.

## 4. Portfolio construction
[Stage C] Two-stage process: market-cap splits within asset-class blocks; diversifiers sized by risk budget; core
blocks by mean-variance under the risk anchor. Binding constraints; tracking error used. Diagnostics: comparison
with a simple re-risking rule, weight uncertainty (near-optimal range and resampled weights), and what an
unanchored optimiser would do.

## 5. Risk assessment
[Stage D] Historical stress tests (2000–02, 2008, 2020, 2022), hypothetical scenarios (including stagflation),
10- and 20-year outcome ranges in real terms (median, 5th percentile, probability of a real loss, drawdowns),
factor risk decomposition. Reference vs proposed SAA throughout.

## 6. Risk budget by layer
[Stages C–E] Reference (risk tolerance) → SAA (tracking error vs reference) → TAA (tracking error vs SAA): what each
layer adds in expected return, volatility, stress loss and shortfall probability.

## 7. Implementation and governance
[Stage E] Currency hedging policy, rebalancing policy, review cycle, CMA refresh procedure.

## 8. Assumptions, sensitivities and limitations
[Stages B–E] Decision log summary (`docs/decisions.md`), assumption sensitivity ("tornado": which inputs move any
block weight by more than 2pp), and limitations (public data, proxies before ETF inception, ex-ante SAA with no
historical backtest, no private markets).
