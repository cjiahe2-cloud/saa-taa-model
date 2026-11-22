# Factor-Based Multi-Asset Allocation Model — Design Spec

*Status: agreed design, v0.1 (2026-11-21). Source inspiration: `Multi-Asset_Summary.docx` (sections 2.2–2.9).*

## Objective
A working, tangible asset-allocation model for an asset-manager audience: a **Global Multi-Asset Balanced Strategy (USD)**
run like a real model portfolio — benchmark, house views, live weights, track record — with a **factor-based** core
and standard mean-variance as the comparison. Output = interactive dashboard + monthly factsheet + clean repo.
Not an academic paper. No insurance liabilities / capital charges (separate project).

## Factor model (two layers)
**Macro layer (from the doc, §2.3)** — investable factor-mimicking portfolios built from market variables:

| Factor | Initial construction (to validate in Phase 1) |
|---|---|
| Growth | Global equity excess return (credit-spread change as secondary input) |
| Duration | Duration-matched US Treasury excess return |
| Inflation | TIPS minus nominal Treasuries (breakeven) blended with commodities |
| Defensiveness | Safe-haven basket (gold, JPY, CHF, USD), orthogonalised to growth |

**Style layer (in-house, cross-asset)** — long-short across the universe (equity indices, bond markets, commodities, FX proxies):
Value, Momentum, Carry (+ optional Defensive/low-risk).

Assets map to factors via rolling (EWMA-weighted) regressions → betas **B**; covariance **Σ = B Σf Bᵀ + D**.

## SAA — factor-space optimisation
1. Compute factor exposures of the reference portfolio per profile (Conservative 30/70, Balanced 60/40, Growth 80/20).
2. Set target exposures: **keep total risk / growth exposure, rediversify** across duration, inflation, defensiveness and style premia.
3. Solve for long-only ETF weights that hit the targets at lowest idiosyncratic risk and cost (weight bounds, cluster limits).
4. Comparison set: asset-level mean-variance (with CMAs), HRP / hierarchical 2-stage MVO (§2.2), and the 60/40 reference.
5. CMAs: equilibrium (reverse-optimised) blended with building-block forecasts; factor premia derived from these.

## TAA — factor views → asset tilts
- Signals: momentum, carry, value, macro composite (~8 FRED indicators: growth, policy, inflation, credit), risk/sentiment.
- Signals produce **views on factors**, weighted by rolling information coefficient (IC); size via risk budgeting.
- Views translated to asset tilts that minimise tracking error to the desired factor tilt, within a TE budget vs SAA.
- Discretionary overlay: `config/views.yaml`, tracked and attributed separately.
- Attribution reported by factor (SAA vs TAA vs overlay vs implementation).

## Instruments
- Core: long-only ETFs. Overlay: futures-style sleeve (ETF return − cash) allowing modest shorts/leverage for TAA and
  style factors, within gross/net and TE limits.

## Universe (~18) & data
Equities: US, Europe, Japan, EM, Asia ex-Japan · Bonds: UST short & long, global agg, TIPS, IG, HY, EM debt ·
Real/diversifiers: gold, broad commodities, global REITs · Cash.
History: **ETF prices spliced with free index proxies** (FRED yields → bond returns, Ken French equity data, gold/commodity series)
back to ~1990s. Sources: yfinance, FRED/ALFRED, Ken French library.

## Discipline
Walk-forward only; data release lags and point-in-time macro (ALFRED); after-cost results; turnover reported; "what didn't work" kept.

## Dashboard pages
1. Current Allocation (SAA + TAA = final, with per-tilt rationale in factor terms)
2. Factor Lab (factor returns, asset betas, target vs achieved exposures, clustering)
3. SAA Lab (CMAs, factor-space vs MVO vs HRP vs 60/40, efficient frontier, profiles)
4. Signals (factor-view heatmap, rolling IC, macro composite)
5. Risk & Diversification (factor risk contributions, conditional correlations, crisis replays 2000-02 / 2008 / 2020 / 2022)
6. Performance (walk-forward backtest, factor attribution, Sharpe / IR / Sortino / Omega, drawdowns, costs)
7. Implementation (trade list, costs, rebalance bands, TE usage)

## Build sequence
1. Thin end-to-end slice: data + backfill, 4 macro factors, betas, simple factor-space SAA vs MVO, backtest, 2-page dashboard
2. Full SAA: profiles, CMAs, HRP/hierarchical comparison
3. Style factors + full TAA (signals → factor views → tilts, IC, risk budget)
4. Risk analytics: conditional correlations, stress/crisis replays
5. Implementation page, factsheet PDF, deployment
6. Optional: hedging comparison, de-smoothed private assets

## Stack
Python · pandas/numpy · cvxpy · scikit-learn/scipy · statsmodels · Streamlit · pytest
