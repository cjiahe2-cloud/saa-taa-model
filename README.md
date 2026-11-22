# Multi-Asset Allocation Model

A working **strategic asset allocation (SAA)** model for a global multi-asset portfolio (USD). It follows a
practitioner process: start from a simple reference portfolio, expand the universe, set capital market
assumptions, and build the allocation with a two-stage hierarchical optimisation. Results are shown in an
interactive dashboard.

> Hypothetical model for educational and research purposes only. Not investment advice. Public data only.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| **1. SAA** | Reference portfolio → expanded universe → CMAs → two-stage hierarchical optimisation | ✅ done |
| 2. TAA | Momentum, carry and value signals, macro and risk sentiment, risk budgeting | planned |
| 3. Correlation & diversification | Hierarchical clustering; four macro factors (growth, duration, inflation, defensiveness); crisis analysis | planned (factor code prototyped) |
| 4. Implementation & monitoring | Trade list, rebalancing, attribution | planned |

Design details: [SPEC.md](SPEC.md).

## How the SAA is built

1. **Reference portfolio.** Only equities and government bonds, matched to risk tolerance:
   Conservative 30/70, Balanced 60/40, Growth 80/20. Its volatility is the risk target.
2. **Expanded universe in building blocks.** Assets that move together form one block:
   *equities* (US, Europe, Japan, EM, US REITs), *government bonds* (US Treasuries 1-3Y/7-10Y/20Y+,
   global ex-US hedged, TIPS), *credit* (IG, HY, EM debt), *gold*, *commodities*, *cash*.
3. **Capital market assumptions.** About 10-year expected returns:
   - *Equilibrium:* reverse optimisation from an approximate global market portfolio.
   - *Conditional:* current valuations. Treasury, TIPS and credit yields come from FRED; equity earnings yields
     come from P/E ratios.
   - The two are blended 50/50.
   - Risk is estimated from 10 years of monthly returns, with correlation shrinkage.
4. **Two-stage hierarchical optimisation.**
   - *Stage 1:* market-cap splits inside each block, adjustable for liquidity, views or client preferences.
   - *Stage 2:* gold and commodities are *diversifying alternatives*, sized by **the largest weight that keeps
     them within a risk budget** (10% of portfolio risk). No return forecast is needed. The core blocks are set by
     **mean-variance** at the reference portfolio's volatility, within ±15pp of the reference.

## Results (as of Oct 2026, hypothetical)

| Profile | Expected return: reference → SAA | Volatility | Diversifiers' share of risk | Equity share of risk |
|---|---|---|---|---|
| Conservative | 6.00% → 6.07% | 6.3% | 0% → 10% | 60% → 62% |
| Balanced | 6.96% → 6.98% | 9.5% | 0% → 10% | 90% → 85% |
| Growth | 7.60% → 7.61% | 11.8% | 0% → 7% | 97% → 89% |

**What this shows:**
- **The SAA reaches the same risk with a broader set of risk sources.** In Balanced and Growth, equities'
  dominance of portfolio risk falls, with about 7–10% of risk moved to gold and commodities.
- **Expected return barely changes.** That's by design: the CMAs are anchored to equilibrium, which makes the
  market mix close to optimal, so the optimiser has no reason to make large bets. In conservative portfolios,
  cash currently yields about the same as bonds, so the optimiser trims bonds toward their floor.
- **Every input is traceable.** Each expected return lists its method, inputs and source in the dashboard. Manual
  estimates are flagged for verification.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate on macOS/Linux
pip install -e ".[dev]"
cp .env.example .env                                 # then add your free FRED_API_KEY (fred.stlouisfed.org)
python scripts/run_saa.py                            # data -> CMAs -> SAA for all profiles
streamlit run app/Home.py                            # dashboard at http://localhost:8501
pytest                                               # unit tests
```

All settings live in [`config/saa.yaml`](config/saa.yaml): profiles, block splits, CMA inputs, risk budgets
and limits.

## Layout

```
config/saa.yaml       Phase 1 settings (profiles, blocks, CMAs, risk budgets, limits)
config/universe.yaml  assets, ETFs and historical proxies
src/saataa/data       Yahoo / Ken French / FRED loaders, ETF + proxy return splicing
src/saataa/saa        cma.py (capital market assumptions), hierarchical.py (two-stage optimisation)
src/saataa/factors    four-factor model (prototype for Phase 3)
src/saataa/backtest   walk-forward engine (prototype for Phase 3)
scripts/run_saa.py    Phase 1 pipeline
app/                  Streamlit dashboard: SAA, CMAs, Building Blocks
```

## Limitations

- Market-cap splits and the global market portfolio are approximate, rounded public figures.
- Equity P/E ratios come from Yahoo and are approximate; they can be overridden in config.
- The global ex-US hedged bond yield is a manual estimate.
- Currency hedging costs, fees and taxes are not modelled.
- Expected returns are long-term assumptions, not forecasts of actual results.
