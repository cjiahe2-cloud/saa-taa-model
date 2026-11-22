# Factor-Based Multi-Asset Allocation

A working strategic asset allocation (SAA) model built in **factor space**. It is compared with a 60/40-style
reference portfolio and classic mean-variance, tested walk-forward, and shown in an interactive dashboard.

> Hypothetical model for educational and research purposes only. Not investment advice. Public data only.

## What it does

1. **Builds four investable macro factors** from market prices: *growth, duration, inflation, defensiveness*.
   Inflation and defensiveness are orthogonalised (using past data only) so that each factor carries risk the
   others don't.
2. **Measures each ETF's factor sensitivities** with EWMA-weighted regressions. These give a factor risk model:
   Σ = B Σ<sub>f</sub> Bᵀ + D.
3. **Sets factor targets per risk profile.** Each target keeps the reference portfolio's systematic risk but
   spreads it across factors according to a risk budget (e.g. Balanced: growth 55%, duration 20%,
   inflation 15%, defensiveness 10%).
4. **Solves for the long-only ETF mix** that best delivers those exposures with the least asset-specific risk.
5. **Backtests walk-forward**: annual re-estimation, monthly rebalancing, 10 bps costs. Strategies are compared
   on Sharpe, information ratio, Sortino, Omega, drawdown and crisis windows.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate on macOS/Linux
pip install -e ".[dev]"
python scripts/run_pipeline.py                       # downloads data, builds factors, runs backtest
streamlit run app/Home.py                            # dashboard at http://localhost:8501
pytest                                               # unit tests
```

Optional: copy `.env.example` to `.env` and add your free `FRED_API_KEY` (from fred.stlouisfed.org). This extends FX history
and other backfills to the early 1990s, so the backtest covers the 2000-02 bear market.

## Layout

```
config/            universe.yaml (assets, proxies), model.yaml (profiles, budgets, constraints)
src/saataa/data    Yahoo / Ken French / FRED loaders, ETF + proxy return splicing
src/saataa/factors macro factor construction, factor risk model
src/saataa/saa     reference portfolio, factor-space SAA, mean-variance
src/saataa/backtest walk-forward engine, performance metrics
app/               Streamlit dashboard (Home, Factor Lab, SAA Backtest)
data/output/       pipeline outputs read by the dashboard
```

## Data and proxies

| Asset | ETF | Proxy before inception |
|---|---|---|
| US / Europe / Japan / EM / Asia ex-Japan equities | SPY, VGK, EWJ, EEM, AAXJ | Ken French regional market returns (USD) |
| US Treasuries 1-3Y / 7-10Y / 20Y+ | SHY, IEF, TLT | Constant-maturity bonds priced from yields |
| Gold, commodities, REITs | GLD, DBC, VNQ | Gold futures; S&P GSCI + T-bills; IYR |
| Global agg, TIPS, IG, HY, EM debt | BNDX, TIP, LQD, HYG, EMB | none yet; enter after 3 years of ETF data |

## Status

Phase 1 of the plan in [SPEC.md](SPEC.md) is done: the end-to-end slice. Next come full capital market
assumptions, the hierarchical/HRP comparison, cross-asset style factors (value, momentum, carry) and the
tactical layer (factor views turned into asset tilts).

### Findings so far (Balanced profile, Jan 1996 to Oct 2026, with FRED backfills)

| | Reference 60/40 | Factor SAA | Mean-Variance |
|---|---|---|---|
| Ann. return | 7.4% | 6.2% | 8.1% |
| Volatility | 9.3% | 8.1% | 10.0% |
| Sharpe | 0.57 | 0.50 | 0.60 |
| Max drawdown | −31.7% | −21.4% | −24.2% |
| Dot-com bust (2000-02) | −19.9% | −4.3% | −17.4% |
| GFC (2007-09) | −31.7% | −17.9% | −16.4% |
| Inflation shock (2022) | −19.2% | −20.9% | −24.1% |

- **The factor SAA is a resilience result, not a return result.** It lost much less in the equity-led crises
  (dot-com, GFC), but its Sharpe ratio was lower. The inflation factor earned about zero (+0.4% a year), so the
  risk budgeted to it cost return.
- **2022 is the weak spot.** When stocks and bonds fell together, the factor SAA did no better than 60/40: its
  inflation exposure did not offset losses in credit and long Treasuries. This is the case the source framework
  warns about, and the tactical layer (Phase 3) is meant to address it.
- **The defensiveness factor works as designed.** It made money in 76% of the worst equity months, against 60%
  for duration, while having low correlation with duration (+0.23).
- **Mean-variance had the highest Sharpe**, but its weights are concentrated (currently ~29% gold, driven by
  trailing returns). This is the estimation-error problem that motivates the factor approach. Phase 1 uses a
  placeholder for expected returns (CMAs); Phase 2 replaces it.
