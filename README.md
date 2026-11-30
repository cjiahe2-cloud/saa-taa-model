# Multi-Asset Allocation Model

A working **strategic and tactical asset allocation (SAA + TAA)** model for a global multi-asset portfolio (USD). It follows a
practitioner process: start from a simple reference portfolio, expand the universe, set capital market
assumptions, and build the allocation with a two-stage hierarchical optimisation. Results are shown in an
interactive dashboard.

> Hypothetical model for educational and research purposes only. Not investment advice. Public data only.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| **1. SAA** | Reference portfolio → expanded universe → CMAs → two-stage hierarchical optimisation | ✅ done |
| **2. TAA** | Momentum, value, carry and macro signals → walk-forward IC → risk-budgeted tilts around the SAA | ✅ done |
| 3. Correlation & diversification | Hierarchical clustering; four macro factors (growth, duration, inflation, defensiveness); crisis analysis | planned (factor model already used for the SAA's factor risk report) |
| 4. Implementation & monitoring | Trade list, rebalancing, attribution | planned |

Design details: [SPEC.md](SPEC.md). In progress: an institutional SAA upgrade for a sovereign-style fund
([plan](docs/design/institutional-saa-plan.md), [decision log](docs/decisions.md)).

## How the SAA is built

1. **Reference portfolio.** Only equities and government bonds, matched to risk tolerance:
   Conservative 30/70, Balanced 60/40, Growth 80/20. Its volatility is the risk target.
2. **Expanded universe in building blocks.** Assets that move together form one block:
   *equities* (US, Europe, Japan, EM, US REITs), *government bonds* (US Treasuries 1-3Y/7-10Y/20Y+,
   global ex-US hedged, TIPS), *credit* (IG, HY, EM debt), *gold*, *commodities*, *cash*.
3. **Capital market assumptions.** About 10-year expected returns:
   - *Equilibrium:* reverse optimisation from an approximate global market portfolio.
   - *Conditional:* current valuations. Government bonds earn expected cash plus the Fed's term premium at their
     maturity; credit earns the same plus its spread (FRED) minus expected losses; equities are built from dividends, net buybacks, real growth, a US
     valuation drag (Shiller CAPE) and inflation. Converted to arithmetic
     returns before blending.
   - The two are blended 50/50.
   - Risk is an average of 10- and 20-year monthly estimates, with correlation shrinkage.
4. **Two-stage hierarchical optimisation.**
   - *Stage 1:* market-cap splits inside each block, adjustable for liquidity, views or client preferences.
   - *Stage 2:* gold and commodities are *diversifying alternatives*, sized by **the largest weight that keeps
     them within a risk budget** (10% of portfolio risk). No return forecast is needed. The core blocks are set by
     **mean-variance utility** at the reference's own implied risk aversion, within a risk anchor: volatility ≤
     reference, tracking error vs the reference ≤ 2%, equity beta ≤ reference.
5. **Factor risk check (diagnostic only).** The result is decomposed into four macro factors (growth, duration,
   inflation, defensiveness) to show where diversification is real. Factors describe the SAA; they do not drive it.

## Results (as of Oct 2026, hypothetical)

| Profile | Expected return: reference → SAA | Volatility: reference → SAA | Diversifiers' share of risk | Equity share of risk | Growth-factor share of risk |
|---|---|---|---|---|---|
| Conservative | 5.63% → 5.37% | 6.1% → 5.2% | 0% → 10% | 63% → 41% | 66% → 51% |
| Balanced | 6.39% → 6.31% | 9.6% → 9.0% | 0% → 10% | 92% → 73% | 90% → 81% |
| Growth | 6.90% → 6.82% | 12.2% → 11.6% | 0% → 7% | 98% → 84% | 94% → 89% |

These are ex-ante figures from the capital market assumptions, not backtested results (see Limitations).
Nominal USD; subtract 2.34% expected inflation (10-year breakeven) for real returns.

Cash rate: 4.03%, the expected 10-year average (10-year Treasury yield 4.94% − term premium 0.91%).

**What this shows:**
- **The optimiser now responds to the CMAs.** "Maximise return at the reference's volatility" ran into its limits
  (three core blocks, three binding conditions), so the expected returns did not affect the weights. With
  mean-variance utility at the reference's own risk aversion, Balanced credit moves from 13% to 20% as the weight
  on equilibrium returns goes from 0% to 100% (`construction_comparison.csv`).
- **The SAA is slightly safer than the reference, by choice.** The valuation-based CMAs give equities a lower
  premium than equilibrium, so at the reference's risk appetite the optimiser takes less equity risk: Balanced
  volatility 9.0% vs 9.6%, expected return 9bp lower, Sharpe 0.25 vs 0.25. The 2% tracking-error budget binds
  and stops it de-risking further; with a 3% budget it would cut volatility to 7.8%.
- **The weights are not precise.** Portfolios within 5bp of the optimum hold 0–20% credit and 15–38% government
  bonds (Balanced); resampled weights span a similar range. The largest input sensitivities are the stock-bond
  correlation, credit loss assumptions and the TE budget; the equity building blocks barely move Balanced
  (< 1pp). Because government bonds and credit are both priced off expected cash, the cash-rate rule no longer
  moves Balanced (0.3pp).
- **Anchoring matters.** An unanchored optimiser on valuation-only CMAs puts 64% in credit and nothing in
  government bonds or gold (Balanced).
- **The SAA loses less than the reference in every stress test.** Balanced: 2008 −29% vs −34%, dot-com −14%
  vs −21%, stagflation −12% vs −16%, 2022 −17% vs −18%. Part of this is its slightly lower risk; against a
  portfolio with the same diversifiers at the reference's full volatility (the simple rule), the SAA still does
  better in equity-led crashes but slightly worse in 2022 and a rates-up scenario, where its extra government
  bonds hurt (`stress_tests.csv`).
- **Over 20 years the SAA trades a little median return for a better bad case.** In 10,000 simulated 20-year
  paths (real terms, block bootstrap of history re-centred to the CMAs), Balanced median real return 3.80% vs
  3.86% for the reference; 1-in-20 bad case −0.82% vs −1.10% a year; chance of losing money after inflation 8.6%
  vs 10.0%; typical worst real drawdown −28% vs −32%. The SAA beats the reference on 46% of paths, as expected of
  a slightly lower-risk portfolio. Conservative gives up more median return (2.98% vs 3.26%) because its SAA
  takes noticeably less risk (`outcomes.csv`).
- **Risk budget by layer.** Of the live Balanced portfolio's 9.3% volatility, the reference contributes 9.2pp, the
  SAA decisions −0.3pp and the TAA tilts +0.3pp. Active risk vs the reference is 2.4%: 72% from the SAA layer
  (full 2% budget used, mostly gold) and 28% from the TAA (1.2% of its 2% budget, IR ≈ 0.4 both ex-ante and in the
  backtest). The two layers are nearly uncorrelated (0.1), so their risks partly offset (`risk_budget.csv`).
- **Diversifiers are kept within budget.** Gold and commodities take 7–10% of risk; equities' share of risk falls
  by 14–23pp, growth's factor share by 5–15pp. The factor view is a diagnostic.
- **Every input is traceable.** Each expected return lists its method, inputs and source in the dashboard. Manual
  estimates are flagged for verification.

## How the TAA works

Tilts around the SAA, built the way the doc describes: systematic signals, confidence measured by the
information coefficient (IC), positions sized by risk budgeting, plus a documented discretionary overlay.

1. **Nine decisions**, each a long/short pair. *Between blocks:* equities vs government bonds, credit vs government
   bonds, commodities vs equities, gold vs government bonds. *Within blocks:* US vs developed ex-US, EM vs
   developed, duration (7-10Y vs 1-3Y), TIPS vs nominals, high yield vs investment grade.
2. **Four signals**, scored in standard deviations:
   - *Momentum:* 12-month relative return divided by its volatility.
   - *Value:* 5-year reversal.
   - *Carry:* yield advantage vs its own history (FRED), where free history exists.
   - *Macro:* a four-indicator composite of growth (CFNAI), inflation momentum (CPI), financial conditions (NFCI)
     and risk sentiment (VIX), lagged for publication delay.
3. **Confidence.** Each signal's IC is its correlation with the next month's risk-adjusted return. It is estimated
   walk-forward and pooled across decisions. Signals are weighted by IC, and IC ≤ 0 means no weight.
4. **Sizing.** Expected active return = √12 × IC × score × volatility. Each decision's stand-alone risk is set in
   proportion to IC × score. Limits: 2% tracking error vs the SAA, ±5pp per position, block and asset, and
   long-only. A position never goes against its own signal.

## TAA results (walk-forward backtest, Feb 2000 – Oct 2026, hypothetical)

| Profile | Active return (net) | Tracking error | Information ratio | Hit rate |
|---|---|---|---|---|
| Conservative | +0.66% | 1.31% | 0.50 | 59% |
| Balanced | +0.61% | 1.42% | 0.43 | 57% |
| Growth | +0.65% | 1.38% | 0.47 | 58% |

**What this shows:**
- **Momentum does the work.** On its own it earns an IR of about 0.4. Carry is weakly positive, macro is flat,
  and 5-year reversal (value) *lost* money over this period (IR −0.3).
- **Weighting by IC matters more than adding signals.** An equal-weight blend of all four signals earns an IR of
  about 0.08, because value cancels momentum. Walk-forward IC weighting learns to drop value without hindsight
  (its IC has been negative since the 1990s) and earns an IR of 0.43.
- **Risk budgeting vs full mean-variance.** Letting correlations size the positions gives a similar IR (0.48), but
  it treats correlated views as substitutes and concentrates in a few positions (2 of 9 today). Without the sign
  rule it would even take positions against their own signal as hedges. Risk budgeting keeps every view visible
  and is easier to explain to an investment committee.
- **About 1.1% of the 2% budget is used on average.** The ±5pp limits and long-only constraint bind first. Credit
  tilts are small because the SAA holds little credit.
- **Honest caveats.** The SAA is held at today's weights. Before ETFs existed, legs use documented proxies, and
  the TAA's ICs and design choices were made on this same history.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate on macOS/Linux
pip install -e ".[dev]"
cp .env.example .env                                 # then add your free FRED_API_KEY (fred.stlouisfed.org)
python scripts/snapshot_inputs.py                    # download all inputs and freeze them in data/inputs/<as_of>/
python scripts/run_saa.py                            # CMAs -> SAA for all profiles, from the latest snapshot
python scripts/run_taa.py                            # signals -> ICs -> live TAA + walk-forward backtest (~2 min)
python scripts/run_risk_budget.py                    # risk budget by layer: reference -> SAA -> TAA
streamlit run app/Home.py                            # dashboard at http://localhost:8501
pytest                                               # unit tests
```

Every run reads a frozen, dated input snapshot, so reruns give identical results; refresh the data by creating
a new snapshot (`--snapshot NAME` picks an older one). All settings live in [`config/saa.yaml`](config/saa.yaml) (profiles, block splits, CMA inputs, risk budgets, limits)
and [`config/taa.yaml`](config/taa.yaml) (decisions, signals, IC, tracking-error budget, discretionary overlay).

## Layout

```
config/saa.yaml       Phase 1 settings (profiles, blocks, CMAs, risk budgets, limits)
config/taa.yaml       Phase 2 settings (decisions, signals, sizing, overlay)
config/universe.yaml  assets, ETFs and historical proxies
src/saataa/data       Yahoo / Ken French / FRED loaders, dated input snapshots, ETF + proxy return splicing
src/saataa/saa        cma.py (capital market assumptions), hierarchical.py (two-stage optimisation),
                      diagnostics.py, stress.py (stress tests), outcomes.py (20-year outcome simulation),
                      risk_budget.py (risk by layer)
src/saataa/taa        signals.py, ic.py (walk-forward IC), sizing.py (risk budgeting), backtest.py
src/saataa/factors    four-factor model (factor risk report for the SAA; fuller use in Phase 3)
scripts/snapshot_inputs.py  download and freeze all inputs (dated snapshot)
scripts/run_saa.py    Phase 1 pipeline
scripts/run_taa.py    Phase 2 pipeline (run after run_saa.py)
app/                  Streamlit dashboard: SAA (incl. efficient frontier), CMAs, Building Blocks, TAA, TAA Backtest
```

## Limitations

- **The SAA is ex-ante only.** It is built once on current data and has no historical backtest: its inputs
  (trailing P/E, ICE BofA credit yields, market-cap splits) have no free point-in-time history. The TAA backtest
  holds today's SAA weights throughout and measures only the active return of the tilts.
- Market-cap splits and the global market portfolio are approximate, rounded public figures.
- Equity P/E ratios come from Yahoo and are approximate; they can be overridden in config.
- The global ex-US hedged bond yield is a manual estimate.
- Currency hedging costs, fees and taxes are not modelled.
- Expected returns are long-term assumptions, not forecasts of actual results.
- TAA: macro data uses today's vintage (CFNAI is revised), and only a one-month publication lag is applied.
  Equity and commodity carry are missing because there is no free history. The macro sign map is a prior, not
  fitted.
