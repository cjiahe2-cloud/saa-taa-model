# Multi-Asset Allocation Model

A working **strategic and tactical asset allocation (SAA + TAA)** model for a global multi-asset portfolio (USD). It follows a
practitioner process: start from a simple reference portfolio, expand the universe, set capital market
assumptions, and build the allocation with a two-stage hierarchical optimisation. Results are shown in an
interactive dashboard.

**Status:** SAA and TAA complete, each independently reviewed and written up as an investment-committee paper.

**Live dashboard: [saa-taa-model.streamlit.app](https://saa-taa-model-l6h6rsmunrshpjaksi4yaj.streamlit.app)**
(free hosting: if the app has been idle, click the wake-up button and allow about a minute to start).

> Hypothetical model for educational and research purposes only. Not investment advice. Public data only.

## What this demonstrates

An institutional-style portfolio optimiser, built in Python (NumPy, SciPy, pandas):

- **Constrained mean-variance optimisation.** Utility = expected return − (λ/2) × variance, with λ implied by the
  reference portfolio, solved under tracking-error, equity-beta, volatility and policy limits
  ([`hierarchical.py`](src/saataa/saa/hierarchical.py)).
- **Two-stage hierarchical construction.** Market-cap weights inside each block of similar assets; the optimiser
  only chooses between blocks. Gold and commodities are sized by risk (Euler risk-contribution budgets, weight caps and the
  tracking-error budget), and the two stages iterate to convergence.
- **Inputs built, not assumed.** Reverse-optimised equilibrium returns blended with building-block forecasts
  (yields, term premia, credit spreads, CAPE); covariance from 10- and 20-year windows with Ledoit-Wolf shrinkage
  ([`cma.py`](src/saataa/saa/cma.py)).
- **Tests of the optimiser itself.** Efficient frontiers, near-optimal ranges, resampling, a one-input-at-a-time
  sensitivity (tornado), a tracking-error frontier and an unconstrained comparison.
- **Risk and outcomes.** Historical and hypothetical stress tests, a 10,000-path simulation of 20-year real
  returns, and tracking-error decomposition by block.
- **Governance.** Dated decision log, frozen input snapshots, rebalancing and review rules, and an
  investment-committee [paper](docs/saa-paper.md) generated from the outputs.
- **Tactical layer.** Five IC-weighted signals, risk-budgeted long-only tilts, a walk-forward backtest with
  pre-registered robustness checks, and its own [TAA paper](docs/taa-paper.md).

Also: a Streamlit dashboard and 88 unit tests.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| **1. SAA** | Reference portfolio → expanded universe → CMAs → two-stage hierarchical optimisation | ✅ done |
| **2. TAA** | Momentum, value, carry and macro signals → walk-forward IC → risk-budgeted tilts around the SAA | ✅ done |
| 3. Correlation & diversification | Hierarchical clustering; four macro factors (growth, duration, inflation, defensiveness); crisis analysis | planned (factor model already used for the SAA's factor risk report) |
| 4. Implementation & monitoring | Trade list, rebalancing, attribution | planned |

**Main deliverable: the [SAA paper](docs/saa-paper.md)** ([Word version](docs/saa-paper.docx)), an investment
committee-style review of the 65/35 policy portfolio, generated from the model outputs. The
**[TAA paper](docs/taa-paper.md)** ([Word version](docs/taa-paper.docx)) does the same for the tactical tilts:
process, current positioning, track record, signal evidence and limitations.

Design details: [SPEC.md](SPEC.md). Institutional SAA upgrade for a sovereign-style fund:
[plan](docs/design/institutional-saa-plan.md), [decision log](docs/decisions.md).

## How the SAA is built

1. **Reference portfolio.** One policy portfolio for a sovereign-style fund (USD base, 20-year real-return
   objective): **65% global equities / 35% government bonds**, following the 65/35 mix GIC has publicly disclosed for its
   Reference Portfolio (GIC's bond leg is global bonds; here it is implemented as government bonds; this model
   does not replicate any real fund). Its volatility and equity beta are the risk anchor;
   50/50 and 80/20 references are run as a sensitivity.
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
   - *Stage 2:* gold and commodities are *diversifying alternatives*, sized by risk, not return forecasts: each
     has a **risk budget** (together 10% of portfolio risk) and a weight cap. Commodities stop at their risk
     budget; gold stops just under its 10% cap, where the 2% tracking-error budget binds. The core blocks are set by
     **mean-variance utility** at the reference's own implied risk aversion, within a risk anchor: volatility ≤
     reference, tracking error vs the reference ≤ 2%, equity beta ≤ reference.
5. **Factor risk check (diagnostic only).** The result is decomposed into four macro factors (growth, duration,
   inflation, defensiveness) to show where diversification is real. Factors describe the SAA; they do not drive it.

## Scope: why no private markets?

Large funds diversify mainly through private markets (private equity, real estate, infrastructure). They are
excluded here for the two reasons below, so gold and commodities stand in as the diversifiers.

- **No reliable free data.** Private-market returns are appraisal-based and smoothed, so their volatility and
  correlations look artificially low, and an optimiser would over-allocate to them.
- **They need a different framework:** illiquidity, commitment pacing and a liquidity budget.

**How I would add them:** de-smooth the returns, then treat each private asset as its public equivalent plus an
illiquidity premium (e.g. private equity ≈ levered equities). This is how reference-portfolio funds such as CPP
Investments fund private investments from the reference.

## Results (as of Oct 2026, hypothetical)

| 65/35 | Reference | SAA |
|---|---|---|
| Equities / government bonds / credit / gold / commodities (%, rounded) | 65 / 35 / 0 / 0 / 0 | 53 / 19 / 14 / 10 / 4 |
| Expected return (nominal) | 6.51% | 6.45% |
| Volatility | 10.2% | 9.8% |
| Sharpe ratio | 0.24 | 0.25 |
| Equity beta | 0.68 | 0.63 |
| Tracking error vs reference | – | 2.0% (budget 2%) |
| Diversifiers' / equities' share of risk | 0% / 94% | 10% / 78% |
| Growth-factor share of risk | 91% | 84% |

These are ex-ante figures from the capital market assumptions, not backtested results (see Limitations).
Nominal USD; subtract 2.34% expected inflation (10-year breakeven) for real returns.
Cash rate: 4.03%, the expected 10-year average (10-year Treasury yield 4.94% − term premium 0.91%).

Other references, same process (`reference_sensitivity.csv`): 50/50 → SAA 34/37/19/7/3 (volatility 8.3% → 7.6%);
80/20 → SAA 67/5/15/9/4 (12.2% → 11.6%). The 2% tracking-error budget binds in all three.

**What this shows:**
- **The optimiser responds to the CMAs.** "Maximise return at the reference's volatility" ran into its limits
  (three core blocks, three binding conditions), so the expected returns did not affect the weights. With
  mean-variance utility at the reference's own risk aversion, credit moves from 11% to 20% as the weight on
  equilibrium returns goes from 0% to 100% (`blend_sensitivity.csv`).
- **The SAA is slightly safer than the reference, by design.** Funding the diversifiers and credit within the
  tracking-error and equity-beta limits takes equities to 53% at every blend weight; the valuation-based CMAs then
  favour government bonds over credit: volatility 9.8% vs 10.2%, expected return 6bp lower, Sharpe 0.25 vs 0.24. The 2% tracking-error budget binds and stops it
  de-risking further; with a 3% budget it would cut volatility to 8.4% (`te_frontier.csv`).
- **The weights are not precise.** Portfolios within 5bp of the optimum hold 0–20% credit and 10–31% government
  bonds; resampled weights span a similar range. The largest input sensitivities are the market Sharpe ratio, the
  stock-bond correlation, credit loss assumptions and the TE budget (each up to 6–8pp); the equity building blocks
  and the cash-rate rule barely move the weights (< 0.5pp; `tornado.csv`).
- **Anchoring matters.** An unanchored optimiser on valuation-only CMAs puts 55% in credit and nothing in
  government bonds or gold.
- **The SAA loses less than the reference in every stress test:** 2008 −32% vs −37%, dot-com −17% vs −23%,
  stagflation −13% vs −17%, 2022 −17% vs −19%. Part of this is its slightly lower risk; against a portfolio with
  the same diversifiers at the reference's full volatility (the simple rule), the SAA still does better in
  equity-led crashes but slightly worse in 2022 and a rates-up scenario, where its larger fixed-income holding (bonds plus credit, 33% vs
  25%) hurts
  (`stress_tests.csv`).
- **Over 20 years the SAA trades a little median return for a better bad case.** In 10,000 simulated 20-year
  paths (real terms, block bootstrap of history re-centred to the CMAs): median real return 3.91% vs 3.95% a
  year; 1-in-20 bad case −1.05% vs −1.30%; chance of losing money after inflation 9.4% vs 10.6%; typical worst real
  drawdown −31% vs −34%. The SAA beats the reference on 47% of paths, as expected of a slightly lower-risk
  portfolio (`outcomes.csv`).
- **Risk budget by layer.** Of the live portfolio's 10.2% volatility, the reference contributes 10.0pp, the SAA
  decisions −0.2pp and the TAA tilts +0.5pp. Active risk vs the reference is 2.0%, within the 3% total limit: 89%
  from the SAA layer (full 2% budget used, mostly gold) and 11% from the TAA (0.9% of its 2% budget). The two
  layers are slightly negatively correlated (−0.2), so their risks partly offset (`risk_budget.csv`).
- **Diversifiers are kept within budget.** Gold and commodities take 10% of risk; equities' share of risk falls
  by 16pp, growth's factor share by 7pp. The factor view is a diagnostic.
- **Every input is traceable.** Each expected return lists its method, inputs and source in the dashboard. Manual
  estimates are flagged for verification.

## Governance (stated policy, `investor.policies` in `config/saa.yaml`)

- **Derivatives:** for hedging only (e.g. FX forwards to hedge currency); never for leverage, short positions or
  tactical views. The model holds none directly today (BNDX hedges its currency inside the fund).
- **Currency:** foreign equities unhedged (diversifies a USD investor; the CMAs assume no currency return);
  non-USD government bonds hedged to USD; credit, gold and commodities are USD-priced.
- **Rebalancing:** checked monthly; trades happen only when a block leaves its range. Equities ±3pp; other blocks
  ±2pp or ±25% of their weight, whichever is smaller (commodities ±0.9pp). Outside the range, trade halfway back
  to the SAA weight; cash flows are used first. Example: a rally lifts equities from 53% to 57% → sell 2pp, spread
  over the underweight blocks (`rebalancing_example.csv`).
- **Review:** annual, with refreshed CMAs; a full review every 5 years. An early review is triggered if a refresh
  moves any block by more than 5pp, or tracking error or equity beta exceed their limits; each run checks this
  (`review_triggers.csv`).

## How the TAA works

Tilts around the SAA, built the way the source framework describes: systematic signals, confidence measured by
the information coefficient (IC), positions sized by risk budgeting, plus a documented discretionary overlay.

1. **Nine decisions**, each a pair: overweight one leg, funded by underweighting the other. The portfolio stays
   long-only and unlevered (no short positions or leverage; derivatives for hedging only, so none in the
   TAA, whose tilts are views, not hedges). *Between blocks:* equities vs
   government bonds, credit vs government bonds, commodities vs the 65/35 mix, gold vs the 65/35 mix (the
   diversifiers are funded from the reference mix so that they do not cancel the equity view). *Within blocks:*
   US vs developed ex-US, EM vs developed, duration (7-10Y vs 1-3Y), TIPS vs nominals, high yield vs investment
   grade. The last two are duration-matched: Treasuries in their legs cancel the rate bet, so each is a pure
   inflation or credit-quality view.
2. **Five signals**, scored in standard deviations:
   - *Momentum:* 12-month relative return divided by its volatility.
   - *Value:* how cheap the first leg looks vs the second, using the SAA's own building blocks rebuilt each
     month, compared with its own last 10 years. Equities vs bonds: CAPE earnings yield − real bond yield;
     duration: term premium (7-10Y vs 1-3Y); TIPS: expected inflation − breakeven; US vs ex-US and EM vs
     developed: dividend yields. Credit is left to carry, and commodities and gold have no valuation measure.
   - *Carry:* yield advantage vs its own history (FRED), where free history exists.
   - *Macro:* eight FRED indicators, two per theme: growth (Chicago Fed activity index, jobless claims),
     inflation (CPI and producer-price momentum), monetary policy (2-year yield change, 10Y−3M curve) and
     credit conditions (Chicago Fed financial conditions, Fed loan officer survey). Each decision maps the
     themes with an economic sign. Published data are lagged one month; market prices (yields, VIX) are not.
   - *Risk/sentiment:* the 3-month change in VIX (rising fear favours bonds, gold and the US).
3. **Confidence.** Each signal's IC is its correlation with the next month's risk-adjusted return, estimated
   walk-forward and pooled across decisions. Signals are weighted by IC (IC ≤ 0 means no weight), and each
   decision's combined score is rescaled to one standard deviation, so decisions with fewer signals do not get
   larger scores.
4. **Sizing.** Expected active return = √12 × IC × score × volatility, and each decision's stand-alone risk is set
   in proportion to IC × score. The scale is fixed at a reference IC of 0.05, so the TAA takes less risk when
   measured ICs fall. Limits: 2% tracking error vs the SAA, at most 40% of that risk in any one decision, ±5pp
   per position, block and asset, and long-only. A position never goes against its own signal.
5. **Risk limits by layer.** The SAA has 2% tracking error vs the reference and the TAA 2% vs the SAA. On top, a
   **3% total limit** applies to the live portfolio vs the reference (on the SAA's CMA covariance). If the tilts
   would breach it, they are all scaled down pro rata; the SAA is never changed. Today the total is 2.0%.
6. **Discretionary overlay.** Investment-committee score adjustments, each with a rationale and date, applied to
   the live tilts only. None are in force; an illustrative example (trimming equities vs government bonds by
   0.5 sd, which cuts that position from 5.0pp to 3.6pp) is shown as a what-if in the dashboard.

Signals and trades both use the month-end close. Every design choice, and each result, is dated in the
[decision log](docs/decisions.md); design changes are committed before the runs that test them.

## TAA results (walk-forward backtest, Feb 2000 – Oct 2026, hypothetical)

| 65/35 SAA + TAA | Active return (net) | Tracking error | Information ratio | t-stat | Hit rate |
|---|---|---|---|---|---|
| Current model | +0.74% | 1.46% | 0.51 | 2.6 | 59% |
| Before duration-matched pairs | +0.77% | 1.46% | 0.53 | 2.7 | 57% |
| Before the review fixes | +0.64% | 1.36% | 0.47 | 2.4 | 58% |

The review fixes and the duration-matched pairs (TIPS vs nominals, HY vs IG) are listed in the decision log. The
differences between the rows are within noise: over 27 years the standard error of an information ratio is about
0.19.

**What this shows:**
- **Momentum does most of the work.** On its own it earns an IR of 0.37, and it is the only signal whose pooled
  IC is clearly significant (0.08, t-stat 2.8 clustered by month). The other signals add a little together; no
  single one is significant.
- **Value, macro and sentiment have no proven edge on their own.** Value built from valuations has an IR of
  −0.08 (the old 5-year price reversal −0.26); it worked until 2007 and has been near zero since. Macro is
  slightly positive (0.09) once every series is lagged for publication. Sentiment has a positive IC but trades
  so much (1.2× a year one-way) that 10bp costs turn +0.15% gross into −0.10%. At 6–12 month horizons, value
  and carry look stronger and sentiment fades.
- **The blends cannot be told apart.** IC weighting (0.51), an equal-weight blend (0.53), full mean-variance
  sizing (0.54) and IC shrinkage toward a prior (0.48) all sit within one standard error; the t-stats of their
  return differences are all below 2. IC weighting is kept because it was chosen first, not because it won.
- **The return is timing, not a static tilt**, but it is uneven: commodities, EM vs developed and gold supply
  two-thirds of it, and 2009–19 added almost nothing (IR 0.06, vs 0.90 in 2000–08 and 0.65 since 2020).
- **Costs and the risk model.** Breakeven cost is about 56bp per unit traded; at 30bp the IR falls to 0.29.
  Realised tracking error (1.46%) runs above the ex-ante forecast (1.28%; bias statistic 1.14, where 1 is
  accurate), mostly in crises.
- **Risk is spread, but the budget is not used.** The 40% cap keeps any one decision from dominating (before the
  review, 78% of live TAA risk sat in commodities vs equities). The ±5pp limits bind first on the low-volatility
  pairs, so the TAA averages about 1.2% ex-ante tracking error against its 2% budget.
- **Honest caveats.** The SAA is held at today's weights, and the total limit uses today's CMA covariance. Before
  ETFs existed, legs use documented proxies, and the TAA's design was revised on this same history.

## Where the TAA deviates from industry practice

The process follows the source framework and standard references (Grinold & Kahn; Asness, Moskowitz &
Pedersen). Where it differs from how a large manager would run it:

| Area | This model | Industry norm | Effect / reason |
|---|---|---|---|
| Signal weights | Walk-forward IC; IC ≤ 0 means no weight | Prior (theory-based) weights, adjusted only partly toward measured ICs | Noisy ICs can switch a sound signal off. Shrinkage toward a prior is reported as a sensitivity; the results cannot be told apart |
| IC horizon | Every signal judged on next-month returns | Slow signals (value) judged over 6–12 months or longer | Value and carry look stronger at 6–12 months (reported, not used for sizing) |
| Carry | Yield gap compared with its own 10-year history | Carry level, usually divided by volatility | Measures whether a spread is unusually wide, closer to value; e.g. it can be negative on credit while credit's carry is positive. Level carry is reported as a sensitivity |
| Position limits | ±5pp per position, block and asset, plus 40% of risk per decision | Limits set in risk terms | Low-volatility pairs hit ±5pp on weak signals, so the 2% budget is rarely reached |
| Macro data | Free US FRED series, today's revised data | Global PMIs, nowcasts, point-in-time data vintages | US data also drive Europe/EM decisions; the macro backtest may be slightly optimistic |
| Macro signs | Fixed economic priors per theme | Priors, regime models or estimated sensitivities | Transparent and not fitted |
| Risk/sentiment | VIX only | Composites: investor positioning, fund flows, surveys, option skew | Free data only |
| Value | US CAPE stands in for global equities; no value signal for commodities or gold | Country valuations, commodity fair-value models | Free data only |
| Trading | Full monthly rebalance to target, flat 10bp cost | Cost-aware trading; fast signals smoothed | Costs absorb the risk/sentiment signal's edge; breakeven about 55bp |
| Implementation | Physical ETFs; long-only; no leverage; derivatives for hedging only, so none in the TAA | Futures overlays are common (source framework §2.9) | Investor policy: tactical tilts are views, not hedges, so they cannot use futures |
| Pair sizing | Dollar-neutral (+x pp in one leg, −x pp in the other); TIPS vs nominals and HY vs IG are also duration-matched, with Treasuries in their legs | Often beta- or duration-matched, so a pair isolates the relative view; credit-quality trades are sometimes also matched on spread risk (duration × spread) | Equities vs bonds is a beta bet by design. Before matching, HY vs IG behaved like −0.6 units of 7-10Y Treasuries and TIPS vs nominals like −0.4 (2000–26). HY vs IG is not matched on spread risk: credit vs government bonds carries the direction of credit. EM vs developed carries little hidden equity beta (0.2; equities and duration explain 5% of its variance) |
| Currency | No FX decisions; foreign equities unhedged by policy, so the only dollar view is implicit in US vs ex-US | FX is a major TAA return source (carry and value signals), traded with forwards | The policy allows derivatives for hedging only, so FX forwards may hedge currency but not express a tactical FX view. Planned for a later stage: an FX hedging overlay using forwards |
| Testing | Design revised on the same history; SAA held at today's weights | Out-of-sample hold-out and a live track record | Changes pre-registered in the decision log |
| Breadth | Nine decisions (five within blocks) | Many decisions within asset classes: countries, sectors, styles, credit ratings (source framework, Belief 1) | Needs new assets in the universe; planned for Phase 4 |
| Macro scenarios | None: macro enters only as a systematic signal | Monthly macro scenarios debated at a quarterly forum (source framework §2.5) | A qualitative committee process, not modelled |
| Downside hedging | No long-volatility or option positions | Tactical long volatility and options (source framework §2.7) | Options used purely as protection would count as hedging under the policy, but are not modelled; a tactical long-volatility view would not qualify |

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate on macOS/Linux
pip install -e ".[dev]"
cp .env.example .env                                 # then add your free FRED_API_KEY (fred.stlouisfed.org)
python scripts/snapshot_inputs.py                    # download all inputs and freeze them in data/inputs/<as_of>/
python scripts/run_saa.py                            # CMAs -> SAA for the 65/35 policy, from the latest snapshot
python scripts/run_taa.py                            # signals -> ICs -> live TAA + walk-forward backtest (~2 min)
python scripts/run_risk_budget.py                    # risk budget by layer: reference -> SAA -> TAA
python scripts/make_saa_paper.py                     # SAA paper (docs/saa-paper.md) from the outputs
python scripts/make_taa_paper.py                     # TAA paper (docs/taa-paper.md) from the outputs
pip install -e ".[paper]" && python scripts/paper_to_docx.py saa   # optional: Word versions (saa or taa)
streamlit run app/Home.py                            # dashboard at http://localhost:8501
pytest                                               # unit tests
```

Every run reads a frozen, dated input snapshot, so reruns give identical results; refresh the data by creating
a new snapshot (`--snapshot NAME` picks an older one). All settings live in [`config/saa.yaml`](config/saa.yaml) (investor policy and reference, block splits, CMA inputs, risk budgets, limits)
and [`config/taa.yaml`](config/taa.yaml) (decisions, signals, IC, tracking-error budget, discretionary overlay).

## Layout

```
config/saa.yaml       Phase 1 settings (investor policy, blocks, CMAs, risk budgets, limits)
config/taa.yaml       Phase 2 settings (decisions, signals, sizing, overlay)
config/universe.yaml  assets, ETFs and historical proxies
src/saataa/data       Yahoo / Ken French / FRED loaders, dated input snapshots, ETF + proxy return splicing
src/saataa/saa        cma.py (capital market assumptions), hierarchical.py (two-stage optimisation),
                      diagnostics.py, stress.py (stress tests), outcomes.py (20-year outcome simulation),
                      risk_budget.py (risk by layer), governance.py (rebalancing, review triggers)
src/saataa/taa        signals.py, ic.py (walk-forward IC), sizing.py (risk budgeting), backtest.py
src/saataa/factors    four-factor model (factor risk report for the SAA; fuller use in Phase 3)
scripts/snapshot_inputs.py  download and freeze all inputs (dated snapshot)
scripts/run_saa.py    Phase 1 pipeline
scripts/run_taa.py    Phase 2 pipeline (run after run_saa.py)
scripts/make_*_paper.py  SAA and TAA investment-committee papers (docs/), generated from the outputs
app/                  Streamlit dashboard: SAA (incl. efficient frontier), CMAs, Building Blocks, TAA, TAA Backtest
```

## Limitations

- The stress tests and the outcome simulation reset to SAA weights every month; the range-based rebalancing policy
  is stated, not simulated.
- **The SAA is ex-ante only.** It is built once on current data and has no historical backtest: its inputs
  (ETF distribution yields, ICE BofA spreads, term premia, market-cap splits) have no complete free point-in-time
  history. The TAA backtest
  holds today's SAA weights throughout and measures only the active return of the tilts.
- Market-cap splits and the global market portfolio are approximate, rounded public figures.
- Judgement inputs: equity net buybacks and real earnings growth, and expected credit losses, are set in config
  and dated (the tornado chart shows their effect). The CAPE valuation change applies to the US only.
- The foreign term premium for hedged ex-US bonds is assumed equal to the US one; EM debt uses the EM corporate
  spread as a proxy for the sovereign spread.
- Currency hedging costs, fees and taxes are not modelled.
- Expected returns are long-term assumptions, not forecasts of actual results.
- TAA: macro data uses today's vintage. CFNAI, claims and CPI are revised, and NFCI is re-estimated over its whole
  history every week; published series are lagged one month, market prices not at all. The
  value signal uses US CAPE as a proxy for global equities, and model estimates (Kim-Wright term premium,
  Cleveland Fed expected inflation) in today's version; its dividend-yield pairs have only about 10 years of
  backtest after the z-score window.
  Equity and commodity carry are missing because there is no free history. The macro sign map is a prior, not
  fitted.
