# Working on this repo

Multi-asset SAA + TAA model for a sovereign-style fund (USD, 65/35 reference). Design: `SPEC.md`; every
decision and result: `docs/decisions.md`; settings: `config/*.yaml`.

## Follow industry practice

- Match practitioner norms as closely as possible. Before recommending a design choice, state the industry norm
  and whether the model matches it.
- Where the model must deviate (free data only, long-only and unlevered, derivatives for hedging only), keep the
  deviation and its reason in the README table *Where the TAA deviates from industry practice*.
- Weigh practice against simplicity: prefer changes to the core design; flag optional add-ons (extra diagnostics,
  exhibits) as optional instead of building them.

## Discipline for model changes

- Record the decision in `docs/decisions.md` and commit it, with the config change and a test, **before** the
  run that tests it. Run once; record the result as found, without tuning afterwards.
- Keep the previous headline next to the new one (README results table, `PRE_*` rows in
  `scripts/make_taa_paper.py`).
- Do not change signals or pairs because of their backtest results; justify changes by construction or practice.

## Workflow

- Branch for each change, merge into `main` with `--no-ff`; push only when asked.
- Runs read a frozen input snapshot (`data/inputs/<as_of>/`); new data means a new snapshot, never editing one.
- Pipeline order: `run_saa.py` → `run_taa.py` → `run_risk_budget.py` → `make_saa_paper.py` / `make_taa_paper.py`
  → `paper_to_docx.py saa|taa`. Papers in `docs/` are generated: change the generator, never the paper.
- README numbers are hand-written: update them from `data/output/` after every rerun.
- `pytest` must pass before merging.

## Investor policy (do not change without a decision-log entry)

Long-only, no leverage, no short positions; derivatives for hedging only (tactical views use physical ETFs);
public markets only; foreign equities unhedged, non-USD bonds hedged.
