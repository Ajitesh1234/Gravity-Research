# Gravity-Research: Progress and Resume Guide

Last updated: 23 Dec 2026

## Where we are
- **Phase 1 (correctness fixes): DONE, merged.** Date-grouped purged CV, exact DSR/PSR, causal HMM, next-open execution with costs,
  look-ahead and start-date-dependent features fixed, leakage test suite, date-based train/OOS split with a gap.
- **Weekly signals: working.** Fixed models are in the `models` release. Tickers with missing or stale data are skipped
  (Step 1), and tickers whose newest row is empty are scored on their last real bar (Step 1b). Dead tickers fixed in
  `configs/universe.yaml` (TMPV.NS, LTM.NS, POL-USD, ...). Last run: 115 signals.
- **Model Arena app: DONE (v1).** `streamlit run arena/app.py` (docs/ARENA.md). Reads the committed `results/` folder.
- **Live website:** https://gravity-research.streamlit.app/ (Streamlit Community Cloud, deploys from `main`, file `arena/app.py`).
- **Forward test (Step 8, running):** the app's "Forward test (live)" view scores the weekly signals on data after the freeze. Rules in docs/FORWARD_TEST.md; first counted file signals_20261217.csv. First 5-day result about 24 Dec 2026; verdict about March 2027 (5-day view, 12 matured snapshots) and mid-2027 (20-day view, 24 matured snapshots). Do NOT change the models or the rules while it runs.
- **Skill-or-luck statistics (Step 4):** random pickers, block bootstrap, reality check, leaderboard view (docs/ARENA.md).
- **Real scenario results (Step 3):** 11 scenarios (2015-2025 crises plus calm controls), models retrained for each scenario
  using only earlier data (point in time), 3 model families + ensemble + random control + buy and hold.
  Rebuild: `python -m arena.build_results --out results` or `research/colab_driver/arena_precompute.ipynb`.

## Honest numbers
- Main pipeline (fixed): Best CPCV Rank IC 0.0335, PSR 0.87, DSR 0.43, SPA p-value 0.354 -> small edge, not significant.
- Arena v1 (50 stocks, 11 scenarios): Ensemble beat buy & hold in 8 of 11 (+5.3%/yr, 95% range -3.2% to +13.5%, reality check p = 0.26): not proven.
- Model Lab (docs/EXPERIMENTS.md): on development data (2005-2014) the new recipe lifted IC from 0.031 to 0.042 (borderline).
- **Final one-shot test (2015-2025, S&P 500 members, results_v2):** the improvement was NOT confirmed. New recipe vs current recipe
  -0.6%/yr (95% range -6.1% to +4.9%, p = 0.58); new recipe vs equal-weight members +1.8%/yr (95% range -7.9% to +10.8%, p = 0.36);
  reality check across 5 models p = 0.42. Best models beat the median random picker in 8-9 of 11 scenarios, not significant after
  correcting for the 16 configurations tried.
- Safe wording: "I built an honest evaluation framework (point-in-time retraining, luck controls, corrected statistics) and found no
  statistically significant edge over simply holding the S&P 500 members." Do NOT claim alpha.

## Step 10 result (fundamentals)
Point-in-time SEC fundamentals (606 companies, 2009+) were tested under rules written first (docs/PREREG_FUNDAMENTALS.md). On 2013-2019
development data adding them did NOT improve accuracy (IC gain -0.0005, better in 4 of 7 years; rule needed +0.005 and 5 of 7), so they
were not adopted and the 2020+ confirmation was not run. Details in docs/EXPERIMENTS.md. The forward test is untouched.

## Forward test calendar
- ~24 Dec 2026: first 5-day snapshot matures. Check the page monthly; send anything odd to the assistant.
- ~Mar 2027: 12 matured weekly snapshots, first 5-day verdict. ~Jun-Jul 2027: 24 snapshots, first 20-day verdict.
- Success is defined in advance: US top fifth beats the average with a luck chance below 0.05. Otherwise "no significant skill so far".

## Known issues / to-do (in this order)
1. Deploy the Arena app (Streamlit Community Cloud) and put the link in the README and resume; keep the honest verdict visible.
1b. Forward test: record the weekly signals (v2 recipe) and judge them only on data after the freeze date (live paper trading).
1c. Commission-free cost sensitivity was planned but not run.
2. Daily data fetch is flaky: Yahoo sometimes returns nothing for a ticker for one day (XOM, INDUSINDBK). Add per-ticker retries.
3. POL-USD still returns no data on Yahoo: find the right symbol or delete the line. UNI, APT, IMX were removed (look up their Yahoo symbols if wanted).
4. The model is trained on US stocks only but the weekly job also scores India and crypto: treat those signals as untested.
5. Entry rule: the fixed 0.58 cutoff rarely triggers; use daily rank (top 10%) like the Arena does.
6. `compute_summary_metrics` Sharpe subtracts a risk-free rate from a mostly-cash portfolio; report Sharpe vs 0 / benchmark.
7. Pin `scikit-learn==1.6.1` in `requirements-gha.txt` (scaler was saved with 1.6.1; GitHub runs 1.9.1).

## Plan
- Step 4 (done): Arena statistics (random-picker range, bootstrap ranges, reality check, leaderboard).
- Step 5: Stress Lab (synthetic crises, what-if sliders), longer history (index-level 1927+), desktop version.
- Later: train and test separate India / crypto models.

## Working rules
- Small steps, each on its own branch: `python -m pytest -q`, `python -m ruff check .`, `python -m mypy . --ignore-missing-imports`,
  then commit, push, open a pull request into `main`, merge.
- Never merge with red checks. Never commit keys, `.env`, or large data/model files.
- Colab: comment out `!gh release upload` lines unless you really want to overwrite the live models.
- Never present in-sample results as real performance. Every result shows model, train_end, data tier and data version.

## Resume prompt (paste into any new chat with an AI assistant)
> I am building Gravity-Research (github.com/Ajitesh1234/Gravity-Research). Read docs/PROGRESS.md and docs/ARENA.md in
> the repo first. Continue from the first item in "Known issues / to-do" or "Plan". Work in small
> tested steps, give me exact commands, and keep answers short and in plain language.
