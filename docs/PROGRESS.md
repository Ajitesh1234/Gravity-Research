# Gravity-Research: Progress and Resume Guide

Last updated: 18 Dec 2026

## Where we are
- **Phase 1 (correctness fixes): DONE, merged.** Date-grouped purged CV, exact DSR/PSR, causal HMM, next-open execution with costs,
  look-ahead and start-date-dependent features fixed, leakage test suite, date-based train/OOS split with a gap.
- **Weekly signals: working.** Fixed models are in the `models` release. Tickers with missing or stale data are skipped
  (Step 1), and tickers whose newest row is empty are scored on their last real bar (Step 1b). Dead tickers fixed in
  `configs/universe.yaml` (TMPV.NS, LTM.NS, POL-USD, ...). Last run: 115 signals.
- **Model Arena app: DONE (v1).** `streamlit run arena/app.py` (docs/ARENA.md). Reads the committed `results/` folder.
- **Skill-or-luck statistics (Step 4):** random pickers, block bootstrap, reality check, leaderboard view (docs/ARENA.md).
- **Real scenario results (Step 3):** 11 scenarios (2015-2025 crises plus calm controls), models retrained for each scenario
  using only earlier data (point in time), 3 model families + ensemble + random control + buy and hold.
  Rebuild: `python -m arena.build_results --out results` or `research/colab_driver/arena_precompute.ipynb`.

## Honest numbers
- Main pipeline (fixed): Best CPCV Rank IC 0.0335, PSR 0.87, DSR 0.43, SPA p-value 0.354 -> small edge, not significant.
- Arena (11 non-overlapping scenarios 2015-2025, 200 random pickers each, block bootstrap, reality check):
  - Ensemble beat buy & hold in 8 of 11 scenarios: +5.3%/yr, 95% range -3.2% to +13.5%, luck chance 0.11.
    Reality check across the 4 models: p = 0.26 -> NOT proven.
  - Random top-10 pickers trail buy & hold by about 6.8%/yr (concentration plus trading costs), so beating random is the fairer test.
    LightGBM beat the median random picker in 10 of 11 scenarios, the Ensemble in 9 of 11 (coin-flip tests p = 0.006 and 0.033,
    before correcting for trying 4 models). LightGBM's settings were tuned on data that includes these scenarios (small optimistic bias).
  - Safe wording: "models pick better than random stocks, but I could not prove they beat simply holding all 50."
    Do NOT claim alpha.

## Known issues / to-do (in this order)
1. Arena: CSV / PDF export of the leaderboard; deploy the app (Streamlit Community Cloud) and put the link in the README.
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
