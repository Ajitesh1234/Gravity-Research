# Gravity-Research: Progress and Resume Guide

Last updated: 16 Dec 2026

## Where we are
- **Phase 1 (correctness fixes): DONE and merged into `main` (PR #3).**
  Fixed: date-grouped purged CV (purge >= 20 days), exact DSR/PSR math, PBO / Reality Check / SPA tests,
  forward-only (causal) HMM regimes, next-open execution with costs, start-date-dependent and
  look-ahead features, leakage test suite (incl. positive control), date-based train/OOS split with gap.
- Models in the `models` release are from the fixed code (uploaded 16 Dec 2026).
- Weekly Signal Generation workflow ran successfully on `main`.

## Results (honest numbers)
| | Old code | Fixed code |
|---|---|---|
| Best CPCV Rank IC | 0.0374 | 0.0335 |
| PSR | 0.9675 | 0.8694 |
| DSR | 0.5738 (12 trials) | 0.4299 (16 trials) |
| SPA p-value | not computed | 0.354 |

Reading: small edge, not statistically significant. Do not claim alpha.

## Known issues (do in this order)
1. **Placeholder signals:** several tickers get the identical probability 0.558679
   (APT-USD, ARB-USD, IMX-USD, MATIC-USD, UNI-USD, LTIM.NS, TATAMOTORS.NS, HD) = missing features.
   Fix: skip tickers whose features are missing instead of scoring them.
2. **Model trained on US stocks only** but weekly job also scores India and crypto: untested.
   Label as "untested" or train separate models.
3. **Entry rule:** fixed 0.58 cutoff rarely triggers (probabilities sit around 0.52-0.57).
   Use daily rank (e.g. top 10%) instead.
4. **Sharpe in `compute_summary_metrics`** subtracts a risk-free rate from a mostly-cash portfolio.
   Report Sharpe vs 0 and vs a benchmark.

## Plan: Model Arena app (small steps, each ends green and committed)
- Step 1: fix known issue 1 (missing-feature tickers).
- Step 2: app skeleton (Streamlit) that only reads precomputed results from `results/`, with sample data.
- Step 3: Colab notebook that precomputes crisis replays for 2011-2025
  (2011 US downgrade, 2015-16 selloff, 2018 Q4, COVID 2020, 2022 bear, 2023 banks, 2024, 2025 tariffs)
  using models trained ONLY on data before each crisis (point-in-time), saved as Parquet.
- Step 4: app pages: model picker, crisis picker, equity/drawdown, metrics, Out-of-sample badge.
- Step 5: significance tests, leaderboard, exports, README limitations section.
- Later: longer history (1927+ index data, 1900s macro charts only), Stress Lab, desktop version.

## Working rules
- Small steps. After each: `python -m pytest -q`, `python -m ruff check .`,
  `python -m mypy . --ignore-missing-imports`, then commit and push.
- Never merge to `main` with red checks. Never commit keys, `.env`, or large data/model files.
- Colab: open the notebook from the GitHub branch you want; comment out the `!gh release upload`
  lines unless you really want to overwrite the live models.
- Never present in-sample results as real performance. Every result shows
  model_id, train_end date, data tier, data version.

## Resume prompt (paste into any new chat with an AI assistant)
> I am building Gravity-Research (github.com/Ajitesh1234/Gravity-Research). Read docs/PROGRESS.md in
> the repo first. Continue from the first unfinished item in "Known issues" or "Plan". Work in small
> tested steps, give me exact commands, and keep answers short and in plain language.
