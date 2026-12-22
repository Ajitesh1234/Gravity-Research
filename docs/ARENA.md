# Model Arena

A small Streamlit app that compares models across market scenarios. It only READS precomputed results,
so it is fast and free to host. It never trains or trades.

## Run it
```
pip install -r requirements-app.txt
streamlit run arena/app.py
```
It reads `results/` (committed in this repo). With no results folder it shows clearly-labelled SAMPLE data.
To use another folder: `set ARENA_RESULTS_DIR=path\to\results` (Windows) and run the same command.

## Institutional report
The sidebar view "Institutional report" (final-test results set) shows fifth-by-fifth predictions, cost sensitivity (before costs,
commission-free, repo costs), style attribution (market, momentum, reversal, low volatility) and a risk report. Rebuild with
`python -m arena.analytics_run --stage preds ...` then `--stage report ...` (see the file header); the output is `results_v2/analytics.json`.

## Forward test (live)
The sidebar view "Forward test (live)" scores the weekly signals against what happened AFTER they were published
(rules written in advance in `docs/FORWARD_TEST.md`). It reads the public `signals` branch and the daily price release at
run time, so it needs no extra job; a verdict appears only after 12 (5-day view) or 24 (20-day view) matured weekly snapshots.

## Two result sets
The app's sidebar lets you switch between them (it only shows the switch when both folders exist).
- `results/`: the original 50 US large caps, 11 scenarios, top-10 picks, current recipe (see below).
- `results_v2/`: the one-shot final test. S&P 500 members at the time (about 600 stocks since 2000), new recipe (v2) against
  the current recipe (v1) under identical rules, equal-weight members as the benchmark. Rebuild with
  `python -m arena.final_test --data-dir data_long --stage features`, then `--stage scenarios --draws 0`, then `--stage draws --draws 200`
  (each stage is resumable). The protocol and the verdict are in `docs/EXPERIMENTS.md`.

## What the first results set (results/) is
- **Universe:** the 50 US large caps in `configs/universe.yaml` (today's constituents, so survivorship bias is reduced, not removed).
- **Models:** LightGBM, CatBoost, XGBoost, and an Ensemble (simple average of the three probabilities).
- **Strategy (same for every model):** every 5 trading days hold the 10 stocks with the highest predicted probability,
  equal weight, long only, 100% invested, traded at the NEXT open with spread, commission and slippage costs.
- **Benchmarks:** equal-weight buy & hold, and a RANDOM top-10 picker (a luck control: a model that cannot beat it has no skill).
- **Point-in-time training:** for each scenario the models are retrained using only data that ended at least 30 days
  before the scenario started, minus the 20-day label horizon. `runs.json` records the exact `train_end`.
- **Scenarios:** 2015-16 selloff, Feb 2018 vol spike, Q4 2018, COVID 2020, 2022 bear, Mar 2023 banks, Aug 2024 yen carry,
  2025 tariff shock, plus calm/bull controls (2017, 2021, AI rally). 2011-2013 events are left out on purpose:
  US data starts in 2010, so there is not enough earlier history to train honestly.

## Rebuild the results
Colab (recommended): open `research/colab_driver/arena_precompute.ipynb`, run all cells, unzip `results.zip` into the repo root.
Local: `pip install -r requirements-arena-build.txt` then `python -m arena.build_results --out results`
(resumable; `--only covid_2020` for one scenario; `--redo` to rebuild; `--fast` for a quick smoke test).

## Results folder format
| File | Content |
|---|---|
| `scenarios.json` | list of `{id, name, start, end, kind, notes}` (dates as `YYYY-MM-DD`; kind: historical / calm / synthetic) |
| `models.json` | list of `{id, name, family, is_benchmark}` |
| `runs.json` | one row per scenario and model: `{scenario_id, model_id, train_end, data_tier, data_version}` (`train_end` is null for benchmarks) |
| `returns.parquet` | long table: `scenario_id, model_id, date, ret` (daily portfolio return as a fraction of capital) |
| `random_draws.parquet` | optional: one row per random picker: `scenario_id, draw, total_return, sharpe, max_drawdown` |

## The honesty rule
A model is shown as **Out-of-sample** only if its `train_end` is at least `embargo` days (default 30) before the
scenario start. Otherwise it is flagged **In-sample (inflated)**. A missing `train_end` is never trusted.
`tests/unit/test_arena_results.py` fails if any committed result is not out-of-sample.

## Skill or luck? (the statistics)
- **Random pickers:** 200 random top-10 pickers per scenario (`results/random_draws.parquet`), same rule and costs.
  The app shows what share of them each model beats, and a coin-flip (sign) test across scenarios.
- **Block bootstrap interval:** the average yearly excess return over buy & hold, with a 95% range and a p-value
  ("luck chance"). Days are resampled in blocks of 10 because daily returns are not independent.
- **Reality check:** a Hansen-style test across all models that corrects for trying several and showing the best.
- Rebuild only these draws: `python -m arena.build_results --out results --stats-only --random-draws 200`.

## Limitations (read before quoting any number)
- 11 hand-picked periods of one market is a small sample. The windows do not overlap, but they share one market and one
  stock list, so treat wins and losses as evidence to weigh, not proof of skill.
- The LightGBM settings were tuned on data that includes these scenarios (settings only, not the trained weights),
  a small optimistic bias. CatBoost and XGBoost use default config settings.
- 50 survivor large caps, daily data from Yahoo Finance, US stocks only. India and crypto are not covered.
- Random pickers hold only 10 stocks and pay trading costs, so they trail buy & hold. Beating random is the fairer
  test for a stock-picking model; beating buy & hold is the harder, more practical one.

## Long-history data (Step 5, for building a better model)
The Arena models only have data from 2010, so there is no clean development period. `research/colab_driver/arena_fetch_history.ipynb`
(or `python -m arena.fetch_history --out data_long`) downloads about 1,100 stocks that were EVER in the S&P 500, from 2000,
and adds an `in_sp500` flag that is true only on the dates a stock was really an index member (membership list from
github.com/fja05680/sp500). It publishes the files to a GitHub release called `history-data`.
- **Why the flag:** today's index members are past winners. Restricting each day's picks to stocks that were members then
  removes much of that hindsight.
- **What is still missing:** companies that were delisted (bankruptcies, takeovers) mostly have no Yahoo data, so survivorship
  bias is reduced, not removed. `fetch_report.json` lists how many symbols failed.
- **The rule for using it:** develop and compare model ideas only on data up to 2014, freeze the choice, then test once on the
  2015-2025 scenarios. Every idea tried is logged, so the final statistics can be corrected for how many were tried.

## Roadmap
1. (done) App skeleton, sample data, tests
2. (done) Real point-in-time scenario replays for 2015-2025
3. (done) Random-control draws, bootstrap ranges, reality check, leaderboard
4. CSV / PDF export, then Stress Lab (synthetic crises, what-if sliders) and longer history (1927+ index data)
