# Model Arena

A small Streamlit app that compares models across market scenarios. It only READS precomputed results,
so it is fast and free to host. It never trains or trades.

## Run it
```
pip install -r requirements-app.txt
streamlit run arena/app.py
```
With no results folder it shows clearly-labelled SAMPLE data (synthetic, not real).
To use real results: `ARENA_RESULTS_DIR=path\to\results streamlit run arena/app.py`

## Results folder format
| File | Content |
|---|---|
| `scenarios.json` | list of `{id, name, start, end, kind, notes}` (dates as `YYYY-MM-DD`; kind: historical / calm / synthetic) |
| `models.json` | list of `{id, name, family, is_benchmark}` |
| `runs.json` | one row per scenario and model: `{scenario_id, model_id, train_end, data_tier, data_version}` (`train_end` is null for benchmarks) |
| `returns.parquet` | long table: `scenario_id, model_id, date, ret` (daily portfolio return as a fraction of capital) |

## The honesty rule
A model is shown as **Out-of-sample** only if its `train_end` is at least `embargo` days (default 30) before the
scenario start. Otherwise it is flagged **In-sample (inflated)**. A missing `train_end` is never trusted.
The precompute step (Colab) must therefore retrain a separate model for each scenario, using only data before it.

## Roadmap
1. (done) App skeleton + sample data + tests
2. Colab notebook that precomputes real 2011-2025 scenario replays into the results folder
3. Significance tests and a leaderboard, CSV / PDF export
4. Stress Lab (synthetic crises, what-if sliders) and longer history (1927+ index data)
