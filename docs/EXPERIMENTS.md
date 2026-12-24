# Experiments log (Model Lab)

## Pre-registration (written BEFORE any development result was seen)
**Goal:** a stronger stock-ranking model than the current one (average rank IC about 0.046 on the 2015-2025 scenarios).

**Data and honesty rules**
- Development data: S&P 500 ever-members from 2000, Yahoo prices, only rows dated up to **2014-12-31**.
  The 2015-2025 scenarios are the final exam and are not touched until the design is frozen.
- Walk-forward: test years 2005-2014. For each test year the model is trained only on data that ended 30 days plus
  20 label-days before that year began. Stocks are scored only on dates they were index members.
- Scoring uses every 5th trading date (labels look 20 days ahead, so daily rows add little new information).
- Model family for development: LightGBM only (fast). The final test also reruns CatBoost and XGBoost.

**Signal variants (all of them will be run and reported, none dropped):**
| id | target | features |
|---|---|---|
| V0 | triple-barrier label (current) | current 46 features |
| V1 | cross-sectional rank of the 20-day return | current features |
| V2 | rank of the 20-day return | + 5 momentum / reversal features |
| V3 | rank of the 20-day return | + 5 extra features, every feature rank-normalised per date |

**Primary criterion (fixed now):** highest mean daily rank IC across 2005-2014, and the winner must have a positive IC in at
least 7 of the 10 test years. If no variant beats V0 by at least 0.005 IC, V0 stays and we say so.
**Secondary:** average 20-day excess return of the top quintile (gross).

**Portfolio variants (run later, on the winning signal only):** top 10 / 25 stocks, rebalance every 5 / 10 / 20 days,
with and without a rank buffer. Chosen by net return vs the equal-weight index members in 2005-2014.

**Freeze rule:** after the dev choice, the configuration is committed, and only then run once on the 2015-2025 scenarios.
Every variant that was run is counted below, and the final significance statistics must account for that number.

## Results (development data, test years 2005-2014)

### Signal variants (rule fixed in advance)
| id | target | features | mean rank IC | years with IC > 0 | top-fifth extra return per 20 days | IC gain vs V0 (95% range, luck chance) |
|---|---|---|---|---|---|---|
| V0 | triple-barrier label (current) | 44 current | 0.0308 | 8 of 10 | 0.65% | - |
| V1 | 20-day return rank | 44 current | 0.0401 | 9 of 10 | 0.69% | +0.0093 (-0.0016 to +0.0203, 0.045) |
| **V2** | 20-day return rank | + 5 extra | **0.0416** | 9 of 10 | 0.71% | **+0.0108 (+0.0003 to +0.0212, 0.021)** |
| V3 | 20-day return rank | + 5 extra, rank-normalised | 0.0366 | 8 of 10 | 0.60% | +0.0058 |

**Winner by the pre-registered rule: V2** (highest IC, 9 of 10 positive years, beats V0 by more than 0.005).
Honest reading: most of the gain comes from switching the target to the cross-sectional rank (V1). The 5 extra features add
only +0.0015 (luck chance 0.13, not significant) and per-date rank-normalising hurt. Counting the 4 variants tried, the
improvement over V0 is real but borderline; the signal itself remains small (IC about 0.04).

### Portfolio variants on the V2 signal
| top-k | rebalance every | rank buffer | net return / yr | extra vs equal-weight / yr | 95% range | Sharpe | worst drawdown |
|---|---|---|---|---|---|---|---|
| 10 | 5 days | no | 36.3% | 27.2% | 7.0% to 46.0% | 0.89 | -80% |
| 10 | 5 days | yes | 33.6% | 24.0% | 6.7% to 40.0% | 0.87 | -78% |
| 10 | 10 days | no | 39.7% | 29.5% | 10.3% to 48.9% | 0.94 | -76% |
| 10 | 10 days | yes | 40.7% | 29.0% | 12.0% to 45.4% | 0.99 | -69% |
| 10 | 20 days | no | 29.7% | 20.9% | 5.1% to 36.8% | 0.81 | -73% |
| 10 | 20 days | yes | 28.9% | 19.3% | 4.7% to 33.4% | 0.81 | -72% |
| 25 | 5 days | no | 26.8% | 15.7% | 5.0% to 26.2% | 0.82 | -68% |
| 25 | 5 days | yes | 28.8% | 16.6% | 7.1% to 26.3% | 0.89 | -62% |
| 25 | 10 days | no | 28.9% | 17.3% | 6.2% to 27.4% | 0.87 | -67% |
| 25 | 10 days | yes | 26.2% | 14.6% | 4.7% to 23.7% | 0.83 | -69% |
| 25 | 20 days | no | 25.1% | 14.3% | 4.6% to 24.8% | 0.79 | -63% |
| 25 | 20 days | yes | 24.7% | 13.7% | 4.0% to 23.7% | 0.79 | -64% |

Benchmark: equal-weight of all index members with data, 13.1% a year. Costs: the repo cost model (about 15 bps per side).

**These portfolio numbers must NOT be read as performance.** The development data only contains stocks that survived to 2026
(coverage of true index members was 46% in 2000 and 65% in 2010). Companies that went bankrupt in 2008-09 are missing, so a
strategy that likes volatile stocks looks far better than it could have been (an 80% drawdown alongside +30% a year is the
tell-tale). They also cannot be used to choose between portfolio rules, because the bias favours concentrated, high-risk
picks.

### Deviation from the pre-registration (stated openly)
The plan said to choose the portfolio rule by net return in 2005-2014. Seeing the result above, that rule is unreliable, so
the portfolio rule is instead fixed on principle: **top 25 stocks (diversified), rebalance every 10 trading days, keep a stock
until its rank falls below 50** (fewer trades, lower costs). It sits in the middle of the grid, so it is not the best-looking
cell.

### Bugs found while doing this (all fixed, with regression tests)
1. **Label leak in the lab (mine):** two columns made by the label function were fed to the model as features and gave an
   impossible IC of 0.84. Caught by the plausibility check; now an assertion, a test, and an automatic tripwire (IC > 0.25).
   The main notebook and the Arena choose features before labeling and were never affected.
2. **Engine bug on stale prices:** a stock whose prices stop earned a phantom positive return every day, because the open and
   close were filled separately. Fixed in `simulation/engine.py` with a regression test. Arena results are unaffected (no
   missing prices in any of the 11 windows).
3. **Positions left behind in stocks that left the index:** now sold on the next rebalance.

### Frozen configuration for the final test (2015-2025 scenarios, run once)
- Target: cross-sectional rank of the 20-day return (regression). Features: the 44 current ones plus the 5 `x_*` features.
- Models: LightGBM, CatBoost, XGBoost and their average; retrained for every scenario using only earlier data.
- Universe: S&P 500 members at the time (`in_sp500`); benchmark: equal-weight of the same members; random-picker control.
- Portfolio: top 25, rebalance every 10 days, rank buffer 50, repo cost model, with a commission-free sensitivity.
- The current recipe (V0 target and features) is run on the SAME universe and rules as the fair comparison.
- Configurations tried before freezing: 4 signal variants + 12 portfolio variants = **16** (plus one invalid, leaky run that
  was discarded and is disclosed here). The final significance statistics must be corrected for this count.


## Final test: the one-shot run on the 2015-2025 scenarios (result: improvement NOT confirmed)
Run exactly as frozen above, once. 11 scenarios, every model retrained with only earlier data (all out-of-sample), S&P 500
members at the time, top 25, rebalance every 10 days, rank buffer 50, repo cost model, 200 random pickers per scenario under
the same rules. Files: `results_v2/` (view it in the app: sidebar, "Results set").

| scenario | equal-weight members | random picker (median) | current recipe (v1) | new recipe (v2) | v2 beats % of random pickers |
|---|---|---|---|---|---|
| 2015-16 China / oil | -14.3% | -16.8% | -16.2% | -15.8% | 66 |
| Calm 2017 | +20.9% | +11.8% | +16.1% | +19.9% | 98 |
| Feb 2018 vol spike | -5.8% | -7.9% | -1.7% | -3.2% | 98 |
| Q4 2018 | -13.4% | -13.5% | -15.5% | -14.3% | 36 |
| COVID 2020 | -12.3% | -15.2% | -17.5% | -16.9% | 36 |
| 2021 bull | +30.5% | +21.9% | +53.0% | +36.2% | 98 |
| 2022 bear | -19.7% | -23.3% | -28.1% | -23.6% | 46 |
| Mar 2023 banks | -3.1% | +0.4% | -1.4% | +2.0% | 82 |
| AI rally 2023-24 | +22.7% | +13.5% | +21.3% | +16.4% | 73 |
| Aug 2024 yen carry | +7.0% | +5.0% | +6.2% | +6.1% | 65 |
| 2025 tariff shock | +1.1% | -1.4% | +6.3% | +8.9% | 100 |

**Statistics (all 11 scenarios stitched together, block bootstrap):**
- **New recipe vs current recipe:** -0.6% a year (95% range -6.1% to +4.9%, luck chance 0.58). The new recipe won 7 of 11
  scenarios (coin-flip test 0.27). The improvement seen on development data did NOT carry over.
- **New recipe (v2 Ensemble) vs equal-weight members:** +1.8% a year (95% range -7.9% to +10.8%), luck chance 0.36; after
  correcting for the 16 configurations tried it is 1.0. Reality check across the 5 real models: p = 0.42. Not proven.
- **Versus random pickers (same rules and costs):** v2 LightGBM and v2 XGBoost beat the median random picker in 9 of 11
  scenarios (coin-flip p = 0.033 each), the v2 Ensemble in 8 of 11 (0.113). After correcting for 16 tries these are not
  significant either (about 0.5 or higher).
- **Risk:** the models hold 25 stocks and run hotter than the index: volatility 30% vs 22.6%, worst drawdown -59% vs -51%
  on the stitched series. Random pickers trail the equal-weight members by 2.9% a year.

**Conclusion.** With a rank IC of about 0.04, the models carry a small signal, but it is not strong enough to beat holding the
S&P 500 members equally after costs, and the new recipe is not provably better than the current one. This is a normal
outcome for daily price-based stock models, and the framework (point-in-time retraining, luck controls, corrected statistics)
is what makes the answer trustworthy.

**What was NOT done:** the planned commission-free cost sensitivity was not run.

**Rules from here:** the 2015-2025 scenarios have now been used and must not be used to tune anything again. Further ideas
(company fundamentals, longer holding periods, a bigger signal) need new information, and their honest test is forward:
log the weekly signals and judge them on data that did not exist when the model was frozen.


## Step 9: institutional analysis of the final test (describes the results, changes nothing)
The same frozen predictions were re-created (they reproduce the saved daily returns exactly, difference 0.00) and analysed four ways.
Files: `results_v2/analytics.json`, view "Institutional report" in the app, code `arena/analytics.py` and `arena/analytics_run.py`.

**1. Do the stocks the model likes beat the ones it dislikes?** (average extra 20-day return by prediction fifth, all 11 windows)
| model | least liked | most liked | most minus least (95% range) | luck chance |
|---|---|---|---|---|
| v2 LightGBM | -0.18% | +0.28% | **+0.46% (+0.02% to +0.88%)** | 0.021 |
| v2 CatBoost | +0.06% | +0.05% | -0.01% (-0.56% to +0.51%) | 0.52 |
| v2 XGBoost | -0.08% | +0.13% | +0.22% (-0.28% to +0.74%) | 0.20 |
| v2 Ensemble | -0.05% | +0.14% | +0.19% (-0.30% to +0.67%) | 0.23 |
| v1 Ensemble (current) | -0.09% | +0.21% | +0.30% (-0.34% to +0.99%) | 0.18 |
Only LightGBM rises steadily across the fifths. With five models looked at, a luck chance of 0.021 corresponds to about 0.10
after correction, so it is suggestive, not proven.

**2. Costs** (yearly return versus the equal-weight members; v2 Ensemble): before costs +4.5%, commission-free broker +3.7%,
repo cost model +1.8% (95% range -8.6% to +10.5%). The commission-free sensitivity planned earlier is now done. Costs matter but
do not change the verdict.

**3. Where the returns come from** (daily returns regressed on market, momentum, short-term reversal, low volatility):
the models carry market beta of about 1.0 plus tilts toward volatile stocks (low-vol loading -0.13 to -0.25) and recent losers
(reversal +0.06 to +0.18). Left over after the styles ("alpha"): v2 Ensemble +2.3% a year (95% range -4.9% to +9.1%, luck chance
0.24); best case v2 XGBoost +4.5% (-2.3% to +11.4%, 0.09); the random pickers show -2.7%. Nothing left over is distinguishable from zero.
Caveat: the style factors are gross, rebalanced daily, and built on a survivor-biased universe, so their sizes are indicative only.

**4. Risk** (against holding all members equally): v2 Ensemble beta 1.23, volatility 30.0% (index 22.6%), worst drawdown -59% (index
-51%), tracking error 12.4%, information ratio +0.15; it gained 1.18x the index on up days and lost 1.17x on down days, so the extra
return came with proportional extra risk and no downside protection.

**Reading.** The portfolios earn slightly more than the index mainly by taking more market and style risk. A small pure
stock-picking signal may exist (LightGBM), but this data cannot prove it. This is the honest institutional summary of the project.
Note: the windows are crisis-heavy by design, so the annualised return of the benchmark over them (about 0%) is not a long-run market figure.


## Step 10: do company fundamentals add accuracy? (result: NO, stopped by the pre-registered rule)
Rules: `docs/PREREG_FUNDAMENTALS.md` (written before any SEC data was seen). Data: SEC XBRL, usable the day after filing, first filed
value only, trailing twelve months, split-adjusted. 606 of 608 companies have data; 90-94% of member-days had usable fundamentals in 2013-2019.
Known gaps: 6 companies that re-organised under new SEC identities have truncated history (APA, CI, XOM, DIS, BLK, NAVI); XOM has none
before 2026. Spot checks (AAPL, MSFT) match the filings.

Development only (data up to 2019-12-31, walk-forward, test years 2013-2019, LightGBM, 20-day rank target):
| variant | features | mean rank IC | years with IC above zero |
|---|---|---|---|
| F0 | price features (current v2) | +0.0245 | 7 of 7 |
| F1 | fundamentals only | +0.0061 | 5 of 7 |
| F2 | price + fundamentals | +0.0237 | 7 of 7 |

By year, F0: 2013 +0.063, 2014 +0.017, 2015 +0.027, 2016 +0.015, 2017 +0.016, 2018 +0.023, 2019 +0.009. F2: +0.022, +0.018, +0.030,
+0.010, +0.015, +0.040, +0.031.
- F2 minus F0: -0.0008 (95% range -0.0117 to +0.0095, luck chance 0.56); F2 was better in 4 of 7 years.
- **Rule: adopt F2 only if it beats F0 by at least 0.005 IC and wins at least 5 of 7 years. It did neither, so it is NOT adopted and the
  2020-onward confirmation was NOT run.**
- Fundamentals alone carry a weak signal (+0.006) and add nothing once price features are present (F2 minus F1 = +0.0175 only because F1 is so weak).
- Sensitivity: with 7 years, differences smaller than about 0.012 IC cannot be told apart from luck, so "no help" means
  "no help large enough to matter", not "exactly zero".

Why this is plausible: S&P 500 companies are the most analysed stocks in the world; value and quality information is already in their
prices, and daily-to-monthly ranking by fundamentals has historically worked better in smaller, less-covered stocks and at longer horizons.
Note: price-feature IC in 2013-2019 (0.0245) is lower than in 2005-2014 (0.042), consistent with a signal that is weak and fading.

**What this closes:** inside the frozen design (S&P 500 members, 20-day horizon, daily-bar features) the obvious extra information
source did not improve accuracy. Further ideas (smaller stocks, 60-120 day horizons, earnings revisions or news data) would each need
new data and a new pre-registered test. The live forward test is unchanged.
