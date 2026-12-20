# Forward test: rules written before any result exists

**Purpose.** Every backtest in this repo, however careful, was designed by someone who had seen the past. The forward test
judges the weekly signals on data that did not exist when the models were frozen.

**Frozen:** the models in the `models` release uploaded on 16 Dec 2026, produced by the code on `main` at that date
(leak fixes, skip rules, last-real-bar rule). Nothing about them will be changed to improve this test. If new models are ever
released, a new forward test starts from zero.

**What is logged.** The weekly GitHub Actions job commits `signals/signals_YYYYMMDD.csv` to the public `signals` branch
(date of the last real price bar, market, ticker, probability, signal). The branch history shows when each file appeared and
that it was never edited. The page links every counted file to its history.

**Which files count.** Files dated 2026-12-17 or later (the first made by the final code and models), keeping one file per
week: a file counts only if it is at least 3 days after the previously counted one.

**How a signal is scored.**
- Entry: open of the first trading day after the signal's data date. Exit: close of the 5th (and, separately, the 20th)
  trading day, entry day counted as day 1. A snapshot "matures" when its window has finished for the stocks scored.
- Each stock's return is compared with the average return of all scored stocks of that market (equal weight).
- Per snapshot: rank IC (probability order against return order) and the extra return of the top fifth by probability.
- Across snapshots: mean with a block-bootstrap 95% range and a one-sided luck chance (blocks of 2 weeks for the 5-day view,
  4 weeks for the 20-day view, because 20-day windows of weekly snapshots overlap).

**Primary question.** US stocks (the only market the models were trained on), top fifth against the average.

**When a verdict is given.** After 12 matured weekly snapshots for the 5-day view and 24 for the 20-day view. Before that
the page says "TOO EARLY".

**Success, defined now.** US top-fifth extra return above zero with a luck chance below 0.05. Anything else is reported as
"no significant skill so far". India and crypto are shown for curiosity only: the models never saw those markets.

**What cannot be tested.** Costs and the exact portfolio rules are not part of this test; it measures only whether the
probabilities rank stocks better than chance after publication.
