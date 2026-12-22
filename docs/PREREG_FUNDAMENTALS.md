# Step 10: do company fundamentals add accuracy? Rules written before any SEC data was seen

**Question.** Does adding point-in-time fundamentals to the frozen v2 price features improve stock ranking?

**Data rules.** SEC XBRL company facts; a figure is usable the day after filing; first filed value only; trailing twelve months;
split-adjusted prices and share counts. Stocks count only while they were S&P 500 members.
XBRL begins around 2009. Companies without a current SEC ticker mapping (mostly delisted) have no data: coverage is reported.

**Features (fixed):** book-to-market, earnings yield, operating cash-flow yield, sales yield, gross profitability, return on
equity, accruals, asset growth, leverage, each ranked across members on the day. Missing stays missing.

**Development (2013-2019 only, walk-forward, one retrain per year, same embargo as before).** LightGBM, 20-day rank target.
| id | features |
|---|---|
| F0 | v2 price features (baseline, rerun on the same rows) |
| F1 | fundamentals only |
| F2 | price + fundamentals |
All three are run and reported. **F2 is adopted only if** its mean rank IC beats F0 by at least 0.005 and it is better in at
least 5 of the 7 years. Otherwise we stop and report that fundamentals did not help.

**Confirmation (run once, only if F2 is adopted): 2020 to the latest data**, F2 against F0 on the same stocks and dates,
paired monthly IC difference with a block-bootstrap range. Honest note: these years were already looked at for the price model,
but nothing about the fundamentals was chosen with them.

**What can be detected.** With 7 years of data an IC improvement smaller than about 0.013 cannot be told apart from luck.
A small or zero result is the likely outcome for large companies and will be reported as such.

**Untouched:** the live forward test and the models it scores stay exactly as they are.
