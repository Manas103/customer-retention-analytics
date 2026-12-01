# Design notes

How the warehouse and each study are built, the decisions behind them, what broke along the way, and the
full measured results. The [README](README.md) is the overview; [FINDINGS.md](FINDINGS.md) is the
business reading. Every number here is copied from a file in `docs/`.

## Why this exists

Customer analytics questions (who stays, who leaves, what a customer is worth, what will sell next
month, whether an observed difference is real) are easy to answer wrongly with data you generated
yourself, because the answer is whatever the generator put in. This project answers them on a real
retailer's real transactions, where nothing is known in advance and every result can be checked by
anyone who downloads the same file. That also means some results are disappointing, and they are
reported as they came out.

## Data

UCI Online Retail II (Chen 2012, CC BY 4.0): every transaction of a UK online retailer of gifts and
homeware, mostly to wholesale buyers, 1 Dec 2009 to 9 Dec 2011, published as one workbook with two
sheets. `scripts/download_data.py` downloads the zip, checks its SHA-256
(`572e3627...0e67bfb`), and writes both sheets to one Parquet file with `source_sheet` and
`source_row` added so every later rule can name the exact spreadsheet row. The data is never committed;
`sample/` holds 90,389 unmodified rows (all rows of 503 customers and 300 guest invoices) for CI.

### Machine and toolchain

| | |
|---|---|
| CPU / RAM | AMD Ryzen 7 7800X3D (8 cores), 31 GB, shared with other jobs during every run |
| OS | Windows 11 (CI: Ubuntu 24.04) |
| Python | 3.12.10 in a repo-local venv; versions pinned in `requirements.txt` (duckdb 2.0.1, dbt-core 1.12.7, dbt-duckdb 1.11.1, pandas 3.1.2, scikit-learn 1.9.1, lightgbm 4.7.0, statsmodels 0.15.0, Lifetimes 0.11.3) |
| Determinism | every reported number is deterministic except the per-model fit times in `forecast_output.txt`; a third full run matched every text output in `docs/`. The JSON files hold full-precision floats, and k-means inertia differed in the 16th significant digit between runs (BLAS summation order), which no printed number or label is sensitive to |

## The warehouse (dbt + DuckDB)

`scripts/build_warehouse.py` loads the Parquet into `raw.transactions` and runs `dbt build`, which
seeds, builds every model and runs every data test in dependency order.

```
raw.transactions
  -> staging.stg_transactions        typed, renamed, flags (cancellation, sheet overlap, product or not)
  -> staging.int_lines_classified    exactly one line_status per source row
  -> main.fct_invoice_lines          grain: one product line of a sale or a return (signed revenue)
  -> main.fct_orders                 grain: one sales invoice of a known customer
  -> main.dim_customer, dim_product, dim_date
  -> analytics.cohort_retention, customer_rfm, dq_line_status
```

### Cleaning rules, with what each one took (`docs/data_quality_output.txt`)

Precedence is first match wins, in this order:

| status | rule | rows | value |
|---|---|---|---|
| overlap_duplicate | the 2009-2010 sheet's rows dated 1 to 9 Dec 2010, which the 2010-2011 sheet repeats | 22,523 | 377,488.45 |
| exact_duplicate | identical in all eight published fields to an earlier row of the same sheet | 11,812 | 54,228.42 |
| bad_debt_adjustment | invoice prefix A | 6 | -147,614.08 |
| non_product | postage, fees, manual adjustments, discounts, samples, vouchers, tests (a dbt seed lists the codes) | 5,814 | 75,712.13 |
| stock_adjustment | negative quantity on a normal invoice ("damaged", "check", "?"); never has a customer | 3,391 | 0.00 |
| zero_price | price 0 | 2,571 | 0.00 |
| price_error | unit price above 10x the product's median selling price | 751 | 54,616.95 |
| reversed_sale / reversal | a sale cancelled later by the same customer, same product, price and quantity | 5,983 each | +/-541,740.36 |
| return | any other product cancellation (partial, or of a sale before the data starts) | 11,924 | -174,353.78 |
| sale | everything else | 996,613 | 19,047,172.48 |

Decisions worth stating:

- **Guest checkouts stay in the fact.** 226,346 fact lines (22.4%), 13.5% of revenue, have no customer
  id. They count for product demand and are excluded from every customer analysis.
- **Reversal matching** uses a DuckDB ASOF join: each cancellation finds the most recent earlier sale by
  the same customer with the same product, price and opposite quantity; a sale is reversed at most once.
  Both lines leave the fact, so a fully cancelled order is not an order. This is what removes the two
  largest quantities in the file (80,995 and 74,215 units, each cancelled within 20 minutes).
- **Exact duplicates are dropped.** Two identical lines in the same invoice at the same second are far
  more likely a double scan than two purchases; this is a judgment call, and its value (54,228.42) is
  reported so it can be undone.
- **Prices are DECIMAL(18,3).** The published prices have at most three decimals (checked), and DOUBLE
  sums made the analyses non-deterministic (see "What building this found").
- **Price errors:** the 10x threshold is a parameter (`price_error_multiple`). Of the 751 lines, 743 are
  guest lines; the 8 with customers include a 60-piece picnic basket keyed at 649.50 a piece (median 5.95,
  line value 38,970.00) whose correction was a manual adjustment line (`C556445`, code M) rather than a
  return, so the reversal rule could not have caught it.

### Data tests (37, all passing on the full data and on the sample)

Generic: unique and not-null keys on every model, accepted values for `line_status` and `rfm_segment`,
relationships from the facts to every dimension. Singular (`warehouse/tests/`):

- every raw row is classified exactly once (row conservation);
- the overlap rows are an exact multiset copy of the later sheet's rows for those days;
- fact revenue plus the value of every excluded status equals the raw total (to the cent);
- sales are positive and returns negative; order revenue equals the sum of its lines;
- every reversed sale points at a matching cancellation that is not earlier;
- every cohort is 100% retained in month 0; RFM scores are in 1 to 5.

`tests/test_cleaning_rules.py` builds the real dbt project on 17 hand-made rows, one or more per status,
and checks the status each row gets and the resulting customer revenue.

## Cohort retention and RFM (SQL)

`cohort_retention` groups customers by first-order month and counts how many order k months later.
Two caveats travel with it: the Dec 2009 cohort (951 customers) is mostly customers who predate the
data (its month-1 retention is 0.348, against 0.209 for genuinely new cohorts), and Dec 2011 has only
nine days. Size-weighted over the cohorts from Jan 2010 (`docs/segments_output.txt`):

| months after first order | retained | customers |
|---|---|---|
| 1 | 0.209 | 976 of 4,670 |
| 3 | 0.211 | 899 of 4,264 |
| 6 | 0.184 | 728 of 3,949 |
| 12 | 0.184 | 604 of 3,276 |

The autumn cohorts come back the next autumn: the Nov 2010 cohort is at 0.174 in month 1 and 0.251 in
month 12. `customer_rfm` scores recency, frequency (orders) and monetary (net revenue) in quintiles as of
2011-12-09 and maps them to six rule-based segments; "champions" are 25.1% of customers and 70.3% of
revenue.

## Segmentation

k-means on standardized log(recency), log(orders) and log(net revenue) for 5,838 customers, k from 2 to
10, seeds fixed. The rule, written into the script before the profiles were printed: the highest
silhouette among k >= 3, because a two-way split cannot separate value from recency.

| k | silhouette | k-means inertia | Gaussian-mixture BIC |
|---|---|---|---|
| 2 | 0.4382 | 8587.79 | 37091.07 |
| 3 | 0.3457 | 6380.96 | 36510.39 |
| 4 | 0.3621 | 4980.75 | 20046.03 |
| 5 | 0.3383 | 4163.36 | 19752.44 |
| 6 to 10 | 0.2892 to 0.3312 | | falls to -2929.21 at k = 9 |

k = 4 is a local silhouette maximum. BIC was meant as a second opinion and turned out to be unusable:
27.6% of customers have exactly one order, so log(orders) takes few distinct values, and at k = 9 five of
the nine components have collapsed onto a single order count with variance at the 1e-6 floor, which is
what drives the BIC down. The four segments:

| segment | customers | share | revenue share | median days since order | median orders | median revenue |
|---|---|---|---|---|---|---|
| high-value active frequent | 1,173 | 20.1% | 73.6% | 16 | 13 | 4,861.72 |
| cooling repeat | 1,465 | 25.1% | 16.4% | 179 | 4 | 1,429.95 |
| active repeat | 1,233 | 21.1% | 6.3% | 23 | 3 | 712.04 |
| lapsed one-or-two-order | 1,967 | 33.7% | 3.7% | 400 | 1 | 264.50 |

Names come from a fixed rule on each segment's medians (`cra/segments.py::name_segment`), not chosen by
hand after looking.

## Churn backtest

**Question.** Of the customers who ordered in the past 365 days, who will not order in the next 90?

**Leakage control.** `cra/churn.py` computes 20 features in one SQL query with the cutoff as a bound
parameter: every feature reads rows dated strictly before it, the label reads only `[cutoff, cutoff + 90
days)`. `tests/test_churn.py` adds orders on the cutoff day, inside the window and on day 91, and asserts
the features do not move and the label moves only for the first two.

**Split.** Six quarterly cutoffs from 2010-06-01 to 2011-09-01. Each of the four test cutoffs (2010-12-01
on) trains on every earlier cutoff whose 90-day label window has closed before it. Before 2010-12-01 the
365-day lookback is cut short by the data start, which the output notes.

**Models**, hyperparameters fixed before any test cutoff was scored: a recency rule (rank by days since
the last order), logistic regression on signed-log, standardized features, and LightGBM (300 trees,
15 leaves, learning rate 0.03, deterministic mode).

**Metrics.** ROC AUC and PR-AUC with 95% bootstrap intervals (2,000 resamples of customers); AUC
differences are paired (every model scored on the same resample). Calibration: Brier score, equal-count
reliability bins and expected calibration error. Outreach: precision, lift and share of churners
reached in the top 500.

| cutoff | churn rate | recency AUC | logistic AUC | LightGBM AUC | logistic minus LightGBM (95% CI) | logistic mean predicted |
|---|---|---|---|---|---|---|
| 2010-12-01 | 0.668 | 0.705 | 0.790 | 0.778 | +0.0122 [+0.0061, +0.0181] | 0.419 |
| 2011-03-01 | 0.632 | 0.714 | 0.768 | 0.750 | +0.0180 [+0.0107, +0.0257] | 0.537 |
| 2011-06-01 | 0.634 | 0.746 | 0.797 | 0.797 | +0.0001 [-0.0052, +0.0052] | 0.625 |
| 2011-09-01 | 0.505 | 0.707 | 0.769 | 0.762 | +0.0070 [+0.0023, +0.0120] | 0.613 |

Read this way:

- Both models beat recency at every cutoff (all CIs exclude zero): logistic by 0.051 to 0.086 AUC,
  LightGBM by 0.036 to 0.074.
- **H6 came out reversed.** LightGBM was never significantly better than logistic regression and was
  significantly worse at 3 of 4 cutoffs. A plausible reading, not tested here: the features are mostly
  monotone counts and amounts, which a logistic model on log features already fits well. The tree's
  largest gain feature is orders in the last 180 days (0.339 of total gain).
- **Calibration breaks with the season.** At 2010-12-01 the training windows (Jun to Aug, Sep to Nov)
  include the autumn rush, and the test quarter is the post-holiday lull: predicted 0.419 against 0.668
  actual. Pooled over all cutoffs, logistic Brier 0.1975 and ECE 0.0732. Probabilities from a model like
  this should be recalibrated per season before anyone budgets with them.
- **Outreach.** At 500 contacts per quarter the three rankings are close on churners found (precision
  0.834 to 0.851, lift about 1.4), because 50% to 67% of customers churn in any quarter. They differ
  sharply on value: ranking by churn probability reaches 4.4% of the revenue the churners brought in the
  prior year, the recency rule 8.7%, and ranking by probability times last-year revenue 36.3%.

## Customer lifetime value

BG/NBD for the number of purchase days and Gamma-Gamma for spend per purchase day (the `lifetimes`
library; `tests/test_clv.py` checks that it reproduces the published CDNOW parameters, r 0.243, alpha
4.414, a 0.793, b 2.426, and p 6.25, q 3.74, gamma 15.44). The summary (frequency, recency, T, mean repeat
spend) is computed in SQL and unit-tested against hand-computed values. Prediction: expected purchase
days in the holdout times the Gamma-Gamma conditional mean spend. Baseline: each customer repeats what
they did in the same window one year earlier.

**Planned split** (calibration to 2010-12-09, holdout the next 365 days, 4,274 customers):

| | MAE purchase days | Spearman | total vs actual 12,125 | revenue MAE | top-10% revenue capture |
|---|---|---|---|---|---|
| BG/NBD + Gamma-Gamma | 2.5048 | 0.5739 | +53.6% | 1,267.21 | 0.6103 |
| same window last year | 2.1275 | 0.5909 | +32.6% | 1,073.38 | 0.6136 |

The model lost on every measure. Its parameters say why: the implied probability of dropping out after
a repeat purchase is 0.0017, so it treats customers who have gone quiet as slow buyers rather than lost
ones. One-time buyers were predicted 1.933 purchase days and made 0.744. With twelve months of history
the model cannot tell slow from gone. (Gamma-Gamma's independence assumption holds roughly: Pearson
r = 0.18 between frequency and spend.) In a side check that is not part of the committed pipeline, the
modified BG/NBD (which lets one-time buyers drop out) predicted almost the same total (18,652 against
18,630), so the BG/NBD quirk that one-time buyers never die is not the cause; Pareto/NBD returned NaN
predictions in `lifetimes` and was not pursued.

**Follow-up split, added after seeing the first** (calibration to 2011-06-09, holdout 183 days, 4,936
customers):

| | MAE purchase days | Spearman | total vs actual 7,722 | revenue MAE | revenue total vs actual |
|---|---|---|---|---|---|
| BG/NBD + Gamma-Gamma | 1.0437 | 0.6238 | -1.5% | 561.51 | -15.7% |
| same window last year | 1.3594 | 0.4304 | +22.5% | 654.09 | +11.2% |

With 18 months the dropout estimate is 0.0442 and purchase counts are close in total and better per
customer (MAE difference -0.316, 95% CI -0.353 to -0.275). Revenue is 15.7% low because the holdout is
the holiday half-year and Gamma-Gamma spend is stationary. The honest summary: BG/NBD needs more than a
year of history on this data, and it has no seasonality.

## Weekly demand forecasting

**Panel.** Weekly units (Monday weeks; the partial first and last weeks dropped, 104 full weeks) for the
20 highest-revenue products that sold in at least 90% of weeks. Christmas closure weeks are real zeros.

**Backtest.** 12 forecast origins, 4 weeks apart, covering 3 Jan to 28 Nov 2011; each forecasts 1 to 4
weeks ahead from data before the origin only (`tests/test_forecast.py` poisons every week after the
origin and checks the LightGBM forecast does not change).

**Models.** Seasonal naive (same week last year), naive, ETS on log units choosing (A,N,N) or (A,Ad,N)
by AIC, ARIMA on log units choosing from six orders by AIC, and one global LightGBM model across products
(direct multi-horizon; lags, 4 and 8 week means, the same week last year, week of year, horizon,
product; targets divided by the trailing 13-week mean so products share one model). No seasonal ETS or
SARIMA: with one or two seasons of history, 52 weekly seasonal states cannot be estimated.

**Metrics.** WAPE (primary), MAPE over nonzero weeks only, and MASE scaled by the in-sample one-step
naive error (a 52-week seasonal scale needs two years before the origin, which no origin has). CIs
resample whole products (2,000 times).

| model | WAPE (95% CI) | MAPE | MASE | WAPE minus seasonal naive (95% CI) |
|---|---|---|---|---|
| seasonal naive | 0.6633 [0.5890, 0.7671] | 1.6130 | 1.1418 | |
| naive | 0.6729 [0.5966, 0.7448] | 1.1796 | 1.0484 | [-0.0910, +0.0871] |
| ETS | 0.5349 [0.4823, 0.5903] | 0.8353 | 0.8577 | [-0.2294, -0.0494] |
| ARIMA | 0.5319 [0.4903, 0.5795] | 0.8126 | 0.8682 | [-0.2221, -0.0622] |
| LightGBM | 0.5157 [0.4580, 0.5742] | 1.2317 | 0.8353 | [-0.2413, -0.0772] |

Over the whole year ETS, ARIMA and LightGBM are indistinguishable (LightGBM minus ARIMA -0.0162, CI
-0.0571 to +0.0258). LightGBM is best at 1 to 3 weeks ahead and loses its edge at week 4 (WAPE 0.5629
against ARIMA 0.5391). Through the holiday run-up (13 test weeks from 5 Sep 2011) it is clearly best:
0.4380 against 0.5246 for ARIMA (difference -0.0867, CI -0.1247 to -0.0495); this subset was in the
first version of the script, its CI was added after the point estimates were seen. LightGBM's MAPE
(1.2317) is worse than ETS and ARIMA despite its better WAPE; MAPE weights low-volume weeks heavily, so
LightGBM's errors must be concentrated there, which was not investigated further.

**2010 vs 2011 holiday season, total weekly revenue.**

| | Feb to Jul mean | Sep to Nov mean | uplift | peak week |
|---|---|---|---|---|
| 2010 | 149,016 | 262,179 | x1.759 | 8 Nov (365,470) |
| 2011 | 148,118 | 274,121 | x1.851 | 14 Nov (370,732) |

The base was flat year over year (-0.60%) and the season grew (+4.55%), a week later. Copying last year's
week gave WAPE 0.1581 on total revenue through the 2011 run-up: the aggregate is far more predictable
than any single product, whose year-ago week is a noisy guide (0.6008 for the 20 products in the same
weeks). With only two seasons, nothing here can separate a trend in seasonality from noise.

## Hypothesis tests

Written in `docs/hypotheses.md` and committed before `scripts/run_hypothesis_tests.py` existed; run
exactly as written; two-sided, Holm-corrected across H1 to H5 (`docs/hypothesis_tests_output.txt`).

| | comparison | estimate (95% CI) | p | Holm p | result |
|---|---|---|---|---|---|
| H1 | 90-day repeat, Q4 2010 vs Jan to Sep 2010 first orders | -0.1045 [-0.1418, -0.0657] | 2.061e-07 | 6.182e-07 | reject |
| H2 | first order above vs at or below median 282.97 | +0.1201 [+0.0907, +0.1492] | 1.416e-15 | 5.665e-15 | reject |
| H3 | UK vs non-UK | -0.0141 [-0.0655, +0.0357] | 0.5837 | 0.5837 | null |
| H4 | order value Sep to Nov 2011 / 2010 (geometric) | 1.0378 [1.0000, 1.0770] | 0.05003 | 0.1001 | null |
| H5 | ordered in 2011, returned in 2010 vs not | +0.2144 [+0.1849, +0.2428] | 3.957e-40 | 1.978e-39 | reject |

H4 sits on the edge (its CI touches 1.0000) and is null by the rule stated in advance, before and after
correction. The arithmetic-mean difference, +19.78 with a customer-level bootstrap CI of -49.91 to
+91.32, shows how noisy order values are. H5 is an association, not an effect of returns.

**Power for a retention offer.** 2,399 lapsing customers at 2011-09-01 (ordered in the prior 365 days,
not in the last 90); 836 (0.3485, Wilson CI 0.3297 to 0.3678) reordered within 90 days untreated. At
alpha 0.05 and power 0.8: a 10-point lift needs 375 per arm, 5 points 1,468, 3 points 4,034, 2 points
9,024. Randomizing everyone available detects 5.54 points at best.

## Dashboard

`dashboard/app.py` (Streamlit, Altair) reads only warehouse tables the pipeline wrote: KPIs, the cohort
heatmap, segment shares, the top 25 customers by expected revenue at risk at the last cutoff with what
actually happened, and the forecast backtest per product with a model picker.
`docs/dashboard.png` is a screenshot of it on the full data.

## Testing and CI

- `pytest` (23 tests): cleaning rules through a real dbt build, churn and forecast leakage tests,
  published-parameter checks for BG/NBD and Gamma-Gamma, the SQL CLV summary on hand-computed cases,
  metric identities (rank AUC equals scikit-learn's with ties, paired bootstrap of identical scores is
  exactly zero), sample-size closed form.
- `scripts/ci_sample.sh` runs every stage on the committed sample and diffs its data-quality output
  against `docs/sample/` (pure SQL, so it must match on Linux and Windows alike).
- GitHub Actions runs both plus a Docker build and run, and fails on any em or en dash in tracked files.
- `scripts/reproduce.sh` reruns everything from the download and diffs each output against `docs/`.

## What building this found

1. **Non-deterministic results from parallel floating-point sums.** Two identical churn runs differed
   (LightGBM precision at 500 contacts 0.896 vs 0.890 at the first cutoff; seen in a terminal diff before
   the fix, not kept as a file). Every input query had a fixed
   order, so the cause had to be upstream: DuckDB aggregates DOUBLE revenue in parallel, the addition
   order varies, totals differ in the last bit, and an occasional tree split flips. Prices are now
   DECIMAL(18,3) (the data never has more than three decimals); two runs, and two full rebuilds, now
   produce identical output.
2. **Duplicated source data.** The workbook's sheets overlap by nine days (22,523 rows). Caught by
   comparing the sheets' date ranges; the data test proves the copy is exact.
3. **Unstable report ordering.** Ties in sort keys (two statuses with 5,983 rows each; three equal-value
   price errors) printed in a different order on Linux than on Windows, failing the CI diff. Every report
   sort now breaks ties on a key.
4. **A model setup that failed its holdout** (12-month BG/NBD), kept in the results with its diagnosis.
5. **BG/NBD does not converge on the small sample** unpenalized; the penalized fit puts both dropout
   parameters at zero, where predictions are 0/0. The pipeline reports such a fit as degenerate instead of
   printing NaN metrics. The full data converges unpenalized.
6. **Gaussian-mixture BIC collapses on discrete features** (above), so it is reported but not used.
7. Library breakage handled on the way: DuckDB 2.0 removed `fetchone()` on relations; `lifetimes`'
   bundled datasets module imports `pkg_resources`, which current setuptools no longer ships (the tests
   read the CSV directly).

## Limitations

- One retailer, two years, mostly wholesale buyers; two holiday seasons are not enough to model
  seasonality, which is why no model here has a seasonal term.
- Everything is observational. The churn model ranks who is likely to lapse; it says nothing about who
  would respond to an offer. That needs an experiment, and the power analysis shows how large one
  must be.
- The Dec 2009 cohort and BG/NBD's "first purchase" are left-censored: customers who bought before the
  data starts look new.
- Exact duplicates are dropped by judgment; the reversal match is greedy (latest identical earlier sale).
- Hyperparameters were set once, not tuned; a tuned LightGBM might close the gap to logistic regression,
  which is itself the point: it did not beat a linear model as configured.
