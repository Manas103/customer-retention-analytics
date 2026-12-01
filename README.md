# Customer Retention Analytics

[![CI](https://github.com/Manas103/customer-retention-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Manas103/customer-retention-analytics/actions/workflows/ci.yml)

Customer analytics on a real retailer's transactions: 1,067,371 rows from a UK online wholesaler
(UCI Online Retail II, Dec 2009 to Dec 2011). A dbt + DuckDB warehouse cleans and models the data
with 37 SQL data tests; on top of it sit cohort retention and RFM in SQL, k-means segmentation, a
time-split churn backtest, BG/NBD + Gamma-Gamma lifetime value scored against a real holdout, weekly
demand forecasting with rolling-origin backtests, and hypothesis tests written down before they ran.
A Streamlit dashboard reads the warehouse; [FINDINGS.md](FINDINGS.md) is the business memo.

Python (pandas, scikit-learn, LightGBM, statsmodels, lifetimes, SciPy), SQL (dbt-duckdb), Streamlit,
pytest, GitHub Actions, Docker.

## Results

All deterministic (they reproduce exactly; `scripts/reproduce.sh` diffs them) except the one timing line.

| study | result | raw output |
|---|---|---|
| cleaning | 1,067,371 raw rows to 1,008,537 fact lines; 22,523 rows duplicated across the two source sheets, 11,812 exact duplicates, 5,983 sale/cancellation pairs, 751 price-entry errors; 37 / 37 data tests | `docs/data_quality_output.txt` |
| retention | 20.9% of new customers order in month 2, 18.4% in month 12 | `docs/segments_output.txt` |
| segments | k = 4 by silhouette (k >= 3); 1,173 customers (20.1%) produce 73.6% of net revenue | `docs/segments_output.txt` |
| churn, 4 time-split cutoffs | logistic AUC 0.768 to 0.797 vs recency rule 0.705 to 0.746; LightGBM never better than logistic (worse at 3 of 4) | `docs/churn_output.txt` |
| churn outreach, 500 contacts | ranking by expected revenue at risk reaches 36.3% of churners' prior-year revenue vs 4.4% by probability | `docs/churn_output.txt` |
| CLV, 12-month fit | BG/NBD over-forecasts next-year purchase days by 53.6%; loses to "same as last year" (MAE 2.50 vs 2.13) | `docs/clv_output.txt` |
| CLV, 18-month fit | total purchase days within 1.5%; beats the baseline (MAE 1.04 vs 1.36); revenue 15.7% low | `docs/clv_output.txt` |
| weekly demand, 20 products | WAPE: ETS 0.535, ARIMA 0.532, LightGBM 0.516 vs seasonal naive 0.663 | `docs/forecast_output.txt` |
| hypotheses H1 to H5 | 3 reject the null, 2 null (UK vs non-UK; autumn order value), Holm-corrected | `docs/hypothesis_tests_output.txt` |
| experiment power | 2,399 lapsing customers per quarter: minimum detectable lift 5.54 points | `docs/hypothesis_tests_output.txt` |
| full reproduction | about 2.5 minutes on a shared desktop (timing) | `scripts/reproduce.sh` |

![dashboard](docs/dashboard.png)

## What building it found

- **The two source sheets overlap.** Dec 1 to 9, 2010 appears in both, 22,523 rows worth 377,488; a
  naive load double-counts that week. A data test proves the dropped rows are an exact multiset copy.
- **LightGBM results drifted between identical runs.** DuckDB summed DOUBLE revenue in parallel, so totals
  differed in the last bit run to run and occasionally flipped a tree split. Prices carry at most 3
  decimals, so they are now DECIMAL; two full runs and two rebuilds give byte-identical outputs.
- **One keying error would have made a top customer.** A 60-piece picnic basket entered at 649.50 per
  piece (median 5.95) is 38,970 of revenue; it was "cancelled" through a manual adjustment line, not a
  matching return, so only the price-error rule catches it.
- **The planned CLV setup failed its holdout,** with the fit implying almost no customer ever leaves. A
  follow-up with 18 months of history (labeled as such) fixed purchase counts; both are reported.
- **Gaussian-mixture BIC is not usable here:** at its chosen k = 9, 5 components collapse onto single
  order counts (variance at the 1e-6 floor), so k is chosen by k-means silhouette instead.

## How it is built

```
scripts/download_data.py   UCI zip, SHA-256 checked, both sheets -> one Parquet (data/ is never committed)
warehouse/ (dbt-duckdb)    stg_transactions -> int_lines_classified (one status per row)
                           -> fct_invoice_lines, fct_orders, dim_customer, dim_product, dim_date
                           -> cohort_retention, customer_rfm, dq_line_status; 37 data tests
cra/                       churn (features before a cutoff, label after), clv, forecast, segments,
                           hypothesis, metrics (AUC, PR-AUC, bootstrap CIs, calibration, capture)
scripts/run_*.py           one per study, each writes docs/<study>_output.txt and _results.json
dashboard/app.py           Streamlit over the warehouse
```

## Running it

```bash
pip install -r requirements.txt              # Python 3.12
scripts/reproduce.sh                         # download, dbt build, every study -> repro_out/, diffed against docs/
python -m pytest tests -q                    # 23 tests, including a dbt build on hand-made rows
scripts/ci_sample.sh                         # every stage on the committed sample (what CI runs)
streamlit run dashboard/app.py               # after reproduce.sh
docker build -t customer-retention-analytics . && docker run --rm customer-retention-analytics
```

## Layout

| path | what |
|---|---|
| `warehouse/` | dbt project: models, seeds (non-product codes), schema and singular data tests |
| `cra/` | analysis library |
| `scripts/` | download, build, one runner per study, reproduce and CI scripts |
| `tests/` | pytest: cleaning rules, leakage, published-parameter checks, metrics |
| `sample/` | 90,389 unmodified rows (503 customers, 300 guest invoices) for CI |
| `docs/` | raw output behind every number; `hypotheses.md`; dashboard screenshot |
| [DESIGN.md](DESIGN.md) | decisions, methods, full results, limitations |

## Scope, stated plainly

- Real data from one retailer, mostly wholesale buyers, two years. 13.5% of revenue is guest checkout
  with no customer id and is excluded from customer analyses.
- Retention, churn and CLV are observational; nothing here measures the effect of an intervention.
- The CLV follow-up split and the holiday-subset forecast CI were added after seeing the first results
  and are labeled that way. Model hyperparameters were fixed before any backtest was scored.
- The data is CC BY 4.0: Chen, D. (2012), Online Retail II, UCI Machine Learning Repository,
  https://doi.org/10.24432/C5CG6D. The committed sample is a subset of it, not synthetic data.
