# What the data says: a one-page memo

**Data.** Two years (1 Dec 2009 to 9 Dec 2011) of real transactions from a UK online gift and homeware
wholesaler (UCI Online Retail II, CC BY 4.0). Every number below is copied from a committed output in
`docs/`, named after each claim; `scripts/reproduce.sh` regenerates all of them.

## 1. Revenue is concentrated, and most new customers do not come back

- One segment, **1,173 customers (20.1%)** who order often and recently, produced **73.6% of net
  revenue**; at the other end, **1,967 lapsed one- or two-order customers (33.7%)** produced 3.7%.
  (`segments_output.txt`, k-means section)
- Only **20.9%** of new customers (cohorts from Jan 2010; 976 of 4,670) ordered again in their second
  month, and **18.4%** were active in month 12. (`segments_output.txt`)
- Customers acquired in the holiday quarter repeat less: **32.3%** of Q4 2010 first-time buyers ordered
  again within 90 days, against **42.8%** for Jan to Sep 2010, a gap of **-10.5 points (95% CI -14.2 to
  -6.6)**. Many come back the next autumn instead: the Nov 2010 cohort's month-12 retention is 0.251
  against 0.174 at month 1. (`hypothesis_tests_output.txt` H1; `segments_output.txt` cohort table)
- Bigger first orders predict loyalty: **46.6%** vs **34.6%** 90-day repeat above vs at or below the
  median first order of 282.97 (**+12.0 points, CI +9.1 to +14.9**). (`hypothesis_tests_output.txt` H2)
- Customers who returned something in 2010 were *more* likely to order in 2011 (**78.0% vs 56.6%,
  +21.4 points, CI +18.5 to +24.3**). This is an association: returns mark active, larger accounts; it is
  not a reason to encourage returns. (`hypothesis_tests_output.txt` H5)

## 2. Two things that did not matter

- **UK vs international customers:** 40.4% vs 41.9% 90-day repeat, a difference of -1.4 points with a CI
  of -6.6 to +3.6. No evidence of a difference. (`hypothesis_tests_output.txt` H3)
- **Order value, autumn 2011 vs autumn 2010:** geometric-mean ratio 1.038 (CI 1.000 to 1.077), raw
  p = 0.050, Holm-adjusted 0.100. No evidence of a change; the arithmetic-mean difference (+19.78, CI
  -49.91 to +91.32) is too noisy to read. (`hypothesis_tests_output.txt` H4)

Both were written down before any test ran (`docs/hypotheses.md`, an earlier commit than the tests).

## 3. Churn: who will not order in the next 90 days

- In a backtest over 4 quarterly cutoffs (each model trained only on earlier, fully observed quarters),
  logistic regression reached **AUC 0.768 to 0.797** against **0.705 to 0.746** for "rank by days since
  last order"; the gain is significant at every cutoff. (`churn_output.txt`)
- **Gradient boosting did not help.** LightGBM never beat logistic regression and was significantly
  worse at 3 of 4 cutoffs; the pre-stated H6 came out the other way. (`churn_output.txt`)
- **Probabilities do not survive the seasons.** At the 2010-12-01 cutoff the model, trained on windows
  that included the autumn peak, predicted a mean churn of 41.9% for a quarter that actually churned
  66.8%. Use the ranking, not the probability, unless it is recalibrated per season. (`churn_output.txt`)
- **Who to call matters more than which model.** With 500 contacts per quarter, ranking by churn
  probability reaches small accounts: it covers 4.4% of the revenue the churners brought in the prior
  year. Ranking by probability times last-year revenue covers **36.3%**. (`churn_output.txt`)

## 4. Customer lifetime value

- BG/NBD + Gamma-Gamma fitted on the first 12 months **over-forecast the next year's purchase days by
  53.6%** and lost to a plain "same as last year" baseline (MAE 2.50 vs 2.13 purchase days). The fit
  implied almost nobody leaves (dropout 0.0017 per repeat purchase). (`clv_output.txt`, planned split)
- Fitted on 18 months, the same model was **within 1.5%** on total purchase days for the next 6 months
  and beat the baseline (MAE 1.04 vs 1.36), but **under-forecast revenue by 15.7%**: those 6 months hold
  the holiday peak, which the model has no notion of. (`clv_output.txt`, follow-up split)

## 5. Demand

- Weekly revenue in Sep to Nov runs **1.76x** (2010) and **1.85x** (2011) the Feb to Jul level. Autumn
  2011 was **+4.55%** on autumn 2010 while spring and summer were flat (**-0.60%**); the peak week moved
  from 8 Nov to 14 Nov. Copying last year's week gave a 15.8% weighted error on total revenue through
  the 2011 run-up. (`forecast_output.txt`)
- For the 20 best-selling regular products, ETS, ARIMA and LightGBM all beat last year's week by 13 to 15
  WAPE points (0.516 to 0.535 vs 0.663). Over the year they are indistinguishable from each other;
  through the Sep to Nov run-up LightGBM was clearly best (0.438 vs 0.525 for ARIMA, CI on the
  difference -0.125 to -0.050). (`forecast_output.txt`)

## 6. What an experiment could and could not show

At the 2011-09-01 cutoff there were **2,399 lapsing customers** (active in the past year, silent for 90
days), and **34.9%** reordered within 90 days with no intervention. Randomizing all of them would detect
only a lift of **5.5 points** or more; detecting 3 points needs **8,068 customers**, more than three
quarters' worth of lapsing customers. (`hypothesis_tests_output.txt`, power section)

## Caveats

13.5% of revenue comes from guest checkouts with no customer id and is excluded from every customer
figure (`data_quality_output.txt`). The data starts in Dec 2009, so the "Dec 2009 cohort" is mostly
existing customers, and early-2010 cohorts include some. One retailer, mostly wholesale buyers.
