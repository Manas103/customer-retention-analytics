# Hypotheses, written before any test was run

Committed before `cra/hypothesis_tests.py` existed, so the git history shows the order. Every test
below is run exactly as written here; results, whatever they are, go to
`docs/hypothesis_tests_output.txt`. Nothing is added, dropped or re-specified after seeing results.

Shared definitions (all from the warehouse marts, known customers only):

- **First order**: the customer's earliest row in `fct_orders`. Customers whose first order falls in
  Dec 2009 are excluded from acquisition questions: the data starts that month, so many of them are
  existing customers, not new ones.
- **90-day repeat**: at least one further order on a later calendar day within 90 days after the
  first order day.
- **Significance**: two-sided, alpha = 0.05, Holm-Bonferroni across the family H1 to H5. Every
  estimate is reported with a 95% confidence interval whether or not it is significant. A non-significant
  result is reported as "no evidence of a difference at this sample size", with the interval showing
  how large a difference the data can still not rule out.

## Family

**H1. Holiday-season acquisition.** Customers first acquired in Q4 2010 (Oct to Dec 2010) have a
different 90-day repeat rate than customers first acquired in Jan to Sep 2010.
Test: two-proportion z-test; difference in rates with a Newcombe (Wilson) 95% interval.
Expectation going in: lower for Q4 (gift buyers).

**H2. First-basket size.** Customers whose first order value is above the median first-order value
(of the Jan 2010 to Aug 2011 acquisition cohorts) have a different 90-day repeat rate from those at or
below it. Test as H1. Expectation: higher for larger first baskets (wholesale buyers).

**H3. Domestic vs international.** UK customers (by `dim_customer.country`) have a different 90-day
repeat rate than non-UK customers, same cohorts as H2. Test as H1. Expectation: none stated.

**H4. Year-over-year order value.** Mean order value for Sep to Nov 2011 differs from Sep to Nov
2010. Test: Welch t-test on log order value (a ratio of geometric means), with a 95% interval for the
ratio, plus a 95% customer-level bootstrap interval for the difference in arithmetic means.
Expectation: none stated.

**H5. Returns and next-year activity.** Among customers with at least one order in 2010, those who
made at least one return in 2010 have a different probability of ordering in 2011 than those who made
none. Test as H1. Expectation: higher for returners (returns mark engaged, larger accounts).

## Separate, pre-stated model comparison

**H6.** In the churn backtest, LightGBM has a higher ROC AUC than logistic regression on the same
features. Tested per cutoff with a paired customer-level bootstrap (2,000 resamples) of the AUC
difference; a cutoff counts as a win only if the 95% interval excludes zero.

## Power analysis (planning, not a test)

For a retention-offer experiment aimed at lapsing customers (ordered in the 365 days before
2011-09-01 but not in the last 90), use their observed 90-day reorder rate as the control rate and
report: the sample size per arm for an absolute lift of 2, 3, 5 and 10 points at alpha 0.05 and power
0.8, and the minimum detectable lift if every such customer were randomized 50/50.
