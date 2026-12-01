"""Churn as "no order in the next 90 days", with features computed strictly before a cutoff date.

Population at a cutoff: known customers with at least one order in the 365 days before it.
Features read only rows dated before the cutoff; the label reads only the 90 days from the cutoff on.
The SQL takes the cutoff as a bound parameter, so a feature cannot see the label window by accident;
tests/test_churn.py checks this by perturbing post-cutoff data and asserting the features do not move.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

LABEL_DAYS = 90
LOOKBACK_DAYS = 365

FEATURE_SQL = """
with o as (
    select customer_id, date_key, revenue, units, n_lines from main.fct_orders where date_key < $cutoff
),
l as (
    select customer_id, date_key, revenue, is_return, stock_code from main.fct_invoice_lines
    where customer_id is not null and date_key < $cutoff
),
pop as (
    select distinct customer_id from o where date_key >= $cutoff - interval {lookback} day
),
hist as (
    select o.customer_id,
        datediff('day', max(o.date_key), $cutoff)                                         as recency_days,
        datediff('day', min(o.date_key), $cutoff)                                         as tenure_days,
        count(*)                                                                         as orders_all,
        count(distinct o.date_key)                                                       as order_days_all,
        count(*) filter (where o.date_key >= $cutoff - interval 30 day)                   as orders_30,
        count(*) filter (where o.date_key >= $cutoff - interval 90 day)                   as orders_90,
        count(*) filter (where o.date_key >= $cutoff - interval 180 day)                  as orders_180,
        count(*) filter (where o.date_key >= $cutoff - interval {lookback} day)           as orders_365,
        coalesce(sum(o.revenue) filter (where o.date_key >= $cutoff - interval 90 day), 0) as revenue_90,
        coalesce(sum(o.revenue) filter (where o.date_key >= $cutoff - interval 180 day
                                          and o.date_key <  $cutoff - interval 90 day), 0) as revenue_91_180,
        coalesce(sum(o.revenue) filter (where o.date_key >= $cutoff - interval {lookback} day), 0) as revenue_365,
        sum(o.revenue)                                                                   as revenue_all,
        avg(o.revenue)                                                                   as aov_all,
        avg(o.n_lines)                                                                   as lines_per_order,
        sum(o.units) filter (where o.date_key >= $cutoff - interval {lookback} day)       as units_365
    from o join pop using (customer_id)
    group by o.customer_id
),
lines as (
    select l.customer_id,
        coalesce(-sum(l.revenue) filter (where l.is_return and l.date_key >= $cutoff - interval {lookback} day), 0)
                                                                                         as return_value_365,
        count(distinct l.stock_code) filter (where not l.is_return
                                               and l.date_key >= $cutoff - interval {lookback} day)
                                                                                         as products_365
    from l join pop using (customer_id)
    group by l.customer_id
),
cust as (select customer_id, country = 'United Kingdom' as is_uk from main.dim_customer),
label as (
    select distinct customer_id from main.fct_orders
    where date_key >= $cutoff and date_key < $cutoff + interval {label} day
)
select
    h.*,
    ln.return_value_365,
    ln.products_365,
    c.is_uk::int                                                                         as is_uk,
    case when h.order_days_all > 1 then h.tenure_days / (h.order_days_all - 1.0) end   as mean_gap_days,
    (lb.customer_id is null)::int                                                        as churned
from hist h
join lines ln using (customer_id)
join cust c using (customer_id)
left join label lb using (customer_id)
order by h.customer_id
"""

FEATURES = ["recency_days", "tenure_days", "orders_all", "order_days_all", "orders_30", "orders_90", "orders_180",
            "orders_365", "revenue_90", "revenue_91_180", "revenue_365", "revenue_all", "aov_all", "lines_per_order",
            "units_365", "return_value_365", "products_365", "is_uk", "gap_ratio", "mean_gap_days"]


def features_at(con, cutoff: str) -> pd.DataFrame:
    sql = FEATURE_SQL.format(lookback=LOOKBACK_DAYS, label=LABEL_DAYS)
    df = con.execute(sql, {"cutoff": pd.Timestamp(cutoff).date()}).df()
    # recency relative to the customer's own rhythm; one-order customers get their tenure as the gap
    gap = df["mean_gap_days"].fillna(df["tenure_days"].clip(lower=1))
    df["gap_ratio"] = df["recency_days"] / gap.clip(lower=1)
    df["mean_gap_days"] = df["mean_gap_days"].fillna(-1.0)
    df["cutoff"] = pd.Timestamp(cutoff)
    return df


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logistic_model() -> object:
    return make_pipeline(FunctionTransformer(_signed_log), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000))


def gbm_model() -> lgb.LGBMClassifier:
    # fixed before any test fold was scored; not tuned on the backtest
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=0, deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)


def train_cutoffs_for(test_cutoff: str, cutoffs: list[str]) -> list[str]:
    """Training cutoffs whose whole label window closes on or before the test cutoff."""
    t = pd.Timestamp(test_cutoff)
    return [c for c in cutoffs if pd.Timestamp(c) + pd.Timedelta(days=LABEL_DAYS) <= t]
