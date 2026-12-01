"""Customer lifetime value with BG/NBD (purchase count) and Gamma-Gamma (spend per purchase),
scored against what each customer actually did in a held-out year.

A purchase is a calendar day with at least one order (the convention of Fader, Hardie and Lee 2005),
so frequency = repeat purchase days, recency = days from first to last purchase day, T = days from
first purchase day to the end of the calibration period, monetary = mean value of the repeat days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import ConvergenceError

SUMMARY_SQL = """
with days as (
    select customer_id, date_key, sum(revenue) as value
    from main.fct_orders
    where date_key <= $calib_end
    group by customer_id, date_key
),
firsts as (select customer_id, min(date_key) as first_day from days group by customer_id),
calib as (
    select d.customer_id,
        count(*) - 1                                               as frequency,
        datediff('day', f.first_day, max(d.date_key))              as recency,
        datediff('day', f.first_day, $calib_end)                   as T,
        coalesce(avg(d.value) filter (where d.date_key > f.first_day), 0) as monetary_value,
        -- the same window one year before the holdout (for a 365-day holdout: the last calibration year)
        coalesce(sum(d.value) filter (where d.date_key > $calib_end - interval 365 day
                                        and d.date_key <= $calib_end - interval 365 day + interval {holdout} day), 0)
                                                                   as revenue_last_year,
        count(*) filter (where d.date_key > $calib_end - interval 365 day
                           and d.date_key <= $calib_end - interval 365 day + interval {holdout} day)
                                                                   as days_last_year
    from days d join firsts f using (customer_id)
    group by d.customer_id, f.first_day
),
hold as (
    select customer_id, count(distinct date_key) as holdout_purchases, sum(revenue) as holdout_revenue
    from main.fct_orders
    where date_key > $calib_end and date_key <= $calib_end + interval {holdout} day
    group by customer_id
)
select c.*, coalesce(h.holdout_purchases, 0) as holdout_purchases, coalesce(h.holdout_revenue, 0) as holdout_revenue
from calib c left join hold h using (customer_id)
order by c.customer_id
"""


def summary(con, calib_end: str, holdout_days: int) -> pd.DataFrame:
    df = con.execute(SUMMARY_SQL.format(holdout=holdout_days), {"calib_end": pd.Timestamp(calib_end).date()}).df()
    for c in ("frequency", "recency", "T", "days_last_year", "holdout_purchases"):
        df[c] = df[c].astype(int)
    for c in ("monetary_value", "revenue_last_year", "holdout_revenue"):
        df[c] = df[c].astype(float)
    return df


def fit(df: pd.DataFrame, penalizers=(0.0, 0.001, 0.01, 0.1)):
    """Unpenalized maximum likelihood first. If BG/NBD does not converge (on small samples the
    dropout parameters run to the boundary of no dropout at all), retry with growing L2 penalizers;
    the caller reports which one was used. The full data converges unpenalized."""
    for penalizer in penalizers:
        try:
            bgf = BetaGeoFitter(penalizer_coef=penalizer).fit(df["frequency"], df["recency"], df["T"])
            break
        except ConvergenceError:
            continue
    else:
        raise ConvergenceError(f"BG/NBD did not converge with any penalizer in {penalizers}")
    rep = df[(df["frequency"] > 0) & (df["monetary_value"] > 0)]
    ggf = GammaGammaFitter(penalizer_coef=penalizer).fit(rep["frequency"], rep["monetary_value"])
    return bgf, ggf, penalizer


def predict(bgf, ggf, df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    out = df.copy()
    out["pred_purchases"] = bgf.conditional_expected_number_of_purchases_up_to_time(
        horizon_days, df["frequency"], df["recency"], df["T"]).to_numpy()
    out["p_alive"] = bgf.conditional_probability_alive(df["frequency"], df["recency"], df["T"])
    # Gamma-Gamma's conditional mean spend; with no repeat purchases it falls back to the population mean
    p, q, v = ggf.params_["p"], ggf.params_["q"], ggf.params_["v"]
    x = df["frequency"].to_numpy(float)
    m = df["monetary_value"].to_numpy(float)
    pop_mean = v * p / (q - 1)
    w = (p * x) / (p * x + q - 1)
    out["pred_spend"] = np.where(x > 0, (1 - w) * pop_mean + w * m, pop_mean)
    out["pred_revenue"] = out["pred_purchases"] * out["pred_spend"]
    return out


def naive(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline: the holdout window repeats the same window one year earlier, purchase days and revenue."""
    return df.assign(naive_purchases=df["days_last_year"].astype(float), naive_revenue=df["revenue_last_year"])
