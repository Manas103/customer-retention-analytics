"""Retention dashboard over the DuckDB warehouse: cohort retention, segments, churn risk list and
weekly forecasts. Reads only tables the pipeline built; computes nothing new.

    streamlit run dashboard/app.py            # after scripts/reproduce.sh (or the sample run)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cra.paths import duckdb_path  # noqa: E402

# reference palette: categorical slots in fixed order, one blue ramp for magnitude
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUES = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
MODEL_COLORS = dict(zip(["actual", "seasonal_naive", "naive", "ets", "arima", "lightgbm"], SERIES))
INK, MUTED = "#0b0b0b", "#52514e"

st.set_page_config(page_title="Customer retention", layout="wide")


@st.cache_resource
def con():
    return duckdb.connect(str(duckdb_path()), read_only=True)


def q(sql: str, params=None) -> pd.DataFrame:
    return con().execute(sql, params or []).df()


def results(name: str) -> dict:
    p = Path(os.environ.get("CRA_OUT", ROOT / "docs")) / f"{name}_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def axis(**kw):
    return alt.Axis(labelColor=MUTED, titleColor=MUTED, gridColor="#e6e5e0", domainColor="#c3c2b7", **kw)


st.title("Customer retention, UK online retailer, Dec 2009 to Dec 2011")
st.caption("UCI Online Retail II (real transactions, CC BY 4.0). Known customers only unless stated; "
           "every figure here is read from the warehouse the pipeline built.")

kpi = q("""select (select count(*) from main.dim_customer where n_orders > 0) as customers,
                  (select sum(revenue)::double from main.fct_invoice_lines) as revenue,
                  (select count(*) from main.fct_orders) as orders""").iloc[0]
seg_res = results("segments")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers with an order", f"{int(kpi.customers):,}")
c2.metric("Orders (known customers)", f"{int(kpi.orders):,}")
c3.metric("Net revenue, all lines", f"{kpi.revenue:,.0f}")
if "month1_retention_new_cohorts" in seg_res:
    c4.metric("Month-1 retention, new cohorts", f"{seg_res['month1_retention_new_cohorts']:.1%}")

# ---------------------------------------------------------------- cohorts
st.subheader("Cohort retention")
st.caption("Share of each first-order month's customers who ordered again k months later. Dec 2009 holds "
           "customers who predate the data; Dec 2011 has 9 days.")
cr = q("""select strftime(cohort_month, '%Y-%m') as cohort, months_since_first as k, cohort_size,
                 retention_rate from analytics.cohort_retention where months_since_first between 1 and 12""")
heat = alt.Chart(cr).mark_rect(stroke="#fcfcfb", strokeWidth=2).encode(
    x=alt.X("k:O", title="months since first order", axis=axis(labelAngle=0)),
    y=alt.Y("cohort:O", title=None, axis=axis()),
    color=alt.Color("retention_rate:Q", title="retained", scale=alt.Scale(range=BLUES[:5]),
                    legend=alt.Legend(format=".0%")),
    tooltip=[alt.Tooltip("cohort:O"), alt.Tooltip("k:O", title="month"), alt.Tooltip("cohort_size:Q", title="size"),
             alt.Tooltip("retention_rate:Q", title="retained", format=".1%")],
).properties(height=480)
st.altair_chart(heat, use_container_width=True)

# ---------------------------------------------------------------- segments
st.subheader("Segments (k-means on log recency, orders, net revenue)")
seg = q("""select s.name as segment, count(*) as customers, sum(r.monetary)::double as revenue,
                  median(r.recency_days) as median_recency_days, median(r.frequency) as median_orders
           from analytics.customer_segments s join analytics.customer_rfm r using (customer_id)
           group by s.name order by revenue desc""")
seg["revenue_share"] = seg.revenue / seg.revenue.sum()
seg["customer_share"] = seg.customers / seg.customers.sum()
left, right = st.columns([3, 2])
long = seg.melt(id_vars="segment", value_vars=["customer_share", "revenue_share"], var_name="measure",
                value_name="share")
long["measure"] = long.measure.map({"customer_share": "share of customers", "revenue_share": "share of revenue"})
bars = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=14).encode(
    y=alt.Y("segment:N", sort=list(seg.segment), title=None, axis=axis(labelLimit=260)),
    yOffset=alt.YOffset("measure:N"),
    x=alt.X("share:Q", title=None, axis=axis(format=".0%")),
    color=alt.Color("measure:N", scale=alt.Scale(range=SERIES[:2]), legend=alt.Legend(title=None, orient="top")),
    tooltip=["segment", "measure", alt.Tooltip("share:Q", format=".1%")],
).properties(height=260)
left.altair_chart(bars, use_container_width=True)
right.dataframe(seg[["segment", "customers", "median_recency_days", "median_orders"]]
                .rename(columns={"median_recency_days": "median days since order", "median_orders": "median orders"})
                .style.format({"median days since order": "{:.0f}", "median orders": "{:.0f}"}),
                hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- churn risk
st.subheader("Churn risk at the latest backtest cutoff (2011-09-01)")
risk = q("""select customer_id, round(churn_risk, 3) as churn_risk, recency_days, orders_365,
                   round(revenue_365::double, 2) as revenue_365,
                   round(churn_risk * revenue_365::double, 2) as revenue_at_risk, churned as did_churn
            from analytics.churn_risk order by revenue_at_risk desc limit 25""")
ch = results("churn")
if ch:
    last = ch["cutoffs"]["2011-09-01"]["table"]
    st.caption("LightGBM probability of no order in the next 90 days, ranked by probability x last-year revenue "
               f"(expected revenue at risk). Backtest AUC at this cutoff: logistic {last[1]['auc']:.3f}, "
               f"LightGBM {last[2]['auc']:.3f}, recency rule {last[0]['auc']:.3f}. did_churn is what happened.")
st.dataframe(risk, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- forecasts
st.subheader("Weekly unit forecasts, rolling-origin backtest through 2011")
prods = q("""select distinct b.series, p.description from analytics.forecast_backtest b
             join main.dim_product p on p.stock_code = b.series order by 1""")
labels = {f"{r.series}  {r.description}": r.series for r in prods.itertuples()}
fc1, fc2 = st.columns([2, 3])
keys = list(labels)
default = next((i for i, k in enumerate(keys) if k.startswith("85123A")), 0)  # the best-selling product
pick = fc1.selectbox("product", keys, index=default)
models = fc2.multiselect("models", ["seasonal_naive", "naive", "ets", "arima", "lightgbm"],
                         default=["seasonal_naive", "arima", "lightgbm"])
sid = labels[pick]
act = q("select week_start, units from analytics.weekly_units where series = ?", [sid]).assign(model="actual")
fc = q("""select week, model, pred as units from analytics.forecast_backtest
          where series = ? and h = 1""", [sid]).rename(columns={"week": "week_start"})
fc = fc[fc.model.isin(models)]
both = pd.concat([act[["week_start", "units", "model"]], fc], ignore_index=True)
order = ["actual"] + models
line = alt.Chart(both).mark_line(strokeWidth=2).encode(
    x=alt.X("week_start:T", title=None, axis=axis()),
    y=alt.Y("units:Q", title="units per week", axis=axis()),
    color=alt.Color("model:N", sort=order, scale=alt.Scale(domain=order, range=[MODEL_COLORS[m] for m in order]),
                    legend=alt.Legend(title=None, orient="top")),
    tooltip=[alt.Tooltip("week_start:T", title="week"), "model", alt.Tooltip("units:Q", format=",.0f")],
).properties(height=300)
st.altair_chart(line, use_container_width=True)
fr = results("forecast")
if fr:
    st.caption("Shown: the one-week-ahead forecast from each origin (origins are 4 weeks apart). Across 20 products, 12 origins and 4 horizons, WAPE: "
               + ", ".join(f"{r['model']} {r['WAPE']:.3f}" for r in fr["all"]) + ".")
