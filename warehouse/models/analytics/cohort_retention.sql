-- Monthly acquisition cohorts: share of each cohort that ordered again k months after its first month.
-- Caveats carried into every report: the Dec 2009 cohort holds every existing customer who happened
-- to order that month (the data starts there), and Dec 2011 is a partial month (data ends on the 9th).
with orders as (
    select o.customer_id, date_trunc('month', o.date_key)::date as order_month, c.cohort_month
    from {{ ref('fct_orders') }} o
    join {{ ref('dim_customer') }} c using (customer_id)
),
sizes as (
    select cohort_month, count(distinct customer_id) as cohort_size
    from orders group by cohort_month
),
active as (
    select cohort_month,
           datediff('month', cohort_month, order_month) as months_since_first,
           count(distinct customer_id) as active_customers
    from orders group by all
)
select
    a.cohort_month,
    a.months_since_first,
    s.cohort_size,
    a.active_customers,
    a.active_customers / s.cohort_size::double                         as retention_rate,
    date_add(a.cohort_month, interval (a.months_since_first) month)::date = date '2011-12-01'
                                                                       as is_partial_month
from active a join sizes s using (cohort_month)
