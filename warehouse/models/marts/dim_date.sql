-- Grain: one calendar day across the whole dataset, including days with no trading.
with days as (
    select cast(d as date) as date_key
    from range(date '2009-12-01', date '2011-12-10', interval 1 day) t(d)
),
traded as (
    select distinct date_key from {{ ref('fct_invoice_lines') }}
)
select
    d.date_key,
    year(d.date_key)                                as year,
    quarter(d.date_key)                             as quarter,
    month(d.date_key)                               as month,
    date_trunc('month', d.date_key)::date           as month_start,
    date_trunc('week', d.date_key)::date            as week_start,   -- ISO weeks start on Monday
    isodow(d.date_key)                              as iso_day_of_week,
    isodow(d.date_key) >= 6                         as is_weekend,
    t.date_key is not null                          as has_sales
from days d
left join traded t using (date_key)
