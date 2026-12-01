-- Grain: one known customer. A customer whose only lines are returns (of purchases made before the
-- data starts) has no first order and no cohort.
with lines as (
    select * from {{ ref('fct_invoice_lines') }} where customer_id is not null
),
orders as (
    select customer_id, min(date_key) as first_order_date, max(date_key) as last_order_date,
           count(*) as n_orders, sum(revenue) as gross_revenue
    from {{ ref('fct_orders') }}
    group by customer_id
)
select
    l.customer_id,
    mode(l.country)                                              as country,
    o.first_order_date,
    o.last_order_date,
    date_trunc('month', o.first_order_date)::date                as cohort_month,
    coalesce(o.n_orders, 0)                                      as n_orders,
    coalesce(o.gross_revenue, 0)                                 as gross_revenue,
    coalesce(sum(l.revenue) filter (where l.is_return), 0)       as return_value,
    sum(l.revenue)                                               as net_revenue
from lines l
left join orders o using (customer_id)
group by l.customer_id, o.first_order_date, o.last_order_date, o.n_orders, o.gross_revenue
