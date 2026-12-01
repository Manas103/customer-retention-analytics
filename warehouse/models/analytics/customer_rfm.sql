-- RFM as of the snapshot date: recency in days since the last order, frequency in orders,
-- monetary as net revenue after returns. Scores are quintiles (5 = best).
with base as (
    select
        customer_id,
        country,
        datediff('day', last_order_date, date '{{ var("snapshot_date") }}') as recency_days,
        n_orders                                                          as frequency,
        net_revenue                                                       as monetary,
        datediff('day', first_order_date, date '{{ var("snapshot_date") }}') as tenure_days
    from {{ ref('dim_customer') }}
    where n_orders > 0
),
scored as (
    select
        *,
        ntile(5) over (order by recency_days desc, customer_id)  as r_score,
        ntile(5) over (order by frequency, customer_id)          as f_score,
        ntile(5) over (order by monetary, customer_id)           as m_score
    from base
)
select
    *,
    case
        when r_score >= 4 and f_score >= 4 then 'champions'
        when r_score >= 3 and f_score >= 3 then 'loyal'
        when r_score >= 4 and f_score <= 2 then 'recent'
        when r_score <= 2 and f_score >= 3 then 'at_risk'
        when r_score <= 2 and f_score <= 2 then 'hibernating'
        else 'needs_attention'
    end as rfm_segment
from scored
