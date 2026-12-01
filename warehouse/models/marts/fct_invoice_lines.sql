-- Grain: one product line of a sale or a return. Revenue is signed (returns are negative).
-- customer_id is null for guest checkouts; those lines count for product demand, not for customers.
select
    line_id,
    invoice,
    invoice_ts,
    invoice_date                     as date_key,
    stock_code,
    description,
    customer_id,
    country,
    quantity,
    unit_price,
    line_value                       as revenue,
    line_status = 'return'           as is_return
from {{ ref('int_lines_classified') }}
where line_status in ('sale', 'return')
