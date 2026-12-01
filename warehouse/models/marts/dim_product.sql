-- Grain: one stock code. The description is the most common one on that code's lines.
select
    stock_code,
    mode(description)                                           as description,
    median(unit_price) filter (where not is_return)              as median_unit_price,
    min(date_key)                                               as first_seen,
    max(date_key)                                               as last_seen,
    count(*) filter (where not is_return)                       as n_sale_lines
from {{ ref('fct_invoice_lines') }}
group by stock_code
