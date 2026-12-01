-- Grain: one sales invoice from a known customer (returns excluded; reversed lines already removed).
select
    invoice,
    customer_id,
    min(invoice_ts)                  as invoice_ts,
    min(date_key)                    as date_key,
    count(*)                         as n_lines,
    sum(quantity)                    as units,
    sum(revenue)                     as revenue,
    any_value(country)               as country
from {{ ref('fct_invoice_lines') }}
where not is_return and customer_id is not null
group by invoice, customer_id
