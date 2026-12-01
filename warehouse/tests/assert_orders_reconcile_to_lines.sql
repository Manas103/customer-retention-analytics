-- Order revenue equals the sum of its sale lines.
with l as (
    select invoice, sum(revenue) as v from {{ ref('fct_invoice_lines') }}
    where not is_return and customer_id is not null group by invoice
)
select o.invoice from {{ ref('fct_orders') }} o join l using (invoice) where abs(o.revenue - l.v) > 1e-6
