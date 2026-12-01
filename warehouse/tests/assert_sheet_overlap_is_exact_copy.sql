-- The rows dropped as overlap_duplicate must be an exact copy (as a multiset) of the later sheet's
-- rows for the same days; any row present on one side only is returned as a failure.
with a as (
    select invoice, stock_code, description, quantity, unit_price, invoice_ts, customer_id, country, count(*) as k
    from {{ ref('stg_transactions') }} where is_sheet_overlap group by all
),
b as (
    select invoice, stock_code, description, quantity, unit_price, invoice_ts, customer_id, country, count(*) as k
    from {{ ref('stg_transactions') }}
    where source_sheet = 'Year 2010-2011' and invoice_ts < (select max(invoice_ts) from {{ ref('stg_transactions') }} where is_sheet_overlap) + interval 1 second
      and invoice_ts >= timestamp '2010-12-01'
    group by all
)
(select * from a except all select * from b)
union all
(select * from b except all select * from a)
