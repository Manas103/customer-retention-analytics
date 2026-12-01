-- Every source row gets exactly one line_status. Only 'sale' and 'return' rows reach the marts.
-- Precedence (first match wins):
--   overlap_duplicate    row repeated in the 2009-2010 sheet's last nine days (see stg_transactions)
--   exact_duplicate      identical in all eight published fields to an earlier row of the same sheet
--   bad_debt_adjustment  invoice prefix 'A'
--   non_product          postage, fees, manual adjustments, discounts, vouchers, samples, tests
--   stock_adjustment     negative quantity on a normal invoice: damaged, lost, "check"; never a customer
--   zero_price           price 0 (free or placeholder lines)
--   price_error          unit price above price_error_multiple x the product's median selling price
--   reversed_sale        a sale fully cancelled later by the same customer (same product, price, quantity)
--   reversal             the cancellation that reversed it
--   return               any other cancellation of a product (partial return, or a sale before Dec 2009)
--   sale                 everything else
with base as (
    select * from {{ ref('stg_transactions') }}
),

deduped as (
    select
        b.*,
        row_number() over (
            partition by source_sheet, invoice, stock_code, description, quantity, unit_price,
                         invoice_ts, customer_id, country
            order by source_row
        ) > 1 as is_exact_duplicate
    from base b
    where not is_sheet_overlap
),

prelim as (
    select
        d.*,
        case
            when is_exact_duplicate                               then 'exact_duplicate'
            when is_bad_debt_adjustment                           then 'bad_debt_adjustment'
            when not is_product                                   then 'non_product'
            when quantity < 0 and not is_cancellation             then 'stock_adjustment'
            when unit_price = 0                                   then 'zero_price'
        end as early_status
    from deduped d
),

median_price as (
    select stock_code, median(unit_price) as median_unit_price
    from prelim
    where early_status is null and not is_cancellation and quantity > 0
    group by stock_code
),

priced as (
    select
        p.*,
        m.median_unit_price,
        coalesce(p.unit_price > {{ var('price_error_multiple') }} * m.median_unit_price, false) as is_price_error
    from prelim p
    left join median_price m using (stock_code)
),

candidates as (
    select * from priced where early_status is null and not is_price_error and customer_id is not null
),

-- each cancellation looks back to the most recent identical sale (ASOF join) ...
cancel_to_sale as (
    select
        c.line_id as cancel_line_id,
        s.line_id as sale_line_id,
        c.invoice_ts as cancel_ts
    from (select * from candidates where is_cancellation) c
    asof join (select * from candidates where not is_cancellation) s
      on  s.customer_id = c.customer_id
      and s.stock_code  = c.stock_code
      and s.unit_price  = c.unit_price
      and s.quantity    = -c.quantity
      and s.invoice_ts <= c.invoice_ts
),

-- ... and a sale is reversed at most once, by the earliest cancellation that found it
pairs as (
    select cancel_line_id, sale_line_id
    from cancel_to_sale
    qualify row_number() over (partition by sale_line_id order by cancel_ts, cancel_line_id) = 1
)

select
    p.line_id, p.source_sheet, p.source_row, p.invoice, p.stock_code, p.description, p.quantity,
    p.unit_price, p.invoice_ts, p.invoice_date, p.customer_id, p.country, p.is_cancellation,
    p.non_product_category, p.median_unit_price,
    case
        when p.early_status is not null                       then p.early_status
        when p.is_price_error                                 then 'price_error'
        when rs.sale_line_id is not null                      then 'reversed_sale'
        when rc.cancel_line_id is not null                    then 'reversal'
        when p.is_cancellation                                then 'return'
        else 'sale'
    end as line_status,
    rs.cancel_line_id as reversed_by_line_id,
    p.quantity * p.unit_price as line_value
from priced p
left join pairs rs on rs.sale_line_id = p.line_id
left join pairs rc on rc.cancel_line_id = p.line_id

union all

select
    line_id, source_sheet, source_row, invoice, stock_code, description, quantity,
    unit_price, invoice_ts, invoice_date, customer_id, country, is_cancellation,
    non_product_category, null as median_unit_price,
    'overlap_duplicate' as line_status,
    null as reversed_by_line_id,
    quantity * unit_price as line_value
from base
where is_sheet_overlap
