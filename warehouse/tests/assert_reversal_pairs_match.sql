-- Each reversed sale points at a cancellation by the same customer, same product, same price,
-- opposite quantity, at or after the sale.
select s.line_id
from {{ ref('int_lines_classified') }} s
left join {{ ref('int_lines_classified') }} c on c.line_id = s.reversed_by_line_id
where s.line_status = 'reversed_sale'
  and (c.line_id is null or c.line_status <> 'reversal' or c.customer_id <> s.customer_id
       or c.stock_code <> s.stock_code or c.unit_price <> s.unit_price or c.quantity <> -s.quantity
       or c.invoice_ts < s.invoice_ts)
