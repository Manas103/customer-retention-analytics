select * from {{ ref('fct_invoice_lines') }}
where (is_return and (quantity >= 0 or revenue >= 0))
   or (not is_return and (quantity <= 0 or revenue <= 0))
