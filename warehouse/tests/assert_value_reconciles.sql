-- Revenue reconciles: fact revenue plus the value of every excluded status equals the raw total.
with raw_total as (select sum(Quantity * Price) as v from {{ source('raw', 'transactions') }}),
classified as (select sum(line_value) as v from {{ ref('int_lines_classified') }}),
fact as (select sum(revenue) as v from {{ ref('fct_invoice_lines') }}),
excluded as (select sum(line_value) as v from {{ ref('int_lines_classified') }} where line_status not in ('sale', 'return'))
select * from raw_total, classified, fact, excluded
where abs(raw_total.v - classified.v) > 0.01 or abs(fact.v + excluded.v - raw_total.v) > 0.01
