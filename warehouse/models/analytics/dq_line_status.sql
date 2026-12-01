-- Data-quality ledger: how many source rows each rule took, and the value they carried.
select
    line_status,
    count(*)                                         as n_rows,
    count(*) filter (where customer_id is null)      as n_rows_no_customer,
    round(sum(line_value), 2)                        as value
from {{ ref('int_lines_classified') }}
group by line_status
