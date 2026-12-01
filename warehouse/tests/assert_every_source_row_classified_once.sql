-- Conservation: every raw row lands in exactly one line_status, none lost or duplicated.
select 'raw' as side, count(*) as n from {{ source('raw', 'transactions') }}
having count(*) <> (select count(*) from {{ ref('int_lines_classified') }})
