-- By definition every customer is active in their cohort month.
select * from {{ ref('cohort_retention') }}
where months_since_first = 0 and abs(retention_rate - 1.0) > 1e-12
