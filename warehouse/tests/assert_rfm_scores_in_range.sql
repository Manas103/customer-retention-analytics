select * from {{ ref('customer_rfm') }}
where r_score not between 1 and 5 or f_score not between 1 and 5 or m_score not between 1 and 5
   or recency_days < 0 or frequency < 1
