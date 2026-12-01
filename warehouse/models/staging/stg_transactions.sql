-- One row per spreadsheet row, typed and renamed, with the flags every later rule needs.
-- Nothing is dropped here: line_status in int_lines_classified decides what each row is.
with src as (
    select * from {{ source('raw', 'transactions') }}
),

typed as (
    select
        source_sheet || ':' || cast(source_row as varchar)        as line_id,
        source_sheet,
        source_row,
        trim(Invoice)                                             as invoice,
        trim(StockCode)                                           as stock_code,
        nullif(trim(Description), '')                             as description,
        Quantity                                                  as quantity,
        -- prices carry at most 3 decimals; DECIMAL keeps every sum exact, so parallel aggregation
        -- cannot change a total in the last bit between runs (it did with DOUBLE, and LightGBM noticed)
        cast(Price as decimal(18, 3))                             as unit_price,
        InvoiceDate                                               as invoice_ts,
        cast(InvoiceDate as date)                                 as invoice_date,
        CustomerID                                                as customer_id,
        trim(Country)                                             as country,
        starts_with(trim(Invoice), 'C')                           as is_cancellation,
        starts_with(trim(Invoice), 'A')                           as is_bad_debt_adjustment
    from src
)

select
    t.*,
    -- The two sheets overlap: "Year 2009-2010" runs to 2010-12-09 and "Year 2010-2011" starts on
    -- 2010-12-01, so the first nine days of Dec 2010 appear twice. The later sheet is kept.
    (t.source_sheet = 'Year 2009-2010' and t.invoice_ts >= timestamp '2010-12-01')   as is_sheet_overlap,
    coalesce(np.category, case when starts_with(lower(t.stock_code), 'gift_') then 'voucher' end) as non_product_category,
    (np.category is null and not starts_with(lower(t.stock_code), 'gift_'))          as is_product
from typed t
left join {{ ref('non_product_codes') }} np on np.stock_code = t.stock_code
