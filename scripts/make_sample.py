"""Build the small committed sample CI runs on. It is a SAMPLE of the real data, not synthetic:
every row is an unmodified row of UCI Online Retail II (CC BY 4.0, Chen 2012).

Contents: every row (both sheets) of 500 customers drawn at random with a fixed seed, plus three
customers whose rows exercise the cleaning rules (the two largest reversed orders and a keyed price
error), plus every row of 300 random guest invoices. Whole customers and whole invoices are kept,
so the sheet overlap, reversals and returns stay intact.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra.paths import RAW_PARQUET, SAMPLE_PARQUET  # noqa: E402

SEED_CUSTOMERS = (16446, 12346, 15098)


def main() -> None:
    con = duckdb.connect()
    con.execute("select setseed(0.42)")
    con.execute(f"create table r as select * from read_parquet('{RAW_PARQUET.as_posix()}')")
    con.execute("""create table pick_c as
        select CustomerID from (select distinct CustomerID from r where CustomerID is not null order by CustomerID)
        order by hash(CustomerID * 7919) limit 500""")
    con.execute(f"insert into pick_c select * from (values {', '.join(f'({c})' for c in SEED_CUSTOMERS)}) "
                "t(CustomerID) where CustomerID not in (select CustomerID from pick_c)")
    con.execute("""create table pick_i as
        select Invoice from (select distinct Invoice from r where CustomerID is null order by Invoice)
        order by hash(Invoice || 'guest') limit 300""")
    con.execute("""create table s as
        select * from r where CustomerID in (select CustomerID from pick_c)
        union all
        select * from r where CustomerID is null and Invoice in (select Invoice from pick_i)
        order by source_sheet, source_row""")
    SAMPLE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"copy s to '{SAMPLE_PARQUET.as_posix()}' (format parquet, compression zstd)")
    n, nc, ni = con.execute("select count(*), count(distinct CustomerID), count(distinct Invoice) from s").fetchone()
    print(f"sample: {n:,} rows, {nc} customers, {ni:,} invoices -> {SAMPLE_PARQUET}")


if __name__ == "__main__":
    main()
