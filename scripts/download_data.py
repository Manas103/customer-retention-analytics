"""Download UCI Online Retail II, check its SHA-256, and convert both sheets to one Parquet file.

Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D  (CC BY 4.0)

The archive holds one workbook with two sheets, "Year 2009-2010" and "Year 2010-2011". Every cell is
kept as published; the only additions are `source_sheet` and `source_row` so that any later cleaning
step can point back at the exact spreadsheet row.

    python scripts/download_data.py            # writes data/raw/online_retail_ii.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(xlsx: Path, out: Path) -> pd.DataFrame:
    frames = []
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype={"Invoice": str, "StockCode": str, "Description": str},
                           engine="openpyxl")
    for name, df in sheets.items():
        df = df.rename(columns={"Customer ID": "CustomerID"})
        df["source_sheet"] = name
        df["source_row"] = range(2, len(df) + 2)  # spreadsheet row number (row 1 is the header)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Quantity"] = df["Quantity"].astype("int64")
    df["Price"] = df["Price"].astype("float64")
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args()
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    zpath, xlsx, out = d / "online_retail_ii.zip", d / "online_retail_II.xlsx", d / "online_retail_ii.parquet"
    if not zpath.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, zpath)
    got = sha256(zpath)
    if got != SHA256:
        print(f"SHA-256 mismatch: expected {SHA256}, got {got}", file=sys.stderr)
        return 1
    print(f"sha256 ok: {got}")
    if not xlsx.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extract("online_retail_II.xlsx", d)
    print("reading both sheets (takes a few minutes)")
    df = convert(xlsx, out)
    for sheet, n in df.groupby("source_sheet").size().items():
        print(f"sheet {sheet!r}: {n:,} rows")
    print(f"total: {len(df):,} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
