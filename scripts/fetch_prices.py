"""Monthly metal prices from the World Bank Commodity Price Data ('Pink Sheet'). No login.

UNTESTED from the development sandbox (host not reachable there). The World Bank changes the
download link regularly, so pass the current .xlsx URL from the commodity markets page, or a
local file path. Then check the column name for your metal.

Usage: python scripts/fetch_prices.py --source <url-or-path-to-xlsx> --column Copper --name copper
"""
import argparse, io
from pathlib import Path
import pandas as pd
import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--column", default="Copper")
    ap.add_argument("--name", default="copper")
    ap.add_argument("--sheet", default="Monthly Prices")
    a = ap.parse_args()
    if a.source.startswith("http"):
        r = requests.get(a.source, timeout=120); r.raise_for_status()
        raw = io.BytesIO(r.content)
    else:
        raw = a.source
    # The sheet has several header rows; find the row whose first cells name the commodities.
    probe = pd.read_excel(raw, sheet_name=a.sheet, header=None)
    hdr = next(i for i in range(15) if probe.iloc[i].astype(str).str.contains(a.column, case=False).any())
    df = pd.read_excel(raw, sheet_name=a.sheet, header=hdr)
    col = next(c for c in df.columns if a.column.lower() in str(c).lower())
    out = pd.DataFrame({"period": df.iloc[:, 0].astype(str), "price": pd.to_numeric(df[col], errors="coerce")}).dropna()
    out = out[out.period.str.match(r"^\d{4}M\d{2}$")]
    path = Path(__file__).resolve().parents[1] / "data" / f"price_{a.name}.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} months)")


if __name__ == "__main__":
    main()
