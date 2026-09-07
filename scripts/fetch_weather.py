"""Daily precipitation from Open-Meteo's historical archive. No API key; free for non-commercial use.

UNTESTED from the development sandbox (host not reachable there). Run it once locally and check
data/rain_<name>.csv. Data licence CC BY 4.0: keep the attribution 'Weather data by Open-Meteo.com'.

Usage: python scripts/fetch_weather.py --lat -23.5 --lon -46.6 --start 2000-01-01 --end 2024-12-31 --name site
"""
import argparse
from pathlib import Path
import requests
import pandas as pd

URL = "https://archive-api.open-meteo.com/v1/archive"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--name", default="site")
    a = ap.parse_args()
    r = requests.get(URL, params=dict(latitude=a.lat, longitude=a.lon, start_date=a.start, end_date=a.end,
                                      daily="precipitation_sum", timezone="UTC"), timeout=120)
    r.raise_for_status()
    d = r.json()["daily"]
    df = pd.DataFrame({"date": d["time"], "rain_mm": d["precipitation_sum"]}).fillna(0.0)
    out = Path(__file__).resolve().parents[1] / "data" / f"rain_{a.name}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} days)")


if __name__ == "__main__":
    main()
