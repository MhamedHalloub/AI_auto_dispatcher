"""Download historical data for the Irish power system.

Sources
  * ENTSO-E Transparency Platform (token from .env)
  * Open-Meteo historical weather archive (free, no key)

Data is saved month by month under data/raw/ireland/<dataset>/<YYYY-MM>.parquet,
so the script can be stopped and re-run: finished months are skipped.

Usage (from the project root):
    python scripts/download_ireland.py                         # 2023-01 .. today
    python scripts/download_ireland.py --start 2024-01 --end 2024-02 --only load
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dispatcher.data import EntsoeData  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "ireland"
TZ = "Europe/Dublin"

# Weather points: population centres (demand) and windy west/north-west (wind output).
WEATHER_SITES = {
    "dublin": (53.35, -6.26),
    "cork": (51.90, -8.47),
    "limerick": (52.66, -8.63),
    "galway": (53.27, -9.05),
    "mayo_coast": (54.10, -9.70),
    "donegal": (54.95, -8.10),
    "kerry": (52.10, -9.80),
    "wexford": (52.35, -6.45),
}
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]


def entsoe_datasets(c):
    """name -> function(start, end) returning a Series/DataFrame."""
    return {
        "load": lambda s, e: c.query_load("IE", start=s, end=e),
        "load_forecast": lambda s, e: c.query_load_forecast("IE", start=s, end=e),
        "generation": lambda s, e: c.query_generation("IE", start=s, end=e),
        "generation_ni": lambda s, e: c.query_generation("NIE", start=s, end=e),
        "wind_solar_forecast": lambda s, e: c.query_wind_and_solar_forecast("IE", start=s, end=e),
        "day_ahead_prices": lambda s, e: c.query_day_ahead_prices("IE_SEM", start=s, end=e),
        # imbalance prices for the SEM are not on ENTSO-E (published by SEMO instead)
        "flow_ie_to_gb": lambda s, e: c.query_crossborder_flows("IE_SEM", "GB", start=s, end=e),
        "flow_gb_to_ie": lambda s, e: c.query_crossborder_flows("GB", "IE_SEM", start=s, end=e),
        "outages": lambda s, e: c.query_unavailability_of_generation_units("IE", start=s, end=e),
        "installed_capacity": lambda s, e: c.query_installed_generation_capacity("IE", start=s, end=e),
    }


def to_frame(obj, name: str) -> pd.DataFrame:
    df = obj.to_frame(name=name) if isinstance(obj, pd.Series) else obj.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" | ".join(map(str, col)).strip(" |") for col in df.columns]
    df.columns = [str(col) for col in df.columns]
    # parquet can't store mixed-type object columns (outages table has these)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str)
    return df


def fetch_with_retry(fn, tries: int = 3):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:
            # "no data" is a definitive answer, don't retry it
            if type(exc).__name__ == "NoMatchingDataError" or attempt == tries:
                raise
            time.sleep(5 * attempt)


def months(start: str, end: str):
    first = pd.Period(start, "M")
    last = pd.Period(end, "M")
    p = first
    while p <= last:
        yield p
        p += 1


def download_entsoe(periods, only, status):
    client = EntsoeData(use_cache=False).client
    today = pd.Timestamp.now(tz=TZ).normalize()
    for name, fn in entsoe_datasets(client).items():
        if only and name not in only:
            continue
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        for p in periods:
            # installed capacity is yearly: one request per year (January only)
            if name == "installed_capacity" and p.month != 1:
                continue
            path = folder / f"{p}.parquet"
            if path.exists():
                continue
            s = pd.Timestamp(p.start_time, tz=TZ)
            e = min(pd.Timestamp((p + (12 if name == "installed_capacity" else 1)).start_time, tz=TZ), today)
            if s >= e:
                continue
            t0 = time.time()
            try:
                df = to_frame(fetch_with_retry(lambda: fn(s, e)), name)
                df.to_parquet(path)
                msg = f"ok {len(df)} rows"
            except Exception as exc:
                msg = f"FAIL {type(exc).__name__}: {str(exc)[:120]}"
            status.setdefault(name, {})[str(p)] = msg
            print(f"[entsoe] {name:20s} {p}  {msg}  ({time.time() - t0:.0f}s)", flush=True)
            save_status(status)


WEATHER_SOURCES = {
    # observed (reanalysis) weather
    "weather": dict(url="https://archive-api.open-meteo.com/v1/archive", suffix="",
                    lag_days=6, first=None),
    # what the forecast issued ~24 h earlier said for each hour: a realistic
    # day-ahead weather forecast. Open-Meteo keeps these from early 2024.
    "weather_forecast": dict(url="https://previous-runs-api.open-meteo.com/v1/forecast",
                             suffix="_previous_day1", lag_days=1, first="2024-01"),
}


def download_weather(periods, status, dataset="weather"):
    src = WEATHER_SOURCES[dataset]
    folder = OUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=src["lag_days"])
    if src["first"]:
        periods = [p for p in periods if p >= pd.Period(src["first"], "M")]
    for p in periods:
        path = folder / f"{p}.parquet"
        if path.exists():
            continue
        s = p.start_time.normalize()
        e = min(p.end_time.normalize(), cutoff)
        if s > e:
            continue
        frames = []
        try:
            for site, (lat, lon) in WEATHER_SITES.items():
                r = fetch_with_retry(lambda: requests.get(
                    src["url"],
                    params={
                        "latitude": lat, "longitude": lon,
                        "start_date": s.strftime("%Y-%m-%d"), "end_date": e.strftime("%Y-%m-%d"),
                        "hourly": ",".join(v + src["suffix"] for v in WEATHER_VARS),
                        "timezone": "UTC",
                    },
                    timeout=60,
                ))
                r.raise_for_status()
                h = r.json()["hourly"]
                df = pd.DataFrame(h).set_index("time")
                df.index = pd.to_datetime(df.index, utc=True)
                # same column names as observed weather, so the builder can reuse code
                df.columns = [f"{site}__{col.removesuffix(src['suffix'])}" for col in df.columns]
                frames.append(df)
                time.sleep(0.5)  # be polite to the free API
            pd.concat(frames, axis=1).to_parquet(path)
            msg = "ok"
        except Exception as exc:
            msg = f"FAIL {type(exc).__name__}: {str(exc)[:120]}"
        status.setdefault(dataset, {})[str(p)] = msg
        print(f"[{dataset}] {p}  {msg}", flush=True)
        save_status(status)


def save_status(status):
    (OUT / "_download_status.json").write_text(json.dumps(status, indent=1, sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01")
    ap.add_argument("--end", default=pd.Timestamp.now().strftime("%Y-%m"))
    ap.add_argument("--only", nargs="*", help="dataset names to download (default: all)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "_download_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    periods = list(months(args.start, args.end))
    print(f"Downloading {len(periods)} months: {periods[0]} .. {periods[-1]}", flush=True)

    entsoe_only = [o for o in (args.only or []) if o not in WEATHER_SOURCES]
    if not args.only or entsoe_only:
        download_entsoe(periods, entsoe_only, status)
    for dataset in WEATHER_SOURCES:
        if not args.only or dataset in args.only:
            download_weather(periods, status, dataset)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
