"""Turn the raw monthly downloads into one clean hourly table for Ireland.

Output: data/processed/ireland_hourly.parquet, indexed by UTC hour.

Column groups
  load_mw, load_forecast_tso_mw          demand (Republic of Ireland)
  gen_<fuel>_mw, gen_total_mw            generation by fuel (pumped storage is net)
  gen_ni_total_mw, gen_ni_wind_mw        Northern Ireland generation
  wind_forecast_tso_mw                   EirGrid day-ahead wind forecast
  price_eur_mwh                          day-ahead price (all-island market)
  net_import_gb_mw                       imports from GB minus exports (+ = importing)
  temp_c, wind100_ms, ...                weather, aggregated over 8 sites
  hour, dow, month, is_holiday, ...      calendar (Irish local time)
  <col>_filled                           True where a short gap was interpolated

Run:  python -m dispatcher.data.build_dataset
"""

from __future__ import annotations

from pathlib import Path

import holidays
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "ireland"
OUT = ROOT / "data" / "processed" / "ireland_hourly.parquet"
LOCAL_TZ = "Europe/Dublin"
MAX_FILL_HOURS = 6  # interpolate gaps up to this long; longer gaps stay NaN

# Rough population shares, used to weight temperature (demand follows people).
POP_WEIGHTS = {
    "dublin": 0.40, "cork": 0.15, "limerick": 0.08, "galway": 0.08,
    "wexford": 0.08, "kerry": 0.07, "donegal": 0.07, "mayo_coast": 0.07,
}
# West / north-west coast and south-west: where most wind farms are.
WIND_SITES = ["mayo_coast", "donegal", "kerry", "galway", "limerick", "cork"]

FUEL_NAMES = {
    "Fossil Gas": "gas",
    "Fossil Hard coal": "coal",
    "Fossil Oil": "oil",
    "Fossil Peat": "peat",
    "Hydro Pumped Storage": "pumped_storage",
    "Hydro Run-of-river and pondage": "hydro",
    "Solar": "solar",
    "Wind Onshore": "wind",
    "Other": "other",
}


def read_raw(name: str) -> pd.DataFrame:
    files = sorted((RAW / name).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files])
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated()].sort_index()
    # months that are entirely empty (e.g. before forecasts were archived) come
    # back as object columns of None; make everything numeric
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.resample("1h").mean()


def generation_ie() -> pd.DataFrame:
    raw = read_raw("generation")
    out = pd.DataFrame(index=raw.index)
    for long, short in FUEL_NAMES.items():
        produced = raw.get(f"{long} | Actual Aggregated")
        if produced is None:
            continue
        if short == "pumped_storage":
            # net: generating minus pumping
            pumped = raw.get(f"{long} | Actual Consumption", 0)
            out[f"gen_{short}_mw"] = produced - pumped
        else:
            out[f"gen_{short}_mw"] = produced
    # ENTSO-E reports Irish solar as always 0 (it is embedded and shows up as
    # lower load instead), so drop fuels that never produce anything.
    out = out.loc[:, out.fillna(0).ne(0).any()]
    # min_count keeps hours with no data at all as NaN instead of 0
    out["gen_total_mw"] = out.sum(axis=1, min_count=1)
    return out


def generation_ni() -> pd.DataFrame:
    raw = read_raw("generation_ni")
    agg = raw[[c for c in raw.columns if c.endswith("Actual Aggregated")]]
    return pd.DataFrame({
        "gen_ni_total_mw": agg.sum(axis=1, min_count=1),
        "gen_ni_wind_mw": raw.get("Wind Onshore | Actual Aggregated"),
    })


def weather(dataset: str = "weather", prefix: str = "") -> pd.DataFrame:
    raw = read_raw(dataset)
    if raw.empty:
        return pd.DataFrame()
    return aggregate_weather(raw).add_prefix(prefix)


def aggregate_weather(raw: pd.DataFrame) -> pd.DataFrame:
    """Per-site columns '<site>__<variable>' -> national weather features."""

    def col(site, var):
        return raw[f"{site}__{var}"]

    def weighted(var):
        return sum(col(s, var) * w for s, w in POP_WEIGHTS.items())

    def mean_over(sites, var):
        return pd.concat([col(s, var) for s in sites], axis=1).mean(axis=1)

    sites = list(POP_WEIGHTS)
    return pd.DataFrame({
        "temp_c": weighted("temperature_2m"),
        "temp_dublin_c": col("dublin", "temperature_2m"),
        "humidity_pct": weighted("relative_humidity_2m"),
        "wind100_ms": mean_over(WIND_SITES, "wind_speed_100m") / 3.6,  # km/h -> m/s
        "wind10_ms": mean_over(sites, "wind_speed_10m") / 3.6,
        "solar_wm2": mean_over(sites, "shortwave_radiation"),
        "cloud_pct": mean_over(sites, "cloud_cover"),
        "precip_mm": mean_over(sites, "precipitation"),
    })


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(LOCAL_TZ)
    ie_holidays = holidays.Ireland(years=range(local.year.min(), local.year.max() + 1))
    dates = local.date
    return pd.DataFrame({
        "hour": local.hour,
        "dow": local.day_of_week,
        "month": local.month,
        "dayofyear": local.day_of_year,
        "is_weekend": local.day_of_week >= 5,
        "is_holiday": [d in ie_holidays for d in dates],
    }, index=index)


def fill_short_gaps(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for c in columns:
        before = df[c].isna()
        df[c] = df[c].interpolate(method="time", limit=MAX_FILL_HOURS, limit_area="inside")
        df[f"{c}_filled"] = before & df[c].notna()
    return df


def build(start="2023-01-01", end="2026-12-01") -> pd.DataFrame:
    index = pd.date_range(
        pd.Timestamp(start, tz=LOCAL_TZ).tz_convert("UTC"),
        pd.Timestamp(end, tz=LOCAL_TZ).tz_convert("UTC"),
        freq="1h", inclusive="left",
    )
    flows_in = read_raw("flow_gb_to_ie")["flow_gb_to_ie"]
    flows_out = read_raw("flow_ie_to_gb")["flow_ie_to_gb"]

    parts = [
        read_raw("load").rename(columns={"Actual Load": "load_mw"}),
        read_raw("load_forecast").rename(columns={"Forecasted Load": "load_forecast_tso_mw"}),
        generation_ie(),
        generation_ni(),
        read_raw("wind_solar_forecast").rename(columns={"Wind Onshore": "wind_forecast_tso_mw"}),
        read_raw("day_ahead_prices").rename(columns={"day_ahead_prices": "price_eur_mwh"}),
        (flows_in - flows_out).rename("net_import_gb_mw").to_frame(),
        weather(),
        # day-ahead weather forecasts (from 2024): fc_temp_c, fc_wind100_ms, ...
        weather("weather_forecast", prefix="fc_"),
    ]
    df = pd.concat([p.reindex(index) for p in parts], axis=1)

    core = ["load_mw", "load_forecast_tso_mw", "gen_total_mw", "gen_wind_mw",
            "gen_gas_mw", "wind_forecast_tso_mw", "price_eur_mwh", "net_import_gb_mw"]
    df = fill_short_gaps(df, core)
    df = pd.concat([df, calendar(index)], axis=1)
    df.index.name = "time_utc"
    return df


def main():
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    print(f"Saved {OUT.relative_to(ROOT)}: {df.shape[0]:,} hours x {df.shape[1]} columns")
    print(f"Range: {df.index[0]:%Y-%m-%d %H:%M} .. {df.index[-1]:%Y-%m-%d %H:%M} UTC\n")
    value_cols = [c for c in df.columns if not c.endswith("_filled")
                  and c not in ("hour", "dow", "month", "dayofyear", "is_weekend", "is_holiday")]
    summary = pd.DataFrame({
        "missing_%": df[value_cols].isna().mean() * 100,
        "mean": df[value_cols].mean(),
        "min": df[value_cols].min(),
        "max": df[value_cols].max(),
    }).round(1)
    filled = {c[:-7]: int(df[c].sum()) for c in df.columns if c.endswith("_filled")}
    summary["filled_h"] = pd.Series(filled)
    print(summary.astype(object).fillna("").to_string())


if __name__ == "__main__":
    main()
