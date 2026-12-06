"""Plan one day ahead with live data, the way an operator would each morning.

For target day D (normally tomorrow) it:
  1. downloads the latest Irish demand (ENTSO-E) - the forecaster needs the
     last ~17 days, up to 48 h before each target hour
  2. downloads EirGrid's day-ahead wind forecast and demand forecast for D
     (ENTSO-E); if the wind forecast isn't published yet, it estimates wind from
     the weather forecast with a power curve learnt from history
  3. downloads the weather forecast for D from Open-Meteo (8 sites)
  4. forecasts demand with the production model (models/load_forecaster.txt)
  5. plans the dispatch (LP), sets an alert level for each hour and runs the
     1,000-future shortage simulation

Nothing here reads data from after the moment it is run.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import EntsoeData
from .data.build_dataset import MAX_FILL_HOURS, aggregate_weather, calendar
from .dispatch.adequacy import RiskModel, assess, wind_ratio_history
from .dispatch.fleet import IRELAND_2026
from .dispatch.optimizer import solve
from .forecast.load_forecaster import FEATURES, MODEL_PATH, load_data, load_model, make_features, predict

TZ = "Europe/Dublin"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "live"
HISTORY_DAYS = 18  # load history needed by the features (lags up to 336 h + base level)
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_speed_100m",
                "shortwave_radiation", "cloud_cover", "precipitation"]
LEVELS = ["GREEN", "WATCH", "AMBER", "RED"]
# same 8 sites as the historical download (scripts/download_ireland.py)
WEATHER_SITES = {
    "dublin": (53.35, -6.26), "cork": (51.90, -8.47), "limerick": (52.66, -8.63),
    "galway": (53.27, -9.05), "mayo_coast": (54.10, -9.70), "donegal": (54.95, -8.10),
    "kerry": (52.10, -9.80), "wexford": (52.35, -6.45),
}


@dataclass
class Plan:
    day: pd.Timestamp
    hourly: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    @property
    def alert(self) -> str:
        return max(self.hourly["alert"], key=LEVELS.index)


def day_index(day: pd.Timestamp) -> pd.DatetimeIndex:
    start = pd.Timestamp(day.date(), tz=TZ)
    return pd.date_range(start.tz_convert("UTC"), (start + pd.Timedelta(days=1)).tz_convert("UTC"),
                         freq="1h", inclusive="left")


def _hourly(obj, col=None) -> pd.Series:
    df = obj.to_frame() if isinstance(obj, pd.Series) else obj
    s = df[col] if col else df.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index, utc=True)
    return s.resample("1h").mean()


def fetch_entsoe(day: pd.Timestamp, notes: list[str]) -> dict[str, pd.Series]:
    c = EntsoeData(use_cache=False).client
    start = pd.Timestamp(day.date(), tz=TZ)
    hist_start = start - pd.Timedelta(days=HISTORY_DAYS)
    end = start + pd.Timedelta(days=1)
    now = pd.Timestamp.now(tz=TZ)
    out = {"load": _hourly(c.query_load("IE", start=hist_start, end=min(end, now)), "Actual Load")}
    for key, fn, col in (
        ("wind_fc", lambda: c.query_wind_and_solar_forecast("IE", start=start, end=end), "Wind Onshore"),
        ("eirgrid_load_fc", lambda: c.query_load_forecast("IE", start=start, end=end), "Forecasted Load"),
    ):
        try:
            out[key] = _hourly(fn(), col)
        except Exception as exc:  # usually NoMatchingDataError: not published yet
            notes.append(f"ENTSO-E {key} for {day:%Y-%m-%d} not available ({type(exc).__name__})")
            out[key] = pd.Series(dtype=float)
    return out


def fetch_weather(day: pd.Timestamp) -> pd.DataFrame:
    """Open-Meteo forecast for the 4 days before D (needed for 72 h temperature
    means) and for D itself."""
    frames = []
    for site, (lat, lon) in WEATHER_SITES.items():
        for attempt in range(3):
            try:
                r = requests.get("https://api.open-meteo.com/v1/forecast", params={
                    "latitude": lat, "longitude": lon,
                    "start_date": (day - pd.Timedelta(days=4)).strftime("%Y-%m-%d"),
                    "end_date": (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    "hourly": ",".join(WEATHER_VARS), "timezone": "UTC",
                }, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
        h = pd.DataFrame(r.json()["hourly"]).set_index("time")
        h.index = pd.to_datetime(h.index, utc=True)
        h.columns = [f"{site}__{v}" for v in h.columns]
        frames.append(h)
        time.sleep(0.3)
    return aggregate_weather(pd.concat(frames, axis=1).apply(pd.to_numeric, errors="coerce"))


def wind_from_weather(wind100_ms: pd.Series, history: pd.DataFrame) -> pd.Series:
    """Fallback wind forecast: median EirGrid wind forecast for each 0.5 m/s bin
    of forecast 100 m wind speed, over the last 12 months (the fleet grows)."""
    h = history[["fc_wind100_ms", "wind_forecast_tso_mw"]].dropna()
    h = h[h.index >= h.index[-1] - pd.Timedelta(days=365)]
    bins = (h["fc_wind100_ms"] * 2).round() / 2
    curve = h["wind_forecast_tso_mw"].groupby(bins).median()
    curve = curve.rolling(3, center=True, min_periods=1).median()
    x = wind100_ms.clip(curve.index.min(), curve.index.max())
    return pd.Series(np.interp(x, curve.index, curve.to_numpy()), index=wind100_ms.index)


def forecast_load(day: pd.Timestamp, load: pd.Series, weather: pd.DataFrame, notes: list[str]) -> pd.Series:
    idx = day_index(day)
    start = idx[0] - pd.Timedelta(days=HISTORY_DAYS)
    full = pd.date_range(start, idx[-1], freq="1h")
    f = pd.DataFrame(index=full)
    # fill short gaps the same way the training data was built (<= 6 h, inside only)
    before = full < idx[0]
    gaps = int(load.reindex(full)[before].isna().sum())
    f["load_mw"] = load.reindex(full).interpolate(method="time", limit=MAX_FILL_HOURS, limit_area="inside")
    f.loc[f.index >= idx[0], "load_mw"] = np.nan  # never let D's own load in
    filled = gaps - int(f.loc[before, "load_mw"].isna().sum())
    if filled > 0:
        notes.append(f"Filled {filled} missing hours of recent ENTSO-E demand by interpolation")
    f = f.join(weather.reindex(full)).join(calendar(full))
    feats = make_features(f, "observed").loc[idx]

    newest = load.dropna().index.max()
    needed = idx[-1] - pd.Timedelta(hours=48)
    if newest < needed:
        notes.append(f"Newest demand data is {newest.tz_convert(TZ):%d %b %H:%M}; the forecast for "
                     f"late hours is missing recent history (needs up to {needed.tz_convert(TZ):%d %b %H:%M})")
    missing = feats[FEATURES].isna().any(axis=1)
    if missing.all():
        raise RuntimeError("Not enough recent demand data from ENTSO-E to forecast this day.")
    if missing.any():
        notes.append(f"{missing.sum()} hours lacked some inputs (LightGBM fills them as missing)")
    return predict(load_model(MODEL_PATH), feats)


def to_day(day: str | pd.Timestamp | None) -> pd.Timestamp:
    if day is None:
        return (pd.Timestamp.now(tz=TZ) + pd.Timedelta(days=1)).normalize()
    return pd.Timestamp(pd.Timestamp(day).date(), tz=TZ)


@dataclass
class Inputs:
    """Everything known the day before: the forecasts the plan is built on."""
    day: pd.Timestamp
    inputs: pd.DataFrame  # demand_forecast_mw, eirgrid_demand_forecast_mw, wind_forecast_mw, temp_c
    wind_source: str
    notes: list[str]


def fetch_inputs(day: str | pd.Timestamp | None = None, history: pd.DataFrame | None = None) -> Inputs:
    """Download live data and forecast demand and wind for one day (slow part)."""
    day = to_day(day)
    notes: list[str] = []
    idx = day_index(day)
    history = load_data() if history is None else history

    ent = fetch_entsoe(day, notes)
    weather = fetch_weather(day)
    load_fc = forecast_load(day, ent["load"], weather, notes)

    wind_fc = ent["wind_fc"].reindex(idx)
    if wind_fc.isna().any():
        est = wind_from_weather(weather["wind100_ms"].reindex(idx), history)
        n = int(wind_fc.isna().sum())
        wind_fc = wind_fc.fillna(est)
        notes.append(f"Wind: EirGrid forecast missing for {n} h, estimated from the weather forecast instead")
    n_missing = int(ent["wind_fc"].reindex(idx).isna().sum())
    wind_source = ("EirGrid day-ahead" if n_missing == 0 else
                   "estimated from weather" if n_missing == len(idx) else "partly estimated")

    df = pd.DataFrame(index=idx)
    df["hour"] = idx.tz_convert(TZ).hour
    df["demand_forecast_mw"] = load_fc
    df["eirgrid_demand_forecast_mw"] = ent["eirgrid_load_fc"].reindex(idx)
    df["wind_forecast_mw"] = wind_fc
    df["temp_c"] = weather["temp_c"].reindex(idx)
    return Inputs(day=day, inputs=df, wind_source=wind_source, notes=notes)


def compute(inp: Inputs, system=IRELAND_2026, demand_factor: float = 1.0, wind_factor: float = 1.0,
            n_futures: int = 1000, wind_ratios: np.ndarray | None = None, seed: int = 0) -> Plan:
    """Dispatch, alerts and shortage simulation for given inputs (fast part:
    a few seconds). demand_factor / wind_factor scale the forecasts for what-if
    studies; `system` can have units or interconnectors removed."""
    if wind_ratios is None:
        wind_ratios = wind_ratio_history(load_data(), "2100-01-01")
    out = inp.inputs.copy()
    out["demand_forecast_mw"] *= demand_factor
    out["wind_forecast_mw"] *= wind_factor
    load_fc, wind_fc = out["demand_forecast_mw"], out["wind_forecast_mw"]
    dispatch = solve(system, load_fc, wind_fc)
    alerts = assess(system, load_fc, wind_fc)
    risk = RiskModel(system, wind_ratios, n=n_futures, seed=seed).day(load_fc, wind_fc)
    out = out.join(dispatch.drop(columns=[c for c in dispatch.columns if c in out.columns], errors="ignore"))
    out = out.join(alerts).join(risk)
    out.attrs["wind_source"] = inp.wind_source
    return Plan(day=inp.day, hourly=out, notes=list(inp.notes))


def plan_day(day: str | pd.Timestamp | None = None, n_futures: int = 1000) -> Plan:
    history = load_data()
    inp = fetch_inputs(day, history)
    return compute(inp, n_futures=n_futures, wind_ratios=wind_ratio_history(history, "2100-01-01"))


def save(plan: Plan) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"plan_{plan.day:%Y-%m-%d}.parquet"
    plan.hourly.to_parquet(path)
    plan.hourly.round(3).to_csv(path.with_suffix(".csv"))
    meta = {"day": f"{plan.day:%Y-%m-%d}", "wind_source": plan.hourly.attrs.get("wind_source", ""),
            "notes": plan.notes, "created": pd.Timestamp.now(tz=TZ).isoformat(timespec="minutes")}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


INPUT_COLS = ["hour", "demand_forecast_mw", "eirgrid_demand_forecast_mw", "wind_forecast_mw", "temp_c"]


def saved_plans() -> list[str]:
    """Dates (YYYY-MM-DD) with a saved plan, newest first."""
    return sorted((p.stem.removeprefix("plan_") for p in OUT.glob("plan_*.parquet")), reverse=True)


def load_saved(date: str) -> tuple[Plan, Inputs, dict]:
    path = OUT / f"plan_{date}.parquet"
    hourly = pd.read_parquet(path)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    hourly.attrs["wind_source"] = meta.get("wind_source", "")
    day = to_day(date)
    inp = Inputs(day=day, inputs=hourly[INPUT_COLS].copy(), wind_source=meta.get("wind_source", ""),
                 notes=meta.get("notes", []))
    return Plan(day=day, hourly=hourly, notes=inp.notes), inp, meta
