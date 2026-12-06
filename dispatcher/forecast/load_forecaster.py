"""Day-ahead electricity demand forecaster for Ireland.

Setting: every morning (day D-1, before the day-ahead market closes) we forecast
the 24 hourly loads of day D. So for any target hour, the most recent load we are
allowed to use is 48 hours earlier (yesterday's later hours aren't known yet).

Model: LightGBM gradient-boosted trees. Demand in Ireland grows ~5 %/year and
trees can't extrapolate a trend, so the model predicts a *ratio*: load divided by
the average load of the 7 days ending 48 h earlier. The level comes from recent
data, the model learns the shape (hour, weekday, temperature, holidays...).

Weather: two sources are available.
  "observed"  reanalysis weather = a perfect forecast (optimistic, 2023+)
  "forecast"  what the weather forecast issued ~24 h earlier said (realistic,
              archived by Open-Meteo from Feb 2024). Where it is missing, the
              "forecast_fallback" mode uses observed weather instead.
Honest day-ahead results must use forecast weather at test time.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "ireland_hourly.parquet"
MODEL_PATH = ROOT / "models" / "load_forecaster.txt"

TARGET = "load_mw"
MIN_LAG = 48  # hours: newest load available for a day-ahead forecast

FEATURES = [
    # calendar
    "hour", "dow", "month", "dayofyear", "is_weekend", "is_holiday",
    "is_xmas_period", "is_bridge_day",
    # weather (observed; proxy for a perfect weather forecast)
    "temp_c", "temp_24h_mean", "temp_72h_mean", "heating_degrees",
    "humidity_pct", "wind10_ms", "solar_wm2", "cloud_pct", "precip_mm",
    # recent demand, all at least 48 h old, expressed relative to the base level
    "lag48_ratio", "lag72_ratio", "lag168_ratio", "lag336_ratio",
    "base_trend_ratio",
]

PARAMS = dict(
    objective="regression_l1",  # MAE: robust to the odd bad data point
    learning_rate=0.03,
    num_leaves=63,
    min_data_in_leaf=40,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    seed=42,
)


def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA)


WEATHER_COLS = ["temp_c", "humidity_pct", "wind10_ms", "solar_wm2", "cloud_pct", "precip_mm"]


def select_weather(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Put the chosen weather source into the standard weather column names."""
    f = df.copy()
    if source == "observed":
        return f
    for c in WEATHER_COLS:
        fc = f[f"fc_{c}"]
        f[c] = fc.fillna(f[c]) if source == "forecast_fallback" else fc
    return f


def make_features(df: pd.DataFrame, weather: str = "observed") -> pd.DataFrame:
    f = select_weather(df, weather)
    load = f[TARGET]
    # base level: mean load over the 7 days ending MIN_LAG hours ago
    f["base_mw"] = load.shift(MIN_LAG).rolling(168, min_periods=120).mean()
    base_prev_week = f["base_mw"].shift(168)
    f["base_trend_ratio"] = f["base_mw"] / base_prev_week

    for lag in (48, 72, 168, 336):
        f[f"lag{lag}_ratio"] = load.shift(lag) / f["base_mw"]

    f["temp_24h_mean"] = f["temp_c"].rolling(24, min_periods=12).mean()
    f["temp_72h_mean"] = f["temp_c"].rolling(72, min_periods=36).mean()
    f["heating_degrees"] = (15.5 - f["temp_c"]).clip(lower=0)

    local = f.index.tz_convert("Europe/Dublin")
    md = local.month * 100 + local.day
    f["is_xmas_period"] = (md >= 1222) | (md <= 102)
    # a working day sandwiched between a holiday and a weekend
    day_hol = pd.Series(f["is_holiday"].values, index=local.normalize()).groupby(level=0).max()
    prev_hol = day_hol.shift(1, freq="D").reindex(local.normalize()).fillna(False).values
    next_hol = day_hol.shift(-1, freq="D").reindex(local.normalize()).fillna(False).values
    weekday = local.day_of_week
    f["is_bridge_day"] = (~f["is_holiday"]) & (
        ((weekday == 0) & next_hol) | ((weekday == 4) & prev_hol)
    )

    for c in ("is_weekend", "is_holiday", "is_xmas_period", "is_bridge_day"):
        f[c] = f[c].astype(int)
    f["target_ratio"] = load / f["base_mw"]
    return f


def split(f: pd.DataFrame, test_start="2025-12-01", valid_months=2):
    test_start = pd.Timestamp(test_start, tz="Europe/Dublin")
    valid_start = test_start - pd.DateOffset(months=valid_months)
    usable = f.dropna(subset=["target_ratio", "base_mw", "lag336_ratio", "temp_72h_mean"])
    train = usable[usable.index < valid_start]
    valid = usable[(usable.index >= valid_start) & (usable.index < test_start)]
    test = usable[usable.index >= test_start]
    return train, valid, test


def train(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> lgb.Booster:
    dtrain = lgb.Dataset(train_df[FEATURES], train_df["target_ratio"])
    dvalid = lgb.Dataset(valid_df[FEATURES], valid_df["target_ratio"])
    return lgb.train(
        PARAMS, dtrain, num_boost_round=4000, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )


def predict(model: lgb.Booster, f: pd.DataFrame) -> pd.Series:
    ratio = model.predict(f[FEATURES], num_iteration=model.best_iteration)
    return pd.Series(ratio * f["base_mw"].values, index=f.index, name="forecast_mw")


def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    m = actual.notna() & pred.notna()
    a, p = actual[m], pred[m]
    err = p - a
    return {
        "MAE_MW": err.abs().mean(),
        "RMSE_MW": np.sqrt((err**2).mean()),
        "MAPE_%": (err.abs() / a).mean() * 100,
        "bias_MW": err.mean(),
        "hours": int(m.sum()),
    }


def eirgrid_bias_corrected(df: pd.DataFrame) -> pd.Series:
    """EirGrid's published forecast runs consistently high (it appears not to net
    off embedded solar). Remove its typical error for each hour of day, using
    only errors at least 48 h old, i.e. what we'd know when forecasting."""
    err = (df["load_forecast_tso_mw"] - df[TARGET]).shift(MIN_LAG)
    hod = df.index.tz_convert("Europe/Dublin").hour
    bias = err.groupby(hod).transform(lambda s: s.rolling(28, min_periods=10).mean())
    return df["load_forecast_tso_mw"] - bias


def evaluate(f_test: pd.DataFrame, forecast: pd.Series, label="Our model (LightGBM)") -> pd.DataFrame:
    actual = f_test[TARGET]
    local_hour = f_test.index.tz_convert("Europe/Dublin").hour
    peak_hours = (local_hour >= 17) & (local_hour <= 19)
    stress = actual >= actual.quantile(0.95)  # top 5 % demand hours

    rows = {}
    candidates = {
        label: forecast,
        "EirGrid, bias-corrected (fair)": f_test["eirgrid_corrected_mw"],
        "EirGrid, as published": f_test["load_forecast_tso_mw"],
        "Same hour last week (naive)": f_test["lag168_ratio"] * f_test["base_mw"],
    }
    for name, pred in candidates.items():
        rows[(name, "all hours")] = metrics(actual, pred)
        rows[(name, "evening peak 17-19h")] = metrics(actual[peak_hours], pred[peak_hours])
        rows[(name, "top 5% demand hours")] = metrics(actual[stress], pred[stress])
    out = pd.DataFrame(rows).T
    out.index.names = ["forecast", "subset"]
    return out


def fit(train_weather: str, test_weather: str = "forecast", test_start="2025-12-01",
        train_from: str | None = None) -> dict:
    """Train with one weather source, test with another.

    The test set always uses weather *forecasts* by default: that's all a real
    operator has the day before.
    """
    raw = load_data()
    raw["eirgrid_corrected_mw"] = eirgrid_bias_corrected(raw)
    tr, va, _ = split(make_features(raw, train_weather), test_start)
    if train_from:
        tr = tr[tr.index >= pd.Timestamp(train_from, tz="Europe/Dublin")]
    _, _, te = split(make_features(raw, test_weather), test_start)

    model = train(tr, va)
    # refit on train + valid with the tuned number of rounds before testing
    full = pd.concat([tr, va])
    final = lgb.train(PARAMS, lgb.Dataset(full[FEATURES], full["target_ratio"]),
                      num_boost_round=model.best_iteration)
    final.best_iteration = model.best_iteration
    forecast = predict(final, te)
    importance = pd.Series(final.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    return {
        "model": final,
        "train": (tr.index[0], va.index[-1], len(full)),
        "test": (te.index[0], te.index[-1], len(te)),
        "rounds": model.best_iteration,
        "results": evaluate(te, forecast),
        "forecast": forecast,
        "test_frame": te,
        "importance": importance / importance.sum() * 100,
    }


# name -> (train weather, test weather, train from)
SCENARIOS = {
    "A  observed weather train+test (optimistic)": ("observed", "observed", None),
    "B  train observed, test forecast": ("observed", "forecast", None),
    "C  train forecast (observed before 2024), test forecast": ("forecast_fallback", "forecast", None),
    "D  train forecast only (Feb 2024+), test forecast": ("forecast", "forecast", "2024-02-20"),
}
DEPLOYED = "C  train forecast (observed before 2024), test forecast"


def run(test_start="2025-12-01") -> dict:
    """Run all weather scenarios (backtest); save the realistic (DEPLOYED) model
    as the backtest model. The model used for live forecasts comes from
    fit_production()."""
    runs = {name: fit(tr_w, te_w, test_start, train_from=since)
            for name, (tr_w, te_w, since) in SCENARIOS.items()}
    best = runs[DEPLOYED]
    BACKTEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best["model"].save_model(str(BACKTEST_MODEL_PATH))
    best["scenarios"] = {name: r["results"] for name, r in runs.items()}
    return best


BACKTEST_MODEL_PATH = ROOT / "models" / "load_forecaster_backtest.txt"


def fit_production(valid_months: int = 2) -> dict:
    """Train the live model on *all* available history, same recipe as the
    deployed backtest model (scenario C): pick the number of boosting rounds on
    the last `valid_months` months, then refit on everything."""
    raw = load_data()
    f = make_features(raw, "forecast_fallback")
    end = f.index[-1].tz_convert("Europe/Dublin").normalize() + pd.Timedelta(days=1)
    tr, va, _ = split(f, end.strftime("%Y-%m-%d"), valid_months)
    model = train(tr, va)
    full = pd.concat([tr, va])
    final = lgb.train(PARAMS, lgb.Dataset(full[FEATURES], full["target_ratio"]),
                      num_boost_round=model.best_iteration)
    final.best_iteration = model.best_iteration
    valid_mape = metrics(va[TARGET], predict(model, va))["MAPE_%"]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    final.save_model(str(MODEL_PATH))
    return {"model": final, "rounds": model.best_iteration, "hours": len(full),
            "from": full.index[0], "to": full.index[-1], "valid_mape": valid_mape}


def load_model(path: Path = MODEL_PATH) -> lgb.Booster:
    model = lgb.Booster(model_file=str(path))
    model.best_iteration = model.current_iteration()
    return model
