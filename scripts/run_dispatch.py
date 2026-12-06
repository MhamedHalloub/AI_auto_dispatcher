"""Run the day-ahead dispatcher and shortage early warning over the test year.

Each day uses only what an operator would know the day before:
  * our demand forecast (reports/load_forecast_test.parquet)
  * EirGrid's day-ahead wind forecast

Usage (from the project root):
    python scripts/train_load_forecaster.py   # first, if not done
    python scripts/run_dispatch.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dispatcher.dispatch.adequacy import RiskModel, assess, wind_ratio_history  # noqa: E402
from dispatcher.dispatch.fleet import IRELAND_2026 as SYSTEM, LOLE_STANDARD_HOURS  # noqa: E402
from dispatcher.dispatch.optimizer import solve_by_day  # noqa: E402

REPORTS = ROOT / "reports"
TEST_START = "2025-12-01"
SPIKE_EUR = 300  # day-ahead price above this = market signalling scarcity


def main():
    data = pd.read_parquet(ROOT / "data" / "processed" / "ireland_hourly.parquet")
    fc = pd.read_parquet(REPORTS / "load_forecast_test.parquet")
    test = data.loc[fc.index]
    load_fc = fc["forecast_mw"]
    wind_fc = test["wind_forecast_tso_mw"].fillna(test["gen_wind_mw"])  # 4 % gaps

    t0 = time.time()
    plan = solve_by_day(SYSTEM, load_fc, wind_fc)
    print(f"Day-ahead dispatch: {plan.index.normalize().nunique()} days solved in {time.time() - t0:.0f}s")

    alerts = assess(SYSTEM, load_fc, wind_fc)
    risk_model = RiskModel(SYSTEM, wind_ratio_history(data, TEST_START), n=1000)
    days = load_fc.index.tz_convert("Europe/Dublin").normalize()
    risk = pd.concat([risk_model.day(load_fc[days == d], wind_fc[days == d]) for d in days.unique()])

    out = plan.join(alerts).join(risk)
    out["actual_load_mw"] = test["load_mw"]
    out["actual_price"] = test["price_eur_mwh"]
    out["actual_wind_mw"] = test["gen_wind_mw"]
    out.to_parquet(REPORTS / "dispatch_test_year.parquet")

    # ---------------------------------------------------------------- summary
    techs = [*SYSTEM.thermal, "hydro", "wind", "imports",
             "pumped_hydro_net", "battery_net", "demand_response", "unserved"]
    energy = out[techs].sum() / 1e3  # GWh
    print("\nPlanned energy mix over the test year (GWh):")
    print((energy.round(0)).to_string())
    print(f"Wind curtailed: {out['wind_curtailed'].sum() / 1e3:,.0f} GWh "
          f"({out['wind_curtailed'].sum() / (out['wind'].sum() + out['wind_curtailed'].sum()):.1%})")
    print(f"Fuel + import cost: EUR {out['fuel_cost_eur'].sum() / 1e6:,.0f} m")
    print(f"Hours with reserve shortfall in plan: {(out['reserve_shortfall'] > 1).sum()}, "
          f"with demand response: {(out['demand_response'] > 1).sum()}, unserved: {(out['unserved'] > 1).sum()}")

    print("\nDeterministic alerts (hours):", out["alert"].value_counts().to_dict(),
          "| low-wind case:", out["alert_low_wind"].value_counts().to_dict())
    print("Probabilistic (Monte Carlo, 1000 futures/day), expected hours over the year:")
    print(f"  emergency units (TEG) needed : {out['p_teg_needed'].sum():7.1f} h")
    print(f"  AMBER system alert           : {out['p_amber'].sum():7.1f} h")
    print(f"  loss of load (LOLE)          : {out['p_loss_of_load'].sum():7.2f} h   "
          f"(Irish standard: {LOLE_STANDARD_HOURS:.0f} h/year)")
    print(f"  LOLE, market plant only      : {out['p_loss_of_load_market'].sum():7.2f} h   "
          "(no TEG / Moneypoint / demand response: closer to EirGrid's adequacy studies)")
    print(f"  expected energy unserved     : {out['expected_unserved_mw'].sum():7.0f} MWh")

    # --------------------------------------------------------- validation
    p = out[["marginal_price", "actual_price"]].dropna()
    print(f"\nModel marginal price vs actual day-ahead price: correlation {p.corr().iloc[0, 1]:.2f}")
    spike = out["actual_price"] > SPIKE_EUR
    print(f"Price spikes > EUR {SPIKE_EUR}: {spike.sum()} hours")
    for col in ("p_teg_needed", "margin_p05_mw"):
        print(f"  mean {col:18s} spike hours {out.loc[spike, col].mean():8.3f}   other hours {out.loc[~spike, col].mean():8.3f}")
    # ranking quality: how often a spike hour gets a higher risk than a normal hour
    a, b = out.loc[spike, "margin_p05_mw"].to_numpy(), out.loc[~spike, "margin_p05_mw"].to_numpy()
    rng = np.random.default_rng(0)
    auc = (rng.choice(a, 200_000) < rng.choice(b, 200_000)).mean()
    print(f"  AUC (risk ranks spike hours above normal hours): {auc:.2f}  (0.5 = random, 1 = perfect)")

    daily = out.groupby(out.index.tz_convert("Europe/Dublin").date).agg(
        peak_load=("load_mw", "max"), min_wind=("wind", "min"),
        p_teg_needed=("p_teg_needed", "max"), p_amber=("p_amber", "max"),
        p_loss_of_load=("p_loss_of_load", "max"),
        margin_p05=("margin_p05_mw", "min"), max_price=("actual_price", "max"))
    daily.to_csv(REPORTS / "dispatch_daily_risk.csv")
    print("\nTen riskiest days (day-ahead warning):")
    print(daily.sort_values("margin_p05").head(10).round(3).to_string())


if __name__ == "__main__":
    main()
