"""Day-ahead plan for tomorrow (or any date) from live data.

Downloads the latest demand, EirGrid's wind forecast and the weather forecast,
forecasts demand, plans the dispatch and runs the shortage early warning.
Writes reports/live/plan_<date>.parquet and .csv.

Usage (from the project root):
    python scripts/plan_tomorrow.py                 # tomorrow
    python scripts/plan_tomorrow.py --date 2026-12-10
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dispatcher.live import plan_day, save  # noqa: E402
from dispatcher.dispatch.fleet import IRELAND_2026  # noqa: E402

ADVICE = {
    "GREEN": "Normal operation.",
    "WATCH": "Market plant alone can't cover demand + reserve in some hours: line up Temporary Emergency Generation.",
    "AMBER": "Reserve not covered even with emergency units: System Alert. Warm Moneypoint, call demand response, request imports.",
    "RED": "Demand may not be met even with every resource: prepare controlled load reduction.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="day to plan, YYYY-MM-DD (default: tomorrow)")
    args = ap.parse_args()

    plan = plan_day(args.date)
    path = save(plan)
    h = plan.hourly
    thermal = list(IRELAND_2026.thermal)
    emergency = [k for k, t in IRELAND_2026.thermal.items() if t.emergency]

    print(f"\n=== Day-ahead plan for {plan.day:%A %d %B %Y} (Irish time) ===")
    print(f"ALERT: {plan.alert}  -  {ADVICE[plan.alert]}\n")
    peak = h["demand_forecast_mw"].idxmax()
    print(f"Demand forecast : peak {h['demand_forecast_mw'].max():,.0f} MW at {h.loc[peak, 'hour']:02d}:00, "
          f"energy {h['demand_forecast_mw'].sum() / 1e3:,.1f} GWh")
    if h["eirgrid_demand_forecast_mw"].notna().any():
        print(f"EirGrid forecast: peak {h['eirgrid_demand_forecast_mw'].max():,.0f} MW "
              "(as published; it usually runs ~300 MW high)")
    print(f"Wind ({h.attrs.get('wind_source', '')}): {h['wind_forecast_mw'].min():,.0f} - "
          f"{h['wind_forecast_mw'].max():,.0f} MW   |   temperature {h['temp_c'].min():.1f} - {h['temp_c'].max():.1f} C")
    worst = h["p_teg_needed"].idxmax()
    print(f"\nShortage risk (1,000 simulated futures), worst hour {h.loc[worst, 'hour']:02d}:00:")
    print(f"  emergency units needed {h['p_teg_needed'].max():6.1%}   AMBER {h['p_amber'].max():6.1%}   "
          f"loss of load {h['p_loss_of_load'].max():6.2%}")
    print(f"  expected over the day: emergency units {h['p_teg_needed'].sum():.1f} h, "
          f"AMBER {h['p_amber'].sum():.2f} h, loss of load {h['p_loss_of_load'].sum():.3f} h")

    print("\nPlanned energy (MWh):")
    mix = {k: h[k].sum() for k in [*thermal, "hydro", "wind", "imports", "demand_response", "unserved"]}
    mix["storage (net out)"] = sum(h[f"{s}_net"].sum() for s in IRELAND_2026.storage)
    for k, v in mix.items():
        if abs(v) > 0.5:
            print(f"  {k:22s} {v:10,.0f}")
    if any(h[e].sum() > 0.5 for e in emergency):
        print("  -> plan uses emergency units: " + ", ".join(e for e in emergency if h[e].sum() > 0.5))
    print(f"Fuel + import cost: EUR {h['fuel_cost_eur'].sum() / 1e6:,.2f} m")

    print("\nHour  demand   wind  alert   P(emerg)  P(AMBER)")
    for _, r in h.iterrows():
        print(f"{r['hour']:02d}:00 {r['demand_forecast_mw']:7,.0f} {r['wind_forecast_mw']:6,.0f}  "
              f"{r['alert']:6s} {r['p_teg_needed']:8.1%} {r['p_amber']:9.1%}")

    if plan.notes:
        print("\nData notes:")
        for n in plan.notes:
            print("  - " + n)
    print(f"\nSaved {path.relative_to(ROOT)} (+ .csv)")


if __name__ == "__main__":
    main()
