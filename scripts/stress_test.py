"""Stress-test the dispatcher on the riskiest day of the test year.

Each scenario adds one more thing going wrong, and the optimiser re-plans the
day. We look at how it responds: peakers, storage, demand response, and finally
unserved energy (load shedding).

Usage (from the project root, after run_dispatch.py):
    python scripts/stress_test.py [YYYY-MM-DD]
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dispatcher.dispatch.fleet import IRELAND_2026 as BASE  # noqa: E402
from dispatcher.dispatch.optimizer import solve  # noqa: E402

REPORTS = ROOT / "reports"


def scenarios(load, wind):
    """name -> (system, load, wind). Each builds on the previous one."""
    s = BASE
    out = {"0  day-ahead plan": (s, load, wind)}
    cold = load * 1.05
    out["1  cold snap: demand +5 %"] = (s, cold, wind)
    calm = wind * 0.2
    out["2  + wind 80 % below forecast"] = (s, cold, calm)
    s2 = s.with_thermal("gas_ccgt", capacity_mw=s.thermal["gas_ccgt"].capacity_mw - 850)
    out["3  + two big CCGTs trip (-850 MW)"] = (s2, cold, calm)
    s3 = s2.without_interconnector("EWIC")
    out["4  + EWIC interconnector fault (-500 MW)"] = (s3, cold, calm)
    s4 = s3.without_interconnector("Greenlink")
    out["5  + GB also short: no Greenlink imports (-500 MW)"] = (s4, cold, calm)
    s5 = s4.with_thermal("moneypoint_reserve", availability=0.0)
    out["6  + Moneypoint not warmed up in time"] = (s5, cold, calm)
    return out


def main():
    daily = pd.read_csv(REPORTS / "dispatch_daily_risk.csv", index_col=0)
    day = sys.argv[1] if len(sys.argv) > 1 else daily.sort_values("margin_p05").index[0]
    fc = pd.read_parquet(REPORTS / "load_forecast_test.parquet")
    data = pd.read_parquet(ROOT / "data" / "processed" / "ireland_hourly.parquet")
    local = fc.index.tz_convert("Europe/Dublin")
    sel = local.strftime("%Y-%m-%d") == day
    load = fc.loc[sel, "forecast_mw"]
    wind = data.loc[load.index, "wind_forecast_tso_mw"].fillna(data.loc[load.index, "gen_wind_mw"])
    print(f"Stress day {day}: forecast peak {load.max():,.0f} MW, wind forecast {wind.min():,.0f}-{wind.max():,.0f} MW\n")

    rows = {}
    for name, (system, l, w) in scenarios(load, wind).items():
        r = solve(system, l, w)
        rows[name] = {
            "peak_MW": l.max(),
            "peakers_MWh": r["peakers"].sum(),
            "TEG_MWh": r["teg_emergency"].sum(),
            "Moneypoint_MWh": r["moneypoint_reserve"].sum(),
            "imports_MWh": r["imports"].sum(),
            "storage_peak_MW": (r["pumped_hydro_net"] + r["battery_net"]).max(),
            "DR_hours": int((r["demand_response"] > 1).sum()),
            "reserve_short_MWh": r["reserve_shortfall"].sum(),
            "unserved_MWh": r["unserved"].sum(),
            "worst_hour": r["unserved"].idxmax().tz_convert("Europe/Dublin").strftime("%H:00")
            if r["unserved"].max() > 0 else "-",
            "cost_EUR_k": r["fuel_cost_eur"].sum() / 1e3,
        }
        if name.startswith("6"):
            r.to_parquet(REPORTS / "stress_worst_case_dispatch.parquet")
    table = pd.DataFrame(rows).T
    print(table.round(0).to_string())
    table.to_csv(REPORTS / "stress_test.csv")
    plot_dispatch(pd.read_parquet(REPORTS / "stress_worst_case_dispatch.parquet"),
                  f"Worst case on {day}: every stress at once",
                  REPORTS / "stress_worst_case_dispatch.png")


def plot_dispatch(r: pd.DataFrame, title: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = r.index.tz_convert("Europe/Dublin").hour
    storage = (r["pumped_hydro_net"] + r["battery_net"]).clip(lower=0)
    layers = {
        "Hydro": (r["hydro"], "#6baed6"),
        "Wind": (r["wind"], "#74c476"),
        "Gas CCGT": (r["gas_ccgt"], "#fd8d3c"),
        "CHP / biomass / waste": (r["chp_other"], "#a1d99b"),
        "Peakers (OCGT)": (r["peakers"], "#e6550d"),
        "Emergency TEG": (r["teg_emergency"], "#8c2d04"),
        "Moneypoint reserve": (r["moneypoint_reserve"], "#636363"),
        "Imports": (r["imports"], "#9e9ac8"),
        "Storage discharge": (storage, "#3182bd"),
        "Demand response": (r["demand_response"], "#fdd0a2"),
        "UNSERVED (load shedding)": (r["unserved"], "#d62728"),
    }
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(hours, [v for v, _ in layers.values()], labels=list(layers),
                 colors=[c for _, c in layers.values()], alpha=0.9)
    charging = (-(r["pumped_hydro_net"] + r["battery_net"])).clip(lower=0)
    ax.plot(hours, r["load_mw"], color="black", lw=2, label="Demand")
    ax.plot(hours, r["load_mw"] + charging, color="black", lw=1, ls="--", label="Demand + storage charging")
    ax.set_xlabel("Hour (Irish time)")
    ax.set_ylabel("MW")
    ax.set_title(title)
    ax.set_xlim(hours.min(), hours.max())
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
