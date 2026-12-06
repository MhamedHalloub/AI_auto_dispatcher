"""Export model results as JSON files for the dashboard.

Reads reports/ (written by train_load_forecaster.py, run_dispatch.py and
stress_test.py) and writes reports/dashboard/*.json, each {rows, meta}.

Usage (from the project root):
    python scripts/export_dashboard.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dispatcher.dispatch.fleet import IRELAND_2026 as S, LOLE_STANDARD_HOURS  # noqa: E402

REPORTS = ROOT / "reports"
OUT = REPORTS / "dashboard"
CODE = Path(__file__).read_text(encoding="utf-8")
SPIKE_EUR = 300


def write(name: str, rows: list[dict], inputs: str):
    meta = [
        {"label": "export_dashboard.py", "value": CODE, "type": "code", "lang": "python"},
        {"label": "Input", "value": inputs},
    ]
    clean = json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4))
    (OUT / f"{name}.json").write_text(json.dumps({"rows": clean, "meta": meta}), encoding="utf-8")
    print(f"{name}.json: {len(rows)} rows")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    y = pd.read_parquet(REPORTS / "dispatch_test_year.parquet")
    fc = pd.read_parquet(REPORTS / "load_forecast_test.parquet")
    local = y.index.tz_convert("Europe/Dublin")

    # hourly: plan, risk, forecast vs actual
    h = pd.DataFrame({
        "time": local.strftime("%Y-%m-%dT%H:00"),
        "date": local.strftime("%Y-%m-%d"),
        "hour": local.hour,
        "demand_actual": y["actual_load_mw"],
        "demand_forecast": y["load_mw"],
        "eirgrid_forecast": fc.loc[y.index, "eirgrid_forecast_mw"],
        "gas_ccgt": y["gas_ccgt"], "peakers": y["peakers"], "chp_other": y["chp_other"],
        "teg": y["teg_emergency"], "moneypoint": y["moneypoint_reserve"],
        "hydro": y["hydro"], "wind": y["wind"], "imports": y["imports"],
        "storage": (y["pumped_hydro_net"] + y["battery_net"]),
        "demand_response": y["demand_response"], "unserved": y["unserved"],
        "p_teg_needed": y["p_teg_needed"], "p_amber": y["p_amber"],
        "p_loss_of_load": y["p_loss_of_load"], "p_loss_of_load_market": y["p_loss_of_load_market"],
        "price_actual": y["actual_price"], "price_model": y["marginal_price"],
    })
    probs = [c for c in h.columns if c.startswith("p_")]
    mw = [c for c in h.columns if c not in probs and h[c].dtype.kind == "f"]
    h[mw] = h[mw].round(0)
    h[probs] = h[probs].round(3)
    h = h.drop(columns="time")
    write("hourly", h.to_dict("records"), "reports/dispatch_test_year.parquet, reports/load_forecast_test.parquet")

    # daily summary
    d = h.groupby("date").agg(
        peak_demand=("demand_forecast", "max"), min_wind=("wind", "min"),
        p_teg_needed=("p_teg_needed", "max"), p_amber=("p_amber", "max"),
        p_loss_of_load=("p_loss_of_load", "max"), max_price=("price_actual", "max"),
        teg_hours=("p_teg_needed", "sum"), amber_hours=("p_amber", "sum"),
    ).reset_index()
    write("daily", d.round(4).to_dict("records"), "hourly.json (this export)")

    # forecast accuracy: one row per forecast x subset
    m = pd.read_csv(REPORTS / "load_forecast_metrics.csv")
    m.columns = ["forecast", "subset", "mae_mw", "rmse_mw", "mape_pct", "bias_mw", "hours"]
    write("forecast_accuracy", m.round(2).to_dict("records"), "reports/load_forecast_metrics.csv")

    # headline results (computed here so readers can see how)
    spike = h["price_actual"] > SPIKE_EUR
    risk = -y["margin_p05_mw"].to_numpy()  # higher = riskier
    a, b = risk[spike.to_numpy()], risk[~spike.to_numpy()]
    rng = np.random.default_rng(0)
    auc = float((rng.choice(a, 200_000) > rng.choice(b, 200_000)).mean())
    ours = m[(m.forecast == "Our model (LightGBM)") & (m.subset == "all hours")].iloc[0]
    eg = m[(m.forecast == "EirGrid, bias-corrected (fair)") & (m.subset == "all hours")].iloc[0]
    k = [{
        "test_period": f"{h['date'].iloc[0]} to {h['date'].iloc[-1]}",
        "mape_ours_pct": ours.mape_pct, "mape_eirgrid_fair_pct": eg.mape_pct,
        "lole_all_resources_h": h["p_loss_of_load"].sum(),
        "lole_market_only_h": h["p_loss_of_load_market"].sum(),
        "lole_standard_h": LOLE_STANDARD_HOURS,
        "teg_needed_h": h["p_teg_needed"].sum(), "amber_h": h["p_amber"].sum(),
        "spike_hours": int(spike.sum()), "spike_threshold_eur": SPIKE_EUR, "risk_auc": auc,
        "unserved_planned_mwh": h["unserved"].sum(),
    }]
    write("headline", k, "hourly.json, forecast_accuracy.json (this export)")

    # stress test
    st = pd.read_csv(REPORTS / "stress_test.csv", index_col=0)
    st = st.reset_index().rename(columns={"index": "scenario"})
    write("stress_test", st.to_dict("records"), "reports/stress_test.csv (scripts/stress_test.py)")

    # fleet
    fleet = []
    labels = {"gas_ccgt": "Gas CCGT", "peakers": "Peakers (OCGT, gas/distillate)",
              "chp_other": "CHP, biomass, waste", "teg_emergency": "Temporary Emergency Generation",
              "moneypoint_reserve": "Moneypoint reserve (oil)"}
    for k_, t in S.thermal.items():
        fleet.append({"resource": labels[k_], "capacity_mw": t.capacity_mw, "availability": t.availability,
                      "expected_mw": round(t.capacity_mw * t.availability), "in_market": not t.emergency,
                      "source": "EirGrid System Margins Outlook 22 Dec 2025" if t.emergency
                      else "EirGrid Monthly Availability Report Aug 2025"})
    for k_, s in S.storage.items():
        fleet.append({"resource": "Pumped hydro (Turlough Hill)" if k_ == "pumped_hydro" else "Grid batteries",
                      "capacity_mw": s.power_mw, "availability": s.availability,
                      "expected_mw": round(s.power_mw * s.availability), "in_market": True,
                      "source": "EirGrid Monthly Availability Report Aug 2025"})
    for name, (cap, p) in S.interconnectors.items():
        fleet.append({"resource": f"Interconnector: {name}", "capacity_mw": cap, "availability": 1 - p,
                      "expected_mw": round(cap * (1 - p)), "in_market": True,
                      "source": "EirGrid AIRAA 2025-2034 inputs" if name == "North-South"
                      else "EirGrid System Margins Outlook 22 Dec 2025"})
    fleet.append({"resource": "Demand response (DSUs)", "capacity_mw": 711, "availability": 0.205,
                  "expected_mw": S.demand_response_mw, "in_market": True,
                  "source": "EirGrid Monthly Availability Report Aug 2025"})
    write("fleet", fleet, "dispatcher/dispatch/fleet.py")


if __name__ == "__main__":
    main()
