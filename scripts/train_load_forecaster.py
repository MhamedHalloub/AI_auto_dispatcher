"""Train the day-ahead load forecaster, compare it with EirGrid, save plots.

Usage (from the project root):
    python scripts/train_load_forecaster.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dispatcher.forecast.load_forecaster import DEPLOYED, run  # noqa: E402

REPORTS = ROOT / "reports"


def main():
    r = run()
    tr0, tr1, n_tr = r["train"]
    te0, te1, n_te = r["test"]
    print(f"Train: {tr0:%Y-%m-%d} .. {tr1:%Y-%m-%d} ({n_tr:,} h), {r['rounds']} boosting rounds")
    print(f"Test : {te0:%Y-%m-%d} .. {te1:%Y-%m-%d} ({n_te:,} h)  <- never seen during training\n")

    print("Weather scenarios, our model only (MAPE %):")
    rows = {}
    for name, res in r["scenarios"].items():
        ours = res.xs(res.index.get_level_values(0)[0], level=0)["MAPE_%"]
        rows[name] = ours
    fair = r["results"].xs("EirGrid, bias-corrected (fair)", level=0)["MAPE_%"]
    rows["   EirGrid, bias-corrected (reference)"] = fair
    print(pd.DataFrame(rows).T.round(2).to_string())

    print(f"\nDeployed model: {DEPLOYED}\n")
    print(r["results"].round(1).to_string())
    print("\nFeature importance (% of gain):")
    print(r["importance"].round(1).head(12).to_string())

    REPORTS.mkdir(exist_ok=True)
    te, fc = r["test_frame"], r["forecast"]
    out = pd.DataFrame({
        "actual_mw": te["load_mw"],
        "forecast_mw": fc,
        "eirgrid_forecast_mw": te["eirgrid_corrected_mw"],
        "temp_c": te["temp_c"],
    })
    out.to_parquet(REPORTS / "load_forecast_test.parquet")
    r["results"].to_csv(REPORTS / "load_forecast_metrics.csv")

    # Plot 1: the week containing the highest-demand hour of the test year
    peak = out["actual_mw"].idxmax()
    week = out.loc[peak - pd.Timedelta(days=3): peak + pd.Timedelta(days=4)]
    local = week.index.tz_convert("Europe/Dublin")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(local, week["actual_mw"], color="#222", lw=2, label="Actual demand")
    ax.plot(local, week["forecast_mw"], color="#2a7de1", lw=1.6, label="Our forecast (forecast weather)")
    ax.plot(local, week["eirgrid_forecast_mw"], color="#e8833a", lw=1.4, ls="--", label="EirGrid forecast (bias-corrected)")
    ax.set_title(f"Peak-demand week of the test period (peak {week['actual_mw'].max():,.0f} MW)")
    ax.set_ylabel("MW")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "load_forecast_peak_week.png", dpi=130)

    # Plot 2: monthly MAPE, ours vs EirGrid
    err = pd.DataFrame({
        "Our forecast": (out["forecast_mw"] - out["actual_mw"]).abs() / out["actual_mw"],
        "EirGrid (bias-corrected)": (out["eirgrid_forecast_mw"] - out["actual_mw"]).abs() / out["actual_mw"],
    })
    monthly = err.groupby(err.index.tz_convert("Europe/Dublin").strftime("%Y-%m")).mean() * 100
    ax = monthly.plot(kind="bar", figsize=(12, 4), color=["#2a7de1", "#e8833a"], rot=45)
    ax.set_ylabel("MAPE %")
    ax.set_title("Monthly forecast error on the test period")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS / "load_forecast_monthly_error.png", dpi=130)
    print(f"\nSaved model to models/, predictions + plots to {REPORTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
