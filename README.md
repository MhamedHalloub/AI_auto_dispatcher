# Ireland Power Dispatcher

A day-ahead dispatcher seen from the grid operator's side (the TSO) for the Republic of Ireland. Its first goal is to avoid electricity shortages, and its second is to keep cost down.

- **Demand forecast.** A LightGBM model uses ENTSO-E load data and archived Open-Meteo weather forecasts. Its MAPE on the test year is 2.27%, against 2.88% for EirGrid's own forecast after removing its bias.
- **Dispatch.** An hourly linear program (PuLP/CBC) plans the generation fleet. It respects the SNSP limit, the minimum conventional plant online, ramp limits and storage. The fleet is checked against EirGrid's published reports.
- **Shortage early warning.** Hours get GREEN, WATCH, AMBER or RED alerts, following EirGrid's rules. A Monte Carlo simulation runs 1,000 futures per day and gives the expected hours of lost load (LOLE), to compare with the 3-hour standard.
- **Stress test.** Problems are added one at a time on the riskiest day of the test year.

## Run

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
copy .env.example .env   # then put your ENTSO-E token in .env
python scripts/download_ireland.py
python -m dispatcher.data.build_dataset
python scripts/train_load_forecaster.py
python scripts/run_dispatch.py
python scripts/stress_test.py
python scripts/export_dashboard.py
```

The raw downloads (`data/raw/`) and the trained model (`models/`) are not committed. The scripts above recreate them.

## Interactive app

```powershell
.venv\Scripts\streamlit run app.py
```

It opens at http://localhost:8501 and has four tabs:

- **Day-ahead plan:** the latest saved plan, or plan any recent day from live data. It shows the alert, the generation mix, the shortage probability for each hour and the forecasts.
- **What-if:** change demand and wind, or take out CCGTs, peakers, emergency units, interconnectors or demand response. The day is re-planned and the risk re-simulated in about a second, and compared with the base plan.
- **Backtest year:** accuracy and shortage risk over Dec 2025 – Nov 2026, plus the stress test.
- **Fleet & assumptions:** every resource with its source.

## Plan tomorrow (live)

```powershell
python scripts/train_production_model.py   # once, and again after refreshing the data
python scripts/plan_tomorrow.py            # or: --date 2026-12-10
```

`train_production_model.py` retrains the demand forecaster on all the history, not only up to the backtest year. `plan_tomorrow.py` then:

1. Downloads the last 18 days of Irish demand from ENTSO-E, filling gaps of 6 hours or less.
2. Downloads EirGrid's wind and demand forecasts for the day. If the wind forecast isn't published yet, it estimates wind from the weather forecast instead.
3. Gets the Open-Meteo weather forecast for 8 sites.
4. Forecasts demand, plans the dispatch, sets an alert level for every hour and runs the 1,000-future shortage simulation.

It prints the alert and what to do about it, and writes `reports/live/plan_<date>.parquet` and `.csv`, which the app reads.

`scripts/run_daily.ps1` runs it from Windows Task Scheduler every morning; its logs go to `reports/live/logs/`.

Data: ENTSO-E Transparency Platform, Open-Meteo, EirGrid.
