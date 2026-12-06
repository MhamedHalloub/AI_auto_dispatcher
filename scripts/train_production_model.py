"""Train the live demand forecaster on all history (for plan_tomorrow.py).

The backtest (train_load_forecaster.py) holds the last year out to measure
accuracy. For real forecasts we want the newest data in the model, so this
retrains the same recipe on everything in data/processed/ireland_hourly.parquet.

Usage (from the project root):
    python scripts/train_production_model.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dispatcher.forecast.load_forecaster import MODEL_PATH, fit_production  # noqa: E402


def main():
    r = fit_production()
    print(f"Trained on {r['hours']:,} hours, {r['from']:%Y-%m-%d} .. {r['to']:%Y-%m-%d} (UTC)")
    print(f"Boosting rounds: {r['rounds']}  |  MAPE on the last 2 months (held out to pick rounds): {r['valid_mape']:.2f}%")
    print(f"Saved {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
