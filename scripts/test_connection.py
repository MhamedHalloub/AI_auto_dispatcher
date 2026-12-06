"""Quick check that the ENTSO-E token works.

Usage (from the project root):
    python scripts/test_connection.py            # France, yesterday
    python scripts/test_connection.py DE_LU      # another bidding zone
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dispatcher.data import EntsoeData  # noqa: E402

country = sys.argv[1] if len(sys.argv) > 1 else "FR"
end = pd.Timestamp.now(tz="Europe/Brussels").normalize()
start = end - pd.Timedelta(days=1)

data = EntsoeData(use_cache=False)
print(f"Fetching {country} from {start:%Y-%m-%d} to {end:%Y-%m-%d} ...")

try:
    snap = data.snapshot(country, start, end)
except Exception as exc:  # show a readable error instead of a stack dump
    print(f"FAILED: {type(exc).__name__}: {exc}")
    sys.exit(1)

print(snap.round(1).to_string())
print(f"\nOK - {len(snap)} hourly rows. Peak load: {snap.iloc[:, 0].max():,.0f} MW")
