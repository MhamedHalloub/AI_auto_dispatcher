"""Report how complete each downloaded Ireland dataset is.

Usage (from the project root):
    python scripts/check_coverage.py
"""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "ireland"
START = pd.Timestamp("2023-01-01", tz="Europe/Dublin")
END = pd.Timestamp("2026-12-01", tz="Europe/Dublin")
EVENT_DATASETS = {"outages", "installed_capacity"}  # not regular time series


def load_dataset(name: str) -> pd.DataFrame:
    files = sorted((RAW / name).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files])
    df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated()].sort_index()


def longest_gap(missing: pd.Series) -> tuple[int, pd.Timestamp | None]:
    """Longest run of consecutive missing hours and where it starts."""
    if not missing.any():
        return 0, None
    runs = (missing != missing.shift()).cumsum()
    lengths = missing.groupby(runs).sum()
    best = lengths.idxmax()
    start = missing[runs == best].index[0]
    return int(lengths.max()), start


def main():
    hours = pd.date_range(START.tz_convert("UTC"), END.tz_convert("UTC"), freq="1h", inclusive="left")
    print(f"Expected: {len(hours):,} hours from {START:%Y-%m-%d} to {END:%Y-%m-%d}\n")
    print(f"{'dataset':22s} {'cols':>4s} {'first':>10s} {'last':>10s} {'hours ok':>9s} {'missing':>8s}  longest gap")
    for folder in sorted(p for p in RAW.iterdir() if p.is_dir()):
        name = folder.name
        df = load_dataset(name)
        if df.empty:
            print(f"{name:22s}  (no data)")
            continue
        if name in EVENT_DATASETS:
            print(f"{name:22s} {df.shape[1]:4d}  {len(df)} records (event data, not hourly)")
            continue
        hourly = df.resample("1h").mean(numeric_only=True).reindex(hours)
        # an hour counts as present if any column has a value
        present = hourly.notna().any(axis=1)
        gap, gap_start = longest_gap(~present)
        gap_txt = f"{gap} h from {gap_start:%Y-%m-%d %H:00}" if gap else "-"
        print(
            f"{name:22s} {df.shape[1]:4d} {df.index[0]:%Y-%m-%d} {df.index[-1]:%Y-%m-%d} "
            f"{present.mean():9.1%} {(~present).sum():8,d}  {gap_txt}"
        )


if __name__ == "__main__":
    main()
