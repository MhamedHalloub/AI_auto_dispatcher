"""Thin wrapper around the ENTSO-E Transparency Platform RESTful API.

Reads the security token from the ENTSOE_API_KEY environment variable (loaded
from .env) and caches every query result as a parquet file under data/cache so
repeated runs don't hit the API again.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
DEFAULT_TZ = "Europe/Brussels"


def _ts(value: str | pd.Timestamp, tz: str = DEFAULT_TZ) -> pd.Timestamp:
    """ENTSO-E requires timezone-aware timestamps."""
    ts = pd.Timestamp(value)
    return ts.tz_localize(tz) if ts.tzinfo is None else ts


class EntsoeData:
    """Fetch load, generation, prices and flows for European bidding zones.

    Country codes are ENTSO-E area codes understood by entsoe-py,
    e.g. "FR", "DE_LU", "ES", "BE", "NL", "IT_NORD".
    """

    def __init__(self, api_key: str | None = None, use_cache: bool = True):
        load_dotenv(PROJECT_ROOT / ".env")
        api_key = api_key or os.getenv("ENTSOE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ENTSOE_API_KEY is not set. Paste your token into the .env file "
                "at the project root."
            )
        self.client = EntsoePandasClient(api_key=api_key)
        self.use_cache = use_cache
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ cache
    def _cached(self, name: str, fetch, *key_parts) -> pd.DataFrame:
        key = "_".join(str(p) for p in (name, *key_parts))
        digest = hashlib.md5(key.encode()).hexdigest()[:12]
        path = CACHE_DIR / f"{name}_{digest}.parquet"
        if self.use_cache and path.exists():
            return pd.read_parquet(path)
        result = fetch()
        df = result.to_frame(name=name) if isinstance(result, pd.Series) else result
        # MultiIndex columns (e.g. generation "Actual Aggregated"/"Consumption")
        # are flattened so parquet can store them.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [" | ".join(map(str, c)).strip(" |") for c in df.columns]
        if self.use_cache:
            df.to_parquet(path)
        return df

    # ---------------------------------------------------------------- queries
    def load(self, country: str, start, end) -> pd.DataFrame:
        """Actual total load (MW)."""
        s, e = _ts(start), _ts(end)
        return self._cached(
            "load", lambda: self.client.query_load(country, start=s, end=e), country, s, e
        )

    def load_forecast(self, country: str, start, end) -> pd.DataFrame:
        """Day-ahead total load forecast (MW)."""
        s, e = _ts(start), _ts(end)
        return self._cached(
            "load_forecast",
            lambda: self.client.query_load_forecast(country, start=s, end=e),
            country, s, e,
        )

    def generation(self, country: str, start, end) -> pd.DataFrame:
        """Actual generation per production type (MW)."""
        s, e = _ts(start), _ts(end)
        return self._cached(
            "generation",
            lambda: self.client.query_generation(country, start=s, end=e),
            country, s, e,
        )

    def day_ahead_prices(self, country: str, start, end) -> pd.DataFrame:
        """Day-ahead market prices (EUR/MWh)."""
        s, e = _ts(start), _ts(end)
        return self._cached(
            "day_ahead_prices",
            lambda: self.client.query_day_ahead_prices(country, start=s, end=e),
            country, s, e,
        )

    def crossborder_flows(self, from_country: str, to_country: str, start, end) -> pd.DataFrame:
        """Physical cross-border flow from -> to (MW)."""
        s, e = _ts(start), _ts(end)
        return self._cached(
            "crossborder_flows",
            lambda: self.client.query_crossborder_flows(from_country, to_country, start=s, end=e),
            from_country, to_country, s, e,
        )

    def snapshot(self, country: str, start, end) -> pd.DataFrame:
        """Load, forecast and price joined on one hourly index — a handy
        starting table for forecasting / dispatch models."""
        parts = [
            self.load(country, start, end),
            self.load_forecast(country, start, end),
            self.day_ahead_prices(country, start, end),
        ]
        hourly = [p.resample("1h").mean() for p in parts]
        df = pd.concat(hourly, axis=1)
        # some endpoints include the end hour; keep the half-open range [start, end)
        return df[(df.index >= _ts(start)) & (df.index < _ts(end))]
