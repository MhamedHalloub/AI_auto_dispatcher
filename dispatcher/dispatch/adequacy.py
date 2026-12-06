"""Shortage early warning, following EirGrid's System Margins Outlook rules.

EirGrid's definitions (System Margins Outlook, Dec 2025):
  * operating margin: ~500 MW, enough to lose the largest single unit
  * Temporary Emergency Generation (TEG) may only be counted "when the power
    system would otherwise enter a system Alert State"
  * AMBER (System Alert): the operating margin is not met by available
    generation + imports + renewables + TEG
  * RED (System Emergency): high probability that controlled demand reduction
    (load shedding) is needed

Our alert levels per hour:
  GREEN  market plant + imports + renewables cover demand + operating margin
  WATCH  only with TEG counted (EirGrid would bring in emergency units)
  AMBER  even with TEG the operating margin is not covered
  RED    even with every resource (Moneypoint, demand response) demand is not covered

Two layers:
1. Deterministic margin with expected availabilities (fast, explainable)
2. Monte Carlo: N simulated futures per day with random unit breakdowns
   (whole day), interconnector faults, demand forecast error, and wind
   forecast error replayed from real historical days. Gives per-hour
   probabilities and a loss-of-load expectation (LOLE, hours/year) to compare
   with Ireland's 3-hour reliability standard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .fleet import System

WIND_ERROR_MW = 425  # mean abs error of EirGrid's day-ahead wind forecast
LOAD_ERROR_SD = 0.028  # relative sd of our day-ahead demand forecast (~2.3 % MAPE)
STORAGE_CREDIT = {"pumped_hydro": 1.0, "battery": 0.4}  # 1-hour batteries can't hold a 3-h peak


def _hydro(system: System, index: pd.DatetimeIndex) -> np.ndarray:
    months = index.tz_convert("Europe/Dublin").month
    return np.array([system.hydro_mw_by_month[m] for m in months], dtype=float)


def _storage(system: System) -> float:
    return sum(s.power_mw * s.availability * STORAGE_CREDIT.get(k, 1.0) for k, s in system.storage.items())


def _thermal_expected(system: System, emergency: bool) -> float:
    return sum(t.capacity_mw * t.availability for t in system.thermal.values() if t.emergency == emergency)


def _level(market, with_teg, all_in, reserve):
    return np.select([all_in < 0, with_teg < reserve, market < reserve],
                     ["RED", "AMBER", "WATCH"], "GREEN")


def _teg(system: System) -> str:
    return "teg_emergency"


def assess(system: System, load_mw: pd.Series, wind_mw: pd.Series) -> pd.DataFrame:
    """Deterministic margin and alert level per hour (expected availabilities)."""
    wind = wind_mw.clip(lower=0).fillna(0)
    expected_ic = sum(c * (1 - p) for c, p in system.interconnectors.values())
    base = (_thermal_expected(system, emergency=False) - system.network_derate_mw
            + _storage(system) + expected_ic + _hydro(system, load_mw.index))
    teg = system.thermal[_teg(system)]
    teg_mw = teg.capacity_mw * teg.availability
    other_emergency = _thermal_expected(system, emergency=True) - teg_mw + system.demand_response_mw

    out = pd.DataFrame(index=load_mw.index)
    for suffix, w in (("", wind), ("_low_wind", (wind - 2 * WIND_ERROR_MW).clip(lower=0))):
        market = base + w - load_mw
        out[f"margin{suffix}_mw"] = market
        out[f"alert{suffix}"] = _level(market, market + teg_mw, market + teg_mw + other_emergency,
                                       system.reserve_mw)
    return out


class RiskModel:
    def __init__(self, system: System, wind_ratio_days: np.ndarray, n: int = 1000, seed: int = 0):
        """wind_ratio_days: array (days, 24) of actual/forecast wind ratios from
        history *before* the period being assessed (no peeking)."""
        self.system = system
        self.wind_ratio_days = wind_ratio_days
        self.n = n
        self.rng = np.random.default_rng(seed)

    def _sample_thermal(self, emergency: bool, only: str | None = None) -> np.ndarray:
        total = np.zeros(self.n)
        for k, th in self.system.thermal.items():
            if th.emergency != emergency or (only and k != only) or (not only and k == _teg(self.system) and emergency):
                continue
            units = max(1, round(th.capacity_mw / th.unit_size_mw))
            up = self.rng.binomial(units, th.availability, size=self.n)
            total += up * th.capacity_mw / units
        return total

    def day(self, load_fc: pd.Series, wind_fc: pd.Series) -> pd.DataFrame:
        s, rng, n = self.system, self.rng, self.n
        H = len(load_fc)
        market_thermal = self._sample_thermal(emergency=False) - s.network_derate_mw
        teg = self._sample_thermal(emergency=True, only=_teg(s))
        other_emergency = self._sample_thermal(emergency=True) + s.demand_response_mw
        imports = sum(cap * (rng.random(n) > p_out) for cap, p_out in s.interconnectors.values())

        # clock-change days have 23 or 25 hours: reuse the last hour's ratio
        hours = np.minimum(np.arange(H), self.wind_ratio_days.shape[1] - 1)
        ratios = self.wind_ratio_days[rng.integers(len(self.wind_ratio_days), size=n)][:, hours]
        wind = np.clip(wind_fc.fillna(0).to_numpy()[None, :] * ratios, 0, None)
        load = load_fc.to_numpy()[None, :] * (1 + rng.normal(0, LOAD_ERROR_SD, size=(n, 1)))

        market = ((market_thermal + imports)[:, None] + _storage(s)
                  + _hydro(s, load_fc.index)[None, :] + wind - load)
        with_teg = market + teg[:, None]
        all_in = with_teg + other_emergency[:, None]

        out = pd.DataFrame(index=load_fc.index)
        out["p_teg_needed"] = (market < s.reserve_mw).mean(axis=0)
        out["p_amber"] = (with_teg < s.reserve_mw).mean(axis=0)
        out["p_loss_of_load"] = (all_in < 0).mean(axis=0)
        # comparable with EirGrid's adequacy studies: market resources only,
        # no emergency units or demand response
        out["p_loss_of_load_market"] = (market < 0).mean(axis=0)
        out["expected_unserved_mw"] = np.clip(-all_in, 0, None).mean(axis=0)
        out["margin_p05_mw"] = np.percentile(market, 5, axis=0)  # bad-day market margin
        return out


def wind_ratio_history(df: pd.DataFrame, before: str) -> np.ndarray:
    """Daily 24-h profiles of actual/forecast wind from history before `before`."""
    h = df.loc[df.index < pd.Timestamp(before, tz="Europe/Dublin"), ["gen_wind_mw", "wind_forecast_tso_mw"]].dropna()
    ratio = (h["gen_wind_mw"] / h["wind_forecast_tso_mw"].clip(lower=150)).clip(0, 3)
    days = ratio.groupby(ratio.index.tz_convert("Europe/Dublin").normalize())
    profiles = [g.to_numpy() for _, g in days if len(g) == 24]
    return np.vstack(profiles)
