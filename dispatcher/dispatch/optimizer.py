"""Hourly economic dispatch with shortage avoidance, as a linear program.

For one day (or any horizon) it decides, every hour:
  * output of each thermal technology (gas CCGT, peakers, CHP/other, and the
    out-of-market emergency units: temporary emergency generation, Moneypoint)
  * charging / discharging of pumped hydro and batteries
  * imports over the interconnectors
  * how much wind to use (the rest is curtailed)
  * demand response, and - only if nothing else works - unserved energy

Priorities are set by penalty costs: unserved energy (10 000 EUR/MWh) >>
missing reserve (3 000) >> demand response (400) >> fuel cost. So the solver
first keeps the lights on, then keeps a safety reserve, then minimises cost.

Irish operating rules included:
  * operating reserve >= largest single infeed (headroom on thermal + storage)
  * minimum synchronous generation online (grid stability)
  * SNSP limit: wind + imports + batteries <= 75 % of demand
  * fleet ramp limits and storage energy balance (end the day where it started)

It is an LP (no unit on/off decisions): a fleet-level approximation, fast enough
to solve every day of a year in seconds.
"""

from __future__ import annotations

import pandas as pd
import pulp

from .fleet import System

# value of energy left in storage at the end of the day (refilling it later
# costs roughly the price of peaking gas / round-trip efficiency)
STORAGE_REFILL_EUR_MWH = 400.0


def solve(system: System, load_mw: pd.Series, wind_mw: pd.Series) -> pd.DataFrame:
    T = list(range(len(load_mw)))
    idx = load_mw.index
    load = load_mw.to_numpy(dtype=float)
    wind = wind_mw.clip(lower=0).fillna(0).to_numpy(dtype=float)
    months = idx.tz_convert("Europe/Dublin").month
    hydro = [float(system.hydro_mw_by_month[m]) for m in months]
    P = system.penalties

    m = pulp.LpProblem("dispatch", pulp.LpMinimize)
    V = pulp.LpVariable

    g = {(k, t): V(f"g_{k}_{t}", 0, th.capacity_mw * th.availability)
         for k, th in system.thermal.items() for t in T}
    ch = {(s, t): V(f"ch_{s}_{t}", 0, (st.charge_mw or st.power_mw) * st.availability)
          for s, st in system.storage.items() for t in T}
    dis = {(s, t): V(f"dis_{s}_{t}", 0, st.power_mw * st.availability)
           for s, st in system.storage.items() for t in T}
    soc = {(s, t): V(f"soc_{s}_{t}", 0, st.energy_mwh) for s, st in system.storage.items() for t in T}
    rs = {(s, t): V(f"rs_{s}_{t}", 0) for s in system.storage for t in T}  # storage reserve
    imp = {t: V(f"imp_{t}", 0, system.import_capacity_mw) for t in T}
    w = {t: V(f"wind_{t}", 0, wind[t]) for t in T}
    hy = {t: V(f"hydro_{t}", 0, hydro[t]) for t in T}
    dr = {t: V(f"dr_{t}", 0, system.demand_response_mw) for t in T}
    ens = {t: V(f"ens_{t}", 0) for t in T}
    rsv_short = {t: V(f"rsv_short_{t}", 0) for t in T}
    sync_short = {t: V(f"sync_short_{t}", 0) for t in T}

    m += pulp.lpSum(
        [th.cost_eur_mwh * g[k, t] for k, th in system.thermal.items() for t in T]
        + [system.import_cost_eur_mwh * imp[t] for t in T]
        + [system.demand_response_cost * dr[t] for t in T]
        + [P.unserved_energy * ens[t] + P.reserve_shortfall * (rsv_short[t] + sync_short[t]) for t in T]
        + [1.0 * (ch[s, t] + dis[s, t]) for s in system.storage for t in T]  # avoid pointless cycling
        + [-0.1 * w[t] for t in T]  # prefer wind over curtailment
    )

    for t in T:
        gen = pulp.lpSum(g[k, t] for k in system.thermal)
        stor_net = pulp.lpSum(dis[s, t] - ch[s, t] for s in system.storage)
        m += gen + hy[t] + w[t] + imp[t] + stor_net + dr[t] + ens[t] == load[t], f"balance_{t}"

        headroom = pulp.lpSum(th.capacity_mw * th.availability - g[k, t]
                              for k, th in system.thermal.items())
        # storage can only offer reserve it has power headroom AND stored energy for (1 h)
        for s, st in system.storage.items():
            m += rs[s, t] <= st.power_mw * st.availability - dis[s, t]
            m += rs[s, t] <= soc[s, t]
        stor_head = pulp.lpSum(rs[s, t] for s in system.storage)
        m += headroom + stor_head + rsv_short[t] >= system.reserve_mw, f"reserve_{t}"

        sync = pulp.lpSum(g[k, t] for k, th in system.thermal.items() if th.synchronous)
        m += sync + hy[t] + dis.get(("pumped_hydro", t), 0) + sync_short[t] >= system.min_synchronous_mw, f"sync_{t}"

        non_sync = w[t] + imp[t] + dis.get(("battery", t), 0)
        m += non_sync <= system.snsp_limit * (load[t] + pulp.lpSum(ch[s, t] for s in system.storage)), f"snsp_{t}"

        for k, th in system.thermal.items():
            if t > 0:
                m += g[k, t] - g[k, t - 1] <= th.ramp_mw_h
                m += g[k, t - 1] - g[k, t] <= th.ramp_mw_h

        for s, st in system.storage.items():
            eta = st.efficiency ** 0.5
            prev = soc[s, t - 1] if t > 0 else st.start_soc * st.energy_mwh
            m += soc[s, t] == prev + eta * ch[s, t] - dis[s, t] / eta
    # leave storage as found - unless it's worth draining it to keep the lights on:
    # every MWh left short is charged at the cost of refilling it later
    soc_debt = {s: V(f"soc_debt_{s}", 0) for s in system.storage}
    for s, st in system.storage.items():
        m += soc[s, T[-1]] + soc_debt[s] >= st.start_soc * st.energy_mwh
    m.setObjective(m.objective + pulp.lpSum(STORAGE_REFILL_EUR_MWH * soc_debt[s] for s in system.storage))

    status = m.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"dispatch LP not optimal: {pulp.LpStatus[status]}")

    val = pulp.value
    out = pd.DataFrame(index=idx)
    out["load_mw"] = load
    for k in system.thermal:
        out[k] = [val(g[k, t]) for t in T]
    out["hydro"] = [val(hy[t]) for t in T]
    out["wind"] = [val(w[t]) for t in T]
    out["wind_curtailed"] = wind - out["wind"]
    out["imports"] = [val(imp[t]) for t in T]
    for s in system.storage:
        out[f"{s}_net"] = [val(dis[s, t]) - val(ch[s, t]) for t in T]
        out[f"{s}_soc"] = [val(soc[s, t]) for t in T]
    out["demand_response"] = [val(dr[t]) for t in T]
    out["unserved"] = [val(ens[t]) for t in T]
    out["reserve_shortfall"] = [val(rsv_short[t]) for t in T]
    out["fuel_cost_eur"] = sum(out[k] * th.cost_eur_mwh for k, th in system.thermal.items()) \
        + out["imports"] * system.import_cost_eur_mwh
    out["marginal_price"] = [m.constraints[f"balance_{t}"].pi for t in T]
    return out.round(3)


def solve_by_day(system: System, load_mw: pd.Series, wind_mw: pd.Series) -> pd.DataFrame:
    """Solve each local calendar day separately, as a day-ahead plan would."""
    days = load_mw.index.tz_convert("Europe/Dublin").normalize()
    parts = []
    for day in days.unique():
        sel = days == day
        if load_mw[sel].isna().any():
            continue
        parts.append(solve(system, load_mw[sel], wind_mw[sel]))
    return pd.concat(parts)
