"""Generation fleet, storage, interconnectors and system rules for Ireland
(Republic of Ireland control area, winter 2025/26).

Verified against EirGrid publications (December 2025):
  [MAR]  EirGrid Monthly Availability Report, August 2025 - unit-by-unit list of
         every dispatchable unit with 365-day rolling availability (Sep 2024-Aug 2025)
  [SMO]  EirGrid System Margins Outlook Ireland, 22 Dec 2025 - TEG, Moneypoint,
         interconnector availability, operating margin, alert definitions
  [AIRAA] All-Island Resource Adequacy Assessment 2025-2034, Inputs & Assumptions
         for Ireland - reserve (largest single infeed), North-South NTC, battery
         parameters, transmission outage allowance, LOLE standard

Capacities are sums of the units in [MAR] Table 6, grouped by technology.
Availability = 1 - forced outage rate - half the ambient derating (winter view:
scheduled maintenance is avoided in winter), from the same table.
Costs are short-run marginal costs (fuel + carbon), EUR/MWh: modelling
assumptions, used only to rank plants. Avoiding shortage always comes first.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Thermal:
    capacity_mw: float
    availability: float  # expected share not on forced outage / derating
    cost_eur_mwh: float
    ramp_mw_h: float  # fleet-level ramp limit per hour
    unit_size_mw: float  # typical unit, used to sample outages
    synchronous: bool = True
    emergency: bool = False  # outside the market: only used to avoid an alert


@dataclass(frozen=True)
class Storage:
    power_mw: float
    energy_mwh: float  # usable energy
    efficiency: float  # round trip
    charge_mw: float | None = None  # max charging power (None = power_mw)
    availability: float = 1.0
    start_soc: float = 0.5  # share of energy at start and (softly) at end of day


@dataclass(frozen=True)
class Penalties:
    """Order of priorities: serve all demand > keep reserve > use demand
    response > cheapest generation."""
    unserved_energy: float = 10_000.0  # EUR/MWh, value of lost load
    reserve_shortfall: float = 3_000.0  # EUR/MWh of missing operating reserve


@dataclass(frozen=True)
class System:
    thermal: dict[str, Thermal]
    storage: dict[str, Storage]
    interconnectors: dict[str, tuple[float, float]]  # name -> (import MW, forced outage rate)
    import_cost_eur_mwh: float
    demand_response_mw: float
    demand_response_cost: float
    reserve_mw: float  # operating margin: cover loss of the largest single infeed
    min_synchronous_mw: float  # grid stability: minimum spinning plant online
    snsp_limit: float  # max share of wind+imports+batteries in demand
    network_derate_mw: float  # capacity unusable due to transmission outages (adequacy only)
    hydro_mw_by_month: dict[int, float]  # run-of-river, not dispatchable
    penalties: Penalties = field(default_factory=Penalties)

    @property
    def import_capacity_mw(self) -> float:
        return sum(cap for cap, _ in self.interconnectors.values())

    def with_changes(self, **kw) -> "System":
        return replace(self, **kw)

    def with_thermal(self, name: str, **kw) -> "System":
        th = dict(self.thermal)
        th[name] = replace(th[name], **kw)
        return replace(self, thermal=th)

    def without_interconnector(self, name: str) -> "System":
        ic = dict(self.interconnectors)
        ic[name] = (0.0, ic[name][1])
        return replace(self, interconnectors=ic)


IRELAND_2026 = System(
    thermal={
        # [MAR] Whitegate, Aghada AD2, Poolbeg A+B, Great Island, Dublin Bay,
        # Tynagh, Huntstown 1+2 = 3,396 MW, FOR 13.3 %, ambient 2.9 %
        "gas_ccgt": Thermal(3_396, availability=0.85, cost_eur_mwh=95, ramp_mw_h=1_200, unit_size_mw=377),
        # [MAR] Aghada AT1/2/4, Rhode, Tawnaghmore, Edenderry OCGTs, Poolbeg PB7,
        # Ringsend IS3, Corduff FG2 (gas / distillate) = 786 MW, FOR 13.0 %
        "peakers": Thermal(786, availability=0.87, cost_eur_mwh=150, ramp_mw_h=786, unit_size_mw=65),
        # [MAR] Seal Rock CHP, Dublin Waste-to-Energy, Indaver, Edenderry biomass = 365 MW, FOR 17.1 %
        "chp_other": Thermal(365, availability=0.82, cost_eur_mwh=110, ramp_mw_h=150, unit_size_mw=61),
        # [SMO] Temporary Emergency Generation: North Wall 193, Huntstown DG1 50,
        # Shannonbridge 256, Tarbert 150 = 649 MW. Non-market: only when the
        # system would otherwise go into Alert.
        "teg_emergency": Thermal(649, availability=0.90, cost_eur_mwh=300, ramp_mw_h=649,
                                 unit_size_mw=162, emergency=True),
        # [SMO] Moneypoint retained units MP1-3, 3 x 250 MW on oil, long notice:
        # last resort after TEG.
        "moneypoint_reserve": Thermal(750, availability=0.80, cost_eur_mwh=350, ramp_mw_h=250,
                                      unit_size_mw=250, emergency=True),
    },
    storage={
        # [MAR] Turlough Hill 4 x 73 MW, FOR 3.4 %. Reservoir size: assumption (~5.5 h).
        "pumped_hydro": Storage(292, 1_600, efficiency=0.75, availability=0.966),
        # [MAR] 18 grid batteries = 652 MW / 718 MWh. [AIRAA] round trip 80 %,
        # state of charge 10-90 % (-> 575 MWh usable), charging limited to 50 % of output.
        "battery": Storage(652, 575, efficiency=0.80, charge_mw=326, availability=0.97),
    },
    # [SMO] EWIC 500 + Greenlink 500 from GB; [AIRAA] North-South tie NTC 300 MW.
    # Forced outage: EWIC 8.0 % [MAR]; Greenlink new, assume 5 %; HVAC tie 0 % [AIRAA].
    interconnectors={"EWIC": (500, 0.08), "Greenlink": (500, 0.05), "North-South": (300, 0.0)},
    import_cost_eur_mwh=120,  # assumption: GB prices usually near Irish gas cost
    # [MAR] 711 MW of demand side units registered, but only ~20.5 % available on average
    demand_response_mw=150,
    demand_response_cost=400,
    # [AIRAA] largest single infeed 500 MW until 2027 (700 MW after); [SMO] uses ~450-500 MW
    reserve_mw=500,
    min_synchronous_mw=1_400,  # assumption: EirGrid keeps a minimum set of large units online
    snsp_limit=0.75,  # EirGrid operational SNSP limit
    # [AIRAA] from 2025 EirGrid allows 350 MW for transmission outage planning
    network_derate_mw=350,
    # mean run-of-river hydro by month, measured from ENTSO-E 2023-2026
    hydro_mw_by_month={1: 135, 2: 122, 3: 106, 4: 91, 5: 39, 6: 24,
                       7: 29, 8: 40, 9: 46, 10: 83, 11: 97, 12: 130},
)

# [AIRAA] Ireland's reliability standard: loss of load expectation of 3 hours a year
LOLE_STANDARD_HOURS = 3.0
