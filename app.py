"""Ireland Power Dispatcher: interactive app.

Run (from the project root):
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from dispatcher import live  # noqa: E402
from dispatcher.dispatch.adequacy import wind_ratio_history  # noqa: E402
from dispatcher.dispatch.fleet import IRELAND_2026, LOLE_STANDARD_HOURS  # noqa: E402
from dispatcher.forecast.load_forecaster import load_data  # noqa: E402

st.set_page_config(page_title="Ireland Power Dispatcher", page_icon="⚡", layout="wide")
REPORTS = ROOT / "reports"
TZ = live.TZ
S = IRELAND_2026

ALERT_STYLE = {
    "GREEN": ("success", "Normal operation. Market plant, imports and renewables cover demand plus the 500 MW reserve."),
    "WATCH": ("warning", "Market plant alone can't cover demand + reserve in some hours: line up Temporary Emergency Generation."),
    "AMBER": ("error", "System Alert: reserve not covered even with emergency units. Warm Moneypoint, call demand response, request imports."),
    "RED": ("error", "System Emergency: demand may not be met even with every resource. Prepare controlled load reduction."),
}
ALERT_COLOR = {"GREEN": "#2e7d32", "WATCH": "#f9a825", "AMBER": "#ef6c00", "RED": "#c62828"}
# generation layers, bottom to top
LAYERS = [
    ("hydro", "Hydro", "#4f9fd6"),
    ("wind", "Wind", "#59a14f"),
    ("chp_other", "CHP / biomass / waste", "#a0cbe8"),
    ("gas_ccgt", "Gas CCGT", "#f28e2b"),
    ("imports", "Imports", "#9c7fc0"),
    ("storage_out", "Storage", "#1f5f99"),
    ("peakers", "Peakers", "#e15759"),
    ("teg_emergency", "Emergency TEG", "#8c2d04"),
    ("moneypoint_reserve", "Moneypoint (oil)", "#555555"),
    ("demand_response", "Demand response", "#ffbe7d"),
    ("unserved", "UNSERVED", "#ff0000"),
]


# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Loading history…")
def wind_ratios():
    return wind_ratio_history(load_data(), "2100-01-01")


@st.cache_data(show_spinner=False, ttl=3600)
def fetch(date: str) -> live.Inputs:
    return live.fetch_inputs(date)


@st.cache_resource(show_spinner=False)
def saved(date: str, mtime: float):
    return live.load_saved(date)


@st.cache_data(show_spinner=False, max_entries=200)
def run(inp_key: str, _inp: live.Inputs, system_key: str, _system, demand_factor: float, wind_factor: float):
    return live.compute(_inp, _system, demand_factor, wind_factor, n_futures=1000, wind_ratios=wind_ratios())


def local_time(h: pd.DataFrame) -> pd.Series:
    return pd.Series(h.index.tz_convert(TZ).tz_localize(None), index=h.index)


# ------------------------------------------------------------------ charts
def mix_chart(h: pd.DataFrame, height=340):
    d = h.copy()
    d["storage_out"] = sum(d[f"{s}_net"] for s in S.storage).clip(lower=0)
    d["time"] = local_time(d)
    keys = [k for k, _, _ in LAYERS if k in d and d[k].abs().sum() > 0.5]
    long = d.melt(id_vars="time", value_vars=keys, var_name="key", value_name="MW")
    names = {k: n for k, n, _ in LAYERS}
    long["source"] = long["key"].map(names)
    long["order"] = long["key"].map({k: i for i, (k, _, _) in enumerate(LAYERS)})
    color = alt.Color("source:N", sort=[names[k] for k in keys],
                      scale=alt.Scale(domain=[names[k] for k in keys],
                                      range=[c for k, _, c in LAYERS if k in keys]),
                      legend=alt.Legend(orient="right", title=None))
    area = alt.Chart(long).mark_area(opacity=0.9).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")),
        y=alt.Y("MW:Q", stack="zero", title="MW"),
        color=color, order="order:Q",
        tooltip=["source", alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("MW:Q", format=",.0f")])
    charging = (-sum(d[f"{s}_net"] for s in S.storage)).clip(lower=0)
    lines = pd.DataFrame({"time": d["time"], "Demand forecast": d["demand_forecast_mw"],
                          "Demand + storage charging": d["demand_forecast_mw"] + charging})
    ll = lines.melt("time", var_name="line", value_name="MW")
    line = alt.Chart(ll).mark_line(color="black").encode(
        x="time:T", y="MW:Q",
        strokeDash=alt.StrokeDash("line:N", legend=alt.Legend(orient="right", title=None),
                                  scale=alt.Scale(domain=["Demand forecast", "Demand + storage charging"],
                                                  range=[[1, 0], [4, 3]])),
        tooltip=["line", alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("MW:Q", format=",.0f")])
    return (area + line).resolve_scale(color="independent").properties(height=height)


def risk_chart(h: pd.DataFrame, height=260):
    d = pd.DataFrame({"time": local_time(h),
                      "Emergency units needed": h["p_teg_needed"],
                      "AMBER alert": h["p_amber"],
                      "Loss of load": h["p_loss_of_load"]})
    long = d.melt("time", var_name="risk", value_name="p")
    return alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")),
        y=alt.Y("p:Q", title="probability", axis=alt.Axis(format="%")),
        color=alt.Color("risk:N", scale=alt.Scale(domain=list(d.columns[1:]),
                                                  range=["#f9a825", "#ef6c00", "#c62828"]),
                        legend=alt.Legend(orient="bottom", columns=2, title=None)),
        tooltip=["risk", alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("p:Q", format=".1%")],
    ).properties(height=height)


def demand_chart(h: pd.DataFrame, height=260):
    d = pd.DataFrame({"time": local_time(h), "Our forecast": h["demand_forecast_mw"],
                      "EirGrid (as published)": h["eirgrid_demand_forecast_mw"],
                      "Wind forecast": h["wind_forecast_mw"]})
    long = d.melt("time", var_name="series", value_name="MW").dropna()
    return alt.Chart(long).mark_line().encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y("MW:Q"),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(d.columns[1:]),
                                                    range=["#1f77b4", "#999999", "#59a14f"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        strokeDash=alt.condition("datum.series == 'EirGrid (as published)'", alt.value([4, 3]), alt.value([1, 0])),
        tooltip=["series", alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("MW:Q", format=",.0f")],
    ).properties(height=height)


# ------------------------------------------------------------------ blocks
def kpis(h: pd.DataFrame, base: pd.DataFrame | None = None):
    def delta(col, agg, fmt, tol=0.5):
        if base is None:
            return None
        v = agg(h[col]) - agg(base[col])
        return None if abs(v) < tol else fmt(v)
    peak_i = h["demand_forecast_mw"].idxmax()
    c = st.columns(3) + st.columns(3)
    c[0].metric("Peak demand", f"{h['demand_forecast_mw'].max():,.0f} MW",
                delta("demand_forecast_mw", pd.Series.max, lambda v: f"{v:+,.0f} MW"), delta_color="inverse",
                help=f"at {peak_i.tz_convert(TZ):%H:%M}")
    c[1].metric("Lowest wind", f"{h['wind_forecast_mw'].min():,.0f} MW",
                delta("wind_forecast_mw", pd.Series.min, lambda v: f"{v:+,.0f} MW"))
    c[2].metric("P(emergency units), worst hour", f"{h['p_teg_needed'].max():.0%}",
                delta("p_teg_needed", pd.Series.max, lambda v: f"{v * 100:+.0f} pts", 0.005), delta_color="inverse")
    c[3].metric("P(AMBER), worst hour", f"{h['p_amber'].max():.0%}",
                delta("p_amber", pd.Series.max, lambda v: f"{v * 100:+.0f} pts", 0.005), delta_color="inverse")
    c[4].metric("Unserved energy (plan)", f"{h['unserved'].sum():,.0f} MWh",
                delta("unserved", pd.Series.sum, lambda v: f"{v:+,.0f} MWh"), delta_color="inverse",
                help="Load shedding the optimiser can't avoid with every resource")
    c[5].metric("Fuel + import cost", f"€{h['fuel_cost_eur'].sum() / 1e6:,.2f} m",
                delta("fuel_cost_eur", pd.Series.sum, lambda v: f"€{v / 1e6:+,.2f} m", 5_000), delta_color="inverse")


ALERT_HELP = ("The alert follows EirGrid's adequacy rules: expected plant availability, 350 MW held back for "
              "transmission outages, 1-hour batteries counted at 40 %. The generation plan is the optimiser's "
              "best schedule, which can shift storage through the day, so it may avoid load shedding the alert "
              "warns about; the shortage probabilities add random breakdowns and forecast errors.")


def alert_banner(level: str, prefix=""):
    kind, text = ALERT_STYLE[level]
    getattr(st, kind)(f"**{prefix}{level}**: {text}")
    st.caption(ALERT_HELP)


def hourly_table(h: pd.DataFrame):
    t = pd.DataFrame({
        "time": h.index.tz_convert(TZ).strftime("%H:%M"),
        "alert": h["alert"].to_numpy(),
        "demand MW": h["demand_forecast_mw"].round(0).to_numpy(),
        "wind MW": h["wind_forecast_mw"].round(0).to_numpy(),
        "margin MW": h["margin_mw"].round(0).to_numpy(),
        "P(emergency)": h["p_teg_needed"].to_numpy(),
        "P(AMBER)": h["p_amber"].to_numpy(),
        "P(loss of load)": h["p_loss_of_load"].to_numpy(),
        "emergency MW": (h["teg_emergency"] + h["moneypoint_reserve"]).round(0).to_numpy(),
        "unserved MW": h["unserved"].round(0).to_numpy(),
        "price €/MWh": h["marginal_price"].round(0).to_numpy(),
    })
    st.dataframe(
        t.style.map(lambda v: f"background-color: {ALERT_COLOR[v]}; color: white", subset=["alert"])
         .format({"P(emergency)": "{:.1%}", "P(AMBER)": "{:.1%}", "P(loss of load)": "{:.2%}",
                  "demand MW": "{:,.0f}", "wind MW": "{:,.0f}", "margin MW": "{:,.0f}",
                  "emergency MW": "{:,.0f}", "unserved MW": "{:,.0f}", "price €/MWh": "{:,.0f}"}),
        hide_index=True, width="stretch", height=600)


# ------------------------------------------------------------------ sidebar: which day
st.sidebar.title("⚡ Ireland Power Dispatcher")
st.sidebar.caption("Day-ahead dispatch and shortage early warning for the Republic of Ireland, as seen by the grid operator.")

saved_dates = live.saved_plans()
mode = st.sidebar.radio("Day to plan", ["Latest saved plan", "Plan a new day"],
                        index=0 if saved_dates else 1,
                        help="Saved plans come from the daily scheduled run (scripts/plan_tomorrow.py).")
inputs, input_key = None, ""
if mode == "Latest saved plan" and saved_dates:
    date = st.sidebar.selectbox("Saved plans", saved_dates)
    mtime = (live.OUT / f"plan_{date}.parquet").stat().st_mtime
    _, inputs, meta = saved(date, mtime)
    input_key = f"saved|{date}|{mtime}"
    st.sidebar.caption(f"Created {meta.get('created', '?').replace('T', ' ')}")
else:
    tomorrow = (pd.Timestamp.now(tz=TZ) + pd.Timedelta(days=1)).date()
    pick = st.sidebar.date_input("Date", tomorrow, max_value=tomorrow + pd.Timedelta(days=1),
                                 min_value=tomorrow - pd.Timedelta(days=80))
    if st.sidebar.button("Download data and plan", type="primary"):
        with st.spinner(f"Downloading ENTSO-E demand, EirGrid forecasts and weather for {pick}…"):
            try:
                st.session_state["inputs"] = fetch(str(pick))
                st.session_state["input_key"] = f"live|{pick}|{pd.Timestamp.now()}"
            except Exception as exc:
                st.sidebar.error(f"Could not plan {pick}: {exc}")
    inputs = st.session_state.get("inputs")
    input_key = st.session_state.get("input_key", "")
    if inputs is not None and st.sidebar.button("Save this plan"):
        live.save(live.compute(inputs, wind_ratios=wind_ratios()))
        st.sidebar.success("Saved to reports/live/")

if inputs is None:
    st.info("Choose **Plan a new day** in the sidebar and press **Download data and plan**.")
    st.stop()

base = run(input_key, inputs, "base", S, 1.0, 1.0)
h = base.hourly

tab_plan, tab_whatif, tab_backtest, tab_fleet = st.tabs(
    ["📅 Day-ahead plan", "🧪 What-if", "📈 Backtest year", "🏭 Fleet & assumptions"])

# ------------------------------------------------------------------ plan
with tab_plan:
    st.header(f"{base.day:%A %d %B %Y}")
    alert_banner(base.alert, "Day alert: ")
    kpis(h)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Generation plan")
        st.altair_chart(mix_chart(h), width="stretch")
    with right:
        st.subheader("Shortage probability by hour")
        st.altair_chart(risk_chart(h), width="stretch")
        exp = (f"Expected over the day: emergency units **{h['p_teg_needed'].sum():.1f} h**, "
               f"AMBER **{h['p_amber'].sum():.2f} h**, loss of load **{h['p_loss_of_load'].sum():.3f} h** "
               f"(Ireland's standard: {LOLE_STANDARD_HOURS:.0f} h per *year*).")
        st.markdown(exp)
    st.subheader("Forecasts")
    st.altair_chart(demand_chart(h), width="stretch")
    st.caption(f"Wind forecast source: {h.attrs.get('wind_source', '')}. "
               "EirGrid's published demand forecast usually runs about 300 MW high.")
    with st.expander("Hour by hour", expanded=False):
        hourly_table(h)
    if base.notes:
        with st.expander("Data notes"):
            for n in base.notes:
                st.write("• " + n)
    st.download_button("Download plan (CSV)", h.round(3).to_csv().encode(),
                       f"plan_{base.day:%Y-%m-%d}.csv", "text/csv")

# ------------------------------------------------------------------ what-if
with tab_whatif:
    st.header(f"What-if on {base.day:%d %B %Y}")
    st.caption("Change the forecasts or take resources away; the optimiser re-plans the day and the risk "
               "model re-runs 1,000 futures. Compared with the base plan.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Weather and demand**")
        d_pct = st.slider("Demand vs forecast (cold snap)", -10, 20, 0, 1, format="%+d%%")
        w_pct = st.slider("Wind vs forecast", -100, 50, 0, 5, format="%+d%%")
    with c2:
        st.markdown("**Generation**")
        ccgt_out = st.slider("CCGT capacity lost (MW)", 0, 1700, 0, 425,
                             help="Large CCGT units are ~400-450 MW each")
        peak_out = st.slider("Peakers lost (MW)", 0, 786, 0, 65)
        teg_off = st.toggle("Temporary Emergency Generation unavailable")
        mp_off = st.toggle("Moneypoint not available in time")
    with c3:
        st.markdown("**Interconnectors and demand response**")
        ics = {name: st.toggle(f"{name} out ({cap:.0f} MW)") for name, (cap, _) in S.interconnectors.items()}
        dr_off = st.toggle("No demand response")
        reserve = st.slider("Operating reserve (MW)", 300, 700, int(S.reserve_mw), 50,
                            help="EirGrid plans ~500 MW (largest single infeed); 700 MW after 2027")

    system = S.with_thermal("gas_ccgt", capacity_mw=S.thermal["gas_ccgt"].capacity_mw - ccgt_out)
    system = system.with_thermal("peakers", capacity_mw=S.thermal["peakers"].capacity_mw - peak_out)
    if teg_off:
        system = system.with_thermal("teg_emergency", availability=0.0, capacity_mw=0.0)
    if mp_off:
        system = system.with_thermal("moneypoint_reserve", availability=0.0, capacity_mw=0.0)
    for name, off in ics.items():
        if off:
            system = system.without_interconnector(name)
    if dr_off:
        system = system.with_changes(demand_response_mw=0.0)
    system = system.with_changes(reserve_mw=float(reserve))

    key = f"{ccgt_out}|{peak_out}|{teg_off}|{mp_off}|{sorted(ics.items())}|{dr_off}|{reserve}"
    with st.spinner("Re-planning…"):
        w = run(input_key, inputs, key, system,
                1 + d_pct / 100, 1 + w_pct / 100)
    wh = w.hourly
    alert_banner(w.alert, "Scenario alert: ")
    kpis(wh, base=h)
    if wh["unserved"].sum() > 0.5:
        worst = wh["unserved"].idxmax()
        st.error(f"Load shedding needed: {wh['unserved'].sum():,.0f} MWh over "
                 f"{int((wh['unserved'] > 1).sum())} h, worst {wh['unserved'].max():,.0f} MW at "
                 f"{worst.tz_convert(TZ):%H:%M}.")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Scenario generation plan")
        st.altair_chart(mix_chart(wh), width="stretch")
    with right:
        st.subheader("Scenario shortage probability")
        st.altair_chart(risk_chart(wh), width="stretch")
    used = {n: wh[k].sum() for k, n, _ in LAYERS if k in wh and k in
            ("peakers", "teg_emergency", "moneypoint_reserve", "imports", "demand_response", "unserved")}
    was = {n: h[k].sum() for k, n, _ in LAYERS if k in h and n in used}
    used["Reserve shortfall"] = wh["reserve_shortfall"].sum()
    was["Reserve shortfall"] = h["reserve_shortfall"].sum()
    st.subheader("Resources used")
    st.dataframe(pd.DataFrame({"base plan MWh": was, "scenario MWh": used}).round(0),
                 width="content")

# ------------------------------------------------------------------ backtest
with tab_backtest:
    st.header("Backtest: Dec 2025 – Nov 2026")
    st.caption("Each day planned with only what was known the day before, then compared with what happened.")
    m = pd.read_csv(REPORTS / "load_forecast_metrics.csv")
    m.columns = ["forecast", "subset", "MAE MW", "RMSE MW", "MAPE %", "bias MW", "hours"]
    daily = pd.read_csv(REPORTS / "dispatch_daily_risk.csv", index_col=0, parse_dates=True)
    year = pd.read_parquet(REPORTS / "dispatch_test_year.parquet",
                           columns=["p_teg_needed", "p_amber", "p_loss_of_load", "p_loss_of_load_market"])
    c = st.columns(4)
    ours = m[(m.forecast.str.startswith("Our")) & (m.subset == "all hours")]["MAPE %"].iloc[0]
    eg = m[(m.forecast.str.contains("fair")) & (m.subset == "all hours")]["MAPE %"].iloc[0]
    c[0].metric("Demand forecast error", f"{ours:.2f}%", f"{ours - eg:+.2f} pts vs EirGrid (bias-corrected)",
                delta_color="inverse")
    c[1].metric("LOLE, market plant only", f"{year['p_loss_of_load_market'].sum():.1f} h",
                f"standard {LOLE_STANDARD_HOURS:.0f} h", delta_color="off")
    c[2].metric("LOLE, with emergency units", f"{year['p_loss_of_load'].sum():.2f} h")
    c[3].metric("Hours needing emergency units", f"{year['p_teg_needed'].sum():.0f} h")
    dd = daily.reset_index().rename(columns={daily.index.name or "index": "date"})
    dd = dd.rename(columns={dd.columns[0]: "date"})
    long = dd.melt(["date", "peak_load", "max_price"], value_vars=["p_teg_needed", "p_amber"],
                   var_name="risk", value_name="p")
    long["risk"] = long["risk"].map({"p_teg_needed": "Emergency units needed", "p_amber": "AMBER alert"})
    st.subheader("Worst-hour shortage probability, each day")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("date:T", title=None), y=alt.Y("p:Q", stack=None, axis=alt.Axis(format="%"), title=None),
        color=alt.Color("risk:N", scale=alt.Scale(range=["#ef6c00", "#f9a825"]), legend=alt.Legend(orient="bottom", title=None)),
        opacity=alt.value(0.8),
        tooltip=[alt.Tooltip("date:T"), "risk", alt.Tooltip("p:Q", format=".0%"),
                 alt.Tooltip("peak_load:Q", format=",.0f"), alt.Tooltip("max_price:Q", format=",.0f")],
    ).properties(height=280), width="stretch")
    st.subheader("Forecast accuracy")
    st.dataframe(m.round(2), hide_index=True, width="stretch")
    st_path = REPORTS / "stress_test.csv"
    if st_path.exists():
        st.subheader("Stress test on the riskiest day")
        stt = pd.read_csv(st_path, index_col=0)
        st.dataframe(stt[["peakers_MWh", "TEG_MWh", "Moneypoint_MWh", "imports_MWh", "DR_hours",
                          "unserved_MWh", "worst_hour"]].round(0), width="stretch")

# ------------------------------------------------------------------ fleet
with tab_fleet:
    st.header("Fleet and assumptions (winter 2025/26)")
    rows = [{"resource": k, "type": "emergency (non-market)" if t.emergency else "thermal",
             "capacity MW": t.capacity_mw, "availability": t.availability,
             "cost €/MWh": t.cost_eur_mwh} for k, t in S.thermal.items()]
    rows += [{"resource": k, "type": "storage", "capacity MW": s.power_mw, "availability": s.availability,
              "cost €/MWh": None, "energy MWh": s.energy_mwh} for k, s in S.storage.items()]
    rows += [{"resource": k, "type": "interconnector", "capacity MW": c, "availability": 1 - p,
              "cost €/MWh": S.import_cost_eur_mwh} for k, (c, p) in S.interconnectors.items()]
    rows += [{"resource": "demand response", "type": "demand side", "capacity MW": S.demand_response_mw,
              "availability": 1.0, "cost €/MWh": S.demand_response_cost}]
    fleet = pd.DataFrame(rows)
    fleet["availability"] = fleet["availability"].map("{:.1%}".format)
    st.dataframe(fleet, hide_index=True, width="stretch")
    st.markdown(f"""
- **Operating reserve** {S.reserve_mw:.0f} MW (largest single infeed) · **SNSP limit** {S.snsp_limit:.0%} ·
  **minimum conventional plant online** {S.min_synchronous_mw:,.0f} MW · **transmission outage allowance** {S.network_derate_mw:.0f} MW
- **Alert levels** follow EirGrid's System Margins Outlook: WATCH = Temporary Emergency Generation needed,
  AMBER = reserve not covered even with it, RED = demand not covered with every resource.
- **Sources:** EirGrid Monthly Availability Report (Aug 2025), System Margins Outlook (22 Dec 2025),
  All-Island Resource Adequacy Assessment 2025-2034 inputs. Fuel and import costs, the pumped-hydro
  reservoir size and the minimum conventional plant are modelling assumptions.
- **Demand forecast:** LightGBM, trained on ENTSO-E demand and Open-Meteo weather forecasts (Jan 2023 – Nov 2026).
""")
