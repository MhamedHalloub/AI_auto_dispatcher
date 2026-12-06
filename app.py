"""Ireland Power Dispatcher: interactive app.

Run (from the project root):
    streamlit run app.py
"""

from __future__ import annotations

import html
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

st.set_page_config(page_title="Ireland Power Dispatcher", layout="wide", initial_sidebar_state="expanded")
REPORTS = ROOT / "reports"
TZ = live.TZ
S = IRELAND_2026

# ------------------------------------------------------------------ design tokens
INK, INK_2, GRID, AXIS, SURFACE, PAGE, LINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#f6f6f4", "rgba(11,11,11,0.10)"
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
LEVEL = {  # alert level -> (status colour, short action)
    "GREEN": (STATUS["good"], "Normal operation"),
    "WATCH": (STATUS["warning"], "Line up Temporary Emergency Generation"),
    "AMBER": (STATUS["serious"], "System Alert: warm Moneypoint, call demand response, request imports"),
    "RED": (STATUS["critical"], "System Emergency: prepare controlled load reduction"),
}
LEVEL_TEXT = {
    "GREEN": "Market plant, imports and renewables cover demand plus the 500 MW reserve in every hour.",
    "WATCH": "In some hours market plant alone can't cover demand plus reserve; emergency units are needed to stay out of Alert.",
    "AMBER": "In some hours the reserve isn't covered even with emergency units.",
    "RED": "In some hours demand isn't covered even with every resource.",
}
# generation layers, bottom to top. Colours in this order pass the colour-blind
# checks for adjacent layers (dataviz validator: worst adjacent CVD dE 16.8).
LAYERS = [
    ("base_other", "Hydro, CHP, biomass", "#008a17"),
    ("wind", "Wind", "#00b894"),
    ("gas_ccgt", "Gas CCGT", "#257de0"),
    ("imports", "Imports", "#f47230"),
    ("storage_out", "Storage", "#6a4ce2"),
    ("peakers", "Peakers", "#f2a600"),
    ("emergency", "Emergency & demand response", "#ee7fac"),
    ("unserved", "Unserved", STATUS["critical"]),
]
RISKS = [("p_teg_needed", "Emergency units needed", STATUS["warning"]),
         ("p_amber", "AMBER alert", STATUS["serious"]),
         ("p_loss_of_load", "Loss of load", STATUS["critical"])]

st.markdown(f"""
<style>
  #MainMenu, header [data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display: none !important; }}
  header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
  .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }}
  html, body, [class*="css"] {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }}
  h1, h2, h3 {{ font-weight: 600 !important; letter-spacing: -0.01em; color: {INK}; }}
  h3 {{ font-size: 1.0rem !important; margin: 1.2rem 0 0.2rem 0 !important; }}
  [data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
  [data-testid="stSidebar"] h1 {{ font-size: 1.05rem !important; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {LINE}; }}
  .stTabs [data-baseweb="tab"] {{ padding: 0 0 0.5rem 0; font-weight: 500; }}

  .ipd-top {{ display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
             flex-wrap: wrap; margin-bottom: 0.9rem; }}
  .ipd-eyebrow {{ font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: {INK_2}; }}
  .ipd-day {{ font-size: 1.6rem; font-weight: 600; color: {INK}; line-height: 1.2; }}
  .ipd-status {{ display: flex; align-items: center; gap: 0.75rem; padding: 0.7rem 1rem;
                background: {SURFACE}; border: 1px solid {LINE}; border-left: 4px solid var(--lvl);
                border-radius: 6px; margin-bottom: 1rem; }}
  .ipd-pill {{ font-weight: 700; font-size: 0.8rem; letter-spacing: 0.06em; padding: 0.15rem 0.55rem;
              border-radius: 4px; background: var(--lvl); color: var(--lvl-ink); white-space: nowrap; }}
  .ipd-status b {{ color: {INK}; }}
  .ipd-status span.t {{ color: {INK_2}; font-size: 0.9rem; }}

  .ipd-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
               background: {SURFACE}; border: 1px solid {LINE}; border-radius: 6px; margin-bottom: 0.4rem; }}
  .ipd-stat {{ padding: 0.75rem 1rem; border-right: 1px solid {LINE}; }}
  .ipd-stat:last-child {{ border-right: none; }}
  .ipd-stat .l {{ font-size: 0.78rem; color: {INK_2}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .ipd-stat .v {{ font-size: 1.45rem; font-weight: 600; color: {INK}; margin-top: 0.15rem; }}
  .ipd-stat .s {{ font-size: 0.78rem; color: {INK_2}; margin-top: 0.1rem; font-variant-numeric: tabular-nums; }}
  .ipd-stat .s.up {{ color: #b3261e; }} .ipd-stat .s.down {{ color: #006c10; }}
  .ipd-note {{ color: {INK_2}; font-size: 0.85rem; }}
</style>
""", unsafe_allow_html=True)


@alt.theme.register("ipd", enable=True)
def _theme():
    return alt.theme.ThemeConfig({"config": {
        "background": SURFACE,
        "font": "system-ui, -apple-system, Segoe UI, sans-serif",
        "view": {"stroke": None},
        "axis": {"labelColor": INK_2, "titleColor": INK_2, "gridColor": GRID, "domainColor": AXIS,
                 "tickColor": AXIS, "labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": 400},
        "axisX": {"grid": False},
        "legend": {"labelColor": INK, "labelFontSize": 12, "symbolType": "square", "symbolSize": 120,
                   "orient": "top", "direction": "horizontal", "title": None, "columnPadding": 14,
                   "labelLimit": 220},
        "line": {"strokeWidth": 2},
    }})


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


def grouped(h: pd.DataFrame) -> pd.DataFrame:
    d = h.copy()
    d["storage_out"] = sum(d[f"{s}_net"] for s in S.storage).clip(lower=0)
    d["base_other"] = d["hydro"] + d["chp_other"]
    d["emergency"] = d["teg_emergency"] + d["moneypoint_reserve"] + d["demand_response"]
    return d


# ------------------------------------------------------------------ charts
X_HOURS = alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M", labelAngle=0, tickCount=8))


def mix_chart(h: pd.DataFrame, height=320):
    d = grouped(h)
    d["time"] = local_time(d)
    keys = [k for k, _, _ in LAYERS if d[k].abs().sum() > 0.5]
    names = {k: n for k, n, _ in LAYERS}
    long = d.melt(id_vars="time", value_vars=keys, var_name="key", value_name="MW")
    long["source"] = long["key"].map(names)
    long["order"] = long["key"].map({k: i for i, (k, _, _) in enumerate(LAYERS)})
    area = alt.Chart(long).mark_area(stroke=SURFACE, strokeWidth=1, interpolate="step-after").encode(
        x=X_HOURS,
        y=alt.Y("MW:Q", stack="zero", title="MW", axis=alt.Axis(format=",.0f")),
        color=alt.Color("source:N", sort=[names[k] for k in keys],
                        scale=alt.Scale(domain=[names[k] for k in keys],
                                        range=[c for k, _, c in LAYERS if k in keys])),
        order="order:Q",
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="hour"), "source",
                 alt.Tooltip("MW:Q", format=",.0f")])
    demand = pd.DataFrame({"time": d["time"], "MW": d["demand_forecast_mw"]})
    line = alt.Chart(demand).mark_line(color=INK, strokeWidth=2, interpolate="step-after").encode(
        x="time:T", y="MW:Q",
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="hour"),
                 alt.Tooltip("MW:Q", format=",.0f", title="demand forecast")])
    return (area + line).properties(height=height)


def risk_chart(h: pd.DataFrame, height=320):
    d = pd.DataFrame({"time": local_time(h), **{n: h[k] for k, n, _ in RISKS}})
    long = d.melt("time", var_name="risk", value_name="p")
    return alt.Chart(long).mark_line(interpolate="step-after").encode(
        x=X_HOURS,
        y=alt.Y("p:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("risk:N", sort=[n for _, n, _ in RISKS],
                        scale=alt.Scale(domain=[n for _, n, _ in RISKS], range=[c for _, _, c in RISKS]),
                        legend=alt.Legend(symbolType="stroke", symbolStrokeWidth=3, columns=2)),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="hour"), "risk",
                 alt.Tooltip("p:Q", format=".1%", title="probability")],
    ).properties(height=height)


def demand_chart(h: pd.DataFrame, height=220):
    d = pd.DataFrame({"time": local_time(h), "Our forecast": h["demand_forecast_mw"],
                      "EirGrid, as published": h["eirgrid_demand_forecast_mw"]})
    long = d.melt("time", var_name="series", value_name="MW").dropna()
    return alt.Chart(long).mark_line().encode(
        x=X_HOURS, y=alt.Y("MW:Q", title="MW", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(d.columns[1:]), range=["#257de0", "#9c9c9c"]),
                        legend=alt.Legend(symbolType="stroke", symbolStrokeWidth=3)),
        strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=list(d.columns[1:]), range=[[1, 0], [5, 3]]),
                                  legend=None),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="hour"), "series", alt.Tooltip("MW:Q", format=",.0f")],
    ).properties(height=height)


# ------------------------------------------------------------------ blocks
def header(day: pd.Timestamp, eyebrow: str):
    st.markdown(f'<div class="ipd-top"><div><div class="ipd-eyebrow">{html.escape(eyebrow)}</div>'
                f'<div class="ipd-day">{day:%A} {day.day} {day:%B %Y}</div></div></div>',
                unsafe_allow_html=True)


def status_strip(level: str, h: pd.DataFrame):
    color, action = LEVEL[level]
    ink = "#0b0b0b" if level in ("WATCH", "AMBER") else "#ffffff"
    worst = h["p_teg_needed"].idxmax()
    when = f" Highest risk at {worst.tz_convert(TZ):%H:%M}." if h["p_teg_needed"].max() > 0.005 else ""
    st.markdown(
        f'<div class="ipd-status" style="--lvl:{color};--lvl-ink:{ink}">'
        f'<span class="ipd-pill">{level}</span><div><b>{html.escape(action)}</b><br>'
        f'<span class="t">{html.escape(LEVEL_TEXT[level])}{when}</span></div></div>',
        unsafe_allow_html=True)


def stats(h: pd.DataFrame, base: pd.DataFrame | None = None):
    peak_t = h["demand_forecast_mw"].idxmax().tz_convert(TZ)
    items = [
        ("Peak demand", f"{h['demand_forecast_mw'].max():,.0f} MW", f"at {peak_t:%H:%M}",
         "demand_forecast_mw", "max", lambda v: f"{v:+,.0f} MW", 0.5),
        ("Lowest wind", f"{h['wind_forecast_mw'].min():,.0f} MW", h.attrs.get("wind_source", ""),
         "wind_forecast_mw", "min", lambda v: f"{v:+,.0f} MW", 0.5),
        ("Emergency units", f"{h['p_teg_needed'].max():.0%}", "chance at worst hour",
         "p_teg_needed", "max", lambda v: f"{v * 100:+.0f} pts", 0.005),
        ("AMBER alert", f"{h['p_amber'].max():.0%}", "chance at worst hour",
         "p_amber", "max", lambda v: f"{v * 100:+.0f} pts", 0.005),
        ("Load shed in plan", f"{h['unserved'].sum():,.0f} MWh", "after every resource",
         "unserved", "sum", lambda v: f"{v:+,.0f} MWh", 0.5),
        ("Fuel and imports", f"€{h['fuel_cost_eur'].sum() / 1e6:,.2f} m", "planned cost",
         "fuel_cost_eur", "sum", lambda v: f"€{v / 1e6:+,.2f} m", 5_000),
    ]
    cells = []
    for label, value, sub, col, agg, fmt, tol in items:
        cls = ""
        if base is not None:
            v = getattr(h[col], agg)() - getattr(base[col], agg)()
            if abs(v) >= tol:
                worse = v < 0 if col == "wind_forecast_mw" else v > 0
                sub, cls = f"{fmt(v)} vs base", ("up" if worse else "down")
            else:
                sub = "same as base"
        cells.append(f'<div class="ipd-stat"><div class="l">{label}</div><div class="v">{value}</div>'
                     f'<div class="s {cls}">{html.escape(sub)}</div></div>')
    st.markdown(f'<div class="ipd-stats">{"".join(cells)}</div>', unsafe_allow_html=True)


def hourly_table(h: pd.DataFrame):
    g = grouped(h)
    t = pd.DataFrame({
        "hour": h.index.tz_convert(TZ).strftime("%H:%M"),
        "alert": h["alert"].to_numpy(),
        "demand MW": h["demand_forecast_mw"].to_numpy(),
        "wind MW": h["wind_forecast_mw"].to_numpy(),
        "margin MW": h["margin_mw"].to_numpy(),
        "P(emergency)": h["p_teg_needed"].to_numpy(),
        "P(AMBER)": h["p_amber"].to_numpy(),
        "P(loss of load)": h["p_loss_of_load"].to_numpy(),
        "emergency MW": g["emergency"].to_numpy(),
        "unserved MW": h["unserved"].to_numpy(),
        "price €/MWh": h["marginal_price"].to_numpy(),
    })
    tint = {k: c for k, (c, _) in LEVEL.items()}
    st.dataframe(
        t.style.map(lambda v: f"color: {INK}; font-weight: 600; box-shadow: inset 4px 0 0 {tint[v]}", subset=["alert"])
         .format({"P(emergency)": "{:.1%}", "P(AMBER)": "{:.1%}", "P(loss of load)": "{:.2%}",
                  "demand MW": "{:,.0f}", "wind MW": "{:,.0f}", "margin MW": "{:,.0f}",
                  "emergency MW": "{:,.0f}", "unserved MW": "{:,.0f}", "price €/MWh": "{:,.0f}"}),
        hide_index=True, width="stretch", height=420)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Ireland Power Dispatcher")
st.sidebar.caption("Day-ahead dispatch and shortage early warning for the Republic of Ireland.")

saved_dates = live.saved_plans()
mode = st.sidebar.segmented_control("Source", ["Saved plan", "New plan"],
                                    default="Saved plan" if saved_dates else "New plan",
                                    help="Saved plans come from the daily scheduled run (scripts/plan_tomorrow.py).")
inputs, input_key = None, ""
if mode == "Saved plan" and saved_dates:
    date = st.sidebar.selectbox("Day", saved_dates)
    mtime = (live.OUT / f"plan_{date}.parquet").stat().st_mtime
    _, inputs, meta = saved(date, mtime)
    input_key = f"saved|{date}|{mtime}"
    st.sidebar.caption(f"Planned {meta.get('created', '?').replace('T', ' ')[:16]} UTC")
else:
    tomorrow = (pd.Timestamp.now(tz=TZ) + pd.Timedelta(days=1)).date()
    pick = st.sidebar.date_input("Day", tomorrow, max_value=tomorrow + pd.Timedelta(days=1),
                                 min_value=tomorrow - pd.Timedelta(days=80))
    if st.sidebar.button("Download data and plan", type="primary", width="stretch"):
        with st.spinner(f"Downloading demand, EirGrid forecasts and weather for {pick}…"):
            try:
                st.session_state["inputs"] = fetch(str(pick))
                st.session_state["input_key"] = f"live|{pick}|{pd.Timestamp.now()}"
            except Exception as exc:
                st.sidebar.error(f"Could not plan {pick}: {exc}")
    inputs = st.session_state.get("inputs")
    input_key = st.session_state.get("input_key", "")
    if inputs is not None and st.sidebar.button("Save this plan", width="stretch"):
        live.save(live.compute(inputs, wind_ratios=wind_ratios()))
        st.sidebar.success("Saved to reports/live/")

st.sidebar.divider()
st.sidebar.caption("Data: ENTSO-E Transparency Platform, EirGrid, Open-Meteo.")

if inputs is None:
    st.markdown("### No plan loaded")
    st.markdown('<p class="ipd-note">Pick <b>New plan</b> in the sidebar, choose a day and press '
                '<b>Download data and plan</b>.</p>', unsafe_allow_html=True)
    st.stop()

base = run(input_key, inputs, "base", S, 1.0, 1.0)
h = base.hourly

tab_plan, tab_whatif, tab_backtest, tab_fleet = st.tabs(["Day-ahead plan", "What-if", "Backtest", "Fleet"])

# ------------------------------------------------------------------ plan
with tab_plan:
    header(base.day, "Day-ahead plan · Republic of Ireland")
    status_strip(base.alert, h)
    stats(h)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### Generation plan")
        st.altair_chart(mix_chart(h), width="stretch")
    with right:
        st.markdown("### Shortage probability")
        st.altair_chart(risk_chart(h), width="stretch")
    st.markdown(
        f'<p class="ipd-note">Expected over the day: emergency units {h["p_teg_needed"].sum():.1f} h, '
        f'AMBER {h["p_amber"].sum():.2f} h, loss of load {h["p_loss_of_load"].sum():.3f} h. '
        f'Ireland\'s standard is {LOLE_STANDARD_HOURS:.0f} h of loss of load per year. '
        'Probabilities come from 1,000 simulated futures with random plant breakdowns, interconnector faults '
        'and forecast errors.</p>', unsafe_allow_html=True)
    st.markdown("### Demand forecast")
    st.altair_chart(demand_chart(h), width="stretch")
    st.markdown('<p class="ipd-note">EirGrid\'s published forecast usually runs about 300 MW high '
                '(it doesn\'t net off rooftop solar).</p>', unsafe_allow_html=True)
    with st.expander("Hour by hour"):
        hourly_table(h)
        st.download_button("Download CSV", h.round(3).to_csv().encode(), f"plan_{base.day:%Y-%m-%d}.csv", "text/csv")
    with st.expander("How the alert is set"):
        st.markdown(
            "The alert follows EirGrid's System Margins Outlook rules, with expected plant availability, "
            "350 MW held back for transmission outages and 1-hour batteries counted at 40 %. "
            "The generation plan is the optimiser's cheapest schedule that keeps the lights on first, and it "
            "can move storage through the day, so it sometimes avoids load shedding that a RED alert warns about.")
        if base.notes:
            st.markdown("**Data notes**\n" + "\n".join(f"- {n}" for n in base.notes))

# ------------------------------------------------------------------ what-if
with tab_whatif:
    header(base.day, "What-if · re-planned against the base plan")
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown("### Weather and demand")
        d_pct = st.slider("Demand vs forecast", -10, 20, 0, 1, format="%+d%%")
        w_pct = st.slider("Wind vs forecast", -100, 50, 0, 5, format="%+d%%")
        reserve = st.slider("Operating reserve (MW)", 300, 700, int(S.reserve_mw), 50,
                            help="EirGrid plans ~500 MW, the largest single infeed; 700 MW after 2027")
    with c2:
        st.markdown("### Generation")
        ccgt_out = st.slider("CCGT capacity lost (MW)", 0, 1700, 0, 425, help="Large CCGT units are 400-450 MW each")
        peak_out = st.slider("Peakers lost (MW)", 0, 786, 0, 65)
        teg_off = st.toggle("No Temporary Emergency Generation")
        mp_off = st.toggle("Moneypoint not ready in time")
    with c3:
        st.markdown("### Interconnectors and demand")
        ics = {name: st.toggle(f"{name} out ({cap:.0f} MW)") for name, (cap, _) in S.interconnectors.items()}
        dr_off = st.toggle("No demand response")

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
    w = run(input_key, inputs, key, system, 1 + d_pct / 100, 1 + w_pct / 100)
    wh = w.hourly
    st.markdown("### Scenario")
    status_strip(w.alert, wh)
    stats(wh, base=h)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### Generation plan")
        st.altair_chart(mix_chart(wh), width="stretch")
    with right:
        st.markdown("### Shortage probability")
        st.altair_chart(risk_chart(wh), width="stretch")
    gb, gw = grouped(h), grouped(wh)
    rows = {n: (gb[k].sum(), gw[k].sum()) for k, n, _ in LAYERS}
    rows["Reserve shortfall"] = (h["reserve_shortfall"].sum(), wh["reserve_shortfall"].sum())
    used = pd.DataFrame(rows, index=["base MWh", "scenario MWh"]).T
    used["change MWh"] = used["scenario MWh"] - used["base MWh"]
    st.markdown("### Energy by source")
    st.dataframe(used.style.format("{:,.0f}"), width="content")

# ------------------------------------------------------------------ backtest
with tab_backtest:
    st.markdown('<div class="ipd-top"><div><div class="ipd-eyebrow">Backtest · each day planned with only '
                'what was known the day before</div><div class="ipd-day">Dec 2025 – Nov 2026</div></div></div>',
                unsafe_allow_html=True)
    m = pd.read_csv(REPORTS / "load_forecast_metrics.csv")
    m.columns = ["forecast", "subset", "MAE MW", "RMSE MW", "MAPE %", "bias MW", "hours"]
    daily = pd.read_csv(REPORTS / "dispatch_daily_risk.csv", index_col=0, parse_dates=True)
    year = pd.read_parquet(REPORTS / "dispatch_test_year.parquet",
                           columns=["p_teg_needed", "p_amber", "p_loss_of_load", "p_loss_of_load_market"])
    ours = m[(m.forecast.str.startswith("Our")) & (m.subset == "all hours")]["MAPE %"].iloc[0]
    eg = m[(m.forecast.str.contains("fair")) & (m.subset == "all hours")]["MAPE %"].iloc[0]
    cells = [("Demand forecast error", f"{ours:.2f}%", f"EirGrid, bias-corrected: {eg:.2f}%"),
             ("Loss of load, market plant", f"{year['p_loss_of_load_market'].sum():.1f} h",
              f"standard: {LOLE_STANDARD_HOURS:.0f} h per year"),
             ("Loss of load, with emergency units", f"{year['p_loss_of_load'].sum():.2f} h", "expected over the year"),
             ("Emergency units needed", f"{year['p_teg_needed'].sum():.0f} h", "expected over the year")]
    st.markdown('<div class="ipd-stats">' + "".join(
        f'<div class="ipd-stat"><div class="l">{a}</div><div class="v">{b}</div><div class="s">{c}</div></div>'
        for a, b, c in cells) + "</div>", unsafe_allow_html=True)

    dd = daily.reset_index()
    dd = dd.rename(columns={dd.columns[0]: "date"})
    long = dd.melt(["date", "peak_load", "max_price"], value_vars=["p_teg_needed", "p_amber"],
                   var_name="risk", value_name="p")
    names = {"p_teg_needed": "Emergency units needed", "p_amber": "AMBER alert"}
    long["risk"] = long["risk"].map(names)
    st.markdown("### Worst-hour shortage probability, each day")
    st.altair_chart(alt.Chart(long).mark_bar(width=2).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0)),
        y=alt.Y("p:Q", stack=None, axis=alt.Axis(format="%"), title=None, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("risk:N", sort=list(names.values()),
                        scale=alt.Scale(domain=list(names.values()), range=[STATUS["warning"], STATUS["serious"]])),
        order=alt.Order("risk:N", sort="descending"),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y"), "risk", alt.Tooltip("p:Q", format=".0%"),
                 alt.Tooltip("peak_load:Q", format=",.0f", title="peak demand MW"),
                 alt.Tooltip("max_price:Q", format=",.0f", title="max price €/MWh")],
    ).properties(height=260), width="stretch")
    st.markdown("### Demand forecast accuracy")
    st.dataframe(m.style.format({"MAE MW": "{:,.0f}", "RMSE MW": "{:,.0f}", "MAPE %": "{:.2f}",
                                 "bias MW": "{:+,.0f}", "hours": "{:,.0f}"}), hide_index=True, width="stretch")
    st_path = REPORTS / "stress_test.csv"
    if st_path.exists():
        st.markdown("### Stress test on the riskiest day")
        stt = pd.read_csv(st_path, index_col=0)[["peakers_MWh", "TEG_MWh", "Moneypoint_MWh", "imports_MWh",
                                                 "DR_hours", "unserved_MWh", "worst_hour"]]
        stt.index = stt.index.str.replace(r"^\d+\s+", "", regex=True)
        stt.columns = ["peakers MWh", "TEG MWh", "Moneypoint MWh", "imports MWh", "demand response h",
                       "unserved MWh", "worst hour"]
        st.dataframe(stt.style.format("{:,.0f}", subset=stt.columns[:-1]), width="stretch")

# ------------------------------------------------------------------ fleet
with tab_fleet:
    st.markdown('<div class="ipd-top"><div><div class="ipd-eyebrow">Resources and operating rules</div>'
                '<div class="ipd-day">Winter 2025/26</div></div></div>', unsafe_allow_html=True)
    label = {"gas_ccgt": "Gas CCGT", "peakers": "Peakers (OCGT)", "chp_other": "CHP, biomass, waste",
             "teg_emergency": "Temporary Emergency Generation", "moneypoint_reserve": "Moneypoint (oil)",
             "pumped_hydro": "Turlough Hill pumped hydro", "battery": "Grid batteries"}
    rows = [{"resource": label[k], "type": "emergency, non-market" if t.emergency else "thermal",
             "MW": t.capacity_mw, "availability": t.availability, "€/MWh": t.cost_eur_mwh}
            for k, t in S.thermal.items()]
    rows += [{"resource": label[k], "type": f"storage, {s.energy_mwh:,.0f} MWh", "MW": s.power_mw,
              "availability": s.availability, "€/MWh": None} for k, s in S.storage.items()]
    rows += [{"resource": k, "type": "interconnector", "MW": c, "availability": 1 - p,
              "€/MWh": S.import_cost_eur_mwh} for k, (c, p) in S.interconnectors.items()]
    rows += [{"resource": "Demand response", "type": "demand side", "MW": S.demand_response_mw,
              "availability": 1.0, "€/MWh": S.demand_response_cost}]
    fleet = pd.DataFrame(rows)
    st.dataframe(fleet.style.format({"MW": "{:,.0f}", "availability": "{:.1%}", "€/MWh": "{:,.0f}"}, na_rep="–"),
                 hide_index=True, width="stretch")
    st.markdown(f"""
<p class="ipd-note">Operating reserve {S.reserve_mw:.0f} MW (largest single infeed) · wind and imports at most
{S.snsp_limit:.0%} of demand · at least {S.min_synchronous_mw:,.0f} MW of conventional plant online ·
{S.network_derate_mw:.0f} MW held back for transmission outages.</p>
<p class="ipd-note">Sources: EirGrid Monthly Availability Report (Aug 2025), System Margins Outlook (22 Dec 2025),
All-Island Resource Adequacy Assessment 2025–2034 inputs. Fuel and import costs, the pumped-hydro reservoir size
and the minimum conventional plant online are modelling assumptions. Demand forecast: LightGBM trained on ENTSO-E
demand and Open-Meteo weather forecasts, Jan 2023 – Nov 2026.</p>
""", unsafe_allow_html=True)
