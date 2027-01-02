import joblib
import pandas as pd
import streamlit as st
from predict import forecast, MODELS, UK, DRAW_STUDY_MODEL

st.set_page_config(page_title="EPL | Match forecast", page_icon="⚽")
st.caption("PREMIER LEAGUE   /   PRE-MATCH LAB")
st.title("Match forecast")
if not (MODELS / "future.joblib").exists():
    st.error("Run python demo.py for fictional data, or python train.py with local EPL inputs.")
    st.stop()
_, cfg, state, clubs = joblib.load(MODELS / "future.joblib")
if cfg.get("demo"):
    st.info("Synthetic demo · fictional clubs and scores, not EPL forecasts.")
st.caption(f"Results through {state.last:%d %B %Y} · Offline model · No live feed")
l, r = st.columns(2)
home = l.selectbox("Home", clubs)
away = r.selectbox(
    "Away", clubs, index=clubs.index("Liverpool") if "Liverpool" in clubs else 1
)
date = st.date_input(
    "Fixture date (UK)",
    max(pd.Timestamp.now(tz=UK).date(), state.last.date()) + pd.Timedelta(days=3),
)
mode = st.radio(
    "Information available",
    ["history", "day", "xi"],
    format_func={
        "history": "Match history",
        "day": "Day before · experimental",
        "xi": "Confirmed XI · experimental",
    }.get,
    horizontal=True,
)
model_version = "original"
if mode == "history" and not cfg.get("demo") and DRAW_STUDY_MODEL.exists():
    if st.checkbox("Try the experimental draw model"):
        model_version = "challenger"
ko = cut = gw = None
if mode != "history":
    ko = st.text_input("Kickoff with offset", placeholder="2027-01-09T15:00:00Z")
    cut = st.text_input("Forecast cutoff with offset (optional)")
    gw = st.number_input("Gameweek", min_value=1, max_value=38, value=None)
    st.caption(
        "XI requires a timestamped epl_sources/confirmed.csv and prior player data. Missing inputs trigger a fallback."
    )
try:
    result = forecast(home, away, date, ko, cut, mode, gw, model_version)
except ValueError as e:
    st.error(str(e))
    st.stop()
for note in result["warnings"]:
    st.warning(note)
labels = {"H": home + " win", "D": "Draw", "A": away + " win"}
st.subheader("Most likely: " + labels[result["pick"]])
st.caption(f'Model: {result["model_version"]} / {result["mode"]} • Cutoff: {result["cutoff"]}')
if result["draw_aware_pick"] is not None:
    st.write("Draw-aware pick: " + labels[result["draw_aware_pick"]])
    st.caption("An alternative decision rule, not a change to the forecast probabilities.")
if result["snapshot"]:
    st.caption("Snapshot: " + result["snapshot"])
for k, p in result["probabilities"].items():
    st.progress(p, text=f"{k}   {labels[k]}   ·   {p:.1%}")
st.divider()
st.subheader("Recent form")
st.caption("Oldest to newest · up to five EPL matches")
for col, (team, form) in zip(st.columns(2), result["form"].items()):
    col.metric(team, "  ".join(form) or "No recent games")
st.subheader("Attack vs defence")
st.write(result["comparison"])
with st.expander("How to read this"):
    st.write(
        "The pick is the largest probability, not a guarantee. Elo, form and shot records describe past performance, not causes. Draws can have substantial probability without being the top choice."
    )
    st.write(
        "For past fixtures, see reports/predictions.csv. The future model was refitted after testing."
    )
