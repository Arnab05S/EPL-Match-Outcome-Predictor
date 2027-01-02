"""Streamlit entry point for the EPL project.

Cloud: add the exported [epl] table to app Secrets.
Local: with no such setting, use the original app and its demo fallback.
To refresh the private export after training your own local 2026/27 model,
run 'python streamlit_app.py --export' from the repository root.
"""

import base64
import json
import sys
import zlib
from datetime import timedelta
from http.client import HTTPException
from io import BytesIO
from math import isfinite
from pathlib import Path
from runpy import run_path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from data import club
from features import PRIORS, State

FEED = "https://football-data.co.uk/mmz4281/2627/E0.csv"
START = pd.Timestamp("2026-07-01")
END = pd.Timestamp("2027-06-30")
NAMES = {
    "Brighton": "Brighton & Hove Albion",
    "Coventry": "Coventry City",
    "Hull": "Hull City",
    "Ipswich": "Ipswich Town",
    "Leeds": "Leeds United",
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Newcastle": "Newcastle United",
    "Nott'm Forest": "Nottingham Forest",
    "Tottenham": "Tottenham Hotspur",
}


def title(team):
    return NAMES.get(team, team)


def export_model():
    """Local maintenance only. Use a trusted future.joblib from src/train.py."""
    import joblib

    fit, cfg, state, clubs = joblib.load(ROOT / "models" / "future.joblib")
    if (
        cfg.get("demo")
        or cfg.get("method") != "logistic"
        or cfg.get("groups") != "base+goals+stats"
        or len(clubs) != 20
        or not START <= state.last <= END
    ):
        raise ValueError("Expected the 2026/27 match-history logistic model.")
    imputer, scaler, classifier = (step for _, step in fit.steps)
    if classifier.classes_.tolist() != [0, 1, 2]:
        raise ValueError("Unexpected home/draw/away class order.")
    # Combine scaling with the coefficients. Cloud only reads numbers and JSON.
    weights = classifier.coef_ / scaler.scale_
    bias = classifier.intercept_ - weights @ scaler.mean_

    def history(team, venue):
        return [
            [
                day.date().isoformat(),
                [float(row[k]) if isfinite(row[k]) else None for k in PRIORS],
            ]
            for day, row in state.venues[team, venue]
        ]

    payload = {
        "version": 1,
        "date": state.last.date().isoformat(),
        "matches": int(scaler.n_samples_seen_),
        "columns": cfg["columns"],
        "median": imputer.statistics_.tolist(),
        "weights": weights.tolist(),
        "bias": bias.tolist(),
        "total": state.total,
        "count": state.count,
        "keys": list(PRIORS),
        "season_games": sum(
            day >= START for games in state.h2h.values() for day, _, _ in games
        ),
        "clubs": {t: [state.ratings[t], history(t, "H"), history(t, "A")] for t in clubs},
    }
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False, default=float)
    encoded = base64.b64encode(zlib.compress(raw.encode(), 9)).decode("ascii")
    path = ROOT / "models" / "streamlit-secrets.toml"
    path.write_text(f'[epl]\nsnapshot = "{encoded}"\n', encoding="utf-8")
    print(f"Private export saved to {path}. Keep it out of GitHub.")


def restore(encoded):
    """Each rerun starts with a new State so results can never be applied twice."""
    data = json.loads(zlib.decompress(base64.b64decode(encoded, validate=True)))
    if data["version"] != 1 or len(data["clubs"]) != 20 or data["keys"] != list(PRIORS):
        raise ValueError("Incompatible EPL snapshot")
    state = State()
    state.last = pd.Timestamp(data["date"])
    state.total, state.count = data["total"], data["count"]
    for team, (rating, home, away) in data["clubs"].items():
        state.ratings[team] = rating
        for side, rows in [("H", home), ("A", away)]:
            for day, values in rows:
                stats = dict(zip(data["keys"], (np.nan if x is None else x for x in values)))
                state.venues[team, side].append((pd.Timestamp(day), stats))
        # Each venue contains ten games. The overall deque keeps the latest ten.
        both = list(state.venues[team, "H"]) + list(state.venues[team, "A"])
        state.games[team].extend(sorted(both, key=lambda item: item[0]))
    return data, state


def probabilities(data, features):
    """Apply the exported median imputer and multinomial logistic regression."""
    x = np.array([features[k] for k in data["columns"]], dtype=float)
    x = np.where(np.isfinite(x), x, data["median"])
    scores = np.asarray(data["weights"]) @ x + data["bias"]
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


@st.cache_data(ttl=21600, show_spinner=False)
def download_results(url):
    try:
        with urlopen(url, timeout=6) as response:
            body = response.read(2_000_001)
        return body if len(body) <= 2_000_000 else None
    except (OSError, HTTPException):
        return None


def updates(body, data, today):
    """Validate the season feed before changing any team state."""
    if not body:
        raise ValueError("Unavailable feed")
    stats = ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]
    frame = pd.read_csv(
        BytesIO(body),
        encoding="utf-8-sig",
        usecols=["Date", "HomeTeam", "AwayTeam", "FTR"] + stats,
    ).rename(columns={"HomeTeam": "home", "AwayTeam": "away"})
    frame = frame.dropna(subset=["FTR"]).copy()
    frame["date"] = pd.to_datetime(frame["Date"], format="%d/%m/%Y")
    for col in ("home", "away"):
        frame[col] = frame[col].map(club)
    prior = frame.date <= pd.Timestamp(data["date"])
    if (
        prior.sum() != data["season_games"]
        or (set(frame.home) | set(frame.away)) != set(data["clubs"])
        or frame[["home", "away"]].isna().any().any()
        or frame.home.eq(frame.away).any()
        or frame.duplicated(["home", "away"]).any()
        or not frame.date.between(START, END).all()
    ):
        raise ValueError("Incomplete or inconsistent season")
    # Wait until the next UK day before incorporating a day's final scores.
    new = frame.loc[~prior & (frame.date < pd.Timestamp(today))].copy()
    appearances = new.melt(id_vars="date", value_vars=["home", "away"])
    if appearances.duplicated(["date", "value"]).any():
        raise ValueError("A team cannot play twice on the same day")
    nums = new[stats].apply(pd.to_numeric, errors="raise")
    if (
        nums.isna().any().any()
        or (nums < 0).any().any()
        or (nums % 1 != 0).any().any()
        or (nums.HST > nums.HS).any()
        or (nums.AST > nums.AS).any()
    ):
        raise ValueError("Invalid goals or shots")
    new[stats] = nums.astype(int)
    result = np.select([new.FTHG > new.FTAG, new.FTHG < new.FTAG], ["H", "A"], "D")
    if not new.FTR.eq(result).all():
        raise ValueError("Score and result disagree")
    return new.sort_values(["date", "home", "away"])


def real_app(encoded):
    st.set_page_config(page_title="EPL | Match forecast", page_icon="⚽")
    st.caption("ENGLISH PREMIER LEAGUE  ·  2026/27")
    st.title("Match forecast")
    try:
        data, state = restore(encoded)
    except (ValueError, TypeError, IndexError, KeyError, zlib.error):
        st.error("Check the [epl] snapshot in Streamlit Secrets and save it again.")
        st.stop()
    today = pd.Timestamp.now(tz="Europe/London").date()
    completed = data["season_games"]
    try:
        latest = updates(download_results(FEED), data, today)
    except (ValueError, TypeError, KeyError, OverflowError):
        st.caption("Results update unavailable. Using the saved match history.")
    else:
        completed += len(latest)
        for row in latest.itertuples():
            state.update(row)
    st.caption(f"Results through {state.last:%d %B %Y} · Explore a hypothetical matchup.")
    earliest = max(today, state.last.date() + timedelta(days=1))
    if earliest > END.date() or completed == 380:
        st.info("Please update the model and team list for the new season.")
        st.stop()

    clubs = sorted(data["clubs"], key=title)
    left, right = st.columns(2)
    home = left.selectbox("Home", clubs, format_func=title)
    away_list = [t for t in clubs if t != home]
    away = right.selectbox(
        "Away",
        away_list,
        format_func=title,
        index=away_list.index("Liverpool") if "Liverpool" in away_list else 0,
    )
    date = pd.Timestamp(
        st.date_input(
            "Fixture date (UK)", value=earliest, min_value=earliest, max_value=END.date()
        )
    )
    if (date - state.last).days > 3:
        st.caption("Matches played after the results cutoff could change this forecast.")
    f = state.features(home, away, date)
    p = probabilities(data, f)
    labels = [title(home) + " win", "Draw", title(away) + " win"]
    st.subheader(f"Most likely outcome · {labels[p.argmax()]}")
    for label, chance in zip(labels, p):
        st.progress(float(chance), text=f"{label}  ·  {chance:.1%}")

    st.divider()
    st.subheader("Recent form")
    st.caption("Last five league games, oldest first. W = win, D = draw, L = loss.")
    for col, team, side in zip(st.columns(2), (home, away), ("h", "a")):
        form = [
            "W" if r["w"] else "D" if r["d"] else "L"
            for day, r in list(state.games[team])[-5:]
            if (date - day).days <= 365
        ]
        col.metric(title(team), "  ".join(form) or "No recent games")
        col.write(f"{f[side + '_gf10']:.2f} scored per game")
        col.write(f"{f[side + '_ga10']:.2f} conceded per game")
    st.caption("Goal averages use up to ten matches, adjusted toward the league average.")
    with st.expander("How the forecast works"):
        st.write(
            f"Logistic regression trained on {data['matches']:,} EPL results through "
            f"{pd.Timestamp(data['date']):%d %B %Y}. The {len(data['columns'])} inputs "
            "include team ratings, rest, home and away form, goals and shots."
        )
        st.write(
            "The selected date affects rest days. Matchups are hypothetical. "
            "The app does not check fixtures, injuries or starting lineups."
        )
        st.markdown(
            "The app checks [Football-Data.co.uk](https://www.football-data.co.uk/) "
            "for completed matches on use, at most once every six hours. New results "
            "update team form and ratings. The model itself needs a separate retraining run."
        )


@st.cache_resource(show_spinner=False)
def prepare_model(path):
    from demo import make_demo

    if not Path(path).exists():
        try:
            make_demo()
        except FileExistsError:
            pass
    return True


def main():
    try:
        section = st.secrets.get("epl")
    except FileNotFoundError:
        section = None
    if section is not None:
        real_app(section.get("snapshot", "") if hasattr(section, "get") else "")
        return
    from train import MODELS

    prepare_model(str((MODELS / "future.joblib").resolve()))
    run_path(str(SOURCE / "app.py"), run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1:] == ["--export"]:
        export_model()
    else:
        main()
