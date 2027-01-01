"""Predict only from a saved all-history fit. Historical replays live in reports."""

import argparse, json
import joblib
import pandas as pd
from data import club
from train import MODELS, proba, LABELS

DRAW_STUDY_MODEL = MODELS / "draw_study_future.joblib"
from timed import latest, captures, manual, describe, DAY

UK = "Europe/London"


def aware(value):
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        raise ValueError("Include a timezone, e.g. 2027-01-09T15:00:00Z")
    return t.tz_convert("UTC")


def forecast(
    home, away, date, kickoff=None, cutoff=None, mode="history", gw=None,
    model_version="original",
):
    home, away = club(home), club(away)
    d = pd.Timestamp(date).normalize()
    if d.tzinfo or pd.isna(d):
        raise ValueError("Use a UK date: YYYY-MM-DD")
    if home == away:
        raise ValueError("Choose different clubs")
    est, cfg, state, clubs = joblib.load(MODELS / "future.joblib")
    cols = cfg["columns"]
    if model_version not in {"original", "challenger"}:
        raise ValueError("Unknown model version")
    if model_version == "challenger" and mode != "history":
        raise ValueError("The challenger is available only with match history")
    if model_version == "challenger" and not DRAW_STUDY_MODEL.exists():
        raise ValueError("Run python draw_study.py to build the challenger")
    if not {home, away} <= set(clubs):
        raise ValueError("Unknown team. Available: " + ", ".join(clubs))
    if d <= state.last or d.date() < pd.Timestamp.now(tz=UK).date():
        raise ValueError(
            "Past or already covered date. Use reports/predictions.csv for out-of-sample results."
        )
    notes = ["Synthetic demo: fictional clubs and scores."] if cfg.get("demo") else []
    ko = aware(kickoff) if kickoff else None
    if ko is not None and ko.tz_convert(UK).date() != d.date():
        raise ValueError("Kickoff must match the UK date")
    if ko is not None and ko <= pd.Timestamp.now(tz="UTC"):
        raise ValueError("Kickoff has passed")
    cut = (
        aware(cutoff)
        if cutoff
        else (
            ko - (DAY if mode == "day" else pd.Timedelta(minutes=30))
            if ko is not None
            else d.tz_localize(UK)
        )
    )
    if ko is not None and cut >= ko:
        raise ValueError("Cutoff must precede kickoff")
    if ko is None:
        cut = min(cut, d.tz_localize(UK))
    if mode == "day" and ko is not None:
        cut = min(cut, ko - DAY)
    if cut.tz_convert(UK).date() <= state.last.date():
        raise ValueError("Cutoff predates the saved training boundary")
    f = state.features(home, away, d)
    used = "history"
    stamp = None
    if mode != "history" and ko is not None:
        histfile = MODELS / "player_history.joblib"
        hist = joblib.load(histfile) if histfile.exists() else {}
        xi = manual(home, away, ko, cut) if mode == "xi" else None
        if xi is not None and (MODELS / "xi.joblib").exists():
            extra = describe(hist, home, away, cut, xi=xi)
            if all(k + "_changes" in extra for k in ["h", "a"]):
                est, cols = joblib.load(MODELS / "xi.joblib")
                f.update(extra)
                used = "xi"
                stamp = str(xi.captured.iloc[0])
        if used == "history":
            if mode == "xi":
                notes.append(
                    "No usable timestamped XI and prior starter history. Trying the day-before forecast."
                )
            early = min(cut, ko - DAY)
            if (
                early.tz_convert(UK).date() > state.last.date()
                and gw
                and (MODELS / "day.joblib").exists()
            ):
                news = latest(captures(), early, gw)
                extra = describe(hist, home, away, early, news)
                if "h_absences" in extra and "a_absences" in extra:
                    est, cols = joblib.load(MODELS / "day.joblib")
                    f.update(extra)
                    used = "day"
                    stamp = str(news.snapshot_utc.iloc[0])
                    cut = early
    if mode != "history" and used == "history":
        notes.append(
            "History only: missing timing, round, reliable snapshot or experimental model."
        )
    if used != "history":
        notes.append("Experimental scenario, not a validated live improvement.")
    if (d - state.last).days > 3:
        notes.append(
            "Results may be missing between the data cutoff and this fixture. Refresh the season CSV."
        )
    draw_aware_pick = None
    if model_version == "challenger":
        from draw_study import enrich, picks, probabilities

        fit, selection, study_state, study_clubs = joblib.load(DRAW_STUDY_MODEL)
        if study_state.last != state.last or list(study_clubs) != list(clubs):
            raise ValueError("Challenger data is stale. Rerun python draw_study.py")
        p = probabilities(fit, enrich(pd.DataFrame([study_state.features(home, away, d)])))[0]
        draw_aware_pick = str(LABELS[picks(p[None, :], selection["draw_weight"])[0]])
    else:
        p = proba(est, pd.DataFrame([f]).reindex(columns=cols))[0]
    form = {
        t: "".join(
            "W" if r["w"] else "D" if r["d"] else "L"
            for day, r in list(state.games[t])[-5:]
            if (d - day).days <= 365
        )
        for t in [home, away]
    }
    comparison = (
        f"Last 10, adjusted for sample size: {home} scored {f['h_gf10']:.2f} per game against {away}’s {f['a_ga10']:.2f} conceded. "
        f"{away} scored {f['a_gf10']:.2f} against {home}’s {f['h_ga10']:.2f} conceded."
    )
    return dict(
        probabilities=dict(zip(LABELS.tolist(), p.tolist())),
        pick=str(LABELS[p.argmax()]),
        draw_aware_pick=draw_aware_pick,
        model_version=model_version,
        last_result=str(state.last.date()),
        mode=used,
        cutoff=str(cut),
        snapshot=stamp,
        form=form,
        comparison=comparison,
        warnings=notes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["home", "away", "date"]:
        parser.add_argument(key)
    parser.add_argument("--mode", choices=["history", "day", "xi"], default="history")
    parser.add_argument("--model-version", choices=["original", "challenger"], default="original")
    parser.add_argument("--gw", type=int)
    parser.add_argument("--kickoff")
    parser.add_argument("--cutoff")
    try:
        print(json.dumps(forecast(**vars(parser.parse_args())), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
