"""Research only. These inputs have no three-season development record."""

from collections import defaultdict, deque
import json
import joblib
import numpy as np
import pandas as pd
from data import SRC, OUT, club
from squads import snapshot, confirmed
from train import MODELS, model, metrics, proba, TARGET, LABELS
from features import build

DAY = pd.Timedelta(days=1)


def recent():
    return deque(maxlen=10)


def captures():
    paths = {}
    for f in (SRC / "timed").glob("*.csv"):
        row = pd.read_csv(f, nrows=1)
        if not {
            "snapshot_utc",
            "current_gw",
            "next_gw",
            "status",
            "code",
            "team_name",
            "news_added",
        } <= set(row):
            continue
        ts = pd.Timestamp(row.snapshot_utc.iloc[0])
        if ts.tzinfo is not None:
            paths[ts] = f
    return paths


def latest(paths, cut, gw):
    valid = [ts for ts in paths if cut - pd.Timedelta(hours=48) < ts <= cut]
    if not valid:
        return None
    frame = pd.read_csv(paths[max(valid)])
    frame["club"] = frame.team_name.map(club)
    return snapshot(frame, cut, gw)


def eleven(players):
    if players is None:
        return None
    starters = players[players.start]
    if len(starters) != 11 or starters.keeper.sum() != 1 or not starters.code.is_unique:
        return None
    return starters


def describe(history, home, away, cut, news=None, xi=None):
    features = {}
    boundary = cut.tz_convert("Europe/London").tz_localize(None).normalize()
    for side, team in [("h", home), ("a", away)]:
        prev = [
            p
            for d, p in history.get(team, [])
            if d < boundary and (boundary - d).days <= 365
        ][-10:]
        old = eleven(prev[-1]) if prev else None
        records = [p for p in prev if p is not None]
        totals = None
        if records and len(records) == len(prev):
            totals = (
                pd.concat(records)
                .groupby("code")[["minutes_played", "attack"]]
                .sum(min_count=1)
            )
        if news is not None:
            squad = news[news.club == team]
            if len(squad) >= 11:
                out = set(squad.loc[squad.status.isin(["i", "s"]), "code"])
                features[side + "_absences"] = len(out)
                if totals is not None:
                    for k in totals:
                        den = totals[k].sum()
                        if den > 0:
                            features[side + "_lost_" + k] = (
                                totals.loc[totals.index.isin(out), k].sum() / den
                            )
        if xi is not None:
            now = xi[xi.club == team]
            codes = set(now.code)
            if old is not None:
                features[side + "_changes"] = 11 - len(codes & set(old.code))
                features[side + "_new_gk"] = int(
                    set(old[old.keeper].code) != set(now[now.keeper].code)
                )
            if totals is not None:
                for k in totals:
                    den = totals[k].sum()
                    if den > 0:
                        features[side + "_starter_" + k] = (
                            totals.loc[totals.index.isin(codes), k].sum() / den
                        )
    return features


def manual(home, away, ko, cut):
    f = SRC / "confirmed.csv"
    if not f.exists():
        return None
    r = pd.read_csv(f)
    r.club = r.club.map(club)
    r = r[
        (r.home.map(club) == home)
        & (r.away.map(club) == away)
        & (pd.to_datetime(r.kickoff, utc=True, format="mixed") == ko)
    ]
    return confirmed(r, cut, home, away, ko)


def scenarios(m):
    p = pd.read_csv(OUT / "players.csv")
    groups = dict(tuple(p.groupby(["match_id", "club"]))) if len(p) else {}
    paths = captures()
    hist = defaultdict(recent)
    rows = []
    for r in m[m.Season >= "2025/26"].itertuples():
        teams = [r.home, r.away]
        current = [groups.get((getattr(r, "match_id", None), t)) for t in teams]
        ko = getattr(r, "kickoff", None)
        if pd.notna(ko):
            prior = ko - DAY
            near = ko - pd.Timedelta(minutes=30)
            news = latest(paths, prior, r.gameweek)
            late = latest(paths, near, r.gameweek)
            starters = [eleven(c) for c in current]
            xi = None if any(c is None for c in starters) else pd.concat(starters)
            if xi is not None and not xi.code.is_unique:
                xi = None
            day = describe(hist, *teams, prior, news)
            post = describe(hist, *teams, near, late, xi)
            rows.append(
                dict(
                    index=r.Index,
                    day_cutoff=prior,
                    xi_cutoff=near,
                    retrospective=xi is not None,
                    **day,
                    **{"post_" + k: v for k, v in post.items()},
                )
            )
        for t, frame in zip(teams, current):
            hist[t].append((r.date, frame))
    return (pd.DataFrame(rows).set_index("index") if rows else pd.DataFrame()), hist


def run():
    m, x, state = joblib.load(MODELS / "history.joblib")
    cfg = json.loads((OUT / "frozen.json").read_text())
    cols = cfg["columns"]
    z, hist = scenarios(m)
    z = z.reindex(m.index)
    z.groupby(m.Season).count().to_csv(OUT / "timing_coverage.csv")
    joblib.dump(dict(hist), MODELS / "player_history.joblib")
    if "day_cutoff" not in z:
        print("No verified kickoff; history only")
        return
    # Lock exploratory design in advance. First half of 2025/26 trains, second half is a scenario check.
    day, _ = build(m, lead_days=1)
    y = m.FTR.map(TARGET)
    scores = []
    forecasts = []
    for mode, base, prefix in [("day", day, ""), ("xi", x, "post_")]:
        extras = z[
            [k for k in z if k.startswith(prefix + "h_") or k.startswith(prefix + "a_")]
        ].rename(columns=lambda k: k[len(prefix) :])
        data = pd.concat([base, extras], axis=1)
        simple = [k for k in extras if "absences" in k]
        weighted = [k for k in extras if "lost" in k]
        line = [
            k for k in extras if any(s in k for s in ["starter", "changes", "new_gk"])
        ]
        valid = z[mode + "_cutoff"].notna()
        if mode == "xi":
            valid &= z.retrospective.eq(True)
        availability = (
            extras[simple].notna().all(axis=1)
            if len(simple) == 2
            else pd.Series(False, index=m.index)
        )
        if mode == "day":
            valid &= availability
        blocks = {
            "history": [],
            "count": simple,
            "shares": weighted,
            "count+shares": simple + weighted,
        }
        if mode == "xi":
            blocks.update(
                {
                    "XI": line,
                    "XI+count": line + simple,
                    "XI+count+shares": line + simple + weighted,
                }
            )
        for stat in ["xg", "pos", "core"]:
            blocks[stat] = [k for k in base if stat in k and k not in cols]
        blocks["core+pos+news" + ("+XI" if mode == "xi" else "")] = (
            blocks["core"] + blocks["pos"] + simple + weighted + line
        )
        for end in ["2026-01-01", "2026-07-01"]:
            train = valid & (m.date < pd.Timestamp(end))
            test = (
                valid
                & (m.date >= pd.Timestamp(end))
                & (
                    m.date
                    < pd.Timestamp(
                        "2026-07-01" if end == "2026-01-01" else "2027-07-01"
                    )
                )
            )
            if train.sum() < 60 or not test.any():
                continue
            for name, add in blocks.items():
                if name != "history" and (
                    not add or data.loc[train, add].notna().sum().max() < 20
                ):
                    continue
                if end == "2026-07-01" and any("lost" in k or "xg" in k for k in add):
                    continue
                c = cols + add
                est = model("logistic").fit(data.loc[train, c], y[train])
                p = proba(est, data.loc[test, c])
                scores.append(
                    dict(
                        mode=mode,
                        from_date=end,
                        variant=name,
                        train=int(train.sum()),
                        **metrics(y[test], p),
                    )
                )
                pred = m.loc[test, ["date", "home", "away", "FTR"]].copy()
                pred["scenario"] = mode
                pred["variant"] = name
                pred["cutoff"] = z.loc[test, mode + "_cutoff"]
                pred[list(LABELS)] = p
                forecasts.append(pred)
        add = simple if mode == "day" else line
        if valid.sum() >= 60 and add:
            c = cols + add
            est = model("logistic").fit(data.loc[valid, c], y[valid])
            joblib.dump((est, c), MODELS / (mode + ".joblib"))
    pd.DataFrame(scores).to_csv(OUT / "experimental.csv", index=False)
    if forecasts:
        pd.concat(forecasts).to_csv(OUT / "experimental_predictions.csv", index=False)
    print("Experimental comparisons:", len(scores))


if __name__ == "__main__":
    run()
