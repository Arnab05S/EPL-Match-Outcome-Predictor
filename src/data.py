"""Offline imports. A fixture key is never a score or a gameweek."""

from pathlib import Path
from zipfile import ZipFile
import json, re
import numpy as np
import pandas as pd

RAW, SRC, OUT = map(Path, ["raw", "epl_sources", "reports"])
KEY = ["date", "home", "away"]
ALIASES = {
    "Manchester United": "Man United",
    "Manchester Utd": "Man United",
    "Man Utd": "Man United",
    "Manchester City": "Man City",
    "Spurs": "Tottenham",
    "Tottenham Hotspur": "Tottenham",
    "Nottingham Forest": "Nott'm Forest",
    "Nott'ham Forest": "Nott'm Forest",
    "Sheffield Utd": "Sheffield United",
    "Newcastle Utd": "Newcastle",
    "Newcastle United": "Newcastle",
    "Leeds United": "Leeds",
    "West Bromwich Albion": "West Brom",
    "Wolverhampton Wanderers": "Wolves",
    "Luton Town": "Luton",
    "Ipswich Town": "Ipswich",
    **{
        t + " City": t
        for t in "Hull Coventry Swansea Cardiff Norwich Leicester Stoke".split()
    },
}


def club(x):
    return ALIASES.get(x, x)


def read_base():
    names = dict(
        MatchDate="Date",
        FullTimeHomeGoals="FTHG",
        FullTimeAwayGoals="FTAG",
        FullTimeResult="FTR",
        HalfTimeHomeGoals="HTHG",
        HalfTimeAwayGoals="HTAG",
        HalfTimeResult="HTR",
    )
    for side in ["Home", "Away"]:
        for long, short in zip(
            ["Shots", "ShotsOnTarget", "Corners", "Fouls", "YellowCards", "RedCards"],
            ["S", "ST", "C", "F", "Y", "R"],
        ):
            names[side + long] = side[0] + short
    with ZipFile(
        next(RAW.glob("*[y5]*.zip"))
        if not (RAW / "history.zip").exists()
        else RAW / "history.zip"
    ) as z:
        old = pd.read_csv(z.open("epl_final.csv")).rename(columns=names)
    old["source"] = "epl_final.csv"
    parts = [old]
    for f in sorted(RAW.glob("season-????.csv")):
        s = f.stem[-4:]
        parts.append(
            pd.read_csv(f).assign(Season="20" + s[:2] + "/" + s[2:], source=f.name)
        )
    m = (
        pd.concat(parts, ignore_index=True)
        .drop(columns="Referee", errors="ignore")
        .rename(columns={"Date": "date", "HomeTeam": "home", "AwayTeam": "away"})
    )
    m.date = pd.to_datetime(m.date)
    m[["home", "away"]] = m[["home", "away"]].replace(ALIASES)
    audit = {
        "input": m.source.value_counts().to_dict(),
        "missing": m.isna().sum().to_dict(),
        "duplicates": int(m.duplicated(KEY).sum()),
        "aliases": ALIASES,
    }
    assert not m[KEY].isna().any().any() and not m.home.eq(m.away).any()
    assert not m.groupby(KEY)[["FTHG", "FTAG", "FTR"]].nunique().gt(1).any().any()
    m = m.drop_duplicates(KEY).copy()
    for prefix in ["FT", "HT"]:
        h, a = m[prefix + "HG"], m[prefix + "AG"]
        bad = (
            h.isna()
            | a.isna()
            | (h < 0)
            | (a < 0)
            | (h % 1 != 0)
            | (a % 1 != 0)
            | (np.select([h > a, h < a], ["H", "A"], "D") != m[prefix + "R"])
        )
        audit[prefix + " conflicts"] = int(bad.sum())
        if prefix == "FT":
            assert not bad.any(), "Check result conflicts before training"
    for side in "HA":
        cols = [side + c for c in ["S", "ST", "C", "F", "Y", "R"]]
        invalid = m[cols].lt(0) | m[cols].mod(1).gt(0)
        audit[side + " invalid counts"] = int(invalid.sum().sum())
        m[cols] = m[cols].mask(invalid)
        bad = m[side + "ST"] > m[side + "S"]
        audit[side + " target exceeds shots"] = int(bad.sum())
        m.loc[bad, [side + "S", side + "ST"]] = np.nan
    audit["clean_base"] = len(m)
    audit["base_seasons"] = m.Season.value_counts().sort_index().to_dict()
    return m, audit


def attach(m, t, tag, audit):
    t = t.drop_duplicates()
    assert not t.duplicated(KEY).any(), tag
    merged = m.merge(t, on=KEY, how="outer", indicator=True, validate="1:1")
    audit[tag] = merged._merge.value_counts().to_dict()
    merged.loc[merged._merge == "right_only", KEY].to_csv(
        OUT / (tag + "_unmatched.csv"), index=False
    )
    if "hg" in t:
        bad = merged._merge.eq("both") & (
            (merged.hg != merged.FTHG) | (merged.ag != merged.FTAG)
        )
        audit[tag]["score_conflicts"] = int(bad.sum())
        merged.loc[bad, t.columns.difference(KEY)] = np.nan
        merged = merged.drop(columns=["hg", "ag"])
    return merged[merged._merge != "right_only"].drop(columns="_merge")


def load():
    OUT.mkdir(exist_ok=True)
    m, a = read_base()
    manifests = sorted(SRC.glob("manifest*.csv"))
    if manifests:
        log = pd.concat(map(pd.read_csv, manifests)).drop_duplicates(
            "path", keep="last"
        )
        a["manifest"] = log.status.value_counts().to_dict()
        a["missing_saved_files"] = [
            p
            for p in log.loc[log.status.isin(["saved", "cached"]), "path"]
            if not (SRC / p).exists()
        ]
    files = list(SRC.glob("understat/*/fixtures.csv"))
    if files:
        u = pd.concat(map(pd.read_csv, files), ignore_index=True).drop_duplicates()
        u.date = pd.to_datetime(u.date)
        u[["home", "away"]] = u[["home", "away"]].replace(ALIASES)
        u[["hg", "ag"]] = u.score.str.extract(r"^(\d+)-(\d+)$").astype(float)
        bad = ~u.totals_unreliable.astype(str).str.lower().eq("false")
        a["unreliable_xg"] = int(bad.sum())
        u.loc[bad, ["home_xg", "away_xg"]] = np.nan
        assert not u.duplicated(KEY).any()
        missing = (
            u[u.season == 2024]
            .merge(m[KEY], how="left", indicator=True)
            .query("_merge=='left_only'")
            .copy()
        )
        clubs = set(m.loc[m.Season == "2024/25", "home"])
        assert set(missing.home) | set(missing.away) <= clubs
        missing["source"] = "Understat 2024 #" + missing.understat_id.astype(str)
        missing["Season"] = "2024/25"
        missing["FTR"] = np.select(
            [missing.hg > missing.ag, missing.hg < missing.ag], ["H", "A"], "D"
        )
        assert (
            missing[["hg", "ag"]].notna().all().all()
            and missing.date.between("2024-08-01", "2025-05-31").all()
        )
        recovered = missing.rename(columns={"hg": "FTHG", "ag": "FTAG"})[
            KEY + ["Season", "FTHG", "FTAG", "FTR", "source"]
        ]
        recovered.to_csv(OUT / "recovered.csv", index=False)
        a["recovered"] = len(recovered)
        m = pd.concat([m, recovered], ignore_index=True)
        assert not m.duplicated(["Season", "home", "away"]).any()
        m = attach(m, u[KEY + ["hg", "ag", "home_xg", "away_xg"]], "Understat", a)
    if (RAW / "details.zip").exists():
        with ZipFile(RAW / "details.zip") as z:
            logs = pd.read_csv(z.open("team-match-logs.csv"))
        logs.date = pd.to_datetime(logs.date)
        logs.club = logs.club.map(club)
        pairs = logs.query("side=='h'").merge(
            logs.query("side=='a'"), on=["date", "fixture_id"], validate="1:1"
        )
        t = pairs.rename(
            columns=dict(
                club_x="home",
                club_y="away",
                scored_x="hg",
                scored_y="ag",
                xG_x="detail_h",
                xG_y="detail_a",
            )
        )
        t.loc[
            t.totals_unreliable_x | t.totals_unreliable_y, ["detail_h", "detail_a"]
        ] = np.nan
        m = attach(m, t[KEY + ["hg", "ag", "detail_h", "detail_a"]], "details", a)
    files = list(SRC.glob("older_team_stats/*games.csv"))
    if files:
        p = pd.concat(
            [
                pd.read_csv(
                    f,
                    usecols=["Team", "Opp", "Date", "Poss", "GF", "GA", "Unnamed: 13"],
                )
                for f in files
            ],
            ignore_index=True,
        ).drop_duplicates()
        p[["Team", "Opp"]] = p[["Team", "Opp"]].replace(ALIASES)
        p["date"] = pd.to_datetime(p.Date)
        h = p[p["Unnamed: 13"].isna()].rename(
            columns=dict(Team="home", Opp="away", Poss="home_pos", GF="hg", GA="ag")
        )
        v = p[p["Unnamed: 13"] == "@"].rename(
            columns=dict(Team="away", Opp="home", Poss="away_pos")
        )
        t = h.merge(v, on=KEY, validate="1:1")
        a["possession_unpaired_rows"] = len(p) - 2 * len(t)
        t = t[
            (t.hg == t.GA)
            & (t.ag == t.GF)
            & ((t.home_pos + t.away_pos - 100).abs() <= 1)
        ]
        m = attach(m, t[KEY + ["hg", "ag", "home_pos", "away_pos"]], "possession", a)
    from squads import core

    t = core(SRC, OUT, a)
    if len(t):
        m = attach(m, t, "core", a)
    for side in ["home", "away"]:
        for suffix in ["_xg", "_pos", "_corexg", "_corepos"]:
            if side + suffix not in m:
                m[side + suffix] = np.nan
        m[side + "_pos"] = m[side + "_pos"].fillna(m[side + "_corepos"])
        both = m.loc[m.Season == "2025/26", [side + "_xg", side + "_corexg"]].dropna()
        delta = both.iloc[:, 0] - both.iloc[:, 1]
        a[side + "_xg_overlap"] = (
            [len(delta), float(delta.mean()), float(delta.abs().mean())]
            if len(delta)
            else None
        )
    m = m.sort_values(KEY).reset_index(drop=True)
    a["final"] = len(m)
    m.groupby("Season").count().to_csv(OUT / "coverage.csv")
    (OUT / "audit.json").write_text(json.dumps(a, indent=2, default=str))
    return m


if __name__ == "__main__":
    print(load().groupby("Season").size())
