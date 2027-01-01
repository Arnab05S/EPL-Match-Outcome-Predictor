"""Provider-specific player joins. No use of end-of-season club for historical membership."""

import json
import pandas as pd
import numpy as np
from data import club


def core(root, out, a):
    all_matches = []
    players = []
    official = root / "fpl_fixtures.json"
    verified = set()
    if official.exists():
        verified = {
            (f["team_h"], f["team_a"], pd.Timestamp(f["kickoff_time"]))
            for f in json.loads(official.read_bytes())
            if f["kickoff_time"]
        }
    for folder in sorted((root / "core").glob("*")):
        files = list(folder.glob("GW*/matches.csv"))
        if not files or not (folder / "teams.csv").exists():
            continue
        teams = pd.read_csv(folder / "teams.csv").set_index("code")
        names = teams.name.map(club)
        m = pd.concat(map(pd.read_csv, files), ignore_index=True).drop_duplicates()
        m = m[m.finished == True].copy()
        assert m.match_id.is_unique
        m["kickoff"] = pd.to_datetime(m.kickoff_time, format="mixed", utc=True)
        m["date"] = (
            m.kickoff.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
        )
        for side in ["home", "away"]:
            m[side] = m[side + "_team"].map(names)
            m[side + "_corepos"] = m[side + "_possession"]
            m[side + "_corexg"] = m[side + "_expected_goals_xg"]
        naive = ~m.kickoff_time.str.contains(r"(?:Z|[+-]\d\d:\d\d)$")
        ok = pd.Series(
            [
                (teams.id.get(r.home_team), teams.id.get(r.away_team), r.kickoff)
                in verified
                for r in m.itertuples()
            ],
            index=m.index,
        )
        m.loc[naive & ~ok, "kickoff"] = pd.NaT
        a[folder.name + " unverified times"] = int(m.kickoff.isna().sum())
        all_matches.append(
            m.rename(columns={"home_score": "hg", "away_score": "ag"})[
                [
                    "date",
                    "home",
                    "away",
                    "hg",
                    "ag",
                    "match_id",
                    "kickoff",
                    "gameweek",
                    "home_corepos",
                    "away_corepos",
                    "home_corexg",
                    "away_corexg",
                ]
            ]
        )
        line = list(folder.glob("GW*/lineups.csv"))
        stats = list(folder.glob("GW*/playermatchstats.csv"))
        a[folder.name + " lineup files"] = len(line)
        a[folder.name + " player files"] = len(stats)
        if not line or not (folder / "players.csv").exists():
            continue
        ids = (
            pd.read_csv(folder / "players.csv")
            .dropna(subset=["player_id", "player_code"])
            .set_index("player_id")
            .player_code
        )
        l = pd.concat(map(pd.read_csv, line), ignore_index=True).drop_duplicates()
        l["code"] = l.player_id.map(ids)
        l["club"] = l.team_code.map(names)
        l = l.dropna(subset=["code", "club"])
        l = l[~l.duplicated(["match_id", "code"], keep=False)].copy()
        if stats:
            s = pd.concat(
                [
                    pd.read_csv(
                        f,
                        usecols=[
                            "match_id",
                            "player_id",
                            "minutes_played",
                            "goals",
                            "assists",
                        ],
                    )
                    for f in stats
                ],
                ignore_index=True,
            ).drop_duplicates()
            s = s[~s.duplicated(["match_id", "player_id"], keep=False)]
            l = l.merge(s, on=["match_id", "player_id"], how="left", validate="1:1")
        else:
            l[["minutes_played", "goals", "assists"]] = np.nan
        l["start"] = l.is_starting.astype(str).str.lower().eq(
            "true"
        ) & l.lineup_status.eq("confirmed")
        l["keeper"] = l.position.eq("G")
        l["attack"] = l.goals + l.assists
        a[folder.name + " valid XI sides"] = int(
            l.groupby(["match_id", "club"]).start.sum().eq(11).sum()
        )
        players.append(
            l[
                [
                    "match_id",
                    "club",
                    "code",
                    "start",
                    "keeper",
                    "minutes_played",
                    "attack",
                ]
            ]
        )
    pd.concat(players).to_csv(
        out / "players.csv", index=False
    ) if players else pd.DataFrame(
        columns=[
            "match_id",
            "club",
            "code",
            "start",
            "keeper",
            "minutes_played",
            "attack",
        ]
    ).to_csv(out / "players.csv", index=False)
    return pd.concat(all_matches, ignore_index=True) if all_matches else pd.DataFrame()


def snapshot(rows, cutoff, gw):
    if not len(rows) or pd.isna(gw):
        return None
    times = pd.to_datetime(rows.snapshot_utc, utc=True, format="mixed")
    valid = times[(times <= cutoff) & (times > cutoff - pd.Timedelta(hours=48))]
    if valid.empty:
        return None
    s = rows[times == valid.max()].drop_duplicates().copy()
    if s.code.duplicated().any() or s.status.isna().any() or s.code.isna().any():
        return None
    if not ((s.current_gw == gw) | (s.next_gw == gw)).all():
        return None
    news = pd.to_datetime(s.news_added, utc=True, errors="coerce", format="mixed")
    if (news > cutoff).any():
        return None
    return s


def confirmed(rows, cutoff, home, away, ko):
    if not len(rows) or cutoff >= ko:
        return None
    stamp = rows.captured.map(pd.Timestamp)
    if any(t.tzinfo is None for t in stamp):
        return None
    valid = stamp[(stamp <= cutoff) & (stamp >= ko - pd.Timedelta(hours=4))]
    if valid.empty:
        return None
    s = rows[stamp == valid.max()].drop_duplicates()
    if (
        s.code.isna().any()
        or s.code.duplicated().any()
        or s.groupby("club").size().to_dict() != {home: 11, away: 11}
    ):
        return None
    if not s.groupby("club").keeper.sum().eq(1).all():
        return None
    return s
