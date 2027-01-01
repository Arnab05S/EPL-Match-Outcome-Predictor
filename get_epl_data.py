"""Download EPL research inputs with Python 3.10+ and its standard library.

Run:  py get_epl_data.py
      py get_epl_data.py --as-of 2025-08-15T12:00:00Z
      py get_epl_data.py --only current
      py get_epl_data.py --help

All data stays under epl_sources/ by default. Keep the files local. Credit
the underlying providers and consult their terms before redistributing data.
Each run writes a manifest of source URLs, missing files and coverage.
The files contain raw observations, not prediction-ready features.
"""
import argparse
import csv
import io
import json
import lzma
import re
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

UTC = timezone.utc
CORE = "olbauday/FPL-Core-Insights"
CACHE = "Randdalf/fplcache"
FPL = "https://fantasy.premierleague.com/api/bootstrap-static/"
BASE = "https://www.xgtables.io/history/epl"
OLDER = "ScooterStuff/beat-the-bookie"
MISSING = {"", "na", "null", "none", "nan", "n/a", "-"}
FIELDS = ["status", "path", "rows", "with_both_xg", "with_both_possession", "url", "checked_utc", "note"]


def fetch(url, limit=40_000_000):
    req = Request(url, headers={"User-Agent": "EPL-Student-Research/1.0", "Accept-Encoding": "identity"})
    for attempt in range(2):
        try:
            with urlopen(req, timeout=25) as response:
                body = response.read(limit + 1)
            if not body or len(body) > limit:
                raise ValueError("empty or oversized response")
            return body
        except HTTPError as e:
            if attempt or e.code not in {500, 502, 503, 504}:
                raise
        except (URLError, TimeoutError):
            if attempt:
                raise
        time.sleep(2)


def tree(repo):
    url = f"https://api.github.com/repos/{repo}/git/trees/main?recursive=1"
    obj = json.loads(fetch(url))
    if obj.get("truncated"):
        raise ValueError("incomplete GitHub index, check the repository folder manually")
    return {r["path"]: r["sha"] for r in obj["tree"] if r["type"] == "blob"}


def raw(repo, path):
    return f"https://raw.githubusercontent.com/{repo}/main/{quote(path, safe='/')}"


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(data)
    temp.replace(path)


def inspect_csv(data, required=()):
    text = data.decode("utf-8-sig")
    if text.lstrip().startswith(("<", "{", "[", "version https://git-lfs")):
        raise ValueError("expected CSV, received a different file type")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    cols = set(reader.fieldnames or [])
    if len(cols) < 2 or not set(required) <= cols:
        raise ValueError(f"check CSV format or missing columns {sorted(set(required)-cols)}")
    pairs = {}
    for key, choices in {
        "with_both_xg": [("home_xg","away_xg"), ("home_expected_goals_xg","away_expected_goals_xg")],
        "with_both_possession": [("home_possession","away_possession")],
    }.items():
        for pair in choices:
            if set(pair) <= cols:
                pairs[key] = pair
                break
    stats = {k: 0 for k in pairs}
    stats["rows"] = 0
    for row in reader:
        stats["rows"] += 1
        for k, pair in pairs.items():
            if all((row.get(c) or "").strip().lower() not in MISSING for c in pair):
                stats[k] += 1
    if not stats["rows"]:
        raise ValueError("no data rows")
    return stats


def parse_time(value):
    when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if when.tzinfo is None:
        raise ValueError("supply a timezone, e.g. 2025-08-15T12:00:00Z")
    return when.astimezone(UTC)


def latest_before(paths, cutoff):
    eligible = []
    for path in paths:
        m = re.fullmatch(r"cache/(\d{4})/(\d{1,2})/(\d{1,2})/(\d\d)(\d\d)\.json\.xz", path)
        if m:
            dt = datetime(*map(int, m.groups()), tzinfo=UTC)
            # Minute precision. Use only a fully elapsed minute.
            if dt + timedelta(minutes=1) <= cutoff:
                eligible.append((dt, path))
    if not eligible:
        raise ValueError("no earlier time-stamped FPL snapshot in the archive")
    dt, path = max(eligible)
    if cutoff - dt > timedelta(hours=48):
        raise ValueError("latest available snapshot is over 48 hours old")
    return dt, path


def availability(data, when):
    obj = json.loads(data)
    teams = {t["id"]: t["name"] for t in obj["teams"]}
    fields = ["snapshot_utc", "id", "code", "web_name", "team", "team_name", "status",
              "chance_of_playing_this_round", "chance_of_playing_next_round", "news", "news_added"]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for player in obj["elements"]:
        row = {f: player.get(f) for f in fields}
        row.update(snapshot_utc=when.isoformat(), team_name=teams.get(player.get("team"), ""))
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


class Download:
    def __init__(self, folder, refresh):
        self.root = Path(folder)
        self.root.mkdir(exist_ok=True, parents=True)
        self.refresh = refresh
        self.rows = []

    def log(self, status, path, url, note="", **stats):
        self.rows.append(dict(status=status, path=str(path), url=url, note=note,
                              checked_utc=datetime.now(UTC).isoformat(), **stats))
        print(status, path, note or stats.get("rows", ""), flush=True)

    def csv_file(self, url, name, required=(), cache_ok=True, transform=None):
        path = self.root / name
        try:
            cached = path.exists() and not self.refresh and cache_ok
            data = path.read_bytes() if cached else fetch(url)
            if transform and not cached:
                data = transform(data)
            counts = inspect_csv(data, required)
            if not cached:
                write_bytes(path, data)
                time.sleep(0.25)
            self.log("cached" if cached else "saved", name, url, **counts)
            return True
        except Exception as exc:
            self.log("failed", name, url, str(exc))
            return False

    def history(self):
        for year in range(2017, 2026):
            self.csv_file(f"{BASE}/{year}/fixtures.csv", f"understat/{year}/fixtures.csv",
                          ["home", "away", "date", "home_xg", "away_xg"])

    def possession(self):
        # This educational dataset uses one row per club per match.
        for year in range(17, 25):
            file = f"{year}{year+1}_games.csv"
            self.csv_file(raw(OLDER, f"data/{file}"), f"older_team_stats/{file}")

    def recent(self):
        paths = tree(CORE)
        for year in (2025, 2026):
            season = f"{year}-{year+1}"
            prefix = f"data/{season}/By Tournament/Premier League/"
            files = [p for p in paths if p.startswith(prefix) and
                     re.fullmatch(r"GW[1-9]\d*/(matches|lineups|playermatchstats)\.csv", p[len(prefix):])]
            for item in ("teams.csv", "players.csv"):
                key = f"data/{season}/{item}"
                if key in paths:
                    self.csv_file(raw(CORE, key), f"core/{season}/{item}", cache_ok=False)
                else:
                    self.log("warning", key, f"https://github.com/{CORE}", "lookup table missing")
            weeks = sorted({p.split("/")[-2] for p in files if p.endswith("/matches.csv")},
                           key=lambda s: int(s[2:]))
            if not weeks:
                self.log("failed", season, f"https://github.com/{CORE}", "no match files found")
                continue
            for week in weeks:
                folder = f"{prefix}{week}/"
                out = f"core/{season}/{week}"
                use_cache = year == 2025 or week not in weeks[-2:]
                self.csv_file(raw(CORE, folder+"matches.csv"), f"{out}/matches.csv",
                              ["match_id", "kickoff_time", "home_team", "away_team"], use_cache)
                ok = False
                if folder+"lineups.csv" in paths:
                    ok = self.csv_file(raw(CORE, folder+"lineups.csv"), f"{out}/lineups.csv",
                                       ["match_id", "is_starting"], use_cache)
                if not ok:
                    self.log("warning", out, f"https://github.com/{CORE}", "no usable lineup file, check player history")
                if folder+"playermatchstats.csv" in paths:
                    self.csv_file(raw(CORE, folder+"playermatchstats.csv"), f"{out}/playermatchstats.csv",
                                  ["match_id", "player_id"], use_cache)

    def current(self):
        # Timestamp receipt after fetching so this can never be backdated.
        data = fetch(FPL)
        now = datetime.now(UTC)
        name = f"availability/live_{now:%Y%m%dT%H%M%SZ}.csv"
        out = availability(data, now)
        counts = inspect_csv(out, ["status", "team_name"])
        write_bytes(self.root/name, out)
        self.log("saved", name, FPL, **counts)

    def past(self, cutoff):
        dt, path = latest_before(tree(CACHE), cutoff)
        def convert(data):
            unpacker = lzma.LZMADecompressor(memlimit=160_000_000)
            body = unpacker.decompress(data, max_length=35_000_000)
            if not unpacker.eof:
                raise ValueError("incomplete or oversized FPL snapshot")
            return availability(body, dt)
        self.csv_file(raw(CACHE, path), f"availability/archive_{dt:%Y%m%dT%H%MZ}.csv",
                      ["status", "team_name"], transform=convert)

    def report(self):
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(self.rows)
        path = self.root / f"manifest_{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.csv"
        write_bytes(path, buf.getvalue().encode("utf-8"))
        errors = sum(r["status"] == "failed" for r in self.rows)
        warnings = sum(r["status"] == "warning" for r in self.rows)
        print(f"Manifest: {path.resolve()} | {errors} failures, {warnings} warnings")
        print("Missing values are unknown. Check coverage and use past matches only.")
        return 1 if errors else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--output", default="epl_sources", help="destination directory")
    cli.add_argument("--refresh", action="store_true", help="re-download previously cached files")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--only", choices=["current", "history", "possession", "recent"],
                       help="download just one source instead of all four")
    group.add_argument("--as-of", type=parse_time, help="get only the last FPL archive snapshot before this UTC cutoff")
    args = cli.parse_args()
    dl = Download(args.output, args.refresh)
    actions = {"current": dl.current, "history": dl.history, "possession": dl.possession, "recent": dl.recent}
    chosen = ["past"] if args.as_of else [args.only] if args.only else list(actions)
    try:
        for key in chosen:
            try:
                if key == "past":
                    dl.past(args.as_of)
                else:
                    actions[key]()
            except Exception as exc:
                dl.log("failed", key, {"recent":f"https://github.com/{CORE}", "past":f"https://github.com/{CACHE}",
                                       "current":FPL}.get(key, ""), str(exc))
    finally:
        code = dl.report()
    return code


if __name__ == "__main__":
    sys.exit(main())
