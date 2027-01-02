"""One chronological state machine for training and serving."""

from collections import defaultdict, deque
from math import isfinite
import pandas as pd

# Neutral pseudo-games before the first league observations.
PRIORS = dict(
    ppg=1.35,
    w=0.37,
    d=0.26,
    l=0.37,
    gf=1.3,
    ga=1.3,
    gd=0,
    cs=0.28,
    sot=4,
    against=4,
    shots=13,
    xg=1.3,
    xga=1.3,
    pos=50,
    core=1.3,
    corea=1.3,
)


def window():
    return deque(maxlen=10)


def meetings():
    return deque(maxlen=5)


class State:
    def __init__(self):
        self.games = defaultdict(window)
        self.venues = defaultdict(window)
        self.h2h = defaultdict(meetings)
        self.ratings = {}
        self.last = None
        self.total = PRIORS.copy()
        self.count = dict.fromkeys(PRIORS, 1)

    def rating(self, team, date):
        games = self.games[team]
        if not games:
            return 1500.0
        gap = (date - games[-1][0]).days
        decay = 0 if gap > 365 else 0.75 if gap > 60 else 1
        return 1500 + decay * (self.ratings[team] - 1500)

    def summary(self, team, venue, date):
        games = self.games[team]
        gap = (date - games[-1][0]).days if games else 366
        rows = [x for d, x in games if (date - d).days <= 365]
        f = {"elo": self.rating(team, date), "rest": min(30, gap), "n": len(rows)}

        def avg(seq, k):
            values = [r[k] for r in seq if isfinite(r[k])]
            if not values and k in ("xg", "xga", "pos", "core", "corea"):
                return float("nan")
            return (sum(values) + 3 * self.total[k] / self.count[k]) / (len(values) + 3)

        venue_rows = [x for d, x in self.venues[team, venue] if (date - d).days <= 365]
        f["venue_n"] = len(venue_rows)
        f["venue_ppg"] = avg(venue_rows, "ppg")
        f["venue_gd"] = avg(venue_rows, "gd")
        for n in (5, 10):
            seq = rows[-n:]
            r = {k: avg(seq, k) for k in PRIORS}
            r["eff"] = r["gf"] / max(r["shots"], 1)
            r["xgd"] = r["xg"] - r["xga"]
            r["cored"] = r["core"] - r["corea"]
            f.update({k + str(n): v for k, v in r.items()})
        return f

    def features(self, home, away, date):
        if home == away:
            raise ValueError("Choose different clubs")
        if self.last is not None and self.last >= date:
            raise ValueError("State includes this date or later")
        h = self.summary(home, "H", date)
        a = self.summary(away, "A", date)
        f = {
            prefix + k: v
            for prefix, row in [("h_", h), ("a_", a)]
            for k, v in row.items()
        }
        f.update({"diff_" + k: h[k] - a[k] for k in h})
        f.update(home_attack=h["gf10"] + a["ga10"], away_attack=a["gf10"] + h["ga10"])
        pair = [
            (x if t == home else -x)
            for d, t, x in self.h2h[tuple(sorted([home, away]))]
            if (date - d).days <= 1826
        ]
        f["pair_n"] = len(pair)
        f["pair_gd"] = sum(pair) / (3 + len(pair))
        f["pair_wins"] = sum((x > 0) - (x < 0) for x in pair) / (3 + len(pair))
        return f

    def update(self, r):
        h, a, d = r.home, r.away, r.date
        diff = int(r.FTHG - r.FTAG)
        eh, ea = self.rating(h, d), self.rating(a, d)
        delta = 20 * (
            (1 if diff > 0 else 0.5 if not diff else 0)
            - 1 / (1 + 10 ** ((ea - eh - 60) / 400))
        )
        self.ratings[h] = eh + delta
        self.ratings[a] = ea - delta
        self.h2h[tuple(sorted([h, a]))].append((d, h, diff))
        for team, side, opp, pre, other, gf, ga in [
            (h, "H", "A", "home", "away", r.FTHG, r.FTAG),
            (a, "A", "H", "away", "home", r.FTAG, r.FTHG),
        ]:
            val = lambda k: getattr(r, k, float("nan"))
            row = dict(
                ppg=3 if gf > ga else int(gf == ga),
                w=int(gf > ga),
                d=int(gf == ga),
                l=int(gf < ga),
                gf=gf,
                ga=ga,
                gd=gf - ga,
                cs=int(ga == 0),
                sot=val(side + "ST"),
                against=val(opp + "ST"),
                shots=val(side + "S"),
                xg=val(pre + "_xg"),
                xga=val(other + "_xg"),
                pos=val(pre + "_pos"),
                core=val(pre + "_corexg"),
                corea=val(other + "_corexg"),
            )
            self.games[team].append((d, row))
            self.venues[team, side].append((d, row))
            for k, v in row.items():
                if isfinite(v):
                    self.total[k] += v
                    self.count[k] += 1
        self.last = d


def build(matches, lead_days=0):
    state = State()
    pending = deque()
    rows = []
    for date, batch in matches.sort_values(["date", "home", "away"]).groupby("date"):
        boundary = date - pd.Timedelta(days=lead_days)
        while pending and pending[0].date < boundary:
            state.update(pending.popleft())
        for r in batch.itertuples():
            rows.append(
                dict(
                    index=r.Index,
                    last=state.last,
                    **state.features(r.home, r.away, date),
                )
            )
            pending.append(r)
    for r in pending:
        state.update(r)
    return pd.DataFrame(rows).set_index("index").reindex(matches.index), state


def group(k):
    if k.startswith("pair"):
        return "pair"
    if "core" in k:
        return "core"
    if "xg" in k:
        return "xg"
    if "pos" in k:
        return "pos"
    if any(x in k for x in ["sot", "against", "shots", "eff"]):
        return "stats"
    if k.endswith(
        (
            "gd5",
            "gd10",
            "ppg5",
            "ppg10",
            "elo",
            "rest",
            "_n",
            "venue_ppg",
            "venue_gd",
            "w5",
            "w10",
            "d5",
            "d10",
            "l5",
            "l10",
        )
    ):
        return "base"
    return "goals"
