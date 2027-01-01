"""Optional network step. Don't infer the relevant round from a file name."""

import json, lzma, time, io
from pathlib import Path
import pandas as pd
import get_epl_data as g

ROOT = Path("epl_sources")


def capture(body, stamp, path):
    obj = json.loads(body)
    table = pd.read_csv(io.BytesIO(g.availability(body, stamp)))
    for which in ["current", "next"]:
        table[which + "_gw"] = next(
            (e["id"] for e in obj["events"] if e["is_" + which]), None
        )
    table.to_csv(path, index=False)


def main():
    dest = ROOT / "timed"
    dest.mkdir(parents=True, exist_ok=True)
    live = g.fetch(g.FPL)
    now = g.datetime.now(g.UTC)
    capture(live, now, dest / f"live_{now:%Y%m%d%H%M%S}.csv")
    index = ROOT / "index.json"
    if not index.exists():
        index.write_text(json.dumps(g.tree(g.CACHE)))
    paths = json.loads(index.read_text())
    done = set()
    report = []
    fixtures = pd.concat([pd.read_csv(p) for p in ROOT.glob("core/*/GW*/matches.csv")])
    for ko in sorted(
        pd.to_datetime(
            fixtures.loc[fixtures.finished == True, "kickoff_time"],
            utc=True,
            format="mixed",
        )
        .dropna()
        .unique(),
        reverse=True,
    ):
        for delta in [24, 0.5]:
            cutoff = ko - pd.Timedelta(hours=delta)
            try:
                dt, key = g.latest_before(paths, cutoff)
                path = dest / f"archive_{dt:%Y%m%d%H%M}.csv"
                if key not in done and not path.exists():
                    done.add(key)
                    raw = g.fetch(g.raw(g.CACHE, key))
                    dec = lzma.LZMADecompressor(memlimit=160_000_000)
                    body = dec.decompress(raw, max_length=35_000_000)
                    assert dec.eof
                    capture(body, dt, path)
                    time.sleep(0.25)
                report.append([cutoff, str(path), path.exists()])
            except Exception as exc:
                report.append([cutoff, str(exc), False])
                print(exc, flush=True)
                if getattr(exc, "code", None) == 429:
                    break
        if len(report) % 20 == 0:
            print(len(report), len(done), flush=True)
    pd.DataFrame(report, columns=["cutoff", "source", "ok"]).to_csv(
        ROOT / "snapshot_log.csv", index=False
    )


if __name__ == "__main__":
    main()
