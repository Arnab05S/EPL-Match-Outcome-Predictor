"""Build a disposable dashboard demo from fictional data, never real forecasts."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from features import build
from train import MODELS, TARGET, columns, model


CLUBS = ['Brookfield', 'Harbour Town', 'Northbridge', 'Westmere']


def make_demo():
    dest = MODELS / 'future.joblib'
    rng = np.random.default_rng(42)
    today = pd.Timestamp.now(tz='Europe/London').tz_localize(None).normalize()
    pairs = [(i, j) for i in range(len(CLUBS)) for j in range(len(CLUBS)) if i != j]
    rows = []
    for n in range(96):
        h, a = pairs[n % len(pairs)]
        hg, ag = rng.poisson([1.45 + .22 * (a - h), 1.15 + .22 * (h - a)])
        rows.append(dict(date=today - pd.Timedelta(days=3 * (96 - n)), home=CLUBS[h], away=CLUBS[a],
                         FTHG=hg, FTAG=ag, FTR='H' if hg > ag else 'A' if ag > hg else 'D'))
    matches = pd.DataFrame(rows)
    x, state = build(matches)
    cols = columns(x, 'base+goals')
    with threadpool_limits(limits=2):
        est = model('logistic').fit(x[cols], matches.FTR.map(TARGET))
    dest.parent.mkdir(exist_ok=True)
    with dest.open('xb') as f:
        joblib.dump((est, dict(columns=cols, demo=True), state, sorted(CLUBS)), f)
    return dest


if __name__ == '__main__':
    try:
        print(f'Created {make_demo()} from fictional matches. Run streamlit run app.py.')
    except FileExistsError:
        raise SystemExit('A model already exists. Use a clean checkout for the demo; no file changed.')
