"""Compare pre-match models on rolling seasons without changing the v1 artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import skellam
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from train import LABELS, MODELS, TARGET, metrics, model, proba

OUT = Path('reports/draw_study')
DEV = (2021, 2022, 2023, 2024)
BENCHMARK = (2025, 2026)
DRAW_MULTIPLIERS = np.arange(1, 2.01, 0.05).round(2)
MAX_DEV_ACCURACY_COST = 0.02
MATCHUP = ['elo_gap', 'form_gap', 'venue_gap', 'attack_gap', 'attack_total',
           'shot_threat_total', 'shot_threat_gap', 'draw_form', 'xg_total', 'xg_gap']


def enrich(x):
    """Derive only from date-safe historical features; no current match statistics."""
    out = x.copy()
    out['elo_gap'] = (x.diff_elo + 60).abs()
    out['form_gap'] = x.diff_gd10.abs()
    out['venue_gap'] = x.diff_venue_gd.abs()
    out['attack_gap'] = (x.home_attack - x.away_attack).abs()
    out['attack_total'] = x.home_attack + x.away_attack
    h_threat = x.h_sot10 + x.a_against10
    a_threat = x.a_sot10 + x.h_against10
    out['shot_threat_total'] = h_threat + a_threat
    out['shot_threat_gap'] = (h_threat - a_threat).abs()
    out['draw_form'] = (x.h_d10 + x.a_d10) / 2
    hx = x.h_xg10 + x.a_xga10
    ax = x.a_xg10 + x.h_xga10
    out['xg_total'] = hx + ax
    out['xg_gap'] = (hx - ax).abs()
    return out


def pipe(estimator):
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                         StandardScaler(), estimator)


def age_weights(dates, half_life):
    if half_life is None:
        return None
    w = np.exp2(-(dates.max() - dates).dt.days / (365.25 * half_life))
    return (w / w.mean()).to_numpy()


def fit_candidate(name, x, m, base, old_boost=None):
    y = m.FTR.map(TARGET)
    if name in ('logistic', 'boost'):
        return dict(kind=name, base=base, est=model(name).fit(x[base], y))
    short_xg = name.endswith('_xg')
    engineered = MATCHUP if short_xg else MATCHUP[:-2]
    cols = base + engineered + (['h_xg10', 'h_xga10', 'a_xg10', 'a_xga10'] if short_xg else [])
    w = age_weights(m.date, 5 if name.endswith('_recent') else None)
    logistic = lambda: pipe(LogisticRegression(C=.003, max_iter=600, random_state=42))
    if name.startswith('blend'):
        goal_fit = fit_candidate('poisson_recent', x, m, base)
        if old_boost is None:
            old_boost = fit_candidate('boost', x, m, base)
        return dict(kind='blend', parts=(goal_fit, old_boost))
    if name.startswith('poisson'):
        fits = []
        for target in ('FTHG', 'FTAG'):
            est = pipe(PoissonRegressor(alpha=.10, max_iter=300))
            fits.append(est.fit(x[cols], m[target], poissonregressor__sample_weight=w))
        return dict(kind='poisson', cols=cols, fits=fits)
    if name.startswith('two_stage'):
        draw_cols = engineered + ['h_cs10', 'a_cs10', 'h_n', 'a_n']
        not_draw = y != 1
        draw = logistic().fit(x[draw_cols], ~not_draw, logisticregression__sample_weight=w)
        win = logistic().fit(x.loc[not_draw, base], y[not_draw] == 0,
                             logisticregression__sample_weight=None if w is None else w[not_draw])
        return dict(kind='two_stage', base=base, draw_cols=draw_cols, draw=draw, win=win)
    est = logistic().fit(x[cols], y, logisticregression__sample_weight=w)
    return dict(kind='matchup', base=cols, est=est)


def score_probabilities(home, away):
    """Whole Skellam distribution (no finite-grid tail to discard)."""
    h, a = (np.clip(rate, 0.01, 12) for rate in (home, away))
    p = np.column_stack([skellam.sf(0, h, a), skellam.pmf(0, h, a), skellam.cdf(-1, h, a)])
    return p / p.sum(axis=1, keepdims=True)


def probabilities(fit, x):
    kind = fit['kind']
    if kind == 'blend':
        return sum(probabilities(part, x) for part in fit['parts']) / len(fit['parts'])
    if kind == 'poisson':
        return score_probabilities(*(est.predict(x[fit['cols']]) for est in fit['fits']))
    if kind == 'two_stage':
        d = fit['draw'].predict_proba(x[fit['draw_cols']])[:, 1]
        w = fit['win'].predict_proba(x[fit['base']])[:, 1]
        return np.column_stack([(1-d)*w, d, (1-d)*(1-w)])
    return proba(fit['est'], x[fit['base']])


def picks(p, draw_weight=1):
    """Apply the optional pick rule without editing the probabilities."""
    return (p * np.array([1, draw_weight, 1])).argmax(axis=1)


def report(y, p, draw_weight=1):
    pick = picks(p, draw_weight)
    row = metrics(y, np.eye(3)[pick])
    row.update(loss=log_loss(y, p, labels=[0, 1, 2]),
               draw_brier=brier_score_loss(y == 1, p[:, 1]),
               draw_ap=average_precision_score(y == 1, p[:, 1]),
               draw_rate=float((y == 1).mean()), mean_draw_probability=float(p[:, 1].mean()),
               draw_picks=int((pick == 1).sum()), draw_correct=int(((pick == 1) & (y == 1)).sum()))
    return row


def season_masks(m, year):
    season = m.Season.str[:4].astype(int)
    tr, va = season < year, season == year
    assert tr.any() and va.any() and m.loc[tr, 'date'].max() < m.loc[va, 'date'].min()
    return tr, va


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path('reports/frozen.json').read_text())
    base = cfg['columns']
    m, raw, state = joblib.load(MODELS / 'history.joblib')
    assert (raw['last'].isna() | (raw['last'] < m.date)).all()
    x = enrich(raw)
    names = ('logistic', 'boost', 'matchup', 'matchup_recent', 'matchup_xg',
             'two_stage', 'two_stage_recent', 'poisson', 'poisson_recent', 'blend')
    rows, oof = [], {name: [] for name in names}
    for year in DEV:
        tr, va = season_masks(m, year)
        y = m.loc[va, 'FTR'].map(TARGET).to_numpy()
        fold_fits = {}
        for name in names:
            fit = fit_candidate(name, x.loc[tr], m.loc[tr], base, fold_fits.get('boost'))
            fold_fits[name] = fit
            p = probabilities(fit, x.loc[va])
            oof[name].append((y, p))
            rows.append(dict(season=year, model=name, train_n=int(tr.sum()),
                             train_last=str(m.loc[tr, 'date'].max().date()), **report(y, p)))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / 'development.csv', index=False)
    rank = scores.groupby('model')[['loss','accuracy','macro_f1','draw_ap','draw_brier']].mean().sort_values('loss')
    rank.to_csv(OUT / 'ranking.csv')
    selected = rank.index[0]
    dev_y = np.concatenate([y for y, _ in oof[selected]])
    dev_p = np.concatenate([p for _, p in oof[selected]])
    policies = pd.DataFrame([dict(draw_weight=w, **report(dev_y, dev_p, w)) for w in DRAW_MULTIPLIERS])
    accepted = policies[policies.accuracy >= policies.accuracy.iloc[0] - MAX_DEV_ACCURACY_COST]
    policy = accepted.sort_values(['macro_f1','accuracy','draw_weight'], ascending=[False,False,True]).iloc[0]
    weight = float(policy.draw_weight)
    policies.to_csv(OUT / 'policy_development.csv', index=False)
    selection = dict(model=selected, draw_weight=weight, development=list(DEV),
                     accuracy_cost_cap=MAX_DEV_ACCURACY_COST, training_through='2024/25')
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    tr, _ = season_masks(m, min(BENCHMARK))
    best = fit_candidate(selected, x.loc[tr], m.loc[tr], base)
    old, old_cfg = joblib.load(MODELS / 'frozen.joblib')
    old_predictions = pd.read_csv('reports/predictions.csv', parse_dates=['date'])
    rows, details = [], []
    for year in BENCHMARK:
        _, va = season_masks(m, year)
        y = m.loc[va, 'FTR'].map(TARGET).to_numpy()
        fixtures = m.loc[va, ['date','home','away','FTR']].copy()
        fixtures['last'] = raw.loc[va, 'last']
        legacy = proba(old, raw.loc[va, old_cfg['columns']])
        challenger = probabilities(best, x.loc[va])
        for name in ('logistic', 'boost'):
            reference = fixtures.merge(old_predictions.loc[old_predictions.method == name, ['date','home','away','H','D','A']],
                                       on=['date','home','away'], how='left', validate='one_to_one')
            p = reference[list(LABELS)].to_numpy()
            if name == 'logistic':
                np.testing.assert_allclose(p, legacy, atol=1e-8)
            assert np.isfinite(p).all()
            rows.append(dict(season=year, model='v1_' + name, **report(y, p)))
        for name, w in [('challenger_argmax', 1), ('challenger_draw_aware', weight)]:
            rows.append(dict(season=year, model=name, **report(y, challenger, w)))
        fixtures[list(LABELS)] = challenger
        fixtures['argmax_pick'] = LABELS[picks(challenger)]
        fixtures['draw_aware_pick'] = LABELS[picks(challenger, weight)]
        details.append(fixtures)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / 'benchmark.csv', index=False)
    pd.concat(details).to_csv(OUT / 'predictions.csv', index=False)
    joblib.dump((best, selection), MODELS / 'draw_study_frozen.joblib')
    clubs = sorted(m.loc[m.Season.str[:4].astype(int) == max(BENCHMARK), 'home'].unique())
    joblib.dump((fit_candidate(selected, x, m, base), selection, state, clubs),
                MODELS / 'draw_study_future.joblib')
    print(rank.round(4).to_string())
    print(selection)
    print(results[['season','model','loss','accuracy','macro_f1','draw_precision','draw_recall','draw_ap','draw_picks','draw_correct']].round(4).to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
