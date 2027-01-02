import joblib
import numpy as np
import pandas as pd
import pytest

from draw_study import enrich, picks, probabilities, score_probabilities, season_masks
from features import State
from predict import DRAW_STUDY_MODEL, forecast, UK
from train import MODELS
from pathlib import Path


def test_goal_probabilities_and_draw_policy():
    p = score_probabilities([1.3, 2.1, .6], [1.3, .6, 2.1])
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p[0, 0] == pytest.approx(p[0, 2])
    np.testing.assert_allclose(p[1], p[2, ::-1])
    q = np.array([[.41, .29, .30]])
    frozen = q.copy()
    assert picks(q)[0] == 0 and picks(q, 1.55)[0] == 1
    np.testing.assert_array_equal(q, frozen)


def test_rolling_seasons():
    m = pd.DataFrame(dict(Season=['2023/24', '2024/25', '2025/26'],
                          date=pd.to_datetime(['2024-05-01', '2024-08-01', '2025-08-01'])))
    tr, va = season_masks(m, 2024)
    assert tr.tolist() == [True, False, False]
    assert va.tolist() == [False, True, False]
    m.loc[0, 'date'] = m.loc[1, 'date']
    with pytest.raises(AssertionError):
        season_masks(m, 2024)


@pytest.mark.skipif(not DRAW_STUDY_MODEL.exists(), reason='Run draw_study.py first')
def test_frozen_challenger_replay():
    m, _, _ = joblib.load(MODELS / 'history.joblib')
    fit, selection = joblib.load(MODELS / 'draw_study_frozen.joblib')
    table = pd.read_csv('reports/draw_study/predictions.csv', parse_dates=['date', 'last'])
    r = table.iloc[0]
    state = State()
    for game in m[m.date < r.date].itertuples():
        state.update(game)
    assert (table['last'] < table.date).all() and state.last == r['last']
    p = probabilities(fit, enrich(pd.DataFrame([state.features(r.home, r.away, r.date)])))
    np.testing.assert_allclose(p[0], r[['H','D','A']].to_numpy(float), atol=1e-9)
    assert 'HDA'[picks(p, selection['draw_weight'])[0]] == r.draw_aware_pick


@pytest.mark.skipif(not DRAW_STUDY_MODEL.exists(), reason='Run draw_study.py first')
def test_challenger_cli_backend_and_dashboard():
    from streamlit.testing.v1 import AppTest

    date = (pd.Timestamp.now(tz=UK) + pd.Timedelta(days=45)).date()
    original = forecast('Arsenal', 'Liverpool', date)
    improved = forecast('Arsenal', 'Liverpool', date, model_version='challenger')
    assert original['model_version'] == 'original' and original['draw_aware_pick'] is None
    assert improved['model_version'] == 'challenger' and improved['draw_aware_pick'] in 'HDA'
    assert improved['pick'] == max(improved['probabilities'], key=improved['probabilities'].get)
    assert sum(improved['probabilities'].values()) == pytest.approx(1)
    with pytest.raises(ValueError, match='only with match history'):
        forecast('Arsenal', 'Liverpool', date, mode='xi', model_version='challenger')
    app_file = Path(__file__).resolve().parents[1] / "src" / "app.py"
    app = AppTest.from_file(str(app_file), default_timeout=30).run()
    assert any('Model: original' in caption.value for caption in app.caption)
    app.checkbox[0].check().run()
    assert not app.exception and not app.error
    assert any('Draw-aware pick:' in line.value for line in app.markdown)
