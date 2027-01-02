from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from features import build,State
from squads import snapshot,confirmed
from predict import forecast
from train import proba,MODELS,OUT
from data import read_base,KEY,load

@pytest.fixture
def demo():
    rows=pd.DataFrame([('2020-01-01','A','B',2,0),('2020-01-02','C','D',1,2),('2020-01-02','B','A',1,0),('2020-01-04','A','D',3,1)],columns=KEY+['FTHG','FTAG'])
    rows.date=pd.to_datetime(rows.date);rows['HST']=3;return rows

def test_temporal_invariance(demo):
    before,_=build(demo);demo.loc[1:,['FTHG','HST']]=9
    after,_=build(demo);pd.testing.assert_frame_equal(before.loc[:2],after.loc[:2]); assert before.loc[2,'last']==demo.date.iloc[0]
    early,_=build(demo,1);assert pd.isna(early.loc[2,'last'])

def test_reversal(demo):
    _,s=build(demo.iloc[:1]);d=demo.date.iloc[1];h=s.features('A','B',d);a=s.features('B','A',d)
    assert h['pair_gd']==-a['pair_gd']>0 and h['diff_elo']==-a['diff_elo']>0
    assert h['h_gf5']==a['a_gf5'] and a['h_venue_n']==0

def test_news():
    cut=pd.Timestamp('2025-08-15T12:00Z'); rows=pd.DataFrame(dict(snapshot_utc=[cut-pd.Timedelta(hours=1),cut+pd.Timedelta(minutes=1)],code=[1,1],status=['a','i'],current_gw=[1,1],next_gw=[2,2],news_added=[None,None]))
    assert snapshot(rows,cut,1).status.tolist()==['a'];assert snapshot(rows,cut,3) is None
    assert snapshot(rows,cut+pd.Timedelta(days=3),1) is None
    rows.loc[0,'news_added']=cut+pd.Timedelta(seconds=1); assert snapshot(rows,cut,1) is None

def test_lineup():
    ko=pd.Timestamp('2026-09-11T17:00Z'); cut=ko-pd.Timedelta(minutes=30)
    rows=pd.DataFrame(dict(club=['A']*11+['B']*11,code=range(22),keeper=[True]+[False]*10+[True]+[False]*10,captured=cut))
    assert len(confirmed(rows,cut,'A','B',ko))==22
    assert confirmed(rows.iloc[:-1],cut,'A','B',ko) is None
    assert confirmed(rows,cut-pd.Timedelta(seconds=1),'A','B',ko) is None
    assert confirmed(rows,ko,'A','B',ko) is None

def test_mapping():
    class Scrambled:
        classes_=[2,0,1]
        def predict_proba(self,x): return np.array([[.1,.6,.3]])
    np.testing.assert_allclose(proba(Scrambled(),None),[[.6,.3,.1]])

def test_raw_offline(tmp_path,monkeypatch):
    import data
    monkeypatch.setattr(data,'SRC',tmp_path/'absent');monkeypatch.setattr(data,'OUT',tmp_path/'report')
    m=load();assert not m.duplicated(KEY).any();assert len(m)>=9930
    assert m.loc[m.Season=='2024/25','date'].count()==350

def test_replay():
    m,_,_=joblib.load(MODELS/'history.joblib'); est,cfg=joblib.load(MODELS/'frozen.joblib')
    table=pd.read_csv(OUT/'predictions.csv',parse_dates=['date','last']);r=table[table.method==cfg['method']].iloc[0]
    s=State()
    for game in m[m.date<r.date].itertuples(): s.update(game)
    assert s.last==r['last']<r.date
    x=pd.DataFrame([s.features(r.home,r.away,r.date)])[cfg['columns']]
    np.testing.assert_allclose(proba(est,x)[0],r[['H','D','A']].to_numpy(float),atol=1e-7)
    assert table['last'].lt(table.date).all() and (table[['H','D','A']]>=0).all().all()
    np.testing.assert_allclose(table[['H','D','A']].sum(axis=1),1)

def test_prediction_guards():
    d=str((pd.Timestamp.now()+pd.Timedelta(days=45)).date())
    for a,b,date in [('Arsenal','Arsenal',d),('Arsenal','Liverpool','2025-08-15')]:
        with pytest.raises(ValueError): forecast(a,b,date)
    with pytest.raises(ValueError): forecast('Arsenal','Liverpool',d,d+'T15:00')
    with pytest.raises(ValueError): forecast('Arsenal','Liverpool',d,d+'T15:00Z',d+'T15:00Z')
    result=forecast('Manchester United','Liverpool',d,mode='xi'); assert result['mode']=='history' and result['warnings']
    assert list(result['probabilities'])==list('HDA') and sum(result['probabilities'].values())==pytest.approx(1)

def test_app():
    from streamlit.testing.v1 import AppTest
    app_file = Path(__file__).resolve().parents[1] / "src" / "app.py"
    app = AppTest.from_file(str(app_file), default_timeout=30).run()
    assert not app.exception and not app.error
    assert len(app.get('progress'))==3
    app.selectbox[1].select(app.selectbox[0].value).run(); assert app.error and not app.exception
