from pathlib import Path

import pandas as pd
import pytest

from demo import make_demo
from predict import UK, forecast


def test_source_only_demo(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parents[1] / "src" / "app.py"
    monkeypatch.chdir(tmp_path)
    artifact = make_demo()
    before = artifact.read_bytes()
    with pytest.raises(FileExistsError):
        make_demo()
    assert artifact.read_bytes() == before
    date = pd.Timestamp.now(tz=UK).date() + pd.Timedelta(days=7)
    result = forecast('Brookfield', 'Harbour Town', date)
    assert set(result['probabilities']) == set('HDA')
    assert sum(result['probabilities'].values()) == pytest.approx(1)
    assert any('Synthetic demo' in note for note in result['warnings'])
    app = AppTest.from_file(str(app_file), default_timeout=30).run()
    assert not app.error and not app.exception and len(app.get('progress')) == 3
    assert any('Synthetic demo' in notice.value for notice in app.info)
