from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def test_readme_local_files():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    paths = re.findall(r'\]\(([^\s)]+)\)', readme)
    checked = set()
    for target in paths:
        if target.startswith(('#', 'http://', 'https://')):
            continue
        path, _, anchor = target.partition('#')
        assert (ROOT / path).is_file(), target
        checked.add(path)
        if anchor:
            headings = (ROOT / path).read_text(encoding='utf-8').splitlines()
            slugs = {h.strip('# ').lower().replace(' ', '-') for h in headings if h.startswith('# ' ) or h.startswith('## ')}
            assert anchor in slugs, target
    assert 'docs/benchmark.md' in checked
    assert {p.name for p in (ROOT / 'docs' / 'images').glob('*.png')} == {
        'dashboard.png', 'confusion-matrix.png', 'feature-importance.png',
        'calibration-curves.png', 'model-comparison.png',
    }
    assert all(f'docs/images/{name}' in checked for name in {
        'dashboard.png', 'confusion-matrix.png', 'feature-importance.png',
        'calibration-curves.png', 'model-comparison.png',
    })


def test_cloud_entrypoint_cold_start(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30).run()
    assert not app.error and not app.exception
    assert len(app.get('progress')) == 3
    assert any('Synthetic demo' in notice.value for notice in app.info)
    assert (tmp_path / 'models' / 'future.joblib').exists()
