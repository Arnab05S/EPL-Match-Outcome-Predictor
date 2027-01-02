"""Public entry point; automatically builds the fictional demo on a clean checkout."""
from pathlib import Path
from runpy import run_path
import sys

import streamlit as st

SOURCE = Path(__file__).resolve().parent / 'src'
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from demo import make_demo
from train import MODELS

@st.cache_resource(show_spinner=False)
def prepare_model(path):
    if not Path(path).exists():
        try:
            make_demo()
        except FileExistsError:
            pass
    return True


prepare_model(str((MODELS / 'future.joblib').resolve()))

run_path(str(SOURCE / 'app.py'), run_name='__main__')
