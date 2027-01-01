# ⚽ EPL Match Outcome Predictor

**Pre-match probabilities for a home win, draw, or away win.**  
A Streamlit dashboard and a reproducible machine-learning study built around one rule: **the model cannot see the match it is predicting.**

[Try the demo](#-try-the-demo) · [See the results](#-benchmark-results) · [Train on local data](#-reproduce-the-study) · [Read the methodology](docs/benchmark.md)

| Interface | Training & evaluation | Public checkout |
|:---|:---|:---|
| Streamlit + command line | Rolling-season validation · fixed-model backtest | Fictional demo · no account, data download, or API key |

## 🚀 Try the demo

**Python 3.12 · Windows PowerShell.** Run in the project folder. The demo trains on generated scores for four fictional clubs, not EPL fixtures. It won't overwrite an existing model.

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py demo.py
& $py -m streamlit run app.py --server.address localhost
```

Choose two clubs and a future UK date. The dashboard shows three probability bars, recent form, and a short attack-versus-defence comparison. Stop the server with Ctrl+C.

<details>
<summary>Prefer the command line?</summary>

```powershell
$date = (Get-Date).AddDays(7).ToString('yyyy-MM-dd')
& $py predict.py Brookfield 'Harbour Town' $date
```

</details>

## 🧭 From fixture history to forecast

```mermaid
flowchart LR
    A[Completed matches] --> B[Date-safe replay]
    B --> C[Form, Elo, scoring and shot features]
    C --> D[Train on earlier seasons]
    D --> E[Home / draw / away probabilities]
    E --> F[Streamlit and CLI]
```

- **Original model:** regularized multinomial logistic regression. Compared against training frequencies and XGBoost.
- **Draw challenger:** Poisson goal models with a five-year recency half-life. An optional second pick rule can favour draws without changing the displayed probabilities.
- **Time matters:** a fixture only uses results from earlier dates; preprocessing is fit on training folds. Timed availability and XI modes are optional experiments with explicit fallbacks.

## 📊 Benchmark results

Reported from a private data snapshot. Models were fit through 2024/25 and kept fixed for both benchmark periods; match histories advanced as results arrived. **Lower log loss is better.**

| Model / decision rule | 2025/26 accuracy | 2025/26 log loss | 2026/27 accuracy | 2026/27 log loss |
|:---|---:|---:|---:|---:|
| Frequency baseline | 42.63% | 1.0819 | 42.35% | 1.0869 |
| Logistic regression · original default | 48.42% | 1.0212 | 42.94% | 1.0486 |
| XGBoost | 49.21% | 1.0327 | **47.06%** | **1.0359** |
| Poisson challenger · draw-aware rule | **49.47%** | **1.0194** | 42.35% | 1.0444 |

**380 matches** in 2025/26 and **170 matches** in the 2026/27 snapshot, through 27 December 2026. The draw-aware rule caught **19 of 154 draws**, versus none for the original model, but had worse accuracy in the later period. These were already-examined benchmarks for the challenger, not independent confirmation. Injury and XI inputs did not show consistent gains. This is a research project, not a live feed or betting system.

## 🔬 Reproduce the study

The repository does **not** ship match data, downloaded provider files, training exports, or model artifacts. Use a separate local checkout for real data you have permission to use. The base study expects `raw/history.zip` (containing `epl_final.csv`), `raw/season-2526.csv`, and `raw/season-2627.csv`. See the [input formats and source notes](docs/benchmark.md#data-and-provenance) for optional feeds and the coverage limits behind the published numbers.

```powershell
& $py train.py develop       # chronological folds and model selection
& $py train.py evaluate      # frozen evaluation, then future-fit model
& $py draw_study.py          # optional; compare draw-aware candidates
& $py timed.py               # optional; requires timestamped extras
& $py -m pytest -q           # full suite with the original benchmark snapshot
```

The full result tables are generated locally under `reports/`. Only load locally generated or trusted Joblib artifacts. To try the real challenger, use **Try the experimental draw model** in the dashboard or pass `--model-version challenger` to the CLI.

### Tests without private data

```powershell
& $py -m pytest -q test_demo.py test_draw_study.py test_project.py::test_temporal_invariance test_project.py::test_reversal test_project.py::test_news test_project.py::test_lineup test_project.py::test_mapping
```

Artifact-dependent tests in `test_draw_study.py` skip in a fresh checkout. The synthetic smoke test exercises both the predictor and the Streamlit app.

## 🗺️ Project map

| File | What it does |
|:---|:---|
| `app.py` · `predict.py` | Dashboard and command-line forecast |
| `data.py` · `features.py` | Audit, join, and replay fixture history |
| `train.py` · `draw_study.py` | Fit, benchmark, and compare draw strategies |
| `timed.py` · `squads.py` · `snapshots.py` | Experimental availability and lineup scenarios |
| `demo.py` · `test_*.py` | Synthetic demo and correctness checks |
| [Benchmark notes](docs/benchmark.md) | Reproducibility, provenance, metrics, and caveats |

<i>Independent portfolio project. Not affiliated with the Premier League or any data provider.</i>
