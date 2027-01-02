# ⚽ EPL Match Outcome Predictor

**Pre-match probabilities for a home win, draw, or away win.**  
A Streamlit dashboard and a reproducible machine-learning study built around one rule: **the model cannot see the match it is predicting.**

[Try the demo](#-try-the-demo) · [Deployment instructions](docs/publishing.md#deploy-on-streamlit-community-cloud) · [See the results](#-benchmark-results) · [Train on local data](#-reproduce-the-study) · [Read the methodology](docs/benchmark.md)

| Interface | Training & evaluation | Public checkout |
|:---|:---|:---|
| Streamlit + command line | Rolling-season validation · fixed-model backtest | Demo · no account, data download, or API key |

## 🚀 Try the demo
## [![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://epl-match-outcome-predictor-y5j7kkvpn63xmdz3r4r5pg.streamlit.app/)

![EPL Match Outcome Predictor showing Arsenal vs Liverpool predictions](docs/images/dashboard.png)

**Python 3.12 · Windows PowerShell.** Run in the project folder. The deployed application supports all 20 Premier League clubs. The local demo uses four fictional clubs so users can explore the application without downloading datasets or trained models. It won't overwrite an existing model.

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py -m streamlit run streamlit_app.py --server.address localhost
```

Choose two clubs and a future UK date. The dashboard shows three probability bars, recent form, and a short attack-versus-defence comparison. Stop the server with Ctrl+C.

<details>
<summary>Prefer the command line?</summary>

```powershell
$date = (Get-Date).AddDays(7).ToString('yyyy-MM-dd')
& $py src/predict.py Brookfield 'Harbour Town' $date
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

### What the models got right and wrong

![Confusion matrices for the original and draw-aware models](docs/images/confusion-matrix.png)

The draw-aware rule recovered 15 of 104 draws in 2025/26, but also called some decisive matches as draws. Rows are actual outcomes; columns are picks.

<details>
<summary><strong>View feature importance, calibration and model comparison</strong></summary>

![Permutation feature importance for the original logistic model](docs/images/feature-importance.png)

Permutation importance measures how much log loss rose after shuffling an input on 2025/26. Correlated inputs can share credit; this is not a causal claim.

![Reliability curves for home, draw and away probabilities across both benchmarks](docs/images/calibration-curves.png)

![Accuracy and log-loss comparison across both benchmark seasons](docs/images/model-comparison.png)

</details>

## 🔬 Reproduce the study

The repository does **not** ship match data, downloaded provider files, training exports, or model artifacts. Use a separate local checkout for real data you have permission to use. The base study expects `raw/history.zip` (containing `epl_final.csv`), `raw/season-2526.csv`, and `raw/season-2627.csv`. See the [input formats and source notes](docs/benchmark.md#data-and-provenance) for optional feeds and the coverage limits behind the published numbers.

```powershell
& $py src/train.py develop       # chronological folds and model selection
& $py src/train.py evaluate      # frozen evaluation, then future-fit model
& $py src/draw_study.py          # optional; compare draw-aware candidates
& $py src/timed.py               # optional; requires timestamped extras
& $py -m pytest -q           # full suite with the original benchmark snapshot
```

The full result tables are generated locally under `reports/`. Only load locally generated or trusted Joblib artifacts. To try the real challenger, use **Try the experimental draw model** in the dashboard or pass `--model-version challenger` to the CLI.

### Tests without private data

```powershell
& $py -m pytest -q tests/test_demo.py tests/test_draw_study.py tests/test_docs.py tests/test_project.py::test_temporal_invariance tests/test_project.py::test_reversal tests/test_project.py::test_news tests/test_project.py::test_lineup tests/test_project.py::test_mapping
```

The public GitHub Actions workflow runs these checks on pushes and pull requests. Artifact-dependent challenger tests skip in a fresh checkout. The smoke tests cover the predictor, the dashboard, the Cloud cold start and the README’s local links.

## 🗺️ Project map

| File | What it does |
|:---|:---|
| `streamlit_app.py` · `src/app.py` | Community Cloud entry point and dashboard |
| `src/` | CLI, fixture history, models, timed scenarios and figure generator |
| `tests/` | Forecast, workflow, and documentation checks |
| `.github/workflows/public-tests.yml` | Public continuous integration |
| [Benchmark notes](docs/benchmark.md) | Reproducibility, provenance, metrics, and caveats |

<i>Independent portfolio project. Not affiliated with the Premier League or any data provider.</i>

## Contact
This website is maintained and created by [Arnab05S](https://github.com/Arnab05S/). Open an issue on GitHub for questions or bug reports or any other assistance.
