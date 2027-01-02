# Private benchmark notes

Estimate a home win (H), draw (D) or away win (A) before kickoff. This is a learning project, not a live results service. The model does not see the score, starting formation or shot count of the game it predicts.

## Start on Windows

Open PowerShell at the repository root. Use 64-bit Python 3.12. A fresh installation needs internet for packages, or a local wheelhouse. After installation the base workflow needs neither internet nor keys. Do not load joblib files from untrusted sources.

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py -m streamlit run streamlit_app.py --server.address localhost
```

Stop the server with Ctrl+C. The private bundle already includes trained models. For a source-only checkout, supply the raw files below and train before opening the app. `requirements.txt` provides looser version ranges for a fresh training environment; use the lock for the saved fit. If the example date has passed, choose a future UK date. These are hypothetical matchups, not verified fixtures.

```powershell
& $py src/predict.py Arsenal Liverpool 2027-01-09
& $py src/predict.py Arsenal Liverpool 2027-01-02 --mode day --gw 19 --kickoff 2027-01-02T15:00:00Z --cutoff 2027-01-01T15:00:00Z
& $py -m pytest -q
```

## Reproduce the study

Run from the project root. Save existing reports elsewhere before starting a new study: outputs are replaced. No activation or administrator access needed.

```powershell
& $py src/data.py                 # optional audit alone
& $py src/train.py develop        # history, fold scores and frozen.json
& $py src/train.py evaluate       # score once, then fit future.joblib
& $py src/timed.py                # optional separate scenario study after training
& $py -m pytest -q
```

Alternatively `& $py src/train.py` runs both main stages. Do not rerun evaluate to choose features. For refreshes within 2026/27 replace the season CSV in a working copy with a complete updated export, leave the original backed up, refresh optional sources if needed, and rebuild. Do not mix experimental models from an old build with refreshed base files. The study years are fixed in train.py; revise them deliberately for a new benchmark. Tests assume the supplied historical snapshot.

## Data and provenance

- `raw/history.zip` is the supplied English Premier League (EPL) Match Data 2000-2025.zip, renamed on copy, containing epl_final.csv. `raw/season-2526.csv` and `raw/season-2627.csv` use the compact Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, half-time, shots, shots on target, fouls, corners and cards format. Keep ISO dates and one row per completed game. These three are sufficient for offline training. Referee is dropped. `raw/details.zip` is an optional Understat 2025/26 team-log cross-check, not additional fixtures. `teams.csv` and `players.csv` are current identity checks only. The undated `team_elo.csv` covers just 16 current clubs; replayed Elo avoids look-ahead.
- 9,380 + 380 + 170 = 9,930 unique fixtures, no duplicate keys, missing original cells or FT conflicts. In five team records shots on target exceeded shots; both suspect counts were blanked, not their results. Original incomplete seasons: 2003/04 and 2004/05 (335 each), 2024/25 (350), 2026/27 (170 through 27 December 2026). No fabricated games.
- xGTables / Understat: https://www.xgtables.io/understat-data/ → `epl_sources/understat/YYYY/fixtures.csv`. Join on UK date and canonical home/away clubs; scores are checks, not keys. 3,420 matched after adding 30 missing 2024/25 results with source IDs (9,960 total). The additional results rely on this single fixture source, date bounds and fixture uniqueness checks. Missing box scores stay missing. Flagged xG is masked; probabilities and season totals are ignored.
- https://github.com/ScooterStuff/beat-the-bookie → `epl_sources/older_team_stats/XXYY_games.csv`. Pair venue-marked rows with reciprocal opponents and scores; 2,844 matched pairs and four unpaired rows. Possession after 2024/25 comes from Core, a potential definition change.
- https://github.com/olbauday/FPL-Core-Insights → `epl_sources/core/YYYY-YYYY/{teams,players}.csv` and `GW*/{matches,lineups,playermatchstats}.csv`. Map team codes and season player IDs to stable codes. Verify naive timestamps against official FPL fixtures when available. Ten extra Core results on 29–30 December were outside the supplied benchmark and are excluded from both fit and check. Liverpool v Man United on 19 October 2025: Core 0–1 versus supplied 1–2; Core fields excluded. On 379 overlapping fixtures Understat minus Core averaged +0.154 home and +0.116 away xG (mean absolute gaps 0.302 and 0.230). Separate windows, no substitution. Core’s 2026/27 player rows lack matching lineup membership here; no backfilling from current rosters.
- https://github.com/Randdalf/fplcache and https://fantasy.premierleague.com/api/bootstrap-static/ → `epl_sources/timed/*.csv`. Only the latest eligible timestamp within 48 hours with current/next GW matching the supplied round is accepted. Archived times are minute-granularity, not exact release times. Status i/s counts injuries/suspensions; other flags are not treated as definite absences. Chances and news are retained but not used as a medical inference. No inferred injuries from nonappearances. Archive gaps can trigger fallback. Never backdate a capture.

Optional downloads, not called by training or Streamlit:

```powershell
& $py src/get_epl_data.py
& $py -c "import pathlib,urllib.request; pathlib.Path('epl_sources/fpl_fixtures.json').write_bytes(urllib.request.urlopen('https://fantasy.premierleague.com/api/fixtures/',timeout=25).read())"
& $py src/snapshots.py
```

Inspect `manifest_*.csv` and `snapshot_log.csv` even on a nonzero downloader exit. This run: 192 saved files, 38 lineup warnings, 20 empty future player files; 667 of 676 archive cutoff lookups succeeded, nine failed. `snapshots.py` caches the index once; move `index.json` aside before a new archive refresh. For CSV-only import use the paths above, and for timed news include snapshot_utc, code, team_name, status, news_added, current_gw, next_gw. The original downloader's availability export alone lacks round context. Missing providers are optional. Never redistribute the local bundle without permission from the underlying providers.

## How it works

1. `features.py` batches each date **before** applying its results. A date-only forecast uses UK midnight, assuming earlier dates have settled. The day study also skips the UK cutoff date. Historical result publication timestamps are unavailable. Last 5/10 appearances include both venues. Three pseudo-games at running league rates shrink sparse estimates, starting with neutral constants. Missing provider stats are not zero. Separate home/away form, team differences, attack vs opponent defence and up to five oriented meetings within five years are available. Rest caps at 30 days; history older than 365 days is excluded. Elo starts at 1500, uses K=20 and 60 home points, shrinks 25% after 60 days and resets after 365. Promoted clubs have no imputed lower-division form.
2. `train.py` fits preprocessing inside each fold. Validation seasons start 2022, 2023 and 2024 (380 each); compare expanding history from 2000 vs 2017. Regularized multinomial logistic regression uses median fill, standardization and C=.003. XGBoost uses 80 shallow CPU trees, seed 42. No calibration fit: calibration.png is diagnostic. Additional blocks must improve mean log loss and at least two folds over their base. Within .002 of best eligible loss prefer the simpler estimator and fewer features. Frequency baseline 1.0636; logistic form/Elo 0.9640; adding goals and shots 0.9578; also possession 0.9567. The 92-feature version won the tie rule. Head-to-head 0.9586 and xG 0.9592 on top of goals and shots did not improve it.
3. Fit through 2024/25, then keep weights fixed for **both** later seasons while histories advance. `models/frozen.joblib` is the backtest estimator, `models/future.joblib` the all-history estimator and team state. Never use the latter for a past prediction. `reports/predictions.csv` contains dated forecasts and actuals. Lower log loss rewards probability quality, whereas accuracy looks only at the largest probability.

| Model | 2025/26 loss / accuracy (380) | 2026/27 loss / accuracy (170) |
|---|---:|---:|
| Training frequencies | 1.0819 / 42.63% | 1.0869 / 42.35% |
| Logistic (selected) | 1.0212 / 48.42% | 1.0486 / 42.94% |
| XGBoost | 1.0327 / 49.21% | 1.0359 / 47.06% |

Always-home accuracy equals the frequency baseline here. The chosen model got only one more top pick right than always-home on the forward sample. XGBoost beat it there, but changing the winner after testing would bias the study. Draw precision and recall were both zero for all models (undefined precision reported as zero). See `reports/metrics.csv` for macro F1 and confusion matrices: actual rows, predicted columns, both H/D/A. Example: Liverpool v Bournemouth, 15 August 2025, forecast 64.56/20.05/15.39%, actual 4–2. The replay test uses results only through 25 May.

## Timed modes are experiments

No matching pre-2025/26 player training history was available. `timed.py` compares small logistic fits on identical fixtures within each scenario, not the main frozen model. Train on 185 matches before January 2026, check 194 later in the season; for day mode also train on 379 and check 170. Use previous ten matches for lost minutes, goals plus assists and starter shares. Incomplete histories can leave those features missing; median fill is fit only on training data. The day-before count model scored 1.02925 versus 1.02913 history alone on the forward sample. Retrospective XI 1.09708 vs history 1.09637 on 194. No consistent gain. See `experimental.csv` and `experimental_predictions.csv`. The XI cutoff is a simulated 30 minutes pre-kickoff, **not** proof of lineup availability. No 2026/27 lineup files or verified live XI backtest. Do not compare these subset scores directly to the main holdout.

For `--mode xi` enter a complete confirmed XI from https://www.premierleague.com/en/pl-app in `epl_sources/confirmed.csv`: columns `home,away,kickoff,captured,club,code,keeper`. One row per starter, 22 unique stable FPL codes, 11 per club, one True keeper per side, one shared timezone-aware capture timestamp within four hours before kickoff; use ISO UTC timestamps. Never use future minutes, substitutions or ratings. If prior lineups or capture are unavailable it tries the earlier news model with `--gw`, then history. This bundle lacks recent prior XIs, so that fallback is expected. Day mode defaults to 24 hours before kickoff. Earlier custom cutoffs are respected. Date alone disables timed inputs. Refresh data before interpreting stale forecasts.

## Optional draw-model challenger

From the original reproducible fit (run `train.py develop` and `train.py evaluate` first if needed):

```powershell
& $py src/draw_study.py
& $py src/predict.py Arsenal Liverpool 2027-01-09 --model-version challenger
& $py -m pytest -q
```

Use a future date for CLI forecasts; in Streamlit choose **Try the experimental draw model**. The original remains default and still serves the separate timed modes. See `reports/draw_study/` for development, ranking, pick-policy, benchmark and per-fixture files. All inputs are local. The original artifacts and raw files are not modified by the study.

Ten candidates used expanding season folds (2021/22–2024/25). We tracked the real draw rate instead of randomly stratifying or duplicating draws. We tested pre-match parity and scoring features (including lagged xG in one candidate), a two-stage draw classifier, Poisson goal models and recency weights. The five-year half-life Poisson model had the lowest mean development log loss (0.9571 vs 0.9599 for the original). It assumes independent goal counts. Its optional 1.55× draw pick adjustment maximized development macro F1 on a fixed grid subject to no more than a two-point development accuracy loss. It changes picks, not probabilities.

| Previously examined benchmark | Original accuracy | Challenger draw-aware accuracy | Original / challenger draw recall | Original / challenger log loss |
|---|---:|---:|---:|---:|
| 2025/26 (380) | 48.42% | 49.47% | 0% / 14.42% (15 of 104) | 1.0212 / 1.0194 |
| 2026/27 (170) | 42.94% | 42.35% | 0% / 8.00% (4 of 50) | 1.0486 / 1.0444 |

Challenger argmax alone recognized no draws. The draw-aware rule made 72 draw picks, 19 correct (26.39% precision). XGBoost remained more accurate on 2026/27 (47.06%). Results on these already-seen benchmarks are not fresh confirmation. Next, add consistent historical, pre-cutoff matchup data and score a newly collected block of fixtures without tuning the frozen model or rule on that block.

## Private artifact handling

Publish only reviewed source, README, requirements and tests after approval. `.gitignore` excludes raw data, caches, reports, models and environments. This is a private reproduction bundle, not an upload artifact. `reports/` also contains audit.json, roster.json, coverage.csv, recovered.csv, unmatched files, folds.csv, ranking.csv, frozen.json, timing_coverage.csv and calibration.png. `models/history.joblib` caches the feature matrix and history for replay. Keep data and generated files local.

## README figures

The four statistical PNGs are aggregate-only plots produced from the local frozen benchmark; the dashboard PNG is a browser capture of the fictional demo. To rebuild the plots using your private artifacts:

```powershell
& $py src/make_readme_figures.py --artifacts . --out docs/images
```

The plot generator does not export fixture-level records or weights. Permutation importance was computed after fitting, on the 2025/26 benchmark; it was not used for model selection.
