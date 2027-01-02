"""Build publication-safe PNGs from local private benchmark artifacts."""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from train import LABELS, TARGET


COLORS = ['#138a72', '#d18414', '#2e61ba', '#8250ac']
NAMES = ['Frequency', 'Logistic', 'XGBoost', 'Poisson + rule']
LABEL_WORDS = ['Home win', 'Draw', 'Away win']


def save(fig, out, name):
    fig.savefig(out / (name + '.png'), dpi=160, bbox_inches='tight',
                facecolor='white', metadata={'Software': 'EPL Match Outcome Predictor'})
    plt.close(fig)


def figure_title(fig, title, subtitle):
    fig.suptitle(title, fontsize=20, fontweight='bold', x=0.08, ha='left', y=0.99)
    fig.text(0.08, 0.914, subtitle, fontsize=10, color='#475569')


def build_figures(artifacts, out):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.family': 'DejaVu Sans', 'text.color': '#14243a',
                         'axes.labelcolor': '#14243a', 'axes.titleweight': 'bold'})
    out.mkdir(parents=True, exist_ok=True)
    reports = artifacts / 'reports'
    pred = pd.read_csv(reports / 'predictions.csv', parse_dates=['date'])
    recent = pd.read_csv(reports / 'draw_study' / 'predictions.csv', parse_dates=['date'])
    logistic = pred[pred.method == 'logistic'].copy()
    logistic['season'] = np.where(logistic.date.dt.date < pd.Timestamp('2026-07-01').date(), 2025, 2026)
    recent['season'] = np.where(recent.date.dt.date < pd.Timestamp('2026-07-01').date(), 2025, 2026)
    logistic = logistic.merge(recent[['date','home','away','draw_aware_pick']],
                              on=['date','home','away'], validate='one_to_one')
    first = logistic[logistic.season == 2025]
    assert len(first) == 380 and len(logistic) == 550

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    figure_title(fig, 'Where the models get it wrong', '2025/26 benchmark · 380 matches · cells show fixture counts')
    for ax, pick, title in zip(axes, ['pick','draw_aware_pick'], ['Original logistic','Draw-aware challenger']):
        z = confusion_matrix(first.FTR, first[pick], labels=LABELS)
        ax.imshow(z, cmap='Blues', vmin=0, vmax=145)
        for i, j in np.ndindex(z.shape):
            ax.text(j, i, z[i,j], ha='center', va='center', weight='bold',
                    color='white' if z[i,j] >= 75 else '#14243a')
        ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
               xlabel='Predicted', ylabel='Actual', title=title)
    fig.tight_layout(rect=(0,0,1,.86))
    save(fig, out, 'confusion-matrix')

    fig, axes = plt.subplots(1, 2, figsize=(11,5))
    figure_title(fig, 'Do forecast probabilities match reality?', 'Original logistic regression · equal-count calibration bins · diagonal is ideal')
    for ax, season, label in zip(axes, (2025, 2026), ('2025/26', '2026/27 snapshot')):
        d = logistic[logistic.season == season]
        ax.plot([0,1],[0,1], linestyle='--', color='#94a3b8', linewidth=1)
        for c, name, color in zip(LABELS, LABEL_WORDS, COLORS):
            obs, avg = calibration_curve(d.FTR == c, d[c], n_bins=8, strategy='quantile')
            ax.plot(avg, obs, 'o-', color=color, label=name, markersize=4)
        ax.set(xlim=(0,1), ylim=(0,1), xlabel='Mean forecast probability', ylabel='Observed frequency',
               title=f'{label}  ·  n={len(d)}')
        ax.grid(alpha=.15)
        ax.legend(frameon=False, loc='upper left')
    fig.tight_layout(rect=(0,0,1,.86))
    save(fig, out, 'calibration-curves')

    v1 = pd.read_csv(reports / 'metrics.csv')
    v2 = pd.read_csv(reports / 'draw_study' / 'benchmark.csv')
    v2 = v2[v2.model == 'challenger_draw_aware'].rename(columns={'model':'method'})
    table = pd.concat([v1, v2], ignore_index=True)
    methods = ['frequency', 'logistic', 'boost', 'challenger_draw_aware']
    fig, axes = plt.subplots(1, 2, figsize=(12,4.7))
    figure_title(fig, 'Model comparison across seasons', 'Fixed-model benchmarks · 380 matches in 2025/26 and 170 in the 2026/27 snapshot')
    for ax, key, title, bounds in zip(axes, ['accuracy','loss'], ['Accuracy → higher is better','Log loss → lower is better'], [(0.40,.515),(.995,1.10)]):
        for i, (name, color) in enumerate(zip(methods, COLORS)):
            part = table[table.method == name].sort_values('season')
            y = part[key].to_numpy()
            assert len(y) == 2
            ax.plot([0,1], y, 'o-', lw=2.4, ms=6, color=color, label=NAMES[i])
        ax.set(xticks=[0,1], xticklabels=['2025/26','2026/27'], xlim=(-.16,1.16), ylim=bounds, title=title)
        ax.grid(axis='y', alpha=.23)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0,.09,1,.86))
    save(fig, out, 'model-comparison')

    fit, cfg = joblib.load(artifacts / 'models' / 'frozen.joblib')
    matches, features, _ = joblib.load(artifacts / 'models' / 'history.joblib')
    held = matches.Season == '2025/26'
    cols = cfg['columns']
    assert cfg['method'] == 'logistic' and held.sum() == 380
    with threadpool_limits(limits=2):
        perm = permutation_importance(fit, features.loc[held, cols], matches.loc[held, 'FTR'].map(TARGET),
                                     scoring='neg_log_loss', n_repeats=15, random_state=42, n_jobs=1)
    series = pd.Series(perm.importances_mean, index=cols).sort_values().tail(10)
    def readable(k):
        display = {'diff':'Home–away', 'a':'Away', 'h':'Home', 'elo':'Elo', 'gf':'goals for', 'ga':'goals against',
                   'gd':'goal difference', 'ppg':'points/game', 'sot':'shots on target', 'venue':'venue', 'rest':'rest',
                   'shots':'shots', 'n':'match count', 'eff':'goals per shot', 'l':'loss rate', 'w':'win rate', 'd':'draw rate', 'against':'shots on target allowed'}
        parts = [p for p in k.split('_')]
        words = []
        for part in parts:
            key = part.rstrip('0123456789')
            n = part[len(key):]
            words.append(display.get(key, key) + (f' · last {n}' if n else ''))
        return ' '.join(words)
    fig, ax = plt.subplots(figsize=(10,5.8))
    figure_title(fig, 'Which inputs mattered most?', 'Original logistic model · 2025/26 benchmark · 15 permutations per input')
    ax.barh([readable(k) for k in series.index], series.values, color=COLORS[0], height=.66)
    ax.set_xlabel('Mean increase in log loss after shuffling (larger = more important)')
    ax.grid(axis='x', alpha=.22)
    fig.tight_layout(rect=(0,0,1,.88))
    save(fig, out, 'feature-importance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, default=Path('docs/images'))
    args = parser.parse_args()
    build_figures(args.artifacts, args.out)
