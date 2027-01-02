"""Run from project root: python train.py [develop|evaluate|all]."""

import json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    log_loss,
    accuracy_score,
    f1_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from data import load, OUT
from features import build, group

MODELS = Path("models")
LABELS = np.array(list("HDA"))
TARGET = {"H": 0, "D": 1, "A": 2}
FOLDS = [2022, 2023, 2024]
METHODS = ["frequency", "logistic", "boost"]


def model(method):
    if method == "frequency":
        return DummyClassifier(strategy="prior")
    if method == "boost":
        return XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.75,
            min_child_weight=15,
            reg_lambda=5,
            n_jobs=2,
            random_state=42,
            tree_method="hist",
        )
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.003, max_iter=600, random_state=42),
    )


def proba(est, x):
    p = est.predict_proba(x)[:, [list(est.classes_).index(i) for i in range(3)]].astype(
        float
    )
    assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1)
    return p / p.sum(1, keepdims=True)


def metrics(y, p):
    pred = p.argmax(1)
    return dict(
        loss=log_loss(y, p, labels=[0, 1, 2]),
        accuracy=accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0),
        draw_precision=precision_score(y == 1, pred == 1, zero_division=0),
        draw_recall=recall_score(y == 1, pred == 1, zero_division=0),
        home_accuracy=float((y == 0).mean()),
        n=len(y),
        matrix_HDA=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    )


def columns(x, groups):
    return [k for k in x if k != "last" and group(k) in groups.split("+")]


def develop(m, x):
    year = m.Season.str[:4].astype(int)
    y = m.FTR.map(TARGET)
    results = []
    blocks = [
        "base",
        "base+goals",
        "base+goals+stats",
        "base+pair",
        "base+goals+stats+pair",
    ]
    for extra in ["xg", "pos", "xg+pos"]:
        if all(m["home_" + s].notna()[year < 2022].any() for s in extra.split("+")):
            blocks.extend(["base+" + extra, "base+goals+stats+" + extra])
    for groups in blocks:
        cols = columns(x, groups)
        for start in [2000, 2017]:
            for method in METHODS:
                if method == "frequency" and groups != "base":
                    continue
                for end in FOLDS:
                    tr = (year >= start) & (year < end)
                    va = year == end
                    fit = model(method).fit(x.loc[tr, cols], y[tr])
                    p = proba(fit, x.loc[va, cols])
                    results.append(
                        dict(
                            groups=groups,
                            method=method,
                            start=start,
                            fold=end,
                            train_n=int(tr.sum()),
                            features=len(cols),
                            **metrics(y[va], p),
                        )
                    )
    r = pd.DataFrame(results)
    r.to_csv(OUT / "folds.csv", index=False)
    rank = r.pivot(
        index=["method", "groups", "start", "features"], columns="fold", values="loss"
    ).reset_index()
    rank["mean"] = rank[FOLDS].mean(axis=1)

    # Extra features must beat their own base in at least two folds and on average.
    def eligible(row):
        b = rank[
            (rank.method == row.method)
            & (rank.start == row.start)
            & (rank.groups == "base")
        ].iloc[0]
        return row.groups == "base" or (
            row["mean"] < b["mean"] and sum(row[f] < b[f] for f in FOLDS) >= 2
        )

    rank["eligible"] = rank.apply(eligible, axis=1)
    rank = rank.sort_values("mean")
    rank.to_csv(OUT / "ranking.csv", index=False)
    good = rank[rank.eligible]
    tied = good[good["mean"] <= good["mean"].min() + 0.002].copy()
    tied["complexity"] = tied.method.map(dict(zip(METHODS, range(3))))
    win = tied.sort_values(["complexity", "features", "mean"]).iloc[0]
    cfg = dict(
        method=win.method,
        groups=win.groups,
        start=int(win.start),
        columns=columns(x, win.groups),
    )
    (OUT / "frozen.json").write_text(json.dumps(cfg, indent=2))
    print(rank.head(5).to_string(index=False))
    print("Frozen:", win.to_dict())


def calibration(y, p, ax):
    ax.plot([0, 1], [0, 1], ":", color="gray")
    for i, label in enumerate(LABELS):
        obs, forecast = calibration_curve(
            y == i, p[:, i], n_bins=8, strategy="quantile"
        )
        ax.plot(forecast, obs, "o-", label=label, ms=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Forecast", ylabel="Observed")
    ax.legend()


def evaluate(m, x, state):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = json.loads((OUT / "frozen.json").read_text())
    year = m.Season.str[:4].astype(int)
    y = m.FTR.map(TARGET)
    cols = cfg["columns"]
    train = (year >= cfg["start"]) & (year < 2025)
    scores = []
    preds = []
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for j, method in enumerate(METHODS):
        fit = model(method).fit(x.loc[train, cols], y[train])
        if method == cfg["method"]:
            joblib.dump((fit, cfg), MODELS / "frozen.joblib")
        for i, end in enumerate([2025, 2026]):
            mask = year == end
            p = proba(fit, x.loc[mask, cols])
            scores.append(dict(season=end, method=method, **metrics(y[mask], p)))
            rows = m.loc[mask, ["date", "home", "away", "FTR"]].copy()
            rows["last"] = x.loc[mask, "last"]
            rows["method"] = method
            rows[list(LABELS)] = p
            rows["pick"] = LABELS[p.argmax(1)]
            preds.append(rows)
            calibration(y[mask], p, axes[i, j])
            axes[i, j].set_title(f"{end} / {method}")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png")
    plt.close(fig)
    pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)
    results = pd.DataFrame(scores)
    results.to_csv(OUT / "metrics.csv", index=False)
    print(results.to_string(index=False))
    final = model(cfg["method"]).fit(
        x.loc[year >= cfg["start"], cols], y[year >= cfg["start"]]
    )
    joblib.dump(
        (final, cfg, state, sorted(m[year == year.max()].home.unique())),
        MODELS / "future.joblib",
    )


def main(action):
    MODELS.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        if action in ["all", "develop"]:
            m = load()
            x, state = build(m)
            joblib.dump((m, x, state), MODELS / "history.joblib")
            develop(m, x)
        if action == "evaluate":
            m, x, state = joblib.load(MODELS / "history.joblib")
        if action in ["all", "evaluate"]:
            evaluate(m, x, state)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
