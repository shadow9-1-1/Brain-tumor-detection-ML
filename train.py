"""Evaluate the three classifiers on common stratified folds and held-out images."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from dataset import LABELS
from features import CACHE
from models import MODELS, SEED, build_model

RESULTS = Path("results")


def split_indices(y):
    train, held_out = train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y, random_state=SEED)
    valid, test = train_test_split(
        held_out, test_size=0.5, stratify=y[held_out], random_state=SEED)
    return train, valid, test


def scores(y, predictions, probabilities):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, average="macro", zero_division=0)
    auc = roc_auc_score(y, probabilities, labels=LABELS, multi_class="ovr", average="macro")
    return dict(accuracy=accuracy_score(y, predictions), auc=float(auc), f1=float(f1),
                precision=float(precision), recall=float(recall))


def evaluate(model, X, y):
    if tuple(model.classes_) != LABELS:
        raise ValueError("Unexpected probability column order")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    return scores(y, predictions, probabilities), predictions, probabilities


def score_fold(name, X, y, fit, hold):
    model = build_model(name).fit(X[fit], y[fit])
    return evaluate(model, X[hold], y[hold])[0]


def cross_validate(name, X, y):
    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    with joblib.parallel_config(backend="loky", n_jobs=3, inner_max_num_threads=1):
        rows = joblib.Parallel()(
            joblib.delayed(score_fold)(name, X, y, fit, hold)
            for fit, hold in folds.split(X, y)
        )
    summary = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
    return summary, rows


def experiment(name, X, y, splits):
    train, valid, test = splits
    print(f"{name} | 10-fold CV on {len(train)} training images", flush=True)
    summary, folds = cross_validate(name, X[train], y[train])
    start = perf_counter()
    model = build_model(name).fit(X[train], y[train])
    fit_seconds = perf_counter() - start
    validation = evaluate(model, X[valid], y[valid])[0]
    start = perf_counter()
    metrics, predicted, probabilities = evaluate(model, X[test], y[test])
    evaluation_seconds = perf_counter() - start
    report = {
        "model": name,
        "labels": LABELS,
        "split_counts": {
            key: {label: int(np.sum(y[indices] == label)) for label in LABELS}
            for key, indices in zip(("training", "validation", "test"), splits)
        },
        "cv": summary,
        "folds": folds,
        "pca_variance": float(model.named_steps["pca"].explained_variance_ratio_.sum()),
        "validation": validation,
        "test": metrics,
        "confusion_matrix": confusion_matrix(y[test], predicted, labels=LABELS).tolist(),
        "per_class": classification_report(y[test], predicted, labels=LABELS,
                                           output_dict=True, zero_division=0),
        "fit_seconds": fit_seconds,
        "test_evaluation_seconds": evaluation_seconds,
        "roc": {},
    }
    for i, label in enumerate(LABELS):
        positive = y[test] == label
        fpr, tpr, _ = roc_curve(positive, probabilities[:, i])
        report["per_class"][label]["auc"] = float(roc_auc_score(positive, probabilities[:, i]))
        report["roc"][label] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    RESULTS.mkdir(exist_ok=True)
    # Store curve coordinates locally. Publish aggregate statistics only.
    curves = report.pop("roc")
    (CACHE.parent / f"{name}_roc.json").write_text(json.dumps(curves), encoding="utf8")
    (RESULTS / f"{name}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    joblib.dump(model, CACHE.parent / f"{name}.joblib")
    print(f"{name} | test", {key: round(value, 4) for key, value in metrics.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    args = parser.parse_args()
    with np.load(CACHE) as data:
        X, y = data["X"], data["y"]
    splits = split_indices(y)
    with threadpool_limits(limits=1):
        for name in MODELS if args.model == "all" else [args.model]:
            experiment(name, X, y, splits)


if __name__ == "__main__":
    main()
