"""Metric computation, aggregation and budgeted cross-validation helpers."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

METRIC_COLUMNS = [
    "representation",
    "model",
    "fold",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "fit_seconds",
    "predict_seconds",
    "oov_rate",
    "n_train",
    "n_test",
]

SUMMARY_METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "fit_seconds",
    "predict_seconds",
    "oov_rate",
]


def compute_metrics(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def confusion_matrix_counts(y_true, y_pred, labels) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=labels).astype(int).tolist()


def aggregate_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold metrics into mean/std rows per representation x model."""
    if metrics_df.empty:
        return pd.DataFrame()
    grouped = metrics_df.groupby(["representation", "model"], sort=False)
    records = []
    for (representation, model), block in grouped:
        row = {"representation": representation, "model": model}
        for metric in SUMMARY_METRICS:
            values = block[metric].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        row["n_train"] = int(block["n_train"].iloc[0])
        row["n_test"] = int(block["n_test"].iloc[0])
        row["n_folds"] = int(len(block))
        records.append(row)
    return pd.DataFrame(records)


def fit_predict_fold(representation, model, train_texts, y_train, test_texts):
    """Fit one representation + classifier pair on one training fold."""
    representation = clone(representation)
    model = clone(model)

    start = time.perf_counter()
    x_train = representation.fit_transform(train_texts, y_train)
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    x_test = representation.transform(test_texts)
    y_pred = model.predict(x_test)
    predict_seconds = time.perf_counter() - start

    return representation, model, np.asarray(y_pred), fit_seconds, predict_seconds
