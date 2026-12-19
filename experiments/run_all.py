#!/usr/bin/env python3
"""Run the full 4 representations x 5 classifiers x 5 shared folds experiment.

The experiment is checkpointed per (representation, fold) unit under
``results/cache/``. A finished unit contains the five classifier metric rows,
out-of-fold predictions, the OOV diagnostics and the confusion matrices for
that fold. Re-running the script skips completed units, so an interrupted run
can always resume without losing work.

Final outputs (under results/ by default):
  metrics.csv                 one row per representation x model x fold (100 rows)
  metrics_summary.csv         mean/std per representation x model (20 rows)
  predictions.csv             out-of-fold predictions for every pair
  confusion_matrices.json     summed confusion matrices per pair
  oov_summary.csv             per-representation, per-fold OOV/coverage diagnostics
  dummy_baseline.csv          majority-class sanity check on the same folds
  best_pipeline.json          best pair by mean macro-F1
  figures/metrics_heatmap.png
  figures/confusion_matrix_best.png
  figures/oov.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    DEFAULT_CORPUS,
    DEFAULT_EXPERIMENT,
    DEFAULT_METADATA,
    DEFAULT_SPLITS,
    load_corpus,
    load_experiment_config,
    load_splits,
    load_themes,
)
from src.evaluation import (  # noqa: E402
    METRIC_COLUMNS,
    aggregate_metrics,
    compute_metrics,
    confusion_matrix_counts,
)
from src.models import make_model  # noqa: E402
from src.oov import summarise_oov  # noqa: E402
from src.plots import plot_confusion_matrix, plot_metrics_heatmap, plot_oov  # noqa: E402
from src.representations import make_representation  # noqa: E402


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def unit_path(cache_dir: Path, rep_name: str, fold_idx: int) -> Path:
    return cache_dir / f"{rep_name}_fold{fold_idx}.json"


def fit_unit(
    rep_name: str,
    fold: dict,
    texts,
    labels,
    ids,
    rep_proto,
    model_specs,
    labels_order,
    seed: int,
):
    """Fit one representation x fold unit and all classifiers on that fold."""
    fold_idx = int(fold["fold"])
    train_idx = [int(i) for i in fold["train_idx"]]
    test_idx = [int(i) for i in fold["test_idx"]]
    train_texts = [texts[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]
    y_train = [labels[i] for i in train_idx]
    y_test = [labels[i] for i in test_idx]

    representation = clone(rep_proto)
    start = time.perf_counter()
    x_train = representation.fit_transform(train_texts, y_train)
    rep_fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    x_test = representation.transform(test_texts)
    rep_transform_seconds = time.perf_counter() - start

    fold_oov = summarise_oov(rep_name, representation, train_texts, test_texts, fold_idx)

    unit_metrics = []
    unit_predictions = []
    unit_confusion = {}
    model_times = []
    for idx, (model_name, classifier_proto) in enumerate(model_specs):
        classifier = clone(classifier_proto)
        start = time.perf_counter()
        classifier.fit(x_train, y_train)
        model_fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        y_pred = classifier.predict(x_test)
        model_predict_seconds = time.perf_counter() - start

        metrics = compute_metrics(y_test, y_pred)
        unit_metrics.append(
            {
                "representation": rep_name,
                "model": model_name,
                "fold": fold_idx,
                **metrics,
                "fit_seconds": float(rep_fit_seconds + model_fit_seconds),
                "predict_seconds": float(rep_transform_seconds + model_predict_seconds),
                "oov_rate": float(fold_oov["oov_rate"]),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
            }
        )
        for item_idx, y_true_item, y_pred_item in zip(test_idx, y_test, y_pred):
            unit_predictions.append(
                {
                    "representation": rep_name,
                    "model": model_name,
                    "fold": fold_idx,
                    "book_id": str(ids[item_idx]),
                    "label": str(labels[item_idx]),
                    "y_true": str(y_true_item),
                    "y_pred": str(y_pred_item),
                }
            )
        unit_confusion[model_name] = {
            "labels": labels_order,
            "matrix": confusion_matrix_counts(y_test, y_pred, labels_order),
        }
        model_times.append(f"{model_name}={model_fit_seconds:.1f}s")

    payload = {
        "representation": rep_name,
        "fold": fold_idx,
        "metrics": unit_metrics,
        "predictions": unit_predictions,
        "oov": fold_oov,
        "confusion": unit_confusion,
    }
    return payload, {
        "rep_fit": rep_fit_seconds,
        "rep_transform": rep_transform_seconds,
        "shape_train": getattr(x_train, "shape", None),
        "shape_test": getattr(x_test, "shape", None),
        "model_times": ", ".join(model_times),
    }


def aggregate_units(
    cache_dir: Path,
    rep_names: list[str],
    folds: list[dict],
    model_names: list[str],
    labels: list[str],
    texts,
    out_dir: Path,
    fig_dir: Path,
    no_plots: bool,
):
    expected = [(rep, int(fold["fold"])) for rep in rep_names for fold in folds]
    payloads = []
    for rep, fold_idx in expected:
        path = unit_path(cache_dir, rep, fold_idx)
        if not path.exists():
            raise FileNotFoundError(f"Missing cached unit: {path}")
        payloads.append(json.loads(path.read_text(encoding="utf-8")))

    metric_rows = [row for payload in payloads for row in payload["metrics"]]
    prediction_rows = [row for payload in payloads for row in payload["predictions"]]
    oov_rows = [payload["oov"] for payload in payloads]

    metrics_df = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    metrics_df["representation"] = pd.Categorical(metrics_df["representation"], categories=rep_names, ordered=True)
    metrics_df["model"] = pd.Categorical(metrics_df["model"], categories=model_names, ordered=True)
    metrics_df = metrics_df.sort_values(["representation", "model", "fold"]).reset_index(drop=True)
    metrics_df["representation"] = metrics_df["representation"].astype(str)
    metrics_df["model"] = metrics_df["model"].astype(str)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")

    summary_df = aggregate_metrics(metrics_df)
    summary_df.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8")

    predictions_df = pd.DataFrame(prediction_rows)
    predictions_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")

    oov_df = pd.DataFrame(oov_rows)
    oov_df.to_csv(out_dir / "oov_summary.csv", index=False, encoding="utf-8")

    labels_order = sorted(set(labels))
    confusion: dict[str, dict[str, dict]] = {}
    for payload in payloads:
        rep = payload["representation"]
        for model_name, block in payload["confusion"].items():
            agg = confusion.setdefault(rep, {}).setdefault(
                model_name,
                {"labels": block["labels"], "matrix": [[0] * len(block["labels"]) for _ in block["labels"]]},
            )
            agg["matrix"] = (np.asarray(agg["matrix"]) + np.asarray(block["matrix"])).astype(int).tolist()
    with open(out_dir / "confusion_matrices.json", "w", encoding="utf-8") as handle:
        json.dump(confusion, handle, ensure_ascii=False, indent=2)

    # Majority-class baseline on exactly the same folds.
    dummy_rows = []
    for fold in folds:
        train_idx = [int(i) for i in fold["train_idx"]]
        test_idx = [int(i) for i in fold["test_idx"]]
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit([[0]] * len(train_idx), [labels[i] for i in train_idx])
        y_pred = dummy.predict([[0]] * len(test_idx))
        y_true = [labels[i] for i in test_idx]
        dummy_rows.append(
            {
                "fold": int(fold["fold"]),
                **compute_metrics(y_true, y_pred),
                "majority_class": Counter([labels[i] for i in train_idx]).most_common(1)[0][0],
            }
        )
    dummy_df = pd.DataFrame(dummy_rows)
    dummy_df.to_csv(out_dir / "dummy_baseline.csv", index=False, encoding="utf-8")

    best = summary_df.sort_values(
        ["f1_macro_mean", "accuracy_mean", "fit_seconds_mean"],
        ascending=[False, False, True],
        kind="mergesort",
    ).iloc[0].to_dict()
    best_payload = {
        "representation": best["representation"],
        "model": best["model"],
        "f1_macro_mean": float(best["f1_macro_mean"]),
        "f1_macro_std": float(best["f1_macro_std"]),
        "accuracy_mean": float(best["accuracy_mean"]),
        "accuracy_std": float(best["accuracy_std"]),
        "precision_macro_mean": float(best["precision_macro_mean"]),
        "recall_macro_mean": float(best["recall_macro_mean"]),
        "n_folds": int(best.get("n_folds", len(folds))),
    }
    with open(out_dir / "best_pipeline.json", "w", encoding="utf-8") as handle:
        json.dump(best_payload, handle, ensure_ascii=False, indent=2)

    if not no_plots:
        plot_metrics_heatmap(summary_df, fig_dir / "metrics_heatmap.png")
        plot_oov(oov_df, fig_dir / "oov.png")
        best_cm = confusion[best["representation"]][best["model"]]["matrix"]
        themes = load_themes()
        class_labels = [
            (themes.get(label, {}).get("display", label) if isinstance(themes.get(label), dict) else label)
            for label in labels_order
        ]
        plot_confusion_matrix(
            best_cm,
            class_labels,
            fig_dir / "confusion_matrix_best.png",
            f"Best pipeline: {best['representation']} + {best['model']} (out-of-fold)",
        )

    print("\nExperiment complete; final result files written.")
    print(f"metrics.csv rows: {len(metrics_df)} | summary rows: {len(summary_df)} | predictions: {len(predictions_df)}")
    print(f"Best pair: {best['representation']} + {best['model']} | macro-F1 {best['f1_macro_mean']:.4f} ± {best['f1_macro_std']:.4f}")
    print("Dummy baseline accuracy: %.4f | macro-F1: %.4f" % (dummy_df["accuracy"].mean(), dummy_df["f1_macro"].mean()))
    print(summary_df[["representation", "model", "accuracy_mean", "f1_macro_mean", "f1_macro_std"]].to_string(index=False))
    return summary_df


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_EXPERIMENT), help="experiment.yaml")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA), help="metadata.csv")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="corpus directory")
    parser.add_argument("--splits", default=str(DEFAULT_SPLITS), help="shared splits.json")
    parser.add_argument("--out-dir", default=str(ROOT / "results"), help="output directory")
    parser.add_argument("--figures-dir", default=str(ROOT / "results" / "figures"), help="figures directory")
    parser.add_argument("--cache-dir", default=None, help="checkpoint directory (default: <out-dir>/cache)")
    parser.add_argument("--representations", nargs="+", default=None, help="subset of representations")
    parser.add_argument("--models", nargs="+", default=None, help="subset of models")
    parser.add_argument("--folds", nargs="+", type=int, default=None, help="subset of fold indices (smoke tests)")
    parser.add_argument("--force", action="store_true", help="recompute cached units")
    parser.add_argument("--aggregate-only", action="store_true", help="only rebuild final outputs from cached units")
    parser.add_argument("--max-units", type=int, default=None, help="process at most this many missing units, then exit")
    parser.add_argument("--no-aggregate", action="store_true", help="compute selected units only; do not aggregate final outputs")
    parser.add_argument("--no-plots", action="store_true", help="skip figures")
    args = parser.parse_args(argv)

    config = load_experiment_config(args.config)
    seed = int(config.get("seed", 42))
    texts, labels, ids, _ = load_corpus(args.corpus, args.metadata)
    all_folds = load_splits(args.splits, n_items=len(ids))
    selected_folds = all_folds
    if args.folds is not None:
        selected_folds = [fold for fold in all_folds if int(fold["fold"]) in set(args.folds)]
        if not selected_folds:
            raise SystemExit("No matching folds selected.")
    rep_names = list(args.representations or config.get("representations", []))
    model_names = list(args.models or config.get("models", []))
    if not rep_names or not model_names:
        raise SystemExit("No representations or models selected.")
    rep_params = config.get("representation_params", {})
    model_params = config.get("model_params", {})

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.figures_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected = [(rep, int(fold["fold"])) for rep in rep_names for fold in selected_folds]

    if not args.aggregate_only:
        processed = 0
        for rep_name in rep_names:
            rep_proto = make_representation(rep_name, rep_params.get(rep_name, {}))
            model_specs = [
                (model_name, make_model(model_name, seed=seed, params=model_params.get(model_name, {})))
                for model_name in model_names
            ]
            for fold in selected_folds:
                fold_idx = int(fold["fold"])
                path = unit_path(cache_dir, rep_name, fold_idx)
                if path.exists() and not args.force:
                    print(f"[cached] {rep_name} fold {fold_idx}", flush=True)
                    continue
                if args.max_units is not None and processed >= args.max_units:
                    print(f"Reached --max-units={args.max_units}; exiting for resumable checkpointing.", flush=True)
                    return 0
                print(f"[fit] {rep_name} fold {fold_idx} ...", flush=True)
                start = time.perf_counter()
                payload, info = fit_unit(
                    rep_name,
                    fold,
                    texts,
                    labels,
                    ids,
                    rep_proto,
                    model_specs,
                    sorted(set(labels)),
                    seed,
                )
                atomic_write_json(path, payload)
                processed += 1
                total_time = time.perf_counter() - start
                print(
                    f"[done] {rep_name} fold {fold_idx} in {total_time:.1f}s | "
                    f"rep_fit={info['rep_fit']:.1f}s shape={info['shape_train']} "
                    f"| {info['model_times']} | oov={payload['oov']['oov_rate']:.4f} "
                    f"coverage={payload['oov']['coverage_rate']:.4f}",
                    flush=True,
                )

    missing = [(rep, fold_idx) for rep, fold_idx in expected if not unit_path(cache_dir, rep, fold_idx).exists()]
    done = len(expected) - len(missing)
    print(f"Checkpoint progress: {done}/{len(expected)} units complete in {cache_dir}", flush=True)
    if args.no_aggregate:
        print("--no-aggregate set; unit checkpoints are saved for the final aggregation run.", flush=True)
        return 0
    if missing:
        if args.aggregate_only:
            print(f"Missing cached units: {missing}", file=sys.stderr)
            return 2
        print("Not all units are complete yet; re-run the same command to resume.", flush=True)
        return 0

    print("All units complete; aggregating final result files ...", flush=True)
    aggregate_units(
        cache_dir,
        rep_names,
        selected_folds,
        model_names,
        labels,
        texts,
        out_dir,
        fig_dir,
        args.no_plots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
