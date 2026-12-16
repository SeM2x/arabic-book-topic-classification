#!/usr/bin/env python3
"""AOH-TF-IDF ablation: word_only vs char_only vs hybrid on the same folds.

Checkpointed per (configuration, fold) under ``results/cache_ablation/``.
The full ``hybrid`` configuration is identical to the main ``hybrid_oov``
experiment, so its units are reused from ``results/cache/`` when available
(avoiding duplicate computation without changing any number). If that cache
is absent, the hybrid units are computed here.

Outputs: results/ablation_metrics.csv, results/ablation_summary.csv and
results/figures/ablation.png.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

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
)
from src.evaluation import compute_metrics  # noqa: E402
from src.models import make_model  # noqa: E402
from src.plots import plot_ablation  # noqa: E402
from src.representations import make_representation  # noqa: E402

ABLATION_COLUMNS = [
    "config",
    "model",
    "fold",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "fit_seconds",
    "predict_seconds",
    "n_train",
    "n_test",
]


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def fit_ablation_unit(config_name, fold, texts, labels, rep_proto, model_specs, seed):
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

    rows = []
    model_times = []
    for model_name, classifier_proto in model_specs:
        classifier = clone(classifier_proto)
        start = time.perf_counter()
        classifier.fit(x_train, y_train)
        model_fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        y_pred = classifier.predict(x_test)
        model_predict_seconds = time.perf_counter() - start
        rows.append(
            {
                "config": config_name,
                "model": model_name,
                "fold": fold_idx,
                **compute_metrics(y_test, y_pred),
                "fit_seconds": float(rep_fit_seconds + model_fit_seconds),
                "predict_seconds": float(rep_transform_seconds + model_predict_seconds),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
            }
        )
        model_times.append(f"{model_name}={model_fit_seconds:.1f}s")
    payload = {"config": config_name, "fold": fold_idx, "metrics": rows}
    return payload, rep_fit_seconds, x_train.shape, x_test.shape, ", ".join(model_times)


def source_unit(config_name, fold_idx, cache_dir, main_cache_dir):
    """Return (path, from_main_cache, already_ablation_format)."""
    if config_name == "hybrid":
        main_path = main_cache_dir / f"hybrid_oov_fold{fold_idx}.json"
        if main_path.exists():
            return main_path, True
    return cache_dir / f"{config_name}_fold{fold_idx}.json", False


def load_rows_from_payload(payload, config_name, from_main_cache):
    if from_main_cache:
        rows = []
        for row in payload["metrics"]:
            mapped = dict(row)
            mapped["config"] = config_name
            mapped.pop("representation", None)
            mapped.pop("oov_rate", None)
            rows.append(mapped)
        return rows
    return payload["metrics"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_EXPERIMENT), help="experiment.yaml")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA), help="metadata.csv")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="corpus directory")
    parser.add_argument("--splits", default=str(DEFAULT_SPLITS), help="splits.json")
    parser.add_argument("--out-dir", default=str(ROOT / "results"), help="output directory")
    parser.add_argument("--figures-dir", default=str(ROOT / "results" / "figures"), help="figures directory")
    parser.add_argument("--cache-dir", default=None, help="ablation checkpoint dir (default: <out-dir>/cache_ablation)")
    parser.add_argument("--main-cache-dir", default=None, help="main experiment checkpoint dir (default: <out-dir>/cache)")
    parser.add_argument("--configs", nargs="+", default=None, help="ablation configs (word_only char_only hybrid)")
    parser.add_argument("--models", nargs="+", default=None, help="subset of models")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--max-units", type=int, default=None)
    args = parser.parse_args(argv)

    config = load_experiment_config(args.config)
    seed = int(config.get("seed", 42))
    texts, labels, ids, _ = load_corpus(args.corpus, args.metadata)
    folds = load_splits(args.splits, n_items=len(ids))
    configs = list(args.configs or config.get("ablation", ["word_only", "char_only", "hybrid"]))
    model_names = list(args.models or config.get("models", []))
    base_params = dict(config.get("representation_params", {}).get("hybrid_oov", {}))
    model_params = config.get("model_params", {})

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.figures_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / "cache_ablation"
    main_cache_dir = Path(args.main_cache_dir) if args.main_cache_dir else out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    expected = [(config_name, int(fold["fold"])) for config_name in configs for fold in folds]

    if not args.aggregate_only:
        processed = 0
        for config_name in configs:
            params = dict(base_params)
            params["mode"] = config_name
            rep_proto = make_representation("hybrid_oov", params)
            model_specs = [
                (model_name, make_model(model_name, seed=seed, params=model_params.get(model_name, {})))
                for model_name in model_names
            ]
            for fold in folds:
                fold_idx = int(fold["fold"])
                path, from_main = source_unit(config_name, fold_idx, cache_dir, main_cache_dir)
                if path.exists() and (from_main or not args.force):
                    print(f"[cached] {config_name} fold {fold_idx}" + (" (main hybrid cache)" if from_main else ""), flush=True)
                    continue
                if args.max_units is not None and processed >= args.max_units:
                    print(f"Reached --max-units={args.max_units}; exiting for resumable checkpointing.", flush=True)
                    return 0
                print(f"[fit] ablation {config_name} fold {fold_idx} ...", flush=True)
                start = time.perf_counter()
                payload, rep_fit, shape_tr, shape_te, model_times = fit_ablation_unit(
                    config_name, fold, texts, labels, rep_proto, model_specs, seed
                )
                atomic_write_json(path, payload)
                processed += 1
                print(
                    f"[done] {config_name} fold {fold_idx} in {time.perf_counter() - start:.1f}s | "
                    f"rep_fit={rep_fit:.1f}s shape={shape_tr} | {model_times}",
                    flush=True,
                )

    missing = []
    for config_name, fold_idx in expected:
        path, from_main = source_unit(config_name, fold_idx, cache_dir, main_cache_dir)
        if not path.exists():
            missing.append((config_name, fold_idx))
    print(f"Ablation checkpoint progress: {len(expected) - len(missing)}/{len(expected)} units complete", flush=True)
    if missing:
        if args.aggregate_only:
            print(f"Missing ablation units: {missing}", file=sys.stderr)
            return 2
        print("Not all units are complete yet; re-run the same command to resume.", flush=True)
        return 0

    rows = []
    for config_name in configs:
        for fold in folds:
            fold_idx = int(fold["fold"])
            path, from_main = source_unit(config_name, fold_idx, cache_dir, main_cache_dir)
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows.extend(load_rows_from_payload(payload, config_name, from_main))

    metrics_df = pd.DataFrame(rows)
    for col in ABLATION_COLUMNS:
        if col not in metrics_df.columns:
            metrics_df[col] = np.nan
    metrics_df = metrics_df[ABLATION_COLUMNS]
    metrics_df.to_csv(out_dir / "ablation_metrics.csv", index=False, encoding="utf-8")

    summary = (
        metrics_df.groupby(["config", "model"], sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_macro_mean=("precision_macro", "mean"),
            recall_macro_mean=("recall_macro", "mean"),
            f1_macro_mean=("f1_macro", "mean"),
            f1_macro_std=("f1_macro", "std"),
            f1_weighted_mean=("f1_weighted", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
            predict_seconds_mean=("predict_seconds", "mean"),
            n_folds=("fold", "count"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "ablation_summary.csv", index=False, encoding="utf-8")
    plot_ablation(summary, fig_dir / "ablation.png")

    print("\nAblation complete; final result files written.")
    print(f"ablation_metrics.csv rows: {len(metrics_df)} | ablation_summary.csv rows: {len(summary)}")
    print(summary[["config", "model", "accuracy_mean", "f1_macro_mean", "f1_macro_std"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
