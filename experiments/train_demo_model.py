#!/usr/bin/env python3
"""Refit the best cross-validated pipeline on all books for the Streamlit demo.

The reported score stored in the bundle is the cross-validation estimate, not
the training-set score. The model is only used for the qualitative "Try a text"
page and is clearly labelled as a demo model in the app.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    DEFAULT_CORPUS,
    DEFAULT_EXPERIMENT,
    DEFAULT_METADATA,
    load_corpus,
    load_experiment_config,
    load_themes,
)
from src.models import make_model  # noqa: E402
from src.representations import make_representation  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best", default=str(ROOT / "results" / "best_pipeline.json"), help="best_pipeline.json")
    parser.add_argument("--config", default=str(DEFAULT_EXPERIMENT), help="experiment.yaml")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA), help="metadata.csv")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="corpus directory")
    parser.add_argument("--out", default=str(ROOT / "app" / "model.joblib"), help="Output model bundle")
    args = parser.parse_args(argv)

    best_path = Path(args.best)
    if not best_path.exists():
        print(f"ERROR: {best_path} not found. Run experiments/run_all.py first.", file=sys.stderr)
        return 2
    best = json.loads(best_path.read_text(encoding="utf-8"))
    config = load_experiment_config(args.config)
    seed = int(config.get("seed", 42))
    rep_name = best["representation"]
    model_name = best["model"]
    rep_params = config.get("representation_params", {}).get(rep_name, {})
    model_params = config.get("model_params", {}).get(model_name, {})

    texts, labels, ids, _ = load_corpus(args.corpus, args.metadata)
    pipeline = Pipeline(
        [
            ("rep", make_representation(rep_name, rep_params)),
            ("clf", make_model(model_name, seed=seed, params=model_params)),
        ]
    )
    pipeline.fit(texts, labels)

    themes = load_themes()
    display_labels = {}
    for slug in sorted(set(labels)):
        info = themes.get(slug, {})
        english = info.get("display", slug.title())
        arabic = info.get("ar", "")
        display_labels[slug] = f"{english} ({arabic})" if arabic else english

    bundle = {
        "pipeline": pipeline,
        "representation": rep_name,
        "model": model_name,
        "class_labels": sorted(set(labels)),
        "display_labels": display_labels,
        "trained_on_books": len(texts),
        "cv_f1_macro_mean": float(best["f1_macro_mean"]),
        "cv_f1_macro_std": float(best["f1_macro_std"]),
        "cv_accuracy_mean": float(best["accuracy_mean"]),
        "cv_accuracy_std": float(best["accuracy_std"]),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)
    print(f"Saved demo model bundle -> {out_path}")
    print(f"Best pair: {rep_name} + {model_name} | trained on {len(texts)} books")
    print(
        f"CV estimate: macro-F1 {bundle['cv_f1_macro_mean']:.4f} ± {bundle['cv_f1_macro_std']:.4f}, "
        f"accuracy {bundle['cv_accuracy_mean']:.4f} ± {bundle['cv_accuracy_std']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
