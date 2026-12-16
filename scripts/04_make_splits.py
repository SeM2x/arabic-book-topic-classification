#!/usr/bin/env python3
"""Create the single shared set of stratified 5-fold splits (seed 42)."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    DEFAULT_EXPERIMENT,
    DEFAULT_METADATA,
    DEFAULT_SPLITS,
    load_corpus,
    load_experiment_config,
    make_splits,
    save_splits,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA), help="metadata.csv path")
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus"), help="corpus path")
    parser.add_argument("--config", default=str(DEFAULT_EXPERIMENT), help="experiment.yaml path")
    parser.add_argument("--out", default=str(DEFAULT_SPLITS), help="Output splits JSON path")
    args = parser.parse_args(argv)

    config = load_experiment_config(args.config)
    texts, labels, ids, meta = load_corpus(args.corpus, args.metadata)
    folds = make_splits(labels, ids, n_splits=int(config.get("cv_folds", 5)), seed=int(config.get("seed", 42)))
    out_path = Path(args.out)
    save_splits(folds, out_path)

    print(f"Corpus items: {len(ids)} | classes: {dict(Counter(labels))}")
    print(f"Saved {len(folds)} folds -> {out_path}")
    for fold in folds:
        test_dist = Counter(labels[i] for i in fold["test_idx"])
        print(
            f"  fold {fold['fold']}: train={len(fold['train_idx'])} test={len(fold['test_idx'])} "
            f"test_distribution={dict(sorted(test_dist.items()))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
