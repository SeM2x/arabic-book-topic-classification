"""Corpus, metadata, configuration and shared fold loading."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = ROOT / "data" / "metadata.csv"
DEFAULT_CORPUS = ROOT / "data" / "corpus"
DEFAULT_SPLITS = ROOT / "data" / "splits.json"
DEFAULT_THEMES = ROOT / "config" / "themes.yaml"
DEFAULT_EXPERIMENT = ROOT / "config" / "experiment.yaml"


def load_yaml(path: str | Path = DEFAULT_THEMES) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_themes(path: str | Path = DEFAULT_THEMES) -> dict:
    cfg = load_yaml(path)
    return cfg.get("themes", cfg)


def load_experiment_config(path: str | Path = DEFAULT_EXPERIMENT) -> dict:
    return load_yaml(path)


def load_corpus(
    corpus_dir: str | Path = DEFAULT_CORPUS,
    metadata_path: str | Path = DEFAULT_METADATA,
    labels: list[str] | None = None,
):
    """Load validated corpus rows in one deterministic order.

    Returns ``(texts, labels, book_ids, metadata)`` sorted by ``(label, book_id)``.
    Only rows with ``extraction_status == 'ok'`` are used.
    """
    metadata_path = Path(metadata_path)
    corpus_dir = Path(corpus_dir)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    meta = pd.read_csv(metadata_path, dtype={"book_id": str, "label": str})
    required = {"book_id", "label", "extraction_status", "text_path"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    meta = meta[meta["extraction_status"] == "ok"].copy()
    if labels:
        meta = meta[meta["label"].isin(labels)].copy()
    if meta.empty:
        raise ValueError("No usable corpus rows found (extraction_status == 'ok').")

    meta = meta.sort_values(["label", "book_id"], kind="mergesort").reset_index(drop=True)
    texts = []
    for rel_path in meta["text_path"]:
        path = Path(rel_path)
        if not path.is_absolute():
            # Metadata stores paths relative to the project root (e.g. data/corpus/...).
            candidate = ROOT / path
            path = candidate if candidate.exists() else corpus_dir / Path(rel_path).name
        if not path.exists():
            raise FileNotFoundError(f"Text file listed in metadata does not exist: {rel_path}")
        texts.append(path.read_text(encoding="utf-8"))

    return texts, meta["label"].tolist(), meta["book_id"].tolist(), meta


def make_splits(
    labels: list[str],
    ids: list[str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Create deterministic stratified book-level folds."""
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(ids, labels)):
        folds.append(
            {
                "fold": fold_idx,
                "train_idx": [int(i) for i in train_idx],
                "test_idx": [int(i) for i in test_idx],
            }
        )
    validate_splits(folds, len(ids))
    return folds


def validate_splits(folds: list[dict], n_items: int) -> None:
    seen_train = set()
    seen_test = set()
    for fold in folds:
        train_idx = set(int(i) for i in fold["train_idx"])
        test_idx = set(int(i) for i in fold["test_idx"])
        if train_idx & test_idx:
            raise ValueError(f"Fold {fold.get('fold')} has overlapping train and test indices.")
        if train_idx | test_idx != set(range(n_items)):
            raise ValueError(f"Fold {fold.get('fold')} does not cover all corpus items.")
        seen_train |= train_idx
        seen_test |= test_idx
    if len(seen_test) != n_items:
        raise ValueError("Test indices do not cover each item exactly once across folds.")
    if not folds:
        raise ValueError("No folds found.")


def save_splits(folds: list[dict], path: str | Path = DEFAULT_SPLITS) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(folds, handle, ensure_ascii=False, indent=2)


def load_splits(path: str | Path = DEFAULT_SPLITS, n_items: int | None = None) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        folds = json.load(handle)
    if n_items is not None:
        validate_splits(folds, n_items)
    return folds


def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
