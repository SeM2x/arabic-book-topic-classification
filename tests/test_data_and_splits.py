from pathlib import Path

import pytest

from src.data import ROOT, load_corpus, load_splits, make_splits, validate_splits

METADATA = ROOT / "data" / "metadata.csv"
SPLITS = ROOT / "data" / "splits.json"


pytestmark = pytest.mark.skipif(not METADATA.exists(), reason="corpus metadata not present")


def test_corpus_loads_deterministically_and_meets_minimums():
    texts, labels, ids, meta = load_corpus()
    assert len(texts) == len(labels) == len(ids) == len(meta)
    assert set(labels) == {"business", "politics"}
    assert len(texts) >= 50
    assert all(isinstance(text, str) and len(text) >= 2000 for text in texts)
    for label in set(labels):
        assert labels.count(label) >= 25
    # Sorted by (label, book_id).
    pairs = list(zip(labels, ids))
    assert pairs == sorted(pairs)


def test_shared_splits_are_stratified_and_disjoint():
    texts, labels, ids, _ = load_corpus()
    if not SPLITS.exists():
        pytest.skip("splits.json not generated yet")
    folds = load_splits(SPLITS, n_items=len(ids))
    assert len(folds) == 5
    validate_splits(folds, len(ids))
    all_test = [idx for fold in folds for idx in fold["test_idx"]]
    assert len(all_test) == len(set(all_test)) == len(ids)
    for fold in folds:
        assert len(set(fold["train_idx"]) & set(fold["test_idx"])) == 0
        test_labels = {labels[i] for i in fold["test_idx"]}
        assert test_labels == set(labels)


def test_make_splits_is_deterministic():
    labels = ["a", "b"] * 15
    ids = [str(i) for i in range(30)]
    first = make_splits(labels, ids, n_splits=5, seed=42)
    second = make_splits(labels, ids, n_splits=5, seed=42)
    assert first == second
