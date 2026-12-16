"""OOV (out-of-vocabulary) and feature-coverage diagnostics."""

from __future__ import annotations

import re

import numpy as np
from scipy import sparse

from src.preprocessing import preprocess_for_chars, word_tokens

# Arabic letter runs including diacritics and tatweel, so a vocalised word
# stays one surface token (and differs from its normalised form).
_RAW_ARABIC_RUN = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u064B-\u065F\u0670\u0640]+")


def raw_tokens(text: str) -> list[str]:
    """Surface Arabic-letter runs retaining spelling variants (no normalisation)."""
    return _RAW_ARABIC_RUN.findall(text or "")


def normalised_tokens(text: str) -> list[str]:
    """NFC + letter-normalised tokens, before clitic stripping."""
    return preprocess_for_chars(text).split()


def _oov_from_token_lists(train_tokens: list[list[str]], test_tokens: list[list[str]]):
    train_vocab = {tok for doc in train_tokens for tok in doc}
    total = 0
    oov = 0
    for doc in test_tokens:
        total += len(doc)
        oov += sum(1 for tok in doc if tok not in train_vocab)
    rate = oov / total if total else 0.0
    return rate, oov, total, len(train_vocab)


def oov_rates(train_texts, test_texts) -> dict:
    """OOV rates at three tokenisation levels: raw, normalised, canonical."""
    raw_rate, raw_oov, raw_total, raw_vocab = _oov_from_token_lists(
        [raw_tokens(t) for t in train_texts], [raw_tokens(t) for t in test_texts]
    )
    norm_rate, norm_oov, norm_total, norm_vocab = _oov_from_token_lists(
        [normalised_tokens(t) for t in train_texts],
        [normalised_tokens(t) for t in test_texts],
    )
    can_rate, can_oov, can_total, can_vocab = _oov_from_token_lists(
        [word_tokens(t) for t in train_texts], [word_tokens(t) for t in test_texts]
    )
    return {
        "raw_oov_rate": float(raw_rate),
        "raw_oov_tokens": int(raw_oov),
        "raw_tokens": int(raw_total),
        "raw_vocab_size": int(raw_vocab),
        "normalised_oov_rate": float(norm_rate),
        "normalised_oov_tokens": int(norm_oov),
        "normalised_tokens": int(norm_total),
        "normalised_vocab_size": int(norm_vocab),
        "oov_rate": float(can_rate),
        "oov_tokens": int(can_oov),
        "total_tokens": int(can_total),
        "train_word_vocab_size": int(can_vocab),
    }


def _token_covered(token: str, rep) -> bool:
    """Whether a canonical token produces at least one active feature."""
    # BoW and word TF-IDF expose a single fitted ``vec_`` vocabulary.
    if hasattr(rep, "vec_") and hasattr(rep.vec_, "vocabulary_"):
        return token in rep.vec_.vocabulary_

    # Word2Vec exposes its training vocabulary through the embedding model.
    if hasattr(rep, "w2v_"):
        return token in rep.w2v_.wv.key_to_index

    # AOH-TF-IDF (hybrid, word_only or char_only).
    if hasattr(rep, "word_vec_") or hasattr(rep, "char_vec_"):
        word_vocab = getattr(getattr(rep, "word_vec_", None), "vocabulary_", {})
        if token in word_vocab:
            return True
        char_vec = getattr(rep, "char_vec_", None)
        if char_vec is not None:
            char_vocab = char_vec.vocabulary_
            analyzer = char_vec.build_analyzer()
            return any(ng in char_vocab for ng in analyzer(token))
        return False
    raise TypeError(f"Unsupported representation object: {type(rep)!r}")


def coverage_rate(rep, texts) -> float:
    """Share of canonical test tokens covered by at least one active feature."""
    total = 0
    covered = 0
    for text in texts:
        for token in word_tokens(text):
            total += 1
            if _token_covered(token, rep):
                covered += 1
    return float(covered / total) if total else 0.0


def representation_vocab_sizes(rep) -> tuple[int, int]:
    """Return (word-side feature count, char-side feature count)."""
    if hasattr(rep, "vec_") and hasattr(rep.vec_, "vocabulary_"):
        return len(rep.vec_.vocabulary_), 0
    if hasattr(rep, "w2v_"):
        return len(rep.w2v_.wv.key_to_index), 0
    word_size = len(getattr(getattr(rep, "word_vec_", None), "vocabulary_", {}))
    char_size = len(getattr(getattr(rep, "char_vec_", None), "vocabulary_", {}))
    return word_size, char_size


def active_feature_count(rep, texts) -> int:
    """Number of fitted representation columns with a non-zero value in texts."""
    matrix = rep.transform(texts)
    if sparse.issparse(matrix):
        column_sums = np.asarray(abs(matrix).sum(axis=0)).ravel()
    else:
        column_sums = np.abs(np.asarray(matrix)).sum(axis=0).ravel()
    return int((column_sums > 0).sum())


def summarise_oov(rep_name: str, rep, train_texts, test_texts, fold: int) -> dict:
    """Build one OOV-summary row for a fitted representation on one fold."""
    rates = oov_rates(train_texts, test_texts)
    vocab_word, vocab_char = representation_vocab_sizes(rep)
    row = {
        "representation": rep_name,
        "fold": int(fold),
        **rates,
        "coverage_rate": coverage_rate(rep, test_texts),
        "vocab_size_word": int(vocab_word),
        "vocab_size_char": int(vocab_char),
        "n_active_features": active_feature_count(rep, test_texts),
    }
    return row
