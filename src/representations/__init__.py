"""Representation registry and shared factory."""

from __future__ import annotations

from .bow import BowRepresentation
from .hybrid_oov import HybridOovTfidf
from .tfidf import TfidfRepresentation
from .word2vec import Word2VecRepresentation

REPRESENTATIONS = {
    "bow": BowRepresentation,
    "tfidf": TfidfRepresentation,
    "word2vec": Word2VecRepresentation,
    "hybrid_oov": HybridOovTfidf,
}


def _normalise_params(params: dict | None) -> dict:
    """Convert YAML lists to tuples where the estimator expects tuples."""
    out = dict(params or {})
    for key in ("ngram_range", "word_ngram", "char_ngram"):
        if key in out and isinstance(out[key], list):
            out[key] = tuple(out[key])
    return out


def make_representation(name: str, params: dict | None = None):
    """Return a fresh, unfitted representation transformer by registry name."""
    if name not in REPRESENTATIONS:
        raise KeyError(f"Unknown representation {name!r}; available: {sorted(REPRESENTATIONS)}")
    return REPRESENTATIONS[name](**_normalise_params(params))
