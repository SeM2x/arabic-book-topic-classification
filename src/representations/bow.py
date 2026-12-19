"""Student 1: bag-of-words / raw word-count representation.

Ported from Student 1's from-scratch ``BagOfWordsFromScratch`` CSR counter
into the project transformer interface.  The shared Arabic preprocessing and
the train-only fitting contract are kept identical to the rest of the pipeline;
sklearn is used only for the pipeline interoperability, not for counting.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from src.preprocessing import preprocess_for_words

from ._vocab import VocabularyView, require_fitted


class BowRepresentation(BaseEstimator, TransformerMixin):
    """Sparse raw word-count vectors fitted on training texts only."""

    def __init__(self, min_df: int = 2, max_features: int | None = 20000):
        self.min_df = min_df
        self.max_features = max_features

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [tok for tok in str(text).split() if tok]

    def _prepare(self, texts):
        return [preprocess_for_words(t) for t in texts]

    def fit(self, texts, y=None):
        prepared = self._prepare(texts)
        doc_frequency: Counter[str] = Counter()
        total_term_frequency: Counter[str] = Counter()

        for document in prepared:
            tokens = self._tokenize(document)
            if not tokens:
                continue
            for tok in set(tokens):
                doc_frequency[tok] += 1
            total_term_frequency.update(tokens)

        candidate_words = [
            word for word, df_count in doc_frequency.items() if df_count >= self.min_df
        ]
        # Frequency-descending, then lexical for deterministic column order.
        candidate_words.sort(key=lambda word: (-total_term_frequency[word], word))
        if self.max_features is not None:
            candidate_words = candidate_words[: self.max_features]

        self.vocab_to_idx = {word: idx for idx, word in enumerate(candidate_words)}
        self.idx_to_vocab = candidate_words
        self.doc_freq = {word: doc_frequency[word] for word in candidate_words}
        self.vec_ = VocabularyView(candidate_words)
        return self

    def transform_one(self, document: str) -> tuple[list[int], list[int]]:
        """Return (column indices, counts) for one already-prepared document."""
        term_counts = Counter(self._tokenize(document))
        col_indices: list[int] = []
        values: list[int] = []
        for term, count in term_counts.items():
            idx = self.vocab_to_idx.get(term)
            if idx is not None:
                col_indices.append(idx)
                values.append(int(count))
        return col_indices, values

    def transform(self, texts):
        # Compatibility with any already-pickled model from before the port.
        if not hasattr(self, "vocab_to_idx"):
            require_fitted(self, "vec_")
            return self.vec_.transform(self._prepare(texts))
        require_fitted(self, "vec_")
        data: list[int] = []
        indices: list[int] = []
        indptr = [0]
        processed = 0
        for document in self._prepare(texts):
            cols, vals = self.transform_one(document)
            indices.extend(cols)
            data.extend(vals)
            indptr.append(len(indices))
            processed += 1
        return sparse.csr_matrix(
            (data, indices, indptr),
            shape=(processed, len(self.vocab_to_idx)),
            dtype=np.int64,
        )

    def fit_transform(self, texts, y=None):
        return self.fit(texts, y).transform(texts)

    def get_feature_names(self):
        require_fitted(self, "vec_")
        return self.vec_.get_feature_names_out()

    def get_feature_names_out(self, input_features=None):
        return self.get_feature_names()
