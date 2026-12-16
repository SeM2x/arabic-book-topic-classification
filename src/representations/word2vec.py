"""Student 3: Word2Vec document representation (non-contextual embeddings)."""

from __future__ import annotations

import numpy as np
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import normalize
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import word_tokens


class Word2VecRepresentation(BaseEstimator, TransformerMixin):
    """Train CBOW Word2Vec on training books and average word vectors.

    Each book is split into token chunks of ``chunk_tokens`` so that local
    contexts are learned rather than book-wide co-occurrence. Unseen words at
    prediction time are ignored (the average is over in-vocabulary tokens).
    No pretrained embeddings are used.
    """

    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        sg: int = 0,
        epochs: int = 5,
        chunk_tokens: int = 200,
        seed: int = 42,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.epochs = epochs
        self.chunk_tokens = chunk_tokens
        self.seed = seed

    def _sentences(self, texts):
        chunks = []
        for text in texts:
            toks = word_tokens(text)
            for start in range(0, len(toks), self.chunk_tokens):
                chunk = toks[start : start + self.chunk_tokens]
                if chunk:
                    chunks.append(chunk)
        return chunks

    def fit(self, texts, y=None):
        self.w2v_ = Word2Vec(
            sentences=self._sentences(texts),
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            epochs=self.epochs,
            workers=1,
            seed=self.seed,
        )
        return self

    def transform(self, texts):
        check_is_fitted(self, "w2v_")
        matrix = np.zeros((len(texts), self.vector_size), dtype=np.float32)
        key_to_index = self.w2v_.wv.key_to_index
        for i, text in enumerate(texts):
            vectors = [self.w2v_.wv[tok] for tok in word_tokens(text) if tok in key_to_index]
            if vectors:
                matrix[i] = np.mean(vectors, axis=0).astype(np.float32)
        return normalize(matrix, norm="l2", axis=1, copy=False)

    @property
    def vocabulary_(self):
        check_is_fitted(self, "w2v_")
        return self.w2v_.wv.key_to_index

    def get_feature_names(self):
        check_is_fitted(self, "w2v_")
        return np.asarray(self.w2v_.wv.index_to_key)
