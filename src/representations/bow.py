"""Student 1: bag-of-words / raw word-count representation."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import preprocess_for_words


class BowRepresentation(BaseEstimator, TransformerMixin):
    """Sparse raw word-count vectors fitted on training texts only."""

    def __init__(self, min_df: int = 2, max_features: int | None = 20000):
        self.min_df = min_df
        self.max_features = max_features

    def _prepare(self, texts):
        return [preprocess_for_words(t) for t in texts]

    def fit(self, texts, y=None):
        self.vec_ = CountVectorizer(
            analyzer="word",
            token_pattern=r"\S+",
            lowercase=False,
            preprocessor=None,
            tokenizer=None,
            ngram_range=(1, 1),
            min_df=self.min_df,
            max_features=self.max_features,
            dtype=np.int64,
        )
        self.vec_.fit(self._prepare(texts))
        return self

    def transform(self, texts):
        check_is_fitted(self, "vec_")
        return self.vec_.transform(self._prepare(texts))

    def get_feature_names(self):
        check_is_fitted(self, "vec_")
        return self.vec_.get_feature_names_out()
