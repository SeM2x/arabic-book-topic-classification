"""Student 2: word-level TF-IDF representation."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import preprocess_for_words


class TfidfRepresentation(BaseEstimator, TransformerMixin):
    """Sparse sublinear TF-IDF vectors fitted on training texts only."""

    def __init__(
        self,
        min_df: int = 2,
        max_features: int | None = 50000,
        ngram_range: tuple[int, int] = (1, 1),
        sublinear_tf: bool = True,
    ):
        self.min_df = min_df
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf

    def _prepare(self, texts):
        return [preprocess_for_words(t) for t in texts]

    def fit(self, texts, y=None):
        self.vec_ = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"\S+",
            lowercase=False,
            preprocessor=None,
            tokenizer=None,
            ngram_range=tuple(self.ngram_range),
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=self.sublinear_tf,
            norm="l2",
            dtype=np.float32,
        )
        self.vec_.fit(self._prepare(texts))
        return self

    def transform(self, texts):
        check_is_fitted(self, "vec_")
        return self.vec_.transform(self._prepare(texts))

    def get_feature_names(self):
        check_is_fitted(self, "vec_")
        return self.vec_.get_feature_names_out()
