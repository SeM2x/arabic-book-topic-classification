"""Student 2: word-level TF-IDF representation.

Adapted from Student 2's ``TfidfLivres``: count terms, filter by book-level
document frequency and feature budget, then learn sublinear TF-IDF weights on
the training fold only.  In this unified pipeline each row is one whole book,
so book-level document frequency is the ordinary document frequency over books.
Shared Arabic preprocessing is applied before counting.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from src.preprocessing import preprocess_for_words

from ._vocab import VocabularyView, require_fitted


class TfidfRepresentation(BaseEstimator, TransformerMixin):
    """Sparse sublinear TF-IDF vectors fitted on training texts only."""

    def __init__(
        self,
        min_df: int = 2,
        max_features: int | None = 50000,
        ngram_range: tuple[int, int] = (1, 1),
        sublinear_tf: bool = True,
        max_df: float = 1.0,
    ):
        self.min_df = min_df
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.max_df = max_df

    def _prepare(self, texts):
        return [preprocess_for_words(t) for t in texts]

    def fit(self, texts, y=None):
        documents = self._prepare(texts)
        self.compteur_ = CountVectorizer(
            analyzer="word",
            token_pattern=r"\S+",
            lowercase=False,
            preprocessor=None,
            tokenizer=None,
            ngram_range=tuple(self.ngram_range),
            min_df=self.min_df,
            max_df=self.max_df,
            dtype=np.int32,
        )
        counts = self.compteur_.fit_transform(documents)

        # Book-level document frequency and a stable max_features selection
        # (Student 2's book-level IDF logic, applied to whole-book rows).
        presence = (counts > 0).astype(np.float32)
        nb_livres = np.asarray(presence.sum(axis=0)).ravel()
        garde = np.where(nb_livres >= self.min_df)[0]
        if self.max_features is not None and len(garde) > self.max_features:
            garde = garde[np.argsort(-nb_livres[garde], kind="stable")[: self.max_features]]
        self.colonnes_ = np.sort(garde)

        self.tfidf_ = TfidfTransformer(
            sublinear_tf=self.sublinear_tf,
            norm="l2",
        ).fit(counts[:, self.colonnes_])

        names = self.compteur_.get_feature_names_out()[self.colonnes_]
        self.vec_ = VocabularyView(names)
        return self

    def transform(self, texts):
        # Compatibility with the previously fitted demo bundle: its pickled
        # TfidfRepresentation only carries ``vec_`` (a TfidfVectorizer).
        if not hasattr(self, "compteur_"):
            require_fitted(self, "vec_")
            return self.vec_.transform(self._prepare(texts))
        counts = self.compteur_.transform(self._prepare(texts))
        return self.tfidf_.transform(counts[:, self.colonnes_])

    def get_feature_names(self):
        require_fitted(self, "vec_")
        if hasattr(self.vec_, "get_feature_names_out"):
            return self.vec_.get_feature_names_out()
        return self.vec_.get_feature_names()

    def get_feature_names_out(self, input_features=None):
        return self.get_feature_names()
