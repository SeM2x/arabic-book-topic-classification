"""Student 4: AOH-TF-IDF (Arabic OOV-aware Hybrid TF-IDF).

Two complementary sparse TF-IDF views of the same book:

* word block: canonical word view (normalised + light clitic stripping),
  word 1-2-gram TF-IDF;
* character block: normalised text without stemming, char_wb 3-5-gram TF-IDF.

Each block is L2-normalised, weighted, and concatenated. The representation
uses only scikit-learn sparse features: no BERT, no contextual embeddings and
no pretrained model.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import preprocess_for_chars, preprocess_for_words


class HybridOovTfidf(BaseEstimator, TransformerMixin):
    """Arabic OOV-aware hybrid TF-IDF transformer."""

    def __init__(
        self,
        alpha: float = 0.5,
        word_ngram: tuple[int, int] = (1, 2),
        char_ngram: tuple[int, int] = (3, 5),
        min_df: int = 2,
        max_features_word: int | None = 50000,
        max_features_char: int | None = 100000,
        mode: str = "hybrid",
        sublinear_tf: bool = True,
    ):
        self.alpha = alpha
        self.word_ngram = word_ngram
        self.char_ngram = char_ngram
        self.min_df = min_df
        self.max_features_word = max_features_word
        self.max_features_char = max_features_char
        self.mode = mode
        self.sublinear_tf = sublinear_tf

    def _word_texts(self, texts):
        return [preprocess_for_words(t) for t in texts]

    def _char_texts(self, texts):
        return [preprocess_for_chars(t) for t in texts]

    def _use_word(self):
        return self.mode in ("hybrid", "word_only")

    def _use_char(self):
        return self.mode in ("hybrid", "char_only")

    def fit(self, texts, y=None):
        if self.mode not in ("hybrid", "word_only", "char_only"):
            raise ValueError(f"Unknown mode: {self.mode!r}")
        if self._use_word():
            self.word_vec_ = TfidfVectorizer(
                analyzer="word",
                token_pattern=r"\S+",
                lowercase=False,
                preprocessor=None,
                tokenizer=None,
                ngram_range=tuple(self.word_ngram),
                min_df=self.min_df,
                max_features=self.max_features_word,
                sublinear_tf=self.sublinear_tf,
                norm=None,
                dtype=np.float32,
            )
            self.word_vec_.fit(self._word_texts(texts))
        if self._use_char():
            self.char_vec_ = TfidfVectorizer(
                analyzer="char_wb",
                lowercase=False,
                preprocessor=None,
                ngram_range=tuple(self.char_ngram),
                min_df=self.min_df,
                max_features=self.max_features_char,
                sublinear_tf=self.sublinear_tf,
                norm=None,
                dtype=np.float32,
            )
            self.char_vec_.fit(self._char_texts(texts))
        return self

    def transform(self, texts):
        if self.mode == "word_only":
            check_is_fitted(self, "word_vec_")
        elif self.mode == "char_only":
            check_is_fitted(self, "char_vec_")
        else:
            check_is_fitted(self, ["word_vec_", "char_vec_"])
        if self.mode == "word_only":
            return normalize(self.word_vec_.transform(self._word_texts(texts)), norm="l2", axis=1).tocsr()
        if self.mode == "char_only":
            return normalize(self.char_vec_.transform(self._char_texts(texts)), norm="l2", axis=1).tocsr()

        # Hybrid: each L2-normalised block is weighted before concatenation.
        xw = normalize(self.word_vec_.transform(self._word_texts(texts)), norm="l2", axis=1)
        xc = normalize(self.char_vec_.transform(self._char_texts(texts)), norm="l2", axis=1)
        return sparse.hstack(
            [xw * np.float32(self.alpha), xc * np.float32(1.0 - self.alpha)],
            format="csr",
            dtype=np.float32,
        )

    def get_feature_names(self):
        names = []
        if self._use_word():
            names.extend(f"w::{n}" for n in self.word_vec_.get_feature_names_out())
        if self._use_char():
            names.extend(f"c::{n}" for n in self.char_vec_.get_feature_names_out())
        return np.asarray(names)
