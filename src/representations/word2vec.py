"""Student 3: Word2Vec document representation (non-contextual embeddings).

Adapted from Student 3's ``Word2VecDocumentVectorizer``.  It trains Word2Vec
strictly on the training fold, pools word embeddings into one fixed book vector
via sparse document-term counts (mean or TF-IDF weighted), and ignores
out-of-vocabulary tokens at prediction time.  The gensim backend is used here;
the shared Arabic preprocessing supplies the tokens.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from src.preprocessing import word_tokens

from ._vocab import require_fitted


class Word2VecRepresentation(BaseEstimator, TransformerMixin):
    """Train CBOW/Skip-Gram Word2Vec on training books and pool to book vectors."""

    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        sg: int = 0,
        epochs: int = 5,
        chunk_tokens: int = 200,
        seed: int = 42,
        pooling: str = "mean",
        negative: int = 5,
        subsample_t: float = 1e-4,
        l2_normalize_docs: bool = True,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.epochs = epochs
        self.chunk_tokens = chunk_tokens
        self.seed = seed
        self.pooling = pooling
        self.negative = negative
        self.subsample_t = subsample_t
        self.l2_normalize_docs = l2_normalize_docs

    def _tokenized(self, texts):
        return [word_tokens(text) for text in texts]

    def _sentences_from_tokens(self, token_docs):
        sentences = []
        for tokens in token_docs:
            for start in range(0, len(tokens), self.chunk_tokens):
                chunk = tokens[start : start + self.chunk_tokens]
                if chunk:
                    sentences.append(chunk)
        return sentences

    def fit(self, texts, y=None):
        token_docs = self._tokenized(texts)

        # Deterministic vocabulary: frequency descending, then lexical.
        counts: Counter[str] = Counter()
        for tokens in token_docs:
            counts.update(tokens)
        filtered = [(word, count) for word, count in counts.items() if count >= self.min_count]
        filtered.sort(key=lambda item: (-item[1], item[0]))
        self.idx_to_word = [word for word, _ in filtered]
        self.word_to_idx = {word: idx for idx, word in enumerate(self.idx_to_word)}
        self.word_counts = np.asarray([count for _, count in filtered], dtype=np.int64)

        vocab_size = len(self.idx_to_word)
        dim = int(self.vector_size)
        if vocab_size == 0:
            self.w2v_ = None
            self.embeddings = np.zeros((0, dim), dtype=np.float32)
            self.idf_weights = np.zeros(0, dtype=np.float64)
            return self

        # IDF weights from training books only (for optional TF-IDF pooling).
        doc_freq = np.zeros(vocab_size, dtype=np.int64)
        for tokens in token_docs:
            seen = {self.word_to_idx[tok] for tok in tokens if tok in self.word_to_idx}
            if seen:
                doc_freq[list(seen)] += 1
        n_docs = len(token_docs)
        self.idf_weights = np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0

        model = Word2Vec(
            sentences=self._sentences_from_tokens(token_docs),
            vector_size=dim,
            window=int(self.window),
            min_count=int(self.min_count),
            sg=int(self.sg),
            negative=int(self.negative),
            epochs=int(self.epochs),
            sample=float(self.subsample_t),
            seed=int(self.seed),
            workers=1,
        )
        self.w2v_ = model

        # Align gensim vectors to our deterministic vocabulary index order.
        embeddings = np.zeros((vocab_size, dim), dtype=np.float32)
        for idx, word in enumerate(self.idx_to_word):
            if word in model.wv:
                embeddings[idx] = model.wv[word]
        self.embeddings = embeddings
        return self

    def _term_counts(self, token_docs) -> sparse.csr_matrix:
        n_docs = len(token_docs)
        vocab_size = len(self.idx_to_word)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for doc_idx, tokens in enumerate(token_docs):
            local_counts: Counter[int] = Counter()
            for tok in tokens:
                idx = self.word_to_idx.get(tok)
                if idx is not None:
                    local_counts[idx] += 1
            if local_counts:
                rows.extend([doc_idx] * len(local_counts))
                cols.extend(local_counts.keys())
                data.extend(float(value) for value in local_counts.values())
        return sparse.coo_matrix(
            (
                np.asarray(data, dtype=np.float64),
                (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
            ),
            shape=(n_docs, vocab_size),
            dtype=np.float64,
        ).tocsr()

    def transform(self, texts):
        require_fitted(self, "word_to_idx")
        token_docs = self._tokenized(texts)
        n_docs = len(token_docs)
        dim = int(self.vector_size)
        vocab_size = len(self.idx_to_word)
        if n_docs == 0 or vocab_size == 0:
            return np.zeros((n_docs, dim), dtype=np.float32)

        if self.pooling == "tfidf":
            weights = self._term_counts(token_docs).multiply(self.idf_weights)
        elif self.pooling == "mean":
            weights = self._term_counts(token_docs)
        else:
            raise ValueError(f"Unsupported pooling mode: {self.pooling!r}")

        row_sums = np.asarray(weights.sum(axis=1)).ravel()
        summed = weights @ self.embeddings.astype(np.float64)
        pooled = np.zeros_like(summed, dtype=np.float64)
        np.divide(summed, row_sums[:, None], out=pooled, where=row_sums[:, None] > 0.0)

        if self.l2_normalize_docs:
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            np.divide(pooled, norms, out=pooled, where=norms > 0.0)
        return pooled.astype(np.float32)

    def fit_transform(self, texts, y=None):
        return self.fit(texts, y).transform(texts)

    @property
    def vocabulary_(self):
        require_fitted(self, "word_to_idx")
        return self.word_to_idx

    def get_feature_names(self):
        require_fitted(self, "word_to_idx")
        return np.asarray(self.idx_to_word, dtype=object)

    def get_feature_names_out(self, input_features=None):
        return self.get_feature_names()
