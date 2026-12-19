"""Small fitted-vocabulary view shared by the sparse representations.

The OOV diagnostics and the representation tests access ``rep.vec_.vocabulary_``
for every word-level representation.  The from-scratch and adapted
implementations do not use scikit-learn's vectorizer object internally, so this
lightweight view exposes the same fitted vocabulary interface.
"""

from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted


class VocabularyView:
    """Minimal fitted vocabulary object compatible with the OOV helpers."""

    def __init__(self, names):
        self.names_ = [str(name) for name in names]
        self.vocabulary_ = {name: idx for idx, name in enumerate(self.names_)}

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names_, dtype=object)

    def __len__(self) -> int:
        return len(self.names_)


def require_fitted(estimator, attribute: str) -> None:
    check_is_fitted(estimator, attribute)
