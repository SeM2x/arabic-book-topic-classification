"""Fixed classifier factories shared by every representation and fold."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = [
    "svm",
    "decision_tree",
    "random_forest",
    "knn",
    "logistic_regression",
]


def make_model(name: str, seed: int = 42, params: dict | None = None):
    """Return a fresh, unfitted classifier for ``name``."""
    p = dict(params or {})
    if name == "svm":
        return LinearSVC(
            C=float(p.get("C", 1.0)),
            class_weight=p.get("class_weight", "balanced"),
            max_iter=int(p.get("max_iter", 5000)),
            random_state=seed,
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            random_state=seed,
            min_samples_leaf=int(p.get("min_samples_leaf", 2)),
            class_weight=p.get("class_weight", "balanced"),
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            random_state=seed,
            n_jobs=-1,
            class_weight=p.get("class_weight", "balanced"),
        )
    if name == "knn":
        return KNeighborsClassifier(
            n_neighbors=int(p.get("n_neighbors", 5)),
            metric=p.get("metric", "cosine"),
            weights=p.get("weights", "distance"),
        )
    if name == "logistic_regression":
        # scikit-learn 1.10 replaced C with alpha = 1/C; keep the config's C key
        # as the documented interface while passing the equivalent alpha.
        c_value = float(p.get("C", 1.0))
        return LogisticRegression(
            alpha=1.0 / c_value,
            max_iter=int(p.get("max_iter", 2000)),
            class_weight=p.get("class_weight", "balanced"),
            random_state=seed,
        )
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    raise KeyError(f"Unknown model {name!r}; available: {MODEL_NAMES + ['dummy']}")


def make_models(seed: int = 42, model_params: dict | None = None) -> dict:
    """Return fresh classifiers for the five project models."""
    model_params = model_params or {}
    return {
        name: make_model(name, seed=seed, params=model_params.get(name, {}))
        for name in MODEL_NAMES
    }
