"""Reusable matplotlib figures for the report and Streamlit app."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REP_ORDER = ["bow", "tfidf", "word2vec", "hybrid_oov"]
REP_LABELS = {
    "bow": "BoW (word counts)",
    "tfidf": "TF-IDF (word)",
    "word2vec": "Word2Vec (mean)",
    "hybrid_oov": "AOH-TF-IDF (hybrid)",
}
MODEL_ORDER = ["svm", "decision_tree", "random_forest", "knn", "logistic_regression"]
MODEL_LABELS = {
    "svm": "SVM",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "logistic_regression": "Logistic Regression",
}
THEME_LABELS = {
    "politics": "Politics (سياسة)",
    "business": "Business Admin. (إدارة أعمال)",
}

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "figure.autolayout": False,
    }
)


def _ordered(values, order):
    vals = list(dict.fromkeys(values))
    return [v for v in order if v in vals] + [v for v in vals if v not in order]


def plot_corpus_counts(stats_df: pd.DataFrame, path: Path, display: dict | None = None) -> None:
    display = display or {}
    labels = [display.get(label, label) for label in stats_df["label"]]
    counts = stats_df["books_ok"].astype(int).values
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    colors = ["#2a6f97", "#e09f3e"]
    bars = ax.bar(labels, counts, color=colors[: len(labels)], width=0.55)
    ax.axhline(25, color="#b23a48", linestyle="--", linewidth=1.5, label="Minimum required (25)")
    ax.set_ylabel("Valid books")
    ax.set_title("Valid books per Safahat category")
    ax.set_ylim(0, max(counts) * 1.22 if len(counts) else 30)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, str(count), ha="center", va="bottom", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_corpus_lengths(metadata: pd.DataFrame, path: Path, display: dict | None = None) -> None:
    display = display or {}
    ok = metadata[metadata["extraction_status"] == "ok"].copy()
    ok["display"] = ok["label"].map(lambda x: display.get(x, x))
    order = [display.get(label, label) for label in _ordered(ok["label"], list(display))]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sns.boxplot(data=ok, x="display", y="word_count", order=order, hue="display", palette=["#2a6f97", "#e09f3e"], legend=False, width=0.45, ax=ax, fliersize=0)
    sns.stripplot(data=ok, x="display", y="word_count", order=order, color="#1b1b1b", alpha=0.45, size=4, jitter=0.12, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("Words per book")
    ax.set_title("Distribution of book lengths")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_heatmap(summary_df: pd.DataFrame, path: Path, value_col: str = "f1_macro_mean", title: str | None = None) -> None:
    reps = _ordered(summary_df["representation"], REP_ORDER)
    models = _ordered(summary_df["model"], MODEL_ORDER)
    pivot = summary_df.pivot(index="representation", columns="model", values=value_col).reindex(index=reps, columns=models)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=max(0.0, float(np.nanmin(pivot.values)) - 0.05),
        vmax=1.0,
        linewidths=0.6,
        cbar_kws={"label": "Mean macro-F1"},
        ax=ax,
        annot_kws={"fontsize": 11},
    )
    ax.set_yticklabels([REP_LABELS.get(r, r) for r in pivot.index], rotation=0)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in pivot.columns], rotation=20, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title or "Mean macro-F1 across 5 stratified folds (same folds for all cells)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, class_labels, path: Path, title: str) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_labels,
        yticklabels=class_labels,
        linewidths=0.8,
        annot_kws={"fontsize": 14},
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_oov(oov_df: pd.DataFrame, path: Path) -> None:
    reps = _ordered(oov_df["representation"], REP_ORDER)
    grouped = oov_df.groupby("representation", as_index=False)[["oov_rate", "coverage_rate"]].mean()
    grouped["representation"] = pd.Categorical(grouped["representation"], categories=reps, ordered=True)
    grouped = grouped.sort_values("representation")
    x = np.arange(len(grouped))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    b1 = ax.bar(x - width / 2, grouped["coverage_rate"], width, label="Token coverage (active feature)", color="#2a9d8f")
    b2 = ax.bar(x + width / 2, grouped["oov_rate"], width, label="Exact-word OOV rate", color="#e76f51")
    for bars in (b1, b2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.012, f"{height:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([REP_LABELS.get(r, r) for r in grouped["representation"]], rotation=18, ha="right")
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Share of test tokens")
    ax.set_title("OOV rate and feature coverage (mean over the 5 folds)")
    ax.legend(loc="center right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(summary_df: pd.DataFrame, path: Path, metric_col: str = "f1_macro_mean") -> None:
    configs = _ordered(summary_df["config"], ["word_only", "char_only", "hybrid"])
    models = _ordered(summary_df["model"], MODEL_ORDER)
    pivot = summary_df.pivot(index="model", columns="config", values=metric_col).reindex(index=models, columns=configs)
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(pivot.index))
    width = 0.8 / max(1, len(pivot.columns))
    palette = {"word_only": "#8ecae6", "char_only": "#ffb703", "hybrid": "#219ebc"}
    for i, config in enumerate(pivot.columns):
        offsets = x - (len(pivot.columns) - 1) * width / 2 + i * width
        bars = ax.bar(offsets, pivot[config].values, width, label=config, color=palette.get(config, None))
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in pivot.index], rotation=16, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Mean macro-F1")
    ax.set_title("AOH-TF-IDF ablation: word-only vs character-only vs hybrid")
    ax.legend(title="Configuration", ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
