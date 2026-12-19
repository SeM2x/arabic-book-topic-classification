"""Streamlit application: corpus browser, results dashboard and demo classifier."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METADATA_PATH = DATA_DIR / "metadata.csv"
SUMMARY_PATH = RESULTS_DIR / "metrics_summary.csv"
CONFUSION_PATH = RESULTS_DIR / "confusion_matrices.json"
OOV_PATH = RESULTS_DIR / "oov_summary.csv"
ABLATION_PATH = RESULTS_DIR / "ablation_summary.csv"
DUMMY_PATH = RESULTS_DIR / "dummy_baseline.csv"
BEST_PATH = RESULTS_DIR / "best_pipeline.json"
MODEL_PATH = ROOT / "app" / "model.joblib"

REP_LABELS = {
    "bow": "BoW (word counts)",
    "tfidf": "TF-IDF (word)",
    "word2vec": "Word2Vec (mean)",
    "hybrid_oov": "AOH-TF-IDF (hybrid)",
}
MODEL_LABELS = {
    "svm": "SVM (LinearSVC)",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN (cosine)",
    "logistic_regression": "Logistic Regression",
}
REP_SHORT = {
    "bow": "BoW",
    "tfidf": "TF-IDF",
    "word2vec": "Word2Vec",
    "hybrid_oov": "AOH-TF-IDF",
}
MODEL_SHORT = {
    "svm": "SVM",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "logistic_regression": "Logistic Regression",
}
DEFAULT_THEME_ORDER: list[str] = []
THEME_PALETTE = [
    "#2a6f97", "#e09f3e", "#2a9d8f", "#9b5de5",
    "#b23a48", "#3a86ff", "#8a5a44", "#588157",
    "#d97706", "#64748b",
]


def _load_theme_config():
    try:
        from src.data import load_themes

        themes = load_themes()
    except Exception:  # noqa: BLE001 - app can still run from metadata labels
        themes = {}
    display: dict[str, str] = {}
    arabic: dict[str, str] = {}
    order: list[str] = []
    for slug, info in (themes or {}).items():
        slug = str(slug)
        order.append(slug)
        if isinstance(info, dict):
            display[slug] = str(info.get("display", slug))
            arabic[slug] = str(info.get("ar", ""))
        else:
            display[slug] = slug
            arabic[slug] = ""
    return display, arabic, order


THEME_DISPLAY, THEME_AR, THEME_ORDER = _load_theme_config()
THEME_COLORS = {slug: THEME_PALETTE[i % len(THEME_PALETTE)] for i, slug in enumerate(THEME_ORDER)}


def _ordered_theme_slugs(labels) -> list[str]:
    present = sorted({str(label) for label in labels if str(label)})
    ordered = [slug for slug in THEME_ORDER if slug in present]
    ordered.extend(slug for slug in present if slug not in ordered)
    return ordered

st.set_page_config(page_title="Arabic Book Topic Classifier", page_icon="📚", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #fbfaf7; }
    html, body, [class*="css"] { font-family: "DejaVu Sans", "Liberation Sans", sans-serif; }
    h1, h2, h3 { letter-spacing: -0.02em; color: #14213d; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e7e1d8;
        border-radius: 14px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 8px rgba(20, 33, 61, 0.04);
    }
    div[data-testid="stMetric"] label { color: #5c677d; }
    div[data-testid="stMetricValue"] { font-size: 1.65rem; }
    .hero {
        background: linear-gradient(120deg, #14213d 0%, #1f4e79 60%, #2a6f97 100%);
        color: #ffffff;
        border-radius: 18px;
        padding: 1.6rem 1.8rem 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero h1 { color: #ffffff; margin: 0 0 0.35rem 0; font-size: 2.05rem; }
    .hero p { color: #e8f1f8; margin: 0; max-width: 62rem; line-height: 1.55; }
    .rtl-preview {
        direction: rtl;
        text-align: right;
        font-family: "Noto Naskh Arabic", "Noto Sans Arabic", "Amiri", serif;
        font-size: 1.3rem;
        line-height: 2.15;
        background: #ffffff;
        border: 1px solid #e7e1d8;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin-top: 0.5rem;
        max-height: 390px;
        overflow-y: auto;
        color: #1b1b1b;
    }
    .pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        background: #e8f1f8;
        color: #1f4e79;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    .prediction-card {
        background: #ffffff;
        border: 1px solid #e7e1d8;
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 10px rgba(20, 33, 61, 0.05);
    }
    .small-muted { color: #6b7280; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_metadata() -> pd.DataFrame:
    if not METADATA_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(METADATA_PATH, dtype={"book_id": str, "label": str})
    df = df[df["extraction_status"] == "ok"].copy()
    df["theme"] = df["label"].map(lambda x: THEME_DISPLAY.get(x, x))
    df["theme_ar"] = df["label"].map(lambda x: THEME_AR.get(x, ""))
    return df.sort_values(["theme", "book_id"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def read_book_preview(rel_path: str, max_chars: int = 2300) -> str:
    path = Path(rel_path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return pd.read_csv(file_path)


@st.cache_data(show_spinner=False)
def load_json(path: str):
    file_path = Path(path)
    if not file_path.exists():
        return None
    with open(file_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def load_demo_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def fmt_mean_std(row: pd.Series, metric: str) -> str:
    return f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}"


def count_chart(counts: pd.DataFrame):
    fig_width = max(7.4, 0.82 * len(counts) + 4.5)
    fig, ax = plt.subplots(figsize=(fig_width, 3.4))
    colors = [
        THEME_COLORS.get(slug, THEME_PALETTE[i % len(THEME_PALETTE)])
        for i, slug in enumerate(counts["label"])
    ]
    bars = ax.bar(counts["theme"], counts["books"], color=colors, width=0.52)
    ax.axhline(25, color="#b23a48", linestyle="--", linewidth=1.4, label="Minimum required (25)")
    for bar, value in zip(bars, counts["books"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, str(int(value)), ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Valid books")
    ax.set_ylim(0, max(30, int(counts["books"].max()) + 6))
    ax.set_title("Valid books per category")
    if len(counts) > 3:
        ax.tick_params(axis="x", labelrotation=28)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def confusion_figure(matrix, labels, display_map):
    cm = np.asarray(matrix)
    n = max(len(labels), 1)
    names = [display_map.get(label, label).replace(" Administration", " Admin.") for label in labels]
    side = max(4.8, 0.52 * n + 3.2)
    fig, ax = plt.subplots(figsize=(side, side * 0.88))
    annot_size = 14 if n <= 4 else max(6, int(86 / n))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=names,
        yticklabels=names,
        linewidths=0.8,
        annot_kws={"fontsize": annot_size},
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    if n > 3:
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        ax.tick_params(axis="y", labelrotation=0, labelsize=8)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
    fig.tight_layout()
    return fig


def corpus_page():
    meta = load_metadata()
    if meta.empty:
        st.error("Corpus metadata was not found. Run scripts/01_collect.py, scripts/02_extract_text.py and scripts/03_validate_corpus.py first.")
        return
    ordered_slugs = _ordered_theme_slugs(meta["label"])
    category_names = ", ".join(THEME_DISPLAY.get(slug, slug) for slug in ordered_slugs)
    st.markdown(
        f"""
        <div class="hero">
          <h1>Arabic Book Corpus</h1>
          <p>Explore cleaned Arabic books collected from <b>Safahat / Hindawi Foundation</b> across {len(ordered_slugs)} categories:
          {html.escape(category_names)}. Every book keeps its source URL and metadata; the text shown here
          is the natural Arabic text before NLP normalisation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_books = len(meta)
    total_words = int(meta["word_count"].sum())
    mean_words = float(meta["word_count"].mean())
    mean_ratio = float(meta["arabic_char_ratio"].mean())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Valid books", f"{total_books}")
    c2.metric("Categories", f"{meta['label'].nunique()}")
    c3.metric("Total words", f"{total_words:,}")
    c4.metric("Mean words / book", f"{mean_words:,.0f}")

    left, right = st.columns([1.05, 1.0], gap="large")
    counts = meta.groupby(["label", "theme"], as_index=False).agg(books=("book_id", "nunique"))
    counts["order"] = counts["label"].map({slug: i for i, slug in enumerate(ordered_slugs)})
    counts = counts.sort_values("order").drop(columns="order")
    order = [THEME_DISPLAY.get(slug, slug) for slug in ordered_slugs]
    with left:
        st.pyplot(count_chart(counts), width="stretch")
    with right:
        st.subheader("Collection quality")
        min_ok = int(meta.groupby("label")["book_id"].nunique().min())
        st.markdown(
            f"""
            <span class="pill">✓ {min_ok} books minimum per category</span>
            <span class="pill">✓ No duplicate text hashes</span>
            <span class="pill">✓ Arabic ratio ≥ 0.50</span>
            <span class="pill">✓ ≥ 2,000 characters per book</span>
            <br><br>
            <div class="small-muted">Collection date: {html.escape(str(meta['retrieved_at'].iloc[0]))} · Source:
            <a href="https://www.safahat.org/" target="_blank">safahat.org</a> · Academic use only; every book is cited with its source page.</div>
            """,
            unsafe_allow_html=True,
        )
        summary = (
            meta.groupby("theme", as_index=False)
            .agg(Books=("book_id", "count"), Words=("word_count", "sum"), Arabic_ratio=("arabic_char_ratio", "mean"))
        )
        summary.columns = ["Category", "Books", "Words", "Arabic ratio"]
        summary["Words"] = summary["Words"].map(lambda x: f"{int(x):,}")
        summary["Arabic ratio"] = summary["Arabic ratio"].map(lambda x: f"{x:.3f}")
        st.dataframe(summary, hide_index=True, width="stretch")

    st.divider()
    st.subheader("Browse the books")
    f1, f2, f3 = st.columns([1.1, 1.6, 0.9])
    with f1:
        selected_themes = st.multiselect("Category", options=order, default=order)
    with f2:
        query = st.text_input("Search title, author or book ID", placeholder="e.g. السياسة, إلياس, 51749353")
    with f3:
        sort_by = st.selectbox("Sort by", ["Title", "Longest first", "Shortest first"])

    filtered = meta.copy()
    if selected_themes:
        filtered = filtered[filtered["theme"].isin(selected_themes)]
    if query.strip():
        needle = query.strip()
        mask = (
            filtered["title"].astype(str).str.contains(needle, case=False, regex=False, na=False)
            | filtered["author"].astype(str).str.contains(needle, case=False, regex=False, na=False)
            | filtered["book_id"].astype(str).str.contains(needle, case=False, regex=False, na=False)
        )
        filtered = filtered[mask]
    if sort_by == "Longest first":
        filtered = filtered.sort_values("word_count", ascending=False)
    elif sort_by == "Shortest first":
        filtered = filtered.sort_values("word_count", ascending=True)
    else:
        filtered = filtered.sort_values(["theme", "title"])

    if filtered.empty:
        st.info("No book matches these filters. Try clearing the search or selecting more categories.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Books shown", f"{len(filtered)}")
    m2.metric("Mean word count", f"{filtered['word_count'].mean():,.0f}")
    m3.metric("Mean Arabic ratio", f"{filtered['arabic_char_ratio'].mean():.3f}")

    table = filtered[["book_id", "title", "author", "theme", "word_count", "arabic_char_ratio", "source_url"]].copy()
    table["arabic_char_ratio"] = table["arabic_char_ratio"].map(lambda x: f"{x:.3f}")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=300,
        column_config={
            "book_id": "Book ID",
            "title": "Title",
            "author": "Author",
            "theme": "Category",
            "word_count": st.column_config.NumberColumn("Words", format="%d"),
            "arabic_char_ratio": "Arabic ratio",
            "source_url": st.column_config.LinkColumn("Safahat", display_text="Open source ↗"),
        },
    )

    st.subheader("Book preview")
    options = filtered.head(200).apply(
        lambda row: f"{row['title']} — {row['author']} ({row['book_id']})", axis=1
    ).tolist()
    choice = st.selectbox("Choose a book to read an excerpt", options=options)
    if choice:
        selected_row = filtered.head(200).iloc[options.index(choice)]
        info1, info2, info3 = st.columns(3)
        info1.markdown(f"**Category:** {selected_row['theme']} ({selected_row['theme_ar']})")
        info2.markdown(f"**Words:** {int(selected_row['word_count']):,} · **Arabic ratio:** {selected_row['arabic_char_ratio']:.3f}")
        info3.markdown(f"**[Open on Safahat ↗]({selected_row['source_url']})**")
        preview = read_book_preview(str(selected_row["text_path"]))
        st.markdown(
            f'<div class="rtl-preview" dir="rtl" lang="ar">{html.escape(preview)}</div>',
            unsafe_allow_html=True,
        )
        st.caption("Excerpt: first ~2,300 characters of the cleaned text (diacritics and original orthography are preserved in the corpus).")


def results_page():
    st.markdown(
        """
        <div class="hero">
          <h1>Results Dashboard</h1>
          <p>Four text representations × five classifiers, evaluated on the <b>same five stratified folds</b>
          (seed 42, book-level split). The headline metric is <b>macro-F1</b>, because every category counts equally.
          Every number on this page is read from the committed result files.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    summary = load_csv(str(SUMMARY_PATH))
    if summary is None or summary.empty:
        st.warning("Results not generated yet — run experiments/run_all.py first.")
        return
    dummy = load_csv(str(DUMMY_PATH))
    best = load_json(str(BEST_PATH))
    if best is None:
        best_row = summary.sort_values(["f1_macro_mean", "accuracy_mean"], ascending=False).iloc[0]
        best = {"representation": best_row["representation"], "model": best_row["model"], "f1_macro_mean": float(best_row["f1_macro_mean"]), "f1_macro_std": float(best_row["f1_macro_std"]), "accuracy_mean": float(best_row["accuracy_mean"]), "accuracy_std": float(best_row["accuracy_std"])}

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Best representation", REP_SHORT.get(best["representation"], best["representation"]))
    c2.metric("Best classifier", MODEL_SHORT.get(best["model"], best["model"]))
    c3.metric("Best macro-F1", f"{best['f1_macro_mean']:.3f}")
    c4.metric("Best accuracy", f"{best['accuracy_mean']:.3f}")
    if dummy is not None and not dummy.empty:
        c5.metric("Majority baseline", f"{dummy['f1_macro'].mean():.3f}")
    else:
        c5.metric("Majority baseline", "≈ 0.333")

    tab_overview, tab_detailed = st.tabs(["Overview", "All metrics & error analysis"])
    with tab_overview:
        left, right = st.columns([1.25, 1.0], gap="large")
        with left:
            st.subheader("Macro-F1 heatmap")
            heatmap_path = FIGURES_DIR / "metrics_heatmap.png"
            if heatmap_path.exists():
                st.image(str(heatmap_path), width="stretch")
            else:
                st.info("Heatmap figure not generated yet.")
            st.caption("Rows: text representation. Columns: classifier. Cells: mean macro-F1 over 5 folds; darker is better.")
        with right:
            st.subheader("What the table says")
            best_row = summary[(summary["representation"] == best["representation"]) & (summary["model"] == best["model"])].iloc[0]
            lowest_row = summary.sort_values(["f1_macro_mean", "accuracy_mean"], ascending=True).iloc[0]
            top_f1 = float(summary["f1_macro_mean"].max())
            n_tied = int(np.isclose(summary["f1_macro_mean"], top_f1).sum())
            n_pairs = len(summary)
            lines = [
                f"- **Best pair: {REP_LABELS.get(best['representation'], best['representation'])} + "
                f"{MODEL_LABELS.get(best['model'], best['model'])}** — macro-F1 {best_row['f1_macro_mean']:.3f} ± "
                f"{best_row['f1_macro_std']:.3f}, accuracy {best_row['accuracy_mean']:.3f}.",
                f"- **{n_tied} of {n_pairs} pairs** reach the maximum mean macro-F1 of {top_f1:.3f}; ties are broken by mean accuracy and then fit time.",
                f"- **Lowest cell:** {REP_LABELS.get(lowest_row['representation'], lowest_row['representation'])} + "
                f"{MODEL_LABELS.get(lowest_row['model'], lowest_row['model'])} — macro-F1 {lowest_row['f1_macro_mean']:.3f}.",
            ]
            st.markdown("\n".join(lines))

            rep_means = summary.groupby("representation")["f1_macro_mean"].mean().sort_values(ascending=False)
            st.markdown("**Mean macro-F1 by representation (averaged over classifiers)**")
            st.dataframe(
                pd.DataFrame({
                    "Representation": [REP_LABELS.get(r, r) for r in rep_means.index],
                    "Mean macro-F1": [f"{v:.3f}" for v in rep_means.values],
                }),
                hide_index=True,
                width="stretch",
            )
            hybrid = summary[summary["representation"] == "hybrid_oov"]["f1_macro_mean"].mean()
            tfidf = summary[summary["representation"] == "tfidf"]["f1_macro_mean"].mean()
            if pd.notna(hybrid) and pd.notna(tfidf):
                delta = hybrid - tfidf
                direction = "above" if delta >= 0 else "below"
                st.info(
                    f"AOH-TF-IDF averages {hybrid:.3f} macro-F1 across classifiers, {abs(delta):.3f} {direction} word TF-IDF ({tfidf:.3f}). "
                    "See the ablation and OOV panels before drawing conclusions."
                )

        st.subheader(f"{len(summary)} representation × classifier pairs")
        display = summary.copy()
        display["Representation"] = display["representation"].map(lambda x: REP_LABELS.get(x, x))
        display["Classifier"] = display["model"].map(lambda x: MODEL_LABELS.get(x, x))
        for metric, label in [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("precision_macro", "Macro-P"), ("recall_macro", "Macro-R")]:
            display[label] = display.apply(lambda row, m=metric: fmt_mean_std(row, m), axis=1)
        display["Fit time (s)"] = display["fit_seconds_mean"].map(lambda x: f"{x:.2f}")
        display = display.sort_values("f1_macro_mean", ascending=False)
        st.dataframe(
            display[["Representation", "Classifier", "Accuracy", "Macro-F1", "Macro-P", "Macro-R", "Fit time (s)"]],
            hide_index=True,
            width="stretch",
            height=470,
        )
        st.caption("Mean ± standard deviation across 5 folds. Folds are identical for every representation and classifier.")

    with tab_detailed:
        st.subheader("Confusion matrix")
        confusion = load_json(str(CONFUSION_PATH))
        if confusion is None:
            st.warning("confusion_matrices.json not found.")
        else:
            reps = [r for r in REP_LABELS if r in confusion]
            models = [m for m in MODEL_LABELS if m in confusion[reps[0]]]
            sel1, sel2 = st.columns(2)
            sel_rep = sel1.selectbox("Representation", reps, index=reps.index(best["representation"]) if best["representation"] in reps else 0, format_func=lambda x: REP_LABELS.get(x, x))
            sel_model = sel2.selectbox("Classifier", models, index=models.index(best["model"]) if best["model"] in models else 0, format_func=lambda x: MODEL_LABELS.get(x, x))
            payload = confusion[sel_rep][sel_model]
            fig = confusion_figure(payload["matrix"], payload["labels"], THEME_DISPLAY)
            cm_col, note_col = st.columns([1.0, 1.0], gap="large")
            with cm_col:
                st.pyplot(fig, width="content")
            with note_col:
                matrix = np.asarray(payload["matrix"])
                labels = payload["labels"]
                total = int(matrix.sum())
                correct = int(np.trace(matrix))
                st.markdown(f"**Summed out-of-fold counts** for all {total} books (each book is tested exactly once).")
                st.markdown(f"- Correct predictions: **{correct} / {total}**")
                for i, label in enumerate(labels):
                    st.markdown(f"- {THEME_DISPLAY.get(label, label)}: {matrix[i, i]} / {matrix[i].sum()} correct")
                st.caption("Rows are true categories, columns are predicted categories. Off-diagonal cells are the actual errors.")

        st.divider()
        col_oov, col_abl = st.columns(2, gap="large")
        with col_oov:
            st.subheader("OOV and feature coverage")
            oov = load_csv(str(OOV_PATH))
            if oov is not None and not oov.empty:
                oov_fig = FIGURES_DIR / "oov.png"
                if oov_fig.exists():
                    st.image(str(oov_fig), width="stretch")
                agg = oov.groupby("representation", as_index=False)[["oov_rate", "coverage_rate"]].mean()
                agg["Representation"] = agg["representation"].map(lambda x: REP_LABELS.get(x, x))
                agg["Exact-word OOV"] = agg["oov_rate"].map(lambda x: f"{x:.1%}")
                agg["Coverage"] = agg["coverage_rate"].map(lambda x: f"{x:.1%}")
                st.dataframe(agg[["Representation", "Exact-word OOV", "Coverage"]], hide_index=True, width="stretch")
                st.caption("OOV rate: share of canonical test tokens absent from the training word vocabulary (same for all word-level views). Coverage: share of test tokens producing at least one active feature in that representation.")
            else:
                st.info("OOV summary not found.")
        with col_abl:
            st.subheader("AOH-TF-IDF ablation")
            ablation = load_csv(str(ABLATION_PATH))
            if ablation is not None and not ablation.empty:
                abl_fig = FIGURES_DIR / "ablation.png"
                if abl_fig.exists():
                    st.image(str(abl_fig), width="stretch")
                disp = ablation.copy()
                disp["Configuration"] = disp["config"]
                disp["Classifier"] = disp["model"].map(lambda x: MODEL_LABELS.get(x, x))
                disp["Macro-F1"] = disp["f1_macro_mean"].map(lambda x: f"{x:.3f}")
                st.dataframe(disp[["Configuration", "Classifier", "Macro-F1"]], hide_index=True, width="stretch", height=220)
            else:
                st.info("Ablation results not found — run experiments/run_ablation.py.")


def try_text_page():
    meta = load_metadata()
    ordered_slugs = _ordered_theme_slugs(meta["label"]) if not meta.empty else list(THEME_ORDER)
    example_labels = [THEME_DISPLAY.get(slug, slug) for slug in ordered_slugs]
    st.markdown(
        f"""
        <div class="hero">
          <h1>Try the classifier</h1>
          <p>A qualitative demo: paste an Arabic paragraph and see which category the best cross-validated
          pipeline predicts ({len(ordered_slugs) or "the"} categories in the corpus). This model was trained on whole books,
          so very short or out-of-domain text may be unreliable.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    bundle = load_demo_bundle()
    if bundle is None:
        st.warning("Demo model bundle not found — run experiments/run_all.py then experiments/train_demo_model.py to create app/model.joblib.")
        return

    st.markdown(
        f"""
        <span class="pill">Best CV pipeline: {REP_LABELS.get(bundle['representation'], bundle['representation'])} + {MODEL_LABELS.get(bundle['model'], bundle['model'])}</span>
        <span class="pill">Trained on all {bundle['trained_on_books']} books</span>
        <span class="pill">CV macro-F1: {bundle['cv_f1_macro_mean']:.3f} ± {bundle['cv_f1_macro_std']:.3f}</span>
        """,
        unsafe_allow_html=True,
    )
    st.caption("The model is refit on the full corpus only for this interactive page. All reported scores in the results dashboard come from cross-validation.")

    if "demo_text" not in st.session_state:
        st.session_state.demo_text = ""
    b1, b2, b3 = st.columns([1.4, 1, 1])
    selected_example = None
    with b1:
        if example_labels:
            selected_example = st.selectbox("Example category", example_labels, key="example_category")
    if b2.button("Load example", width="stretch"):
        if selected_example and not meta.empty:
            slug = next((s for s in ordered_slugs if THEME_DISPLAY.get(s, s) == selected_example), ordered_slugs[0])
            sample_row = meta[meta["label"] == slug].iloc[0]
            st.session_state.demo_text = read_book_preview(str(sample_row["text_path"]), max_chars=900)
    if b3.button("Clear text", width="stretch"):
        st.session_state.demo_text = ""

    text = st.text_area("Arabic text", key="demo_text", height=230, placeholder="الصق فقرة عربية هنا…")
    st.caption("The text is normalised with the same shared Arabic preprocessing used during training. The corpus is not modified.")

    if st.button("Classify text", type="primary", width="content"):
        tokens = [tok for tok in text.split() if any("\u0600" <= ch <= "\u06FF" for ch in tok)]
        if not text.strip():
            st.warning("Please enter some Arabic text first.")
            return
        if len(tokens) < 12:
            st.warning("The text is very short. Enter at least a few sentences (about 15–20 Arabic words) for a more meaningful prediction.")
            return

        pipeline = bundle["pipeline"]
        pred = pipeline.predict([text])[0]
        pred_label = bundle["display_labels"].get(pred, pred)
        class_labels = list(bundle["class_labels"])

        scores = None
        score_kind = ""
        if hasattr(pipeline, "predict_proba"):
            try:
                proba = pipeline.predict_proba([text])[0]
                scores = np.asarray(proba, dtype=float)
                score_kind = "probability"
            except Exception:
                scores = None
        if scores is None and hasattr(pipeline, "decision_function"):
            try:
                raw_scores = np.asarray(pipeline.decision_function([text]), dtype=float)
                if raw_scores.ndim == 1:
                    raw_scores = np.atleast_2d(raw_scores)
                if raw_scores.shape[1] == 1 and len(class_labels) == 2:
                    margin = float(raw_scores[0, 0])
                    scores = np.array([-margin, margin], dtype=float)
                else:
                    scores = raw_scores[0]
                score_kind = "decision score"
            except Exception:
                scores = None

        left, right = st.columns([1.0, 1.2], gap="large")
        with left:
            st.markdown(
                f"""
                <div class="prediction-card">
                  <div class="small-muted">Predicted category</div>
                  <div style="font-size: 1.9rem; font-weight: 700; color: #14213d; margin: 0.25rem 0 0.35rem 0;">{html.escape(str(pred_label))}</div>
                  <div class="small-muted">Input length: {len(tokens)} Arabic tokens · Demo model only</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            if scores is not None and len(scores) == len(class_labels):
                order = np.argsort(scores)
                display_names = [
                    bundle["display_labels"].get(class_labels[i], class_labels[i]).split(" (")[0]
                    for i in order
                ]
                fig, ax = plt.subplots(figsize=(6.4, 2.7))
                colors = ["#2a6f97" if class_labels[i] == pred else "#c9d6df" for i in order]
                ax.barh(display_names, scores[order], color=colors)
                ax.set_xlabel("Probability" if score_kind == "probability" else "Decision score (not a calibrated probability)")
                ax.set_title("Model output by category")
                ax.grid(axis="y", visible=False)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
            else:
                st.info("The classifier does not expose a probability or decision score for this input.")
        st.caption("A prediction is a model output, not a scholarly judgement of the book or paragraph. Check the source text before relying on it.")


def main():
    page_options = ["📚 Corpus browser", "📊 Results dashboard", "✍️ Try a text"]
    page_param = st.query_params.get("page", "corpus")
    if isinstance(page_param, list):
        page_param = page_param[0] if page_param else "corpus"
    default_index = {"corpus": 0, "results": 1, "try": 2}.get(str(page_param).lower(), 0)
    with st.sidebar:
        st.markdown("## 📚 Arabic Book Topic Classifier")
        st.caption("Safahat corpus · NLP mini-project\nMaster 2 HPC · USTHB · 2026/2027")
        page = st.radio(
            "Navigation",
            page_options,
            index=default_index,
            label_visibility="collapsed",
        )
        st.divider()
        meta = load_metadata()
        if not meta.empty:
            st.markdown(f"**Corpus:** {len(meta)} books · {int(meta['word_count'].sum()):,} words")
            sidebar_categories = " · ".join(
                THEME_DISPLAY.get(slug, slug) for slug in _ordered_theme_slugs(meta["label"])
            )
            st.markdown(f"**Categories:** {sidebar_categories}")
        st.markdown("**Source:** [Safahat / Hindawi Foundation](https://www.safahat.org/)")
        st.caption("Academic use only. All books are cited with their source page.")

    if page.startswith("📚"):
        corpus_page()
    elif page.startswith("📊"):
        results_page()
    else:
        try_text_page()


if __name__ == "__main__":
    main()
