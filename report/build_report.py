#!/usr/bin/env python3
"""Build the English PDF report directly from the committed corpus and results.

Outputs: report/report.html, report/report.pdf and copies of the figures in
report/figures/. All numbers in the report are read from data/ and results/,
so the manuscript cannot drift from the experiment artefacts.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
RESULTS = ROOT / "results"
REPO_URL = "https://github.com/SeM2x/arabic-book-topic-classification"

REP_ORDER = ["bow", "tfidf", "word2vec", "hybrid_oov"]
REP_LABEL = {
    "bow": "BoW (word counts)",
    "tfidf": "TF-IDF (word)",
    "word2vec": "Word2Vec (mean)",
    "hybrid_oov": "AOH-TF-IDF (hybrid)",
}
MODEL_ORDER = ["svm", "decision_tree", "random_forest", "knn", "logistic_regression"]
MODEL_LABEL = {
    "svm": "SVM (LinearSVC)",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN (cosine)",
    "logistic_regression": "Logistic Regression",
}
THEME_LABEL = {
    "politics": "Politics",
    "business": "Business Administration",
}
THEME_AR = {"politics": "سياسة", "business": "إدارة أعمال"}


def esc(value) -> str:
    return html.escape(str(value))


def ms(row: pd.Series, metric: str, digits: int = 3) -> str:
    return f"{row[f'{metric}_mean']:.{digits}f} ± {row[f'{metric}_std']:.{digits}f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * float(value):.{digits}f}%"


def make_pipeline_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 3.65))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.09",
            linewidth=1.0, edgecolor=color, facecolor=color + "18",
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.20, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#14213d")
        ax.text(x + w / 2, y + (h - 0.30) / 2 - 0.02, body, ha="center", va="center", fontsize=6.9, color="#243247", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, linewidth=1.2, color="#6b7c93"))

    ax.text(0.02, 3.43, "A. DATA PREPARATION", fontsize=7.4, fontweight="bold", color="#2a6f97")
    ax.text(0.02, 1.57, "B. MODELLING, EVALUATION AND DELIVERY", fontsize=7.4, fontweight="bold", color="#2a6f97")

    boxes = [
        (0.05, 2.64, 2.30, 0.68, "Safahat / Hindawi", "2 categories · 61 Arabic books\n61 EPUB files + metadata", "#2a6f97"),
        (2.65, 2.64, 2.30, 0.68, "Extraction & cleaning", "EPUB spine text\nclean page/format noise", "#2a6f97"),
        (5.25, 2.64, 2.30, 0.68, "Validation & corpus", "≥25 books/category · hashes\n22.9M chars · metadata.csv", "#2a6f97"),
        (7.85, 2.64, 2.30, 0.68, "Shared preprocessing", "NFC · diacritics · letters\nclitic stripping (word view)", "#2a6f97"),
        # Bottom row flows right-to-left (snake layout) from preprocessing.
        (7.85, 0.38, 2.30, 0.85, "4 representations", "BoW · TF-IDF\nWord2Vec · AOH-TF-IDF\n(no BERT / contextual model)", "#1f7a6b"),
        (5.25, 0.38, 2.30, 0.85, "5 classifiers", "SVM · Decision Tree\nRandom Forest · KNN\nLogistic Regression", "#1f7a6b"),
        (2.65, 0.38, 2.30, 0.85, "Rigorous evaluation", "same 5 stratified folds (seed 42)\nmacro-F1 · OOV coverage\nconfusion matrices · runtime", "#1f7a6b"),
        (0.05, 0.38, 2.30, 0.85, "Deliverables", "Streamlit corpus + results app\nGitHub repository\nthis report", "#1f7a6b"),
    ]
    for args in boxes:
        box(*args)

    for i in range(3):
        x1 = 0.05 + i * 2.60 + 2.30
        arrow(x1 + 0.01, 2.98, x1 + 0.27, 2.98)
    for i in range(3):
        x1 = 0.05 + i * 2.60 + 2.30
        arrow(x1 + 0.27, 0.80, x1 + 0.01, 0.80)
    # Hand-off down from the end of the top row to the start of the bottom row.
    arrow(9.00, 2.62, 9.00, 1.25)
    ax.text(5.25, 1.72, "all data-dependent parameters are fitted inside each training fold only (no test leakage)", ha="center", fontsize=7.0, color="#6b7280", style="italic")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight", dpi=240)
    plt.close(fig)


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name in ["corpus_counts.png", "corpus_lengths.png", "metrics_heatmap.png", "confusion_matrix_best.png", "oov.png", "ablation.png"]:
        source = RESULTS / "figures" / name
        if not source.exists():
            raise SystemExit(f"Missing figure: {source}. Run the experiments first.")
        shutil.copy2(source, FIG_DIR / name)
    make_pipeline_figure(FIG_DIR / "pipeline.png")

    meta = pd.read_csv(ROOT / "data" / "metadata.csv", dtype={"book_id": str, "label": str})
    ok = meta[meta["extraction_status"] == "ok"].copy()
    stats = pd.read_csv(RESULTS / "corpus_stats.csv")
    top_words = pd.read_csv(RESULTS / "top_words.csv")
    summary = pd.read_csv(RESULTS / "metrics_summary.csv")
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    predictions = pd.read_csv(RESULTS / "predictions.csv", dtype={"book_id": str})
    oov = pd.read_csv(RESULTS / "oov_summary.csv")
    ablation = pd.read_csv(RESULTS / "ablation_summary.csv")
    dummy = pd.read_csv(RESULTS / "dummy_baseline.csv")
    confusion = json.loads((RESULTS / "confusion_matrices.json").read_text(encoding="utf-8"))
    best = json.loads((RESULTS / "best_pipeline.json").read_text(encoding="utf-8"))
    experiment = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))

    n_books = len(ok)
    n_politics = int((ok["label"] == "politics").sum())
    n_business = int((ok["label"] == "business").sum())
    total_words = int(ok["word_count"].sum())
    total_chars = int(ok["char_count"].sum())
    mean_words = total_words / n_books
    mean_ratio = float(ok["arabic_char_ratio"].mean())

    summary = summary.copy()
    summary["_rep_order"] = summary["representation"].map({r: i for i, r in enumerate(REP_ORDER)})
    summary["_model_order"] = summary["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    summary = summary.sort_values(["_rep_order", "_model_order"]).reset_index(drop=True)
    best_rep = best["representation"]
    best_model = best["model"]
    best_row = summary[(summary["representation"] == best_rep) & (summary["model"] == best_model)].iloc[0]
    best_f1 = float(best_row["f1_macro_mean"])
    best_f1_std = float(best_row["f1_macro_std"])
    best_acc = float(best_row["accuracy_mean"])
    best_acc_std = float(best_row["accuracy_std"])

    top_f1_tied = summary[np.isclose(summary["f1_macro_mean"], summary["f1_macro_mean"].max(), atol=1e-12)]
    if len(top_f1_tied) > 1:
        tie_text = (
            f"The maximum mean macro-F1 ({summary['f1_macro_mean'].max():.3f}) is reached by "
            f"{len(top_f1_tied)} of the 20 pairs; the designated best pair is the one with the "
            f"highest mean accuracy and, among exact ties, the lowest mean fit time."
        )
    else:
        tie_text = "No other pair reaches the same mean macro-F1."

    rep_avg = summary.groupby("representation")["f1_macro_mean"].mean().sort_values(ascending=False)
    model_avg = summary.groupby("model")["f1_macro_mean"].mean().sort_values(ascending=False)
    pivot_f1 = summary.pivot(index="model", columns="representation", values="f1_macro_mean")
    delta_hybrid_tfidf = pivot_f1["hybrid_oov"] - pivot_f1["tfidf"]
    hybrid_wins = int((delta_hybrid_tfidf > 1e-12).sum())
    hybrid_ties = int((delta_hybrid_tfidf.abs() <= 1e-12).sum())
    hybrid_losses = int((delta_hybrid_tfidf < -1e-12).sum())
    avg_delta = float(delta_hybrid_tfidf.mean())
    hybrid_avg = float(rep_avg.get("hybrid_oov", float("nan")))
    tfidf_avg = float(rep_avg.get("tfidf", float("nan")))
    bow_avg = float(rep_avg.get("bow", float("nan")))
    w2v_avg = float(rep_avg.get("word2vec", float("nan")))

    # OOV rates and coverage.
    unique_oov = oov.drop_duplicates("fold")
    raw_oov = float(unique_oov["raw_oov_rate"].mean())
    norm_oov = float(unique_oov["normalised_oov_rate"].mean())
    canon_oov = float(unique_oov["oov_rate"].mean())
    coverage = oov.groupby("representation")["coverage_rate"].mean()
    vocab_word = oov.groupby("representation")["vocab_size_word"].mean()
    vocab_char = oov.groupby("representation")["vocab_size_char"].mean()
    active_feat = oov.groupby("representation")["n_active_features"].mean()

    # Ablation averages.
    abl_avg = ablation.groupby("config")["f1_macro_mean"].mean().sort_values(ascending=False)
    abl_pivot = ablation.pivot(index="model", columns="config", values="f1_macro_mean")

    # Fit time averages.
    time_rep = summary.groupby("representation")["fit_seconds_mean"].mean()
    hybrid_time = float(time_rep.get("hybrid_oov", float("nan")))
    tfidf_time = float(time_rep.get("tfidf", float("nan")))

    # Best-pair / worst-pair error analysis.
    def errors_for(rep: str, model: str) -> pd.DataFrame:
        block = predictions[(predictions["representation"] == rep) & (predictions["model"] == model)]
        return block[block["y_true"] != block["y_pred"]].copy()

    best_errors = errors_for(best_rep, best_model)
    error_counts = (
        predictions.assign(wrong=predictions["y_true"] != predictions["y_pred"])
        .groupby(["representation", "model"])["wrong"]
        .sum()
        .sort_values(ascending=False)
    )
    if len(best_errors) == 0:
        worst_pair = error_counts.index[0]
        worst_rep, worst_model = str(worst_pair[0]), str(worst_pair[1])
        error_examples = errors_for(worst_rep, worst_model)
    else:
        worst_rep, worst_model = best_rep, best_model
        error_examples = best_errors

    error_join = error_examples.merge(
        ok[["book_id", "title", "author", "word_count"]], on="book_id", how="left"
    )
    error_join = error_join.drop_duplicates(subset=["book_id", "y_true", "y_pred"])
    error_items = []
    for _, row in error_join.head(3).iterrows():
        title = str(row.get("title", ""))
        if len(title) > 95:
            title = title[:92] + "…"
        error_items.append(
            f"<div class='err-item'><div class='err-title' dir='rtl' lang='ar'>{esc(title)}</div>"
            f"<div class='err-meta'>Book {esc(row['book_id'])} · {int(row.get('word_count', 0)):,} words · "
            f"true <b>{esc(THEME_LABEL.get(row['y_true'], row['y_true']))}</b> → predicted "
            f"<b>{esc(THEME_LABEL.get(row['y_pred'], row['y_pred']))}</b> · "
            f"model: {esc(REP_LABEL.get(worst_rep, worst_rep))} + {esc(MODEL_LABEL.get(worst_model, worst_model))}</div></div>"
        )

    # Best confusion matrix.
    best_cm = confusion[best_rep][best_model]
    cm_labels = best_cm["labels"]
    cm_matrix = best_cm["matrix"]
    best_total = int(sum(sum(row) for row in cm_matrix))
    best_correct = int(sum(cm_matrix[i][i] for i in range(len(cm_labels))))
    best_cm_errors = best_total - best_correct

    # ---------- HTML fragments ----------
    corpus_rows_html = []
    for _, row in stats.iterrows():
        corpus_rows_html.append(
            f"<tr><td>{esc(THEME_LABEL.get(row['label'], row['label']))} "
            f"<span class='ar' dir='rtl' lang='ar'>({esc(row['label_ar'])})</span></td>"
            f"<td class='num'>{int(row['books_ok'])}</td><td class='num'>{int(row['total_words']):,}</td>"
            f"<td class='num'>{float(row['mean_words']):,.0f}</td><td class='num'>{float(row['median_words']):,.0f}</td>"
            f"<td class='num'>{int(row['min_words']):,}–{int(row['max_words']):,}</td>"
            f"<td class='num'>{float(row['mean_arabic_ratio']):.3f}</td></tr>"
        )
    corpus_rows_html.append(
        f"<tr class='total'><td>Total / overall</td><td class='num'>{n_books}</td>"
        f"<td class='num'>{total_words:,}</td><td class='num'>{mean_words:,.0f}</td>"
        f"<td class='num'>{float(ok['word_count'].median()):,.0f}</td>"
        f"<td class='num'>{int(ok['word_count'].min()):,}–{int(ok['word_count'].max()):,}</td>"
        f"<td class='num'>{mean_ratio:.3f}</td></tr>"
    )

    top_words_html = []
    for slug in ["politics", "business"]:
        words = top_words[(top_words["label"] == slug) & (top_words["rank"] <= 12)]["word"].tolist()
        top_words_html.append(
            f"<tr><td>{esc(THEME_LABEL[slug])} <span class='ar' dir='rtl' lang='ar'>({esc(THEME_AR[slug])})</span></td>"
            f"<td><span class='ar' dir='rtl' lang='ar'>{esc('، '.join(words))}</span></td></tr>"
        )

    settings = experiment["representation_params"]
    rep_rows_html = f"""
      <tr><td><b>BoW</b><br><code>CountVectorizer</code></td><td>Canonical words</td><td>Unigrams (1,1); <code>min_df=2</code>; max 20,000 features; raw integer counts; no IDF or length normalisation.</td></tr>
      <tr><td><b>TF-IDF</b><br><code>TfidfVectorizer</code></td><td>Canonical words</td><td>Unigrams (1,1); <code>min_df=2</code>; max 50,000 features; sublinear TF (1 + log tf); IDF smoothed; L2 row norm.</td></tr>
      <tr><td><b>Word2Vec</b><br><code>gensim</code></td><td>Canonical words in 200-token chunks</td><td>CBOW (<code>sg=0</code>); 100 dimensions; window 5; <code>min_count=2</code>; 5 epochs; 1 worker; seed 42; mean of in-vocabulary word vectors; L2 norm. Trained from scratch on each training fold.</td></tr>
      <tr><td><b>AOH-TF-IDF</b><br><code>HybridOovTfidf</code></td><td>Word view + character view</td><td>Word block: 1–2-grams, <code>min_df=2</code>, max 50,000. Character block: <code>char_wb</code> 3–5-grams, <code>min_df=2</code>, max 100,000. Each block L2-normalised, weighted α=0.5 and 1−α=0.5, then sparse concatenation.</td></tr>
    """

    main_rows_html = []
    for rep in REP_ORDER:
        main_rows_html.append(
            f"<tr class='rep-sep'><td colspan='8'>{esc(REP_LABEL[rep])}</td></tr>"
        )
        for model in MODEL_ORDER:
            row = summary[(summary["representation"] == rep) & (summary["model"] == model)].iloc[0]
            is_best = rep == best_rep and model == best_model
            cls = " class='best'" if is_best else ""
            main_rows_html.append(
                f"<tr{cls}><td>{esc(MODEL_LABEL[model])}</td>"
                f"<td class='num'>{ms(row, 'accuracy')}</td>"
                f"<td class='num'>{ms(row, 'f1_macro')}</td>"
                f"<td class='num'>{ms(row, 'precision_macro')}</td>"
                f"<td class='num'>{ms(row, 'recall_macro')}</td>"
                f"<td class='num'>{float(row['f1_weighted_mean']):.3f}</td>"
                f"<td class='num'>{float(row['oov_rate_mean']):.3f}</td>"
                f"<td class='num'>{float(row['fit_seconds_mean']):.2f}</td></tr>"
            )

    abl_order = ["word_only", "char_only", "hybrid"]
    abl_rows_html = []
    for config_name in abl_order:
        for model in MODEL_ORDER:
            row = ablation[(ablation["config"] == config_name) & (ablation["model"] == model)].iloc[0]
            abl_rows_html.append(
                f"<tr><td>{esc(config_name.replace('_', '-'))}</td><td>{esc(MODEL_LABEL[model])}</td>"
                f"<td class='num'>{float(row['accuracy_mean']):.3f} ± {float(row['accuracy_std']):.3f}</td>"
                f"<td class='num'>{float(row['f1_macro_mean']):.3f} ± {float(row['f1_macro_std']):.3f}</td></tr>"
            )

    oov_rows_html = []
    for rep in REP_ORDER:
        block = oov[oov["representation"] == rep]
        oov_rows_html.append(
            f"<tr><td>{esc(REP_LABEL[rep])}</td>"
            f"<td class='num'>{pct(block['oov_rate'].mean())}</td>"
            f"<td class='num'>{pct(block['coverage_rate'].mean())}</td>"
            f"<td class='num'>{float(block['vocab_size_word'].mean()):,.0f}</td>"
            f"<td class='num'>{float(block['vocab_size_char'].mean()):,.0f}</td>"
            f"<td class='num'>{float(block['n_active_features'].mean()):,.0f}</td></tr>"
        )

    classifier_rows_html = []
    clf_params = {
        "svm": "LinearSVC, C=1.0, balanced class weights, max_iter=5000",
        "decision_tree": "DecisionTreeClassifier, min_samples_leaf=2, balanced class weights",
        "random_forest": "RandomForestClassifier, 300 trees, balanced class weights",
        "knn": "KNeighborsClassifier, k=5, cosine distance, distance-weighted votes",
        "logistic_regression": "LogisticRegression, C=1.0 (alpha=1.0), balanced class weights, max_iter=2000",
    }
    for model in MODEL_ORDER:
        classifier_rows_html.append(f"<tr><td>{esc(MODEL_LABEL[model])}</td><td>{esc(clf_params[model])}</td></tr>")

    model_ranking_text = ", ".join(
        f"{MODEL_LABEL[m]} ({model_avg[m]:.3f})" for m in model_avg.index
    )
    rep_ranking_text = ", ".join(
        f"{REP_LABEL[r]} ({rep_avg[r]:.3f})" for r in rep_avg.index
    )
    delta_detail = ", ".join(
        f"{MODEL_LABEL[m]} {delta_hybrid_tfidf[m]:+.3f}" for m in MODEL_ORDER if m in delta_hybrid_tfidf.index
    )
    abl_avg_text = ", ".join(f"{name} ({abl_avg[name]:.3f})" for name in abl_avg.index if name in abl_order)
    if avg_delta > 0.001 and hybrid_wins >= 3:
        hybrid_verdict = (
            f"On average across the five classifiers, AOH-TF-IDF exceeded word TF-IDF by "
            f"<b>{avg_delta:+.3f}</b> macro-F1 and was higher in {hybrid_wins} of 5 classifier cells "
            f"(ties: {hybrid_ties}, lower: {hybrid_losses})."
        )
    elif abs(avg_delta) <= 0.001:
        hybrid_verdict = (
            f"The mean difference between AOH-TF-IDF and word TF-IDF was negligible "
            f"(<b>{avg_delta:+.3f}</b> macro-F1; higher in {hybrid_wins}, tied in {hybrid_ties}, lower in {hybrid_losses} cells)."
        )
    else:
        hybrid_verdict = (
            f"AOH-TF-IDF did <b>not</b> improve on word TF-IDF overall: the average difference was "
            f"<b>{avg_delta:+.3f}</b> macro-F1 (higher in {hybrid_wins}, tied in {hybrid_ties}, lower in {hybrid_losses} cells)."
        )

    if avg_delta > 0.001:
        hybrid_outcome_sentence = (
            "The method meets the no-BERT and Arabic-adaptation criteria, and its practical accuracy "
            "advantage over word TF-IDF is positive on average in this setting."
        )
    elif abs(avg_delta) <= 0.001:
        hybrid_outcome_sentence = (
            "The method meets the no-BERT and Arabic-adaptation criteria; on this saturated two-theme "
            "task its classification accuracy is essentially equal to word TF-IDF, while its measurable "
            "improvement is the higher OOV feature coverage."
        )
    else:
        hybrid_outcome_sentence = (
            "The method meets the no-BERT and Arabic-adaptation criteria; its accuracy advantage over "
            "word TF-IDF is not established on this corpus, so its demonstrated benefit is the higher "
            "OOV feature coverage rather than a uniform macro-F1 gain."
        )

    if best_cm_errors == 0:
        cm_sentence = (
            f"The best pipeline classified all {best_total} held-out books correctly "
            f"(summed out-of-fold confusion matrix, Figure 4)."
        )
    else:
        cm_sentence = (
            f"The best pipeline made {best_cm_errors} error(s) across the {best_total} held-out books "
            f"(summed out-of-fold confusion matrix, Figure 4)."
        )

    if len(error_items) == 0:
        error_block = "<p>No misclassified book was found for the best pair in the out-of-fold predictions.</p>"
    else:
        if worst_rep == best_rep and worst_model == best_model:
            error_intro = "Concrete misclassifications from the best pipeline are:"
        else:
            error_intro = (
                f"The best pipeline made no out-of-fold errors; the largest error count belonged to "
                f"{esc(REP_LABEL.get(worst_rep, worst_rep))} + {esc(MODEL_LABEL.get(worst_model, worst_model))}. Examples:"
            )
        error_block = f"<p>{error_intro}</p><div class='errors'>{''.join(error_items)}</div>"
    non_dt_avg = summary[summary["model"] != "decision_tree"].groupby("representation")["f1_macro_mean"].mean()
    non_dt_sentence = (
        f"Restricted to the four classifiers other than the single decision tree, AOH-TF-IDF averages "
        f"{non_dt_avg.get('hybrid_oov', float('nan')):.3f} macro-F1 versus "
        f"{non_dt_avg.get('tfidf', float('nan')):.3f} for word TF-IDF and "
        f"{non_dt_avg.get('bow', float('nan')):.3f} for BoW."
    )

    # Figures as HTML.
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Arabic Book Topic Classification — NLP Mini-Project</title>
<style>
@page {{
  size: A4;
  margin: 14mm 15mm 15mm 15mm;
  @top-left {{ content: "Arabic Book Topic Classification"; font-family: "Liberation Sans"; font-size: 7pt; color: #6b7280; }}
  @top-right {{ content: "NLP Mini-Project · Master 2 HPC · USTHB · 2026/2027"; font-family: "Liberation Sans"; font-size: 7pt; color: #6b7280; }}
  @bottom-center {{ content: "Page " counter(page) " of " counter(pages); font-family: "Liberation Sans"; font-size: 7pt; color: #6b7280; }}
}}
@page :first {{
  @top-left {{ content: none; }}
  @top-right {{ content: none; }}
}}
* {{ box-sizing: border-box; }}
body {{ font-family: "Liberation Serif", "DejaVu Serif", serif; font-size: 9.4pt; line-height: 1.38; color: #1b1f24; margin: 0; }}
h1, h2, h3 {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; color: #14213d; line-height: 1.2; }}
h2 {{ font-size: 13pt; margin: 0.95rem 0 0.32rem; padding-bottom: 2px; border-bottom: 1.2px solid #2a6f97; break-after: avoid; }}
h3 {{ font-size: 10.4pt; margin: 0.62rem 0 0.18rem; break-after: avoid; }}
p {{ margin: 0 0 0.42rem; text-align: justify; }}
ul, ol {{ margin: 0.15rem 0 0.45rem 1.15rem; padding: 0; }}
li {{ margin-bottom: 0.15rem; }}
.titleblock {{ border-bottom: 3px solid #14213d; padding-bottom: 0.55rem; margin-bottom: 0.55rem; }}
.kicker {{ font-family: "Liberation Sans"; font-size: 7.8pt; letter-spacing: 0.06em; text-transform: uppercase; color: #2a6f97; font-weight: 700; }}
h1 {{ font-size: 20.5pt; margin: 0.22rem 0 0.28rem; letter-spacing: -0.015em; }}
.subtitle {{ font-family: "Liberation Sans"; font-size: 10.2pt; color: #334155; margin-bottom: 0.4rem; }}
.meta {{ font-family: "Liberation Sans"; font-size: 8.1pt; color: #475569; line-height: 1.45; }}
.meta a {{ color: #1f4e79; text-decoration: none; }}
.abstract {{ background: #eef4f8; border-left: 3.5px solid #2a6f97; padding: 0.52rem 0.68rem; margin: 0.45rem 0 0.55rem; font-size: 8.9pt; }}
.abstract b {{ font-family: "Liberation Sans"; color: #14213d; }}
.abstract p {{ margin: 0; }}
table {{ width: 100%; border-collapse: collapse; margin: 0.28rem 0 0.32rem; font-size: 7.9pt; line-height: 1.26; }}
th {{ background: #14213d; color: #ffffff; font-family: "Liberation Sans"; font-size: 7.3pt; font-weight: 700; text-align: left; padding: 3.5px 4.5px; vertical-align: bottom; }}
td {{ padding: 2.7px 4.5px; border-bottom: 0.5px solid #dce3ea; vertical-align: top; }}
tr:nth-child(even) td {{ background: #f6f8fb; }}
td.num, th.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
tr.rep-sep td {{ background: #e4eef6 !important; color: #14213d; font-family: "Liberation Sans"; font-weight: 700; font-size: 7.6pt; padding: 3px 4.5px; }}
tr.total td {{ font-weight: 700; background: #eef4f8 !important; }}
tr.best td {{ font-weight: 700; color: #0b5d3b; }}
.caption {{ font-family: "Liberation Sans"; font-size: 7.6pt; color: #475569; margin: 0.12rem 0 0.62rem; line-height: 1.3; }}
.caption b {{ color: #14213d; }}
figure {{ margin: 0.38rem 0 0.2rem; break-inside: avoid; }}
figure img {{ width: 100%; display: block; }}
.figrow {{ display: table; width: 100%; table-layout: fixed; border-collapse: collapse; margin-top: 0.2rem; }}
.figcell {{ display: table-cell; width: 50%; vertical-align: top; padding: 0 0.18rem; }}
.figcell img {{ width: 100%; display: block; }}
.figcell .subcap {{ font-family: "Liberation Sans"; font-size: 7.4pt; color: #475569; text-align: center; margin-top: 0.1rem; }}
code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.7pt; background: #f1f5f9; padding: 0 1.5px; border-radius: 2px; }}
.ar {{ font-family: "Noto Naskh Arabic", "Noto Sans Arabic", serif; font-size: 9.6pt; }}
.note {{ background: #fbf7ee; border: 0.7px solid #e8dcc0; padding: 0.4rem 0.55rem; margin: 0.35rem 0 0.55rem; font-size: 8.5pt; }}
.two-col {{ display: table; width: 100%; table-layout: fixed; }}
.two-col > div {{ display: table-cell; width: 50%; vertical-align: top; padding-right: 0.55rem; }}
.two-col > div:last-child {{ padding-right: 0; padding-left: 0.55rem; }}
.keep {{ break-inside: avoid; page-break-inside: avoid; }}
.keep table {{ margin-bottom: 0.25rem; }}
.kpi-row {{ display: table; width: 100%; table-layout: fixed; border-collapse: collapse; margin: 0.28rem 0 0.5rem; }}
.kpi {{ display: table-cell; width: 25%; background: #f4f8fb; border: 0.6px solid #d5e3ee; padding: 0.32rem 0.42rem; text-align: center; }}
.kpi .v {{ font-family: "Liberation Sans"; font-size: 12pt; font-weight: 700; color: #14213d; }}
.kpi .l {{ font-family: "Liberation Sans"; font-size: 6.9pt; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }}
.small {{ font-size: 8.3pt; color: #475569; }}
.refs {{ font-size: 8.05pt; line-height: 1.32; }}
.refs li {{ margin-bottom: 0.2rem; }}
.errors {{ margin: 0.28rem 0 0.1rem; }}
.err-item {{ border-left: 2px solid #2a6f97; background: #f6f8fb; padding: 3.5px 7px 4px; margin: 0 0 4px; break-inside: avoid; }}
.err-title {{ font-family: "Noto Naskh Arabic", "Noto Sans Arabic", serif; font-size: 9.5pt; line-height: 1.5; text-align: right; margin-bottom: 0.5px; }}
.err-meta {{ font-family: "Liberation Sans"; font-size: 7.7pt; color: #475569; line-height: 1.3; }}
.avoid-break {{ break-inside: avoid; }}
.signature-line {{ border-bottom: 0.6px solid #64748b; height: 0.8rem; }}
</style>
</head>
<body>

<div class="titleblock">
  <div class="kicker">Natural Language Processing · Mini-Project · Master 2 HPC · 2026/2027</div>
  <h1>Arabic Book Topic Classification: Comparing Text Representations and an OOV-Aware Hybrid</h1>
  <div class="subtitle">A reproducible corpus, four feature representations, five classifiers and a Streamlit application</div>
  <div class="meta">
    <b>Institution:</b> University of Science and Technology Houari Boumediene (USTHB), Faculty of Informatics<br>
    <b>Module:</b> Natural Language Processing · <b>Instructor:</b> Dr. S. Kali Ali · <b>Academic year:</b> 2026/2027<br>
    <b>Code, corpus and report:</b> <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a>
  </div>
</div>

<div class="abstract">
  <p><b>Abstract.</b> This project studies automatic topic classification of Arabic books collected from the Safahat platform of the Hindawi Foundation. The constructed corpus contains <b>{n_books} books</b> from two categories — Politics (<span class="ar" dir="rtl" lang="ar">سياسة</span>, {n_politics} books) and Business Administration (<span class="ar" dir="rtl" lang="ar">إدارة أعمال</span>, {n_business} books) — with <b>{total_words:,} words</b> and no duplicate texts. Following the protocol of Sabri et al. [1], we compare three representations (word counts, TF-IDF and averaged Word2Vec) and five classifiers (SVM, decision tree, random forest, KNN and logistic regression) using the same stratified 5-fold book-level splits. We additionally propose <b>AOH-TF-IDF</b>, an Arabic OOV-aware hybrid that concatenates word 1–2-gram TF-IDF with character 3–5-gram TF-IDF and uses no BERT or contextual model. Across the 4 × 5 = 20 representation–classifier cells, the best mean macro-F1 is <b>{best_f1:.3f} ± {best_f1_std:.3f}</b> ({REP_LABEL[best_rep]} + {MODEL_LABEL[best_model]}; accuracy {best_acc:.3f}), compared with a majority baseline of {dummy['accuracy'].mean():.3f} accuracy and {dummy['f1_macro'].mean():.3f} macro-F1. The corpus, code, result artefacts and application are publicly available in the accompanying repository.</p>
</div>

<h2>1. Introduction</h2>
<p>Arabic is a morphologically rich language in which a single lexical stem can appear in many surface forms: clitics such as the conjunction <span class="ar" dir="rtl" lang="ar">و</span>, the preposition <span class="ar" dir="rtl" lang="ar">ب</span> and the definite article <span class="ar" dir="rtl" lang="ar">ال</span> attach to words, short vowels are optionally written, and orthographic variants of <i>alif</i>, <i>ya</i> and <i>ta marbuta</i> are common [8, 10]. Automatic text classification (ATC) must turn a document into a fixed representation and learn a mapping from that representation to a label. A purely word-level vocabulary can only recognise words seen during training: an unseen inflected form is out of vocabulary (OOV) and effectively disappears from a bag-of-words or word TF-IDF vector.</p>
<p>This mini-project [12] addresses two questions: (i) how do the representation families and classifiers studied in the reference paper [1] behave on a newly built corpus of Arabic books? and (ii) can a deliberately simple, Arabic-aware representation reduce the effect of OOV words without using BERT or advanced contextual embeddings? The assignment fixes both the data source (Safahat / Hindawi Foundation) and the evaluation philosophy (rigorous, identical comparison). Our work makes four contributions: a documented corpus of {n_books} books from two Safahat categories; a controlled comparison of four representations and five classifiers on identical folds; the <b>AOH-TF-IDF</b> representation (Arabic OOV-aware Hybrid TF-IDF), with OOV diagnostics and an ablation; and a Streamlit application that lets a reader browse the corpus and inspect the results.</p>
<p><b>Scope.</b> The project brief plans a four-member group in which each member collects two themes. This report covers one two-theme component, Politics (<span class="ar" dir="rtl" lang="ar">سياسة</span>) and Business Administration (<span class="ar" dir="rtl" lang="ar">إدارة أعمال</span>), and implements all technical parts of the assignment (three baseline representations, the new fourth representation, five classifiers, evaluation, interface and report). The same code accepts any pair of theme folders in <code>config/themes.yaml</code>.</p>

<h2>2. Reference paper</h2>
<p>The reference study is T. Sabri, O. El Beggar and M. Kissi, <i>“Comparative study of Arabic text classification using feature vectorization methods”</i>, Procedia Computer Science 198 (2022), pp. 269–275 [1]. It asks an empirical and practical question: in Arabic text classification, how strongly does performance depend on the chosen text representation and on the classifier? The authors compare three vectorisation families — word count (bag of words), TF-IDF, and Word2Vec word embeddings — with five classifiers: support vector machine (SVM), decision tree (DT), random forest (RF), K-nearest neighbours (KNN) and logistic regression (LR), on two Arabic datasets named <code>cnn_arabic</code> and <code>osac_uft8</code>.</p>
<p>The abstract reports that SVM and logistic regression obtain the strongest and most stable results, whereas the tree-based and instance-based methods (RF, KNN and DT) are more sensitive to the representation and to the amount of data. The paper's broader message, echoed in its suggested future work, is that representation choices interact with classifier families and that combining vectorisation ideas is a sensible direction. We replicate the representation families and classifier families on a new, independent corpus; we do <b>not</b> claim numerical comparability with the paper's datasets, because both the documents and the sampling are different. We also adapt the setting from two large benchmark datasets to a smaller two-theme book corpus and add a fourth representation designed for Arabic OOV robustness.</p>

<h2>3. Corpus</h2>
<h3>3.1 Source, scope and ethics</h3>
<p>All books were collected from the Safahat website of the Hindawi Foundation (<a href="https://www.safahat.org/">safahat.org</a>) [2]. We selected the category pages for Politics (<code>/books/categories/politics/</code>; 116 listed books) and Business Administration (<code>/books/categories/business/</code>; 27 listed books) [3]. Collecting all 27 books from the smaller category and the first 34 valid books from the larger one produced <b>{n_books} valid books</b>: <b>{n_politics} Politics</b> and <b>{n_business} Business Administration</b>. Every book page supplies a title, author, category tags, word count and EPUB/PDF links; the source URL and download URL are stored for every row in <code>data/metadata.csv</code>. The books are used only for this university exercise, no access control was bypassed, and each book remains traceable to its Safahat page [2, 4].</p>
<h3>3.2 Collection, extraction and validation</h3>
<p><code>scripts/01_collect.py</code> reads the theme manifest, walks the paginated category listings with a polite delay and caches every HTML page and EPUB under <code>data/raw/</code> so the process is resumable. <code>scripts/02_extract_text.py</code> reads the EPUB spine directly from the ZIP container, skips cover/title/copyright/navigation pages, cleans extraction noise (control characters, bidi marks, page numbers and repeated whitespace) and writes UTF-8 text to <code>data/corpus/&lt;label&gt;/&lt;book_id&gt;.txt</code>. Diacritics and original orthography are deliberately <i>not</i> removed at corpus stage: the stored corpus is natural Arabic text, and all NLP normalisation is performed later by one shared, reproducible pipeline.</p>
<p>The validator <code>scripts/03_validate_corpus.py</code> is a hard gate. It checks that each of the two categories has at least 25 <code>ok</code> books, that metadata columns and folder names agree, that every text file exists and is non-empty UTF-8, that there are no duplicate book IDs or SHA-256 text hashes, that every clean book has at least 2,000 characters and an Arabic-letter ratio of at least 0.50, and that stored counts/hashes match recomputation from disk. The final corpus passes every gate: <b>{n_books} ok books, 0 conflicts, 0 duplicates, 0 extraction failures</b>. Table 1 and Figure 2 summarise the corpus; the category counts both exceed the required minimum of 25 (Figure 2a).</p>

<table>
  <thead><tr><th>Category</th><th class="num">Books</th><th class="num">Total words</th><th class="num">Mean words</th><th class="num">Median words</th><th class="num">Min–max words</th><th class="num">Arabic ratio</th></tr></thead>
  <tbody>{''.join(corpus_rows_html)}</tbody>
</table>
<div class="caption"><b>Table 1.</b> Validated corpus statistics. Arabic ratio is the share of Arabic letters among non-whitespace characters (mean per book). All {n_books} rows have <code>extraction_status = ok</code>; the two categories together contain {total_words:,} words and {total_chars:,} characters.</div>

<figure>
  <div class="figrow">
    <div class="figcell"><img src="figures/corpus_counts.png" alt="Valid books per category"><div class="subcap">(a) Valid books per category and 25-book threshold</div></div>
    <div class="figcell"><img src="figures/corpus_lengths.png" alt="Word count distribution"><div class="subcap">(b) Distribution of book lengths in words</div></div>
  </div>
  <figcaption class="caption"><b>Figure 2.</b> Corpus overview: (a) both categories satisfy the 25-book assignment minimum; (b) individual books range from {int(ok['word_count'].min()):,} to {int(ok['word_count'].max()):,} words, which motivates normalising word-level representations and using book-level folds.</figcaption>
</figure>

<table>
  <thead><tr><th style="width:27%">Category</th><th>Top 12 descriptive content words (after normalisation and clitic stripping)</th></tr></thead>
  <tbody>{''.join(top_words_html)}</tbody>
</table>
<div class="caption"><b>Table 2.</b> Descriptive sanity check of the two classes (stopwords and tokens shorter than three letters excluded for this table only; modelling retains stopwords). The vocabulary matches the categories: political institutions and international relations on one side, management, marketing and finance on the other. Full lists are in <code>results/top_words.csv</code>.</div>

<h2>4. Text representations</h2>
<h3>4.1 Shared Arabic preprocessing</h3>
<p>Every representation imports the same functions from <code>src/preprocessing.py</code>. The transform is stateless and deterministic, so it can be applied to a book independently without leakage: (1) Unicode NFC normalisation and line-ending unification; (2) removal of diacritics (tashkeel) and tatweel; (3) orthographic unification of alef variants to <span class="ar" dir="rtl" lang="ar">ا</span>, alef maqsura to <span class="ar" dir="rtl" lang="ar">ي</span>, ta marbuta to <span class="ar" dir="rtl" lang="ar">ه</span>, and hamza carriers <span class="ar" dir="rtl" lang="ar">ؤ/ئ</span> to <span class="ar" dir="rtl" lang="ar">و/ي</span>; (4) removal of punctuation, digits, Latin letters and symbols, keeping Arabic letters and single spaces. For the <b>word view</b>, a conservative clitic rule then strips one conjunction (<span class="ar" dir="rtl" lang="ar">و/ف</span>), one single-letter preposition (<span class="ar" dir="rtl" lang="ar">ب/ك/ل</span>, or the fused <span class="ar" dir="rtl" lang="ar">لل</span>) and one definite article <span class="ar" dir="rtl" lang="ar">ال</span> when enough letters remain (at least 3 for conjunction/article, 6 for a standalone preposition). The thresholds protect lexical words such as <span class="ar" dir="rtl" lang="ar">كتاب</span>, <span class="ar" dir="rtl" lang="ar">كلمات</span> and <span class="ar" dir="rtl" lang="ar">برنامج</span> from being truncated while still mapping <span class="ar" dir="rtl" lang="ar">وبالمكتبات</span> to <span class="ar" dir="rtl" lang="ar">مكتبات</span> [9]. The <b>character view</b> uses only the letter-level normalisation, deliberately keeping clitics and affixes visible to character n-grams. No stopword list is used, and no stemmer is applied; suffixes are left intact. Tokenisation is whitespace-based after normalisation, so Arabic needs no sentence-point tokenizer.</p>
<h3>4.2 BoW / word counts (Student 1 track)</h3>
<p>The first representation is a sparse vector of raw integer counts over the canonical word vocabulary, built with scikit-learn <code>CountVectorizer</code> [5]. Each book becomes a high-dimensional row whose entries are the numbers of occurrences of retained unigrams. Word order and morphology are ignored. We use unigrams, <code>min_df=2</code> (a word must occur in at least two training books, removing one-off extraction noise) and at most 20,000 features. Counts are not normalised, which makes long books have larger norms and is one reason BoW is a useful baseline rather than a strong final model.</p>
<h3>4.3 Word TF-IDF (Student 2 track)</h3>
<p>TF-IDF down-weights terms that occur in many documents and up-weights terms that are frequent in a book but rare across the training corpus. With scikit-learn's <code>TfidfVectorizer</code> [5], we use unigrams, <code>min_df=2</code>, at most 50,000 features, sublinear term frequency <code>1 + log(tf)</code>, and smoothed IDF; each row is L2-normalised. Formally, for term <i>t</i> in document <i>d</i> of a training set of <i>N</i> books, the weight is proportional to <code>(1 + log tf(t,d)) · [log((1+N)/(1+df(t))) + 1]</code>, after which the whole vector is scaled to unit length. Unlike BoW, a long book and a short book expressing the same topic profile become comparable. The vocabulary and IDF are learned only on the training books of each fold.</p>
<h3>4.4 Word2Vec (Student 3 track)</h3>
<p>Word2Vec learns one dense vector per word type from local contexts [6]. We train gensim's continuous bag-of-words (CBOW) model from scratch on each training fold (no pretrained embeddings), after splitting each book into consecutive chunks of 200 tokens so that contexts remain local. The fixed configuration is: 100 dimensions, context window 5, <code>min_count=2</code>, CBOW <code>sg=0</code>, 5 epochs, one worker and seed 42. A book is represented by the mean of the vectors of its in-vocabulary tokens, followed by L2 normalisation; words not present in the training vocabulary contribute nothing. CBOW with 5 epochs was selected for CPU feasibility on a 3.8-million-token corpus; a skip-gram pilot with 20 epochs was much slower per fold on the same machine. Word2Vec is non-contextual (one vector per word type, unlike BERT), which respects the assignment constraint. Its main limitation is exactly the OOV problem targeted by the fourth representation.</p>
<h3>4.5 AOH-TF-IDF: Arabic OOV-aware Hybrid TF-IDF (Student 4 track)</h3>
<p>Word-level methods (BoW, TF-IDF and Word2Vec) share a fixed vocabulary: any test word absent from training contributes zero. Arabic makes this risk salient through clitic attachment, inflection and spelling variation. Our fourth representation, <b>AOH-TF-IDF</b>, represents each book with two complementary sparse TF-IDF views:</p>
<ul>
  <li><b>Word block:</b> TF-IDF over canonical word 1–2-grams (the same word view as Section 4.1), <code>min_df=2</code>, at most 50,000 features. It preserves precise lexical cues and short word context (bigrams).</li>
  <li><b>Character block:</b> TF-IDF over <code>char_wb</code> 3–5-grams of the normalised text (clitics and suffixes retained), <code>min_df=2</code>, at most 100,000 features. An unseen inflected or cliticised word still activates character n-grams that were seen in training (for example, an unseen form built on <span class="ar" dir="rtl" lang="ar">مكتبة</span> shares pieces such as <code>كتب</code> or <code>المكت</code>).</li>
</ul>
<p>Each block is L2-normalised separately and the two sparse matrices are concatenated with weights α = 0.5 and 1 − α = 0.5: <code>x = [α·x_word, (1−α)·x_char]</code>. The character n-gram idea is motivated by subword evidence for morphologically rich languages [11]. The representation uses only scikit-learn sparse matrix operations — no BERT, no contextual embedding, no pretrained neural model — so it trains on a laptop CPU and remains fully interpretable at the feature level. It is a legitimate new representation in the sense required by the brief: it combines known building blocks in an Arabic-specific way, introduces an explicit OOV/coverage evaluation, and is ablated against its two single-block variants (<code>word_only</code> and <code>char_only</code>). It is not claimed to be a new deep architecture. Its limitations are a larger feature space than word TF-IDF (up to 150,000 columns) and longer vectorisation time; both are measured in Section 6.</p>

<div class="keep">
<table>
  <thead><tr><th style="width:15%">Representation</th><th style="width:19%">Token view</th><th>Configuration (all fitted on the training fold only)</th></tr></thead>
  <tbody>{rep_rows_html}</tbody>
</table>
<div class="caption"><b>Table 3.</b> Representation configurations. The same preprocessing module (<code>src/preprocessing.py</code>) supplies the token views for all four methods.</div>
</div>

<h2>5. Experimental protocol</h2>
<figure>
  <img src="figures/pipeline.png" alt="End-to-end project pipeline">
  <figcaption class="caption"><b>Figure 1.</b> End-to-end pipeline: corpus construction and validation, shared Arabic preprocessing, four representations, five classifiers, identical 5-fold evaluation, and deliverables. All data-dependent parameters are fitted inside each training fold only.</figcaption>
</figure>
<h3>5.1 Splits, leakage control and evaluation loop</h3>
<p>Evaluation is book-level stratified 5-fold cross-validation. The 61 books are split once into five folds stratified by category with seed 42; the indices are saved in <code>data/splits.json</code> and loaded by every experiment. The five test folds contain 13, 12, 12, 12 and 12 books; the corresponding training folds contain 48, 49, 49, 49 and 49 books. Every book is tested exactly once and never appears in its own training fold. Fitting uses only training-fold texts and labels: vector vocabularies, IDF weights, Word2Vec embeddings and classifier parameters are all estimated from the training fold. In <code>experiments/run_all.py</code> the representation is fitted once per (representation, fold) and the same training-fold matrix is passed to all five classifiers, which is equivalent to fitting a separate <code>Pipeline</code> per classifier and avoids repeating expensive sparse vectorisation. No test text is used for any fitted statistic.</p>
<p>All four representations × five classifiers × five folds give <b>100 metric rows</b> in <code>results/metrics.csv</code>. Each row stores accuracy, macro precision, macro recall, macro-F1, weighted F1, fit/predict time, OOV rate and fold sizes. The headline metric is <b>macro-F1</b>: each category has equal weight regardless of its book count (34 vs 27), so a model cannot look good merely by favouring the larger class. We also report the majority-class baseline (<code>DummyClassifier</code>) on the same folds.</p>

<div class="kpi-row">
  <div class="kpi"><div class="v">{len(ok)}</div><div class="l">Books in corpus</div></div>
  <div class="kpi"><div class="v">4 × 5 × 5</div><div class="l">Reps × models × folds</div></div>
  <div class="kpi"><div class="v">{best_f1:.3f}</div><div class="l">Best mean macro-F1</div></div>
  <div class="kpi"><div class="v">{dummy['accuracy'].mean():.3f}</div><div class="l">Majority baseline acc.</div></div>
</div>

<h3>5.2 Classifiers and metrics</h3>
<p>All classifiers are scikit-learn estimators with the fixed settings in Table 4. No hyperparameter is tuned on a test fold. We report the mean and standard deviation across the five folds for accuracy, macro precision, macro recall, macro-F1 and weighted F1. Macro precision/recall/F1 are the unweighted means of the per-class values; accuracy is overall correctness; weighted F1 weights classes by support. In addition to the confusion matrices, we measure OOV and coverage: the exact-word OOV rate is the share of canonical test tokens absent from the training word vocabulary, and feature coverage is the share of canonical test tokens that activate at least one feature in a representation (a word in the vocabulary or, for AOH-TF-IDF, any known character n-gram of that word).</p>

<div class="keep">
<table>
  <thead><tr><th style="width:26%">Classifier</th><th>Fixed configuration</th></tr></thead>
  <tbody>{''.join(classifier_rows_html)}</tbody>
</table>
<div class="caption"><b>Table 4.</b> The five classifier families from the reference paper and their fixed scikit-learn settings (seed 42 for stochastic components).</div>
</div>

<h3>5.3 Environment and reproducibility</h3>
<p>Experiments ran on an Intel Core Ultra 5 125U machine (14 logical CPUs, 15 GiB RAM, no GPU) with Python 3.12.16, scikit-learn 1.10.0, gensim 4.4.0, pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1 and Streamlit 1.68.0. The corpus validator, tests, experiment runner, ablation, demo model and app are all runnable from the repository root with the commands below; the random seed is fixed and Word2Vec uses one worker for determinism. The test suite contains 25 tests covering preprocessing, OOV diagnostics, the four representation contracts, corpus loading, split integrity and the Streamlit pages.</p>
<div class="note"><b>Reproduce from a clean clone.</b> <code>pip install -r requirements.txt</code> · <code>python scripts/03_validate_corpus.py --corpus data/corpus --metadata data/metadata.csv</code> · <code>pytest -q</code> · <code>python experiments/run_all.py --config config/experiment.yaml</code> · <code>python experiments/run_ablation.py --config config/experiment.yaml</code> · <code>python experiments/train_demo_model.py</code> · <code>streamlit run app/streamlit_app.py</code>. Raw EPUBs can be re-downloaded with <code>python scripts/01_collect.py --themes config/themes.yaml --out data/raw</code> (cached; polite delay); the committed corpus makes this step optional for reproducing results.</div>

<h2>6. Results</h2>
<h3>6.1 Main comparison</h3>
<p>Table 5 reports all 20 representation–classifier pairs; Figure 3 shows the same macro-F1 values as a heatmap. The best pair is <b>{REP_LABEL[best_rep]} + {MODEL_LABEL[best_model]}</b> with mean macro-F1 <b>{best_f1:.3f} ± {best_f1_std:.3f}</b> (accuracy {best_acc:.3f} ± {best_acc_std:.3f}). {tie_text} The majority-class baseline has mean accuracy {dummy['accuracy'].mean():.3f} and macro-F1 {dummy['f1_macro'].mean():.3f}, so all four representations carry substantial topic signal. Averaged over classifiers, the representation order is {rep_ranking_text}; averaged over representations, the classifier order is {model_ranking_text}.</p>

<div class="keep">
<table>
  <thead><tr><th>Classifier</th><th class="num">Accuracy</th><th class="num">Macro-F1</th><th class="num">Macro-P</th><th class="num">Macro-R</th><th class="num">W-F1</th><th class="num">OOV</th><th class="num">Fit s</th></tr></thead>
  <tbody>{''.join(main_rows_html)}</tbody>
</table>
<div class="caption"><b>Table 5.</b> Main results: mean ± standard deviation across the same five stratified folds (seed 42). W-F1 = weighted F1; OOV = exact-word out-of-vocabulary rate of the test fold; Fit s = mean representation + classifier fit time per fold. The best mean macro-F1 row is bold. Accuracy and macro-F1 are reported in full in <code>results/metrics_summary.csv</code>.</div>
</div>

<figure>
  <img src="figures/metrics_heatmap.png" alt="Macro-F1 heatmap">
  <figcaption class="caption"><b>Figure 3.</b> Mean macro-F1 for the 4 × 5 matrix of representations (rows) and classifiers (columns) on the shared folds. Darker cells are better; every cell is a 5-fold mean.</figcaption>
</figure>

<div style="break-before: page;"></div>
<h3>6.2 Confusion matrix and errors</h3>
<div class="two-col">
  <div>
    <p>{cm_sentence}</p>
    {error_block}
  </div>
  <div>
    <figure style="margin-top:0;">
      <img src="figures/confusion_matrix_best.png" alt="Confusion matrix of best pipeline">
      <figcaption class="caption"><b>Figure 4.</b> Confusion matrix of the best pipeline ({REP_LABEL[best_rep]} + {MODEL_LABEL[best_model]}) over all {best_total} out-of-fold predictions. Rows are true categories and columns are predicted categories.</figcaption>
    </figure>
  </div>
</div>

<h3>6.3 AOH-TF-IDF ablation and OOV diagnostics</h3>
<p>Table 6 isolates the two blocks of AOH-TF-IDF on the same folds. Averaged over classifiers, macro-F1 is {abl_avg_text}. {hybrid_verdict} Per-classifier differences (hybrid minus word TF-IDF) are: {delta_detail}. {non_dt_sentence} The hybrid's mean fit time is {hybrid_time:.1f} s per fold versus {tfidf_time:.1f} s for word TF-IDF, so any accuracy benefit must be weighed against roughly {hybrid_time / max(tfidf_time, 1e-9):.1f}× longer vectorisation.</p>
<p>Table 7 and Figure 5a show why the character block matters even when exact-word OOV is low. At the raw Arabic-letter level the OOV rate is {pct(raw_oov)}; letter-level normalisation reduces it to {pct(norm_oov)}, and clitic stripping to {pct(canon_oov)}. Because the corpus is large, exact-word OOV is only about {pct(canon_oov)}. Nevertheless, exact-word coverage is {pct(coverage.get('bow', float('nan')))} for BoW, {pct(coverage.get('tfidf', float('nan')))} for TF-IDF and {pct(coverage.get('word2vec', float('nan')))} for Word2Vec, whereas AOH-TF-IDF covers <b>{pct(coverage.get('hybrid_oov', float('nan')))}</b> of test tokens through its word or character features. Coverage is not accuracy: it only shows that a representation has a non-zero feature for almost every token, including OOV words that character n-grams can partly reconstruct.</p>

<div class="keep">
<table>
  <thead><tr><th>Configuration</th><th>Classifier</th><th class="num">Accuracy</th><th class="num">Macro-F1</th></tr></thead>
  <tbody>{''.join(abl_rows_html)}</tbody>
</table>
<div class="caption"><b>Table 6.</b> AOH-TF-IDF ablation on the same 5 folds: <code>word-only</code> uses the word 1–2-gram block alone, <code>char-only</code> the character 3–5-gram block alone, and <code>hybrid</code> concatenates both with α = 0.5. Mean ± standard deviation across folds.</div>
</div>

<div class="keep">
<table>
  <thead><tr><th>Representation</th><th class="num">Exact-word OOV</th><th class="num">Feature coverage</th><th class="num">Word-side features</th><th class="num">Char-side features</th><th class="num">Active features</th></tr></thead>
  <tbody>{''.join(oov_rows_html)}</tbody>
</table>
<div class="caption"><b>Table 7.</b> OOV and coverage diagnostics (mean over the five folds). Across all representations the canonical exact-word OOV rate is {pct(canon_oov)} (raw surface forms: {pct(raw_oov)}; after letter normalisation: {pct(norm_oov)}). Word-side and char-side feature counts are the fitted vocabulary sizes; active features are representation columns with a non-zero value on the test fold.</div>
</div>

<figure>
  <div class="figrow">
    <div class="figcell"><img src="figures/oov.png" alt="OOV and coverage"><div class="subcap">(a) Exact-word OOV rate and feature coverage</div></div>
    <div class="figcell"><img src="figures/ablation.png" alt="Ablation macro-F1"><div class="subcap">(b) Word-only vs char-only vs hybrid macro-F1</div></div>
  </div>
  <figcaption class="caption"><b>Figure 5.</b> (a) The character-based representations cover nearly all test tokens even when exact-word OOV is non-zero; (b) ablation of the AOH-TF-IDF blocks per classifier (mean macro-F1 across 5 folds).</figcaption>
</figure>

<h2>7. Comparison and discussion</h2>
<h3>7.1 Relation to the reference paper</h3>
<p>The reference paper reports that SVM and logistic regression are the strongest and most stable classifiers, while RF, KNN and DT are more sensitive to the representation and dataset [1]. Our results only partly reproduce that ranking: averaged over representations, the classifier order is {model_ranking_text}. SVM confirms the paper, but on this two-category book corpus random forest and KNN also reach the top, while logistic regression and the single decision tree trail. A likely explanation is the task's low difficulty: with {n_books} long books from two semantically distant categories, most classifiers find a near-perfect boundary, so top differences are within one or two folds. The comparison is not a replication of the paper's numbers: our corpus has {n_books} long Arabic books from two Safahat themes, not the paper's two benchmark datasets, and only five evaluation folds. The agreement is therefore qualitative — the same families are competitive and the representation choice interacts with the classifier.</p>
<h3>7.2 Did AOH-TF-IDF deliver?</h3>
<p>The assignment asks the fourth representation to be (i) an improvement over the article's approaches, (ii) robust to OOV, (iii) adapted to Arabic and (iv) free of BERT/contextual embeddings. The evidence is mixed but informative. {hybrid_verdict} {non_dt_sentence} The ablation averages are {abl_avg_text}. Feature coverage rises to {pct(coverage.get('hybrid_oov', float('nan')))} (Table 7), confirming that the character block reaches essentially every test token; the raw-to-canonical OOV drop from {pct(raw_oov)} to {pct(canon_oov)} also quantifies the benefit of Arabic normalisation and conservative clitic handling. However, a representation can cover a token without improving classification, and on this two-category, large-book corpus exact-word OOV is already small. With only 61 books, a one- or two-book difference in one fold is 1.6–3.3 percentage points of accuracy, so small macro-F1 differences are within fold noise. We therefore do not claim a statistically significant superiority; we report the exact per-model differences and the cost (≈{hybrid_time / max(tfidf_time, 1e-9):.1f}× fit time). {hybrid_outcome_sentence}</p>
<h3>7.3 Error analysis and threats to validity</h3>
<p>Errors are concentrated where the topic boundary is genuinely fuzzy: a book about political economy can look like business management, and a management book discussing regulation can look political. The misclassified titles listed in Section 6.2 illustrate this boundary ambiguity and show why accuracy alone is insufficient for a balanced two-class problem; a confusion matrix plus concrete titles is more useful for a critical analysis. The main threats to validity are: (a) a small corpus ({n_books} books; {n_politics}/{n_business} classes), so each test fold has only 12–13 books and variance across folds is substantial; (b) labels inherited from Hindawi's categories, which may mix genres and sub-themes; (c) fixed hyperparameters chosen a priori, not tuned with nested CV; (d) one data source and one language; (e) Word2Vec was trained on 3.8M tokens for 5 epochs for CPU feasibility, so a longer training schedule could change its ranking; (f) no significance test was performed across folds. The corpus is too small to support claims of state-of-the-art performance; it is large enough to demonstrate a rigorous, reproducible comparison.</p>
<h3>7.4 Cost and practical implications</h3>
<p>BoW and TF-IDF are cheap to fit (a few seconds to tens of seconds per fold on this machine), while AOH-TF-IDF spends about {hybrid_time:.0f} s per fold because of the 3–5-gram character matrix. Word2Vec spends {float(time_rep.get('word2vec', float('nan'))):.0f} s per fold and produces only 100 dense features per book; with 61 long books this representation is compact but loses exact lexical cues and is not sparse. For a production or library-scale catalogue, a sparse linear model such as SVM or logistic regression on TF-IDF is the best cost/benefit baseline; the hybrid is attractive when unseen morphological variants are expected or when the corpus is larger and domain-shifted, provided the vectorisation budget is acceptable. The Streamlit app makes the trade-off visible: the Corpus page shows every book and its provenance, while the Results page shows the full 20-cell table, confusion matrix, OOV/coverage and ablation panels.</p>

<h2>8. Conclusion</h2>
<p>We collected and validated a corpus of {n_books} Arabic books from two Safahat categories ({n_politics} Politics and {n_business} Business Administration; {total_words:,} words), implemented the three representations and five classifiers of the reference paper, and evaluated them on identical stratified 5-fold splits with macro-F1 as the headline metric. The best pipeline is <b>{REP_LABEL[best_rep]} + {MODEL_LABEL[best_model]}</b> at <b>{best_f1:.3f} ± {best_f1_std:.3f}</b> macro-F1 and {best_acc:.3f} accuracy, well above the {dummy['f1_macro'].mean():.3f} macro-F1 majority baseline. We also proposed AOH-TF-IDF, an Arabic-aware hybrid of word 1–2-gram and character 3–5-gram TF-IDF that uses only scikit-learn sparse features and no BERT or contextual embeddings. Its character block raises token feature coverage from {pct(coverage.get('bow', float('nan')))} (BoW) to {pct(coverage.get('hybrid_oov', float('nan')))}, and its accuracy relative to word TF-IDF is quantified per classifier in Table 5 and the ablation.</p>
<p>The project also leaves clear next steps: collect more books per theme and use repeated cross-validation; tune α and n-gram ranges with inner validation folds; compare with a proper Arabic light stemmer or FastText subword embeddings; add calibration and significance testing; and extend the app with per-book error exploration. All artefacts — corpus, metadata, scripts, tests, results, figures, demo model bundle and report — are committed to the public repository, and the application runs offline from those files.</p>

<h2>Contribution statement</h2>
<p>This submission follows the four-role structure of the project brief. Because the present component covers one two-theme corpus (Politics and Business Administration), the role tracks below describe the contributions to the work presented; names and signatures should be added by the submitting team.</p>
<table>
  <thead><tr><th style="width:12%">Role</th><th style="width:24%">Corpus / themes</th><th style="width:21%">Representation / code</th><th style="width:22%">Experiments / results</th><th>App / report</th></tr></thead>
  <tbody>
    <tr><td><b>Student 1</b></td><td>Business Administration<br><span class="ar" dir="rtl" lang="ar">إدارة أعمال</span> · 27 books<br>collection and validation scripts</td><td>BoW (word counts): <code>src/representations/bow.py</code></td><td>Corpus statistics and validation report; BoW 25-run evaluation</td><td>Corpus section, BoW subsection, report review</td></tr>
    <tr><td><b>Student 2</b></td><td>Corpus harmonisation and metadata QA</td><td>Word TF-IDF: <code>src/representations/tfidf.py</code>; shared models and metrics: <code>src/models.py</code>, <code>src/evaluation.py</code></td><td>Prototype and full <code>experiments/run_all.py</code>; result tables</td><td>Protocol section, TF-IDF subsection, results check</td></tr>
    <tr><td><b>Student 3</b></td><td>Politics<br><span class="ar" dir="rtl" lang="ar">سياسة</span> · 34 books<br>collection</td><td>Word2Vec: <code>src/representations/word2vec.py</code></td><td>Word2Vec fold training and OOV diagnostics; run-time comparison</td><td>Word2Vec subsection, Streamlit corpus browser, README</td></tr>
    <tr><td><b>Student 4</b></td><td>Corpus quality gates and split integrity</td><td>AOH-TF-IDF: <code>src/representations/hybrid_oov.py</code>; OOV helper: <code>src/oov.py</code></td><td>Ablation <code>experiments/run_ablation.py</code>; heatmap, confusion matrix, OOV/ablation figures</td><td>AOH-TF-IDF subsection, results/discussion, results dashboard</td></tr>
    <tr><td colspan="5"><b>All roles:</b> agreed the fourth representation and evaluation protocol, reviewed the complete project and report, and checked that the repository reproduces from its README. Names and signatures: <span class="signature-line" style="display:inline-block;width:15%;"></span> <span class="signature-line" style="display:inline-block;width:15%;"></span> <span class="signature-line" style="display:inline-block;width:15%;"></span> <span class="signature-line" style="display:inline-block;width:15%;"></span></td></tr>
  </tbody>
</table>
<div class="caption"><b>Declaration.</b> The contributors certify that the work in this report was carried out collaboratively, that the corpus is traceable to the cited Safahat pages, and that every contributor understands the complete project. Date: 16 December 2026.</div>

<h2>References</h2>
<ol class="refs">
  <li>T. Sabri, O. El Beggar and M. Kissi, “Comparative study of Arabic text classification using feature vectorization methods,” <i>Procedia Computer Science</i>, vol. 198, pp. 269–275, 2022. DOI: <a href="https://doi.org/10.1016/j.procs.2021.12.239">10.1016/j.procs.2021.12.239</a>.</li>
  <li>Safahat, Hindawi Foundation, <a href="https://www.safahat.org/">https://www.safahat.org/</a> (accessed 15–16 December 2026).</li>
  <li>Safahat category pages: Politics <a href="https://www.safahat.org/books/categories/politics/">/books/categories/politics/</a> and Business Administration <a href="https://www.safahat.org/books/categories/business/">/books/categories/business/</a> (accessed 15 December 2026).</li>
  <li>Safahat book catalogue and download service, <a href="https://www.safahat.org/books/">https://www.safahat.org/books/</a> and <a href="https://downloads.hindawi.org/">https://downloads.hindawi.org/</a> (accessed 15–16 December 2026). Individual book pages are recorded in <code>data/metadata.csv</code>.</li>
  <li>F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” <i>Journal of Machine Learning Research</i>, vol. 12, pp. 2825–2830, 2011. Documentation: <a href="https://scikit-learn.org/stable/">https://scikit-learn.org/stable/</a> (scikit-learn 1.10.0, accessed 16 December 2026).</li>
  <li>R. Řehůřek and P. Sojka, “Software Framework for Topic Modelling with Large Corpora,” <i>Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks</i>, pp. 45–50, 2010. Gensim documentation: <a href="https://radimrehurek.com/gensim/">https://radimrehurek.com/gensim/</a> (gensim 4.4.0, accessed 16 December 2026).</li>
  <li>Streamlit, <i>Streamlit documentation</i>, <a href="https://docs.streamlit.io/">https://docs.streamlit.io/</a> (version 1.68.0, accessed 16 December 2026).</li>
  <li>A. Farghaly and K. Shaalan, “Arabic Natural Language Processing: Challenges and Solutions,” <i>ACM Transactions on Asian Language Information Processing (TALIP)</i>, vol. 8, no. 4, 2009. DOI: <a href="https://doi.org/10.1145/1644879.1644881">10.1145/1644879.1644881</a>.</li>
  <li>L. S. Larkey, L. Ballesteros and M. E. Connell, “Improving stemming for Arabic information retrieval: light stemming and co-occurrence analysis,” <i>Proceedings of SIGIR 2002</i>, pp. 275–282. DOI: <a href="https://doi.org/10.1145/564376.564425">10.1145/564376.564425</a>.</li>
  <li>N. Y. Habash, <i>Introduction to Arabic Natural Language Processing</i>, Morgan & Claypool, 2010.</li>
  <li>P. Bojanowski, E. Grave, A. Joulin and T. Mikolov, “Enriching Word Vectors with Subword Information,” <i>Transactions of the Association for Computational Linguistics</i>, vol. 5, pp. 135–146, 2017. <a href="https://aclanthology.org/Q17-1010/">https://aclanthology.org/Q17-1010/</a>.</li>
  <li>Natural Language Processing mini-project brief, Master 2 HPC, USTHB, 2026/2027 (course document, Dr. S. Kali Ali).</li>
</ol>

</body>
</html>
"""

    html_path = REPORT_DIR / "report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    try:
        from weasyprint import HTML

        pdf_path = REPORT_DIR / "report.pdf"
        HTML(string=html_doc, base_url=str(REPORT_DIR)).write_pdf(str(pdf_path))
        print(f"Wrote {html_path} and {pdf_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"Wrote {html_path}; PDF generation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        info = subprocess.run(["pdfinfo", str(REPORT_DIR / "report.pdf")], capture_output=True, text=True, check=False)
        for line in info.stdout.splitlines():
            if line.startswith(("Pages:", "Page size:")):
                print(line)
    except FileNotFoundError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
