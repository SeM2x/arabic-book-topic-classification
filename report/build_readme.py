#!/usr/bin/env python3
"""Generate README.md from the committed corpus/results (single source of truth)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
MODEL_SHORT = {
    "svm": "SVM",
    "decision_tree": "DT",
    "random_forest": "RF",
    "knn": "KNN",
    "logistic_regression": "LR",
}
MODEL_LABEL = {
    "svm": "SVM (LinearSVC)",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN (cosine)",
    "logistic_regression": "Logistic Regression",
}


def main() -> int:
    summary = pd.read_csv(RESULTS / "metrics_summary.csv")
    stats = pd.read_csv(RESULTS / "corpus_stats.csv")
    oov = pd.read_csv(RESULTS / "oov_summary.csv")
    ablation = pd.read_csv(RESULTS / "ablation_summary.csv")
    dummy = pd.read_csv(RESULTS / "dummy_baseline.csv")
    best = json.loads((RESULTS / "best_pipeline.json").read_text(encoding="utf-8"))

    n_books = int(stats["books_ok"].sum())
    total_words = int(stats["total_words"].sum())
    total_chars = int(stats["total_chars"].sum())
    n_politics = int(stats.loc[stats["label"] == "politics", "books_ok"].iloc[0])
    n_business = int(stats.loc[stats["label"] == "business", "books_ok"].iloc[0])
    mean_ratio = float(stats["mean_arabic_ratio"].mean())
    best_rep = best["representation"]
    best_model = best["model"]
    best_f1 = float(best["f1_macro_mean"])
    best_f1_std = float(best["f1_macro_std"])
    best_acc = float(best["accuracy_mean"])
    best_acc_std = float(best["accuracy_std"])

    pivot = summary.pivot(index="representation", columns="model", values="f1_macro_mean").reindex(index=REP_ORDER, columns=MODEL_ORDER)
    header = "| Representation | " + " | ".join(MODEL_SHORT[m] for m in MODEL_ORDER) + " |"
    divider = "|---|" + "|".join(["---:"] * len(MODEL_ORDER)) + "|"
    rows = []
    for rep in REP_ORDER:
        cells = []
        for model in MODEL_ORDER:
            value = pivot.loc[rep, model]
            value_str = f"{value:.3f}"
            if rep == best_rep and model == best_model:
                value_str = f"**{value_str}**"
            cells.append(value_str)
        rows.append(f"| {REP_LABEL[rep]} | " + " | ".join(cells) + " |")
    matrix_table = "\n".join([header, divider] + rows)

    coverage = oov.groupby("representation")["coverage_rate"].mean()
    unique_oov = oov.drop_duplicates("fold")
    canon_oov = float(unique_oov["oov_rate"].mean())
    raw_oov = float(unique_oov["raw_oov_rate"].mean())
    norm_oov = float(unique_oov["normalised_oov_rate"].mean())

    abl_avg = ablation.groupby("config")["f1_macro_mean"].mean()
    abl_text = ", ".join(f"`{name}` {abl_avg[name]:.3f}" for name in ["word_only", "char_only", "hybrid"] if name in abl_avg)

    rep_avg = summary.groupby("representation")["f1_macro_mean"].mean()
    model_avg = summary.groupby("model")["f1_macro_mean"].mean()
    top_f1 = float(summary["f1_macro_mean"].max())
    n_tied_top = int(np.isclose(summary["f1_macro_mean"], top_f1).sum())
    best_row = summary[(summary["representation"] == best_rep) & (summary["model"] == best_model)].iloc[0]
    tie_summary = (
        f"{n_tied_top} of the 20 pairs reach the maximum mean macro-F1 of {top_f1:.3f}; "
        f"the designated best pipeline (**{REP_LABEL[best_rep]} + {MODEL_LABEL[best_model]}**) "
        f"has the highest mean accuracy and the lowest mean fit time among them "
        f"({best_row['fit_seconds_mean']:.1f} s per fold)."
    )

    readme = f"""# Arabic Book Topic Classification

**Safahat corpus · 4 text representations · 5 classifiers · shared 5-fold cross-validation · Streamlit application**

This repository is the complete, reproducible deliverable for the NLP mini-project
(*Arabic thematic book classification*) on two Safahat / Hindawi Foundation categories:
**Politics** (<span dir="rtl" lang="ar">سياسة</span>) and **Business Administration**
(<span dir="rtl" lang="ar">إدارة أعمال</span>). It implements the three representation
families and five classifiers from Sabri et al. (2022), proposes a fourth Arabic
OOV-aware representation (**AOH-TF-IDF**), evaluates all methods on identical folds,
and serves the corpus and results through a web application.

The full English report is **[`report/report.pdf`](report/report.pdf)** (within the 20-page limit).
Repository: **<{REPO_URL}>**

## Key results

- **Corpus:** {n_books} validated Arabic books — {n_politics} Politics and {n_business} Business Administration —
  with **{total_words:,} words**, **{total_chars:,} characters**, zero duplicate hashes and zero extraction failures.
- **Protocol:** 4 representations × 5 classifiers × 5 stratified book-level folds, seed 42, identical folds for every cell
  (100 metric rows; 1,220 out-of-fold predictions).
- **Best pair:** **{REP_LABEL[best_rep]} + {MODEL_LABEL[best_model]}** at
  **macro-F1 {best_f1:.3f} ± {best_f1_std:.3f}** and accuracy **{best_acc:.3f} ± {best_acc_std:.3f}**.
  {tie_summary}
- **Majority baseline:** accuracy {dummy['accuracy'].mean():.3f}, macro-F1 {dummy['f1_macro'].mean():.3f}.
- **OOV diagnostics:** exact-word OOV is {100 * canon_oov:.1f}% after canonical normalisation
  (raw surface forms {100 * raw_oov:.1f}%; letter-normalised {100 * norm_oov:.1f}%). AOH-TF-IDF's character
  n-grams raise feature coverage to **{100 * coverage['hybrid_oov']:.1f}%** versus {100 * coverage['bow']:.1f}%
  for BoW and {100 * coverage['tfidf']:.1f}% for word TF-IDF.
- **Ablation (mean macro-F1 over classifiers):** {abl_text}.

### Mean macro-F1 matrix (5-fold mean)

{matrix_table}

## Corpus

Books were collected from the public category pages
[Politics](https://www.safahat.org/books/categories/politics/) and
[Business Administration](https://www.safahat.org/books/categories/business/) on Safahat
(<https://www.safahat.org/>). Each row in [`data/metadata.csv`](data/metadata.csv) records the
Safahat source URL, download URL, collection date, category, counts, SHA-256 hash and extraction
status. Raw EPUBs are cached under `data/raw/` (gitignored, reproducible); the cleaned UTF-8 text
is committed under [`data/corpus/`](data/corpus/):

```
data/corpus/
├── politics/   34 cleaned Arabic books  (سياسة)
└── business/   27 cleaned Arabic books  (إدارة أعمال)
```

- **Source and ethics:** Safahat / Hindawi Foundation, used only for this university exercise;
  every book stays traceable to its source page. No access control was bypassed; requests use a
  polite delay and cache pages/EPUBs. All third-party works remain the property of their authors
  and publisher.
- **Quality gates** (`scripts/03_validate_corpus.py`): at least 25 valid books per category,
  every book ≥ 2,000 characters and Arabic-letter ratio ≥ 0.50, no duplicate book IDs or text
  hashes, metadata/file/folder consistency, stored counts/hashes recomputed from disk.
- **Cleaning:** EPUB spine extraction skips cover/title/copyright/navigation pages; text keeps
  natural diacritics and orthography. All Arabic NLP normalisation lives in one shared module,
  [`src/preprocessing.py`](src/preprocessing.py), so it can be audited and reused by all models.

## Repository structure

```
.
├── README.md
├── requirements.txt · Makefile · pyproject.toml
├── config/
│   ├── themes.yaml             # selected categories and owners
│   └── experiment.yaml         # seed, folds, representation/model settings
├── data/
│   ├── metadata.csv            # 61 rows, all extraction_status=ok
│   ├── corpus_overview.csv     # compact table used by the app
│   ├── splits.json             # shared 5-fold stratified splits (seed 42)
│   └── corpus/{{politics,business}}/<book_id>.txt
├── src/
│   ├── preprocessing.py        # shared Arabic normalisation + conservative clitics
│   ├── data.py · models.py · evaluation.py · oov.py · plots.py
│   └── representations/
│       ├── bow.py              # Student 1: CountVectorizer
│       ├── tfidf.py            # Student 2: TfidfVectorizer
│       ├── word2vec.py         # Student 3: Gensim Word2Vec mean vector
│       └── hybrid_oov.py       # Student 4: AOH-TF-IDF (word + character TF-IDF)
├── scripts/
│   ├── 01_collect.py           # resumable Safahat listing/book/EPUB collector
│   ├── 02_extract_text.py      # direct EPUB ZIP spine extraction + cleaning
│   ├── 03_validate_corpus.py   # hard validation gates
│   ├── 04_make_splits.py       # shared stratified folds
│   └── 05_eda.py               # corpus stats + EDA figures
├── experiments/
│   ├── run_all.py              # 4 × 5 × 5 experiment, checkpointed per fold
│   ├── run_ablation.py         # word_only / char_only / hybrid ablation
│   └── train_demo_model.py     # refit best pipeline on all books for the app
├── app/
│   ├── streamlit_app.py        # Corpus browser · Results dashboard · Try a text
│   └── model.joblib            # demo bundle (qualitative interaction only)
├── results/                    # metrics, predictions, OOV, ablation, figures
├── report/
│   ├── report.pdf · report.html
│   ├── build_report.py         # builds the PDF from data/results
│   └── figures/
├── tests/                      # 25 tests (preprocessing, representations, OOV, app, splits)
└── submission/                 # email draft + final checklist
```

## Installation

```bash
# Python 3.12 is recommended
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No GPU, pretrained embeddings or network access is needed to reproduce the models, the report
or the app from the committed corpus.

## Reproducing the project

All commands run from the repository root:

```bash
# 1. Validate the committed corpus (exit code 0 = PASS)
python scripts/03_validate_corpus.py --corpus data/corpus --metadata data/metadata.csv

# 2. Re-create the shared folds and EDA assets (deterministic)
python scripts/04_make_splits.py
python scripts/05_eda.py

# 3. Run the 100-row experiment (checkpoints per representation × fold in results/cache/)
python experiments/run_all.py --config config/experiment.yaml

# 4. Run the AOH-TF-IDF ablation (reuses saved hybrid units; word_only/char_only cached too)
python experiments/run_ablation.py --config config/experiment.yaml

# 5. Refit the best pipeline on all 61 books for the interactive demo page
python experiments/train_demo_model.py

# 6. Rebuild the English PDF report from data/results
python report/build_report.py

# 7. Run the tests
pytest -q
```

`python scripts/01_collect.py --themes config/themes.yaml --out data/raw` re-collects the
corpus from Safahat if needed (polite delay, caching, no challenge bypass). Optional:
`python scripts/02_extract_text.py --raw data/raw --out data/corpus --metadata data/metadata.csv`.

The experiment runner is robust to interruption: a finished `representation × fold` unit is
saved under `results/cache/`, and re-running the same command skips completed units. For a
quick smoke test use `python experiments/run_all.py --representations bow --models svm --folds 0`.

## Streamlit application

```bash
streamlit run app/streamlit_app.py
# open http://localhost:8501
```

Pages (also directly addressable via `?page=corpus`, `?page=results`, `?page=try`):

1. **Corpus browser** — corpus KPIs, category counts with the 25-book threshold, category
   filter, title/author/ID search, sortable table with Safahat links, and an RTL Arabic
   excerpt preview of any selected book.
2. **Results dashboard** — best-pair KPIs, sorted 20-pair metrics table, macro-F1 heatmap,
   selectable confusion matrix, OOV/coverage table and AOH-TF-IDF ablation panel.
3. **Try a text** — qualitative demo classifier refit on the full corpus; shows the predicted
   category and decision scores/probabilities. Reported scores always come from cross-validation,
   never from this training-set refit.

![Results dashboard screenshot](submission/screenshots/02_results_dashboard.png)

The app reads only committed CSV/JSON/PNG artefacts and `app/model.joblib`; it needs no network.

## Method in brief

- **Shared preprocessing:** Unicode NFC; remove diacritics/tatweel; unify alef/ya/ta-marbuta
  variants; remove punctuation/digits/Latin; conservative clitic stripping for the word view
  (conjunction, single-letter preposition with a guard, definite article) while the character
  view keeps clitics and affixes. No stopword removal, no stemmer, no leakage.
- **Representations:** BoW (`CountVectorizer`, unigrams, `min_df=2`, max 20k features); word
  TF-IDF (unigrams, `min_df=2`, max 50k, sublinear TF, L2); Word2Vec (CBOW, 100-d, window 5,
  `min_count=2`, 5 epochs, mean-pooled + L2, trained fold-wise from scratch); AOH-TF-IDF
  (word 1–2-grams TF-IDF ⊕ character `char_wb` 3–5-grams TF-IDF, each L2-normalised,
  weighted α=0.5 / 0.5, sparse concatenation). **No BERT and no contextual embeddings.**
- **Classifiers:** LinearSVC, DecisionTreeClassifier, RandomForestClassifier (300 trees),
  KNeighborsClassifier (k=5, cosine), LogisticRegression — fixed settings, seed 42.
- **Evaluation:** book-level stratified 5-fold CV, shared splits, macro-F1 headline metric,
  accuracy/macro-P/macro-R/weighted-F1/time, OOV and feature coverage, confusion matrices.
  Every vectorizer, IDF, embedding and classifier is fitted on training-fold data only.

## Corpus, results and report links

- [`data/metadata.csv`](data/metadata.csv) · [`data/splits.json`](data/splits.json)
- [`results/metrics.csv`](results/metrics.csv) · [`results/metrics_summary.csv`](results/metrics_summary.csv)
- [`results/oov_summary.csv`](results/oov_summary.csv) · [`results/ablation_summary.csv`](results/ablation_summary.csv)
- [`results/README.md`](results/README.md) · [`report/report.pdf`](report/report.pdf)
- [`submission/email_draft.md`](submission/email_draft.md) · [`submission/final_checklist.md`](submission/final_checklist.md) · [`submission/VERIFICATION.md`](submission/VERIFICATION.md)
- [`submission/screenshots/`](submission/screenshots/) — Corpus browser, Results dashboard and Try-a-text app screenshots

## Team roles and contributions

The project brief uses four role tracks. This component covers the two-theme corpus (Politics
and Business Administration) and implements all technical parts along those tracks:

| Role | Corpus | Representation / code | Experiments / app / report |
|---|---|---|---|
| Student 1 | Business Administration (27 books) + collector/extractor/validator | BoW (`bow.py`) | Corpus stats, validation, corpus section |
| Student 2 | Metadata harmonisation + split integrity | Word TF-IDF (`tfidf.py`), shared models/metrics (`models.py`, `evaluation.py`) | `run_all.py`, protocol and result tables |
| Student 3 | Politics (34 books) + collection | Word2Vec (`word2vec.py`) | Word2Vec and OOV timing, corpus browser app, README |
| Student 4 | Quality gates and EDA | AOH-TF-IDF (`hybrid_oov.py`), OOV diagnostics (`oov.py`) | Ablation, OOV/coverage and figures, report/dashboard |

All roles agreed the fourth representation, reviewed the protocol and checked the final
repository and report.

## Limitations

The corpus has {n_books} books from one source and two categories; each test fold has 12–13
books, so variance is non-trivial and no significance test is claimed. Labels are inherited
from Hindawi category tags; hyperparameters are fixed a priori. Word2Vec uses CBOW with 5
epochs for CPU feasibility. The results demonstrate a rigorous internal comparison, not
state-of-the-art Arabic text classification.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote README.md ({len(readme):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
