# Arabic Book Topic Classification

**Safahat corpus · 4 text representations · 5 classifiers · shared 5-fold cross-validation · Streamlit application**

This repository is the complete, reproducible deliverable for the NLP mini-project
(*Arabic thematic book classification*) on two Safahat / Hindawi Foundation categories:
**Politics** (<span dir="rtl" lang="ar">سياسة</span>) and **Business Administration**
(<span dir="rtl" lang="ar">إدارة أعمال</span>). It implements the three representation
families and five classifiers from Sabri et al. (2022), proposes a fourth Arabic
OOV-aware representation (**AOH-TF-IDF**), evaluates all methods on identical folds,
and serves the corpus and results through a web application.

The full English report is **[`report/report.pdf`](report/report.pdf)** (within the 20-page limit).
Repository: **<https://github.com/SeM2x/arabic-book-topic-classification>**

## Key results

- **Corpus:** 61 validated Arabic books — 34 Politics and 27 Business Administration —
  with **3,808,024 words**, **22,904,985 characters**, zero duplicate hashes and zero extraction failures.
- **Protocol:** 4 representations × 5 classifiers × 5 stratified book-level folds, seed 42, identical folds for every cell
  (100 metric rows; 1,220 out-of-fold predictions).
- **Best pair:** **TF-IDF (word) + KNN (cosine)** at
  **macro-F1 1.000 ± 0.000** and accuracy **1.000 ± 0.000**.
  10 of the 20 pairs reach the maximum mean macro-F1 of 1.000; the designated best pipeline (**TF-IDF (word) + KNN (cosine)**) has the highest mean accuracy and the lowest mean fit time among them (22.4 s per fold).
- **Majority baseline:** accuracy 0.558, macro-F1 0.358.
- **OOV diagnostics:** exact-word OOV is 2.3% after canonical normalisation
  (raw surface forms 5.5%; letter-normalised 3.7%). AOH-TF-IDF's character
  n-grams raise feature coverage to **100.0%** versus 91.2%
  for BoW and 96.0% for word TF-IDF.
- **Ablation (mean macro-F1 over classifiers):** `word_only` 0.980, `char_only` 0.980, `hybrid` 0.970.

### Mean macro-F1 matrix (5-fold mean)

| Representation | SVM | DT | RF | KNN | LR |
|---|---:|---:|---:|---:|---:|
| BoW (word counts) | 1.000 | 0.900 | 1.000 | 0.983 | 1.000 |
| TF-IDF (word) | 1.000 | 0.933 | 0.983 | **1.000** | 0.983 |
| Word2Vec (mean) | 0.985 | 0.948 | 1.000 | 1.000 | 0.918 |
| AOH-TF-IDF (hybrid) | 1.000 | 0.866 | 1.000 | 1.000 | 0.983 |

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
│   └── corpus/{politics,business}/<book_id>.txt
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
source .venv/bin/activate            # Windows: .venv\Scripts\activate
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

The corpus has 61 books from one source and two categories; each test fold has 12–13
books, so variance is non-trivial and no significance test is claimed. Labels are inherited
from Hindawi category tags; hyperparameters are fixed a priori. Word2Vec uses CBOW with 5
epochs for CPU feasibility. The results demonstrate a rigorous internal comparison, not
state-of-the-art Arabic text classification.
