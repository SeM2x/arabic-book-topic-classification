# Arabic Book Topic Classification

**Safahat corpus · 4 text representations · 5 classifiers · shared 5-fold cross-validation · Streamlit application**

This repository is the complete, reproducible deliverable for the NLP mini-project
(*Arabic thematic book classification*) on 8 Safahat / Hindawi Foundation categories:
**Politics** (<span dir="rtl" lang="ar">سياسة</span>), **Business Administration** (<span dir="rtl" lang="ar">إدارة أعمال</span>), **Psychology** (<span dir="rtl" lang="ar">علم نفس</span>), **Detective Fiction** (<span dir="rtl" lang="ar">أدب بوليسي</span>), **History** (<span dir="rtl" lang="ar">تاريخ</span>), **Social Sciences** (<span dir="rtl" lang="ar">علوم اجتماعية</span>), **Science** (<span dir="rtl" lang="ar">علوم</span>), **Economics** (<span dir="rtl" lang="ar">اقتصاد</span>). It implements the three representation families and five classifiers from
Sabri et al. (2022), proposes a fourth Arabic OOV-aware representation (**AOH-TF-IDF**),
evaluates all methods on identical folds, and serves the corpus and results through a web
application.

Repository: **<https://github.com/SeM2x/arabic-book-topic-classification>**

## Key results

- **Corpus:** 236 validated Arabic books across 8 categories — Politics (30), Business Administration (27), Psychology (30), Detective Fiction (30), History (33), Social Sciences (30), Science (29), Economics (27) —
  with **15,066,175 words**, **90,443,183 characters**, zero duplicate hashes and zero extraction failures.
- **Protocol:** 4 representations × 5 classifiers × 5 stratified book-level folds, seed 42, identical folds for every cell
  (100 metric rows; 4,720 out-of-fold predictions).
- **Best pair:** **TF-IDF (word) + Logistic Regression** at
  **macro-F1 0.798 ± 0.040** and accuracy **0.805 ± 0.039**.
  1 of the 20 pairs reach the maximum mean macro-F1 of 0.798; the designated best pipeline (**TF-IDF (word) + Logistic Regression**) has the highest mean accuracy and the lowest mean fit time among them (30.2 s per fold).
- **Majority baseline:** accuracy 0.140, macro-F1 0.031.
- **OOV diagnostics:** exact-word OOV is 1.4% after canonical normalisation
  (raw surface forms 3.6%; letter-normalised 2.1%). AOH-TF-IDF's character
  n-grams raise feature coverage to **100.0%** versus 89.9%
  for BoW and 95.4% for word TF-IDF.
- **Ablation (mean macro-F1 over classifiers):** `word_only` 0.714, `char_only` 0.705, `hybrid` 0.705.

### Mean macro-F1 matrix (5-fold mean)

| Representation | SVM | DT | RF | KNN | LR |
|---|---:|---:|---:|---:|---:|
| BoW (word counts) | 0.703 | 0.438 | 0.753 | 0.647 | 0.724 |
| TF-IDF (word) | 0.788 | 0.517 | 0.738 | 0.752 | **0.798** |
| Word2Vec (mean) | 0.734 | 0.550 | 0.719 | 0.677 | 0.687 |
| AOH-TF-IDF (hybrid) | 0.790 | 0.465 | 0.764 | 0.740 | 0.767 |

## Corpus

Books were collected from the public category pages on Safahat (<https://www.safahat.org/>):
[Politics](https://www.safahat.org/books/categories/politics/), [Business Administration](https://www.safahat.org/books/categories/business/), [Psychology](https://www.safahat.org/books/categories/psychology/), [Detective Fiction](https://www.safahat.org/books/categories/detective.fiction/), [History](https://www.safahat.org/books/categories/history/), [Social Sciences](https://www.safahat.org/books/categories/social.sciences/), [Science](https://www.safahat.org/books/categories/science/), [Economics](https://www.safahat.org/books/categories/economics/). Each row in [`data/metadata.csv`](data/metadata.csv) records the Safahat source
URL, download URL, collection date, category, counts, SHA-256 hash and extraction status. Raw
EPUBs are cached under `data/raw/` (gitignored, reproducible); the cleaned UTF-8 text is committed
under [`data/corpus/`](data/corpus/):

```
data/corpus/
├── politics/   30 cleaned Arabic books  (سياسة)
├── business/   27 cleaned Arabic books  (إدارة أعمال)
├── psychology/   30 cleaned Arabic books  (علم نفس)
├── detective.fiction/   30 cleaned Arabic books  (أدب بوليسي)
├── history/   33 cleaned Arabic books  (تاريخ)
├── social_sciences/   30 cleaned Arabic books  (علوم اجتماعية)
├── science/   29 cleaned Arabic books  (علوم)
└── economics/   27 cleaned Arabic books  (اقتصاد)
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
├── requirements.txt · Makefile
├── config/
│   ├── themes.yaml             # 8 categories, Arabic labels, owners and source URLs
│   └── experiment.yaml         # seed, folds, representation/model settings
├── data/
│   ├── metadata.csv            # 236 rows, all extraction_status=ok
│   ├── corpus_overview.csv     # compact table used by the app
│   ├── splits.json             # shared 5-fold stratified splits (seed 42)
│   └── corpus/{<category>}/<book_id>.txt
├── src/
│   ├── preprocessing.py        # shared Arabic normalisation + conservative clitics
│   ├── data.py · models.py · evaluation.py · oov.py · plots.py
│   └── representations/
│       ├── bow.py              # Student 1: from-scratch CSR word counter (ported)
│       ├── tfidf.py            # Student 2: book-level DF TF-IDF (adapted)
│       ├── word2vec.py         # Student 3: Word2Vec vectorizer + pooling (adapted)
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
```

## Installation

```bash
# Python 3.12 is recommended
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No GPU, pretrained embeddings or network access is needed to reproduce the models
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

# 5. Refit the best pipeline on all 236 books for the interactive demo page
python experiments/train_demo_model.py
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
   filter for all 8 categories, title/author/ID search, sortable table with Safahat
   links, and an RTL Arabic excerpt preview of any selected book.
2. **Results dashboard** — best-pair KPIs, sorted 20-pair metrics table, macro-F1
   heatmap, selectable confusion matrix, OOV/coverage table and AOH-TF-IDF ablation panel.
3. **Try a text** — qualitative demo classifier refit on the full corpus; shows the predicted
   category and decision scores/probabilities. Reported scores always come from cross-validation,
   never from this training-set refit.

The app reads only committed CSV/JSON/PNG artefacts and `app/model.joblib`; it needs no network.

## Method in brief

- **Shared preprocessing:** Unicode NFC; remove diacritics/tatweel; unify alef/ya/ta-marbuta
  variants; remove punctuation/digits/Latin; conservative clitic stripping for the word view
  (conjunction, single-letter preposition with a guard, definite article) while the character
  view keeps clitics and affixes. No stopword removal, no stemmer, no leakage.
- **Representations:** BoW (Student 1's from-scratch CSR counter, unigrams, `min_df=2`, max 20k
  features, ported into `bow.py`); word TF-IDF (Student 2's book-level document-frequency
  selection + sublinear TF-IDF, `min_df=2`, max 50k, L2, adapted in `tfidf.py`); Word2Vec
  (Student 3's vectorizer with deterministic vocabulary, CBOW 100-d, window 5, `min_count=2`,
  5 epochs, mean pooling + L2, trained fold-wise from scratch, adapted in `word2vec.py`);
  AOH-TF-IDF (word 1–2-grams TF-IDF ⊕ character `char_wb` 3–5-grams TF-IDF, each L2-normalised,
  weighted α=0.5 / 0.5, sparse concatenation). **No BERT and no contextual embeddings.**
- **Classifiers:** LinearSVC, DecisionTreeClassifier, RandomForestClassifier (300 trees),
  KNeighborsClassifier (k=5, cosine), LogisticRegression — fixed settings, seed 42.
- **Evaluation:** book-level stratified 5-fold CV, shared splits, macro-F1 headline metric,
  accuracy/macro-P/macro-R/weighted-F1/time, OOV and feature coverage, confusion matrices.
  Every vectorizer, IDF, embedding and classifier is fitted on training-fold data only.

## Corpus and results links

- [`data/metadata.csv`](data/metadata.csv) · [`data/splits.json`](data/splits.json)
- [`results/metrics.csv`](results/metrics.csv) · [`results/metrics_summary.csv`](results/metrics_summary.csv)
- [`results/oov_summary.csv`](results/oov_summary.csv) · [`results/ablation_summary.csv`](results/ablation_summary.csv)
- [`results/README.md`](results/README.md)

## Team roles and contributions

The project brief uses four role tracks. This repository covers the merged 8-theme
corpus and implements all technical parts along those tracks:

| Role | Corpus / themes | Representation / code | Experiments / app |
|---|---|---|---|
| Student 1 | Psychology (30 books), Detective Fiction (30 books) | BoW, from-scratch CSR counter (`bow.py`) | Corpus collection and validation; BoW representation |
| Student 2 | History (33 books), Social Sciences (30 books) | Word TF-IDF (`tfidf.py`), book-level DF selection | TF-IDF representation; shared evaluation design |
| Student 3 | Science (29 books), Economics (27 books) | Word2Vec (`word2vec.py`), OOV diagnostics | Word2Vec representation; runtime and coverage analysis |
| Student 4 | Politics (30 books), Business Administration (27 books) | AOH-TF-IDF (`hybrid_oov.py`), OOV/coverage (`oov.py`) | Unified integration, experiments, ablation, app and README |

All roles agreed the fourth representation, reviewed the protocol and checked the final
repository.

## Limitations

The corpus has 236 books from one source and 8 categories; each test fold has
47–48 books, so variance is non-trivial and no significance test is claimed. Labels are
inherited from Hindawi category tags; hyperparameters are fixed a priori. Word2Vec uses CBOW
with 5 epochs for CPU feasibility. The results demonstrate a rigorous internal comparison, not
state-of-the-art Arabic text classification.
