# Results artefacts

All files in this directory are generated from the committed corpus and the fixed
configuration in `config/experiment.yaml`. Numbers in the Streamlit app are read
from these files; nothing is hardcoded.

## Experiment outputs

| File | Rows | Description |
|---|---:|---|
| `metrics.csv` | 100 | One row per representation × classifier × fold (4 × 5 × 5). Columns match the project data contract: `representation,model,fold,accuracy,precision_macro,recall_macro,f1_macro,f1_weighted,fit_seconds,predict_seconds,oov_rate,n_train,n_test`. |
| `metrics_summary.csv` | 20 | Mean and standard deviation across folds for every representation × classifier pair, plus mean OOV rate, mean fit/predict time and fold sizes. |
| `predictions.csv` | 4720 | Out-of-fold predictions for every pair and every book (20 pairs × 236 books, one held-out prediction per book per pair). Used for error analysis and confusion matrices. |
| `confusion_matrices.json` | 20 pairs | Confusion matrix summed over the five folds for every pair, with the label order (8 × 8 labels). |
| `oov_summary.csv` | 20 | Per representation × fold: raw / normalised / canonical OOV rates, feature coverage, fitted word/char vocabulary sizes and active feature count. |
| `dummy_baseline.csv` | 5 | Majority-class baseline on the same folds (sanity check). |
| `best_pipeline.json` | — | Pair with the highest mean macro-F1 (tie-break: accuracy) and its summary metrics. |
| `ablation_metrics.csv` | 75 | AOH-TF-IDF ablation (`word_only`, `char_only`, `hybrid`) × 5 classifiers × 5 folds. |
| `ablation_summary.csv` | 15 | Mean/std ablation metrics per configuration × classifier. |
| `corpus_stats.csv` | 8 | Per-category corpus counts, words, lengths and Arabic-letter ratio. |
| `top_words.csv` | 200 | Top 25 descriptive content words per category (EDA only). |

## Figures (`figures/`)

| Figure | Used in |
|---|---|
| `corpus_counts.png` | Streamlit app corpus page. |
| `corpus_lengths.png` | EDA output. |
| `metrics_heatmap.png` | Streamlit results page. |
| `confusion_matrix_best.png` | Experiment output for the best pair. |
| `oov.png` | Streamlit results page. |
| `ablation.png` | Streamlit results page. |

## How to regenerate

```bash
source .venv/bin/activate                     # or install requirements.txt
python scripts/03_validate_corpus.py --corpus data/corpus --metadata data/metadata.csv
python scripts/04_make_splits.py
python scripts/05_eda.py
python experiments/run_all.py --config config/experiment.yaml
python experiments/run_ablation.py --config config/experiment.yaml
python experiments/train_demo_model.py
```

The splits in `data/splits.json` are deterministic (stratified, seed 42). All
vectorizers, IDFs, Word2Vec embeddings and classifiers are fitted on training
folds only; the same folds are used for every representation and classifier.
