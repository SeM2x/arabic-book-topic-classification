# Final verification evidence (16 December 2026)

## Public repository

- URL: <https://github.com/SeM2x/arabic-book-topic-classification>
- Visibility: public; default branch `main`; tag `v1-submission`.
- GitHub API check: `private=False`, raw `report/report.pdf` returned HTTP 200 (719,859 bytes).

## Corpus validator (committed clone)

```text
Total ok books: 61 | total words: 3,808,024 | total chars: 22,904,985
Excluded rows: 0 | {}
Checks passed: each theme >= 25 books, files match metadata, no duplicate hashes/IDs, Arabic ratio >= 0.5, chars >= 2000
PASS: corpus is valid and ready for modelling.
```

- Politics: 34 ok books (Safahat `سياسة`).
- Business Administration: 27 ok books (Safahat `إدارة أعمال`).
- Excluded: 0 conflicts, 0 duplicates, 0 extraction failures.

## Automated tests

```text
.........................                                                [100%]
25 passed
```

Includes preprocessing, OOV diagnostics, all four representation contracts, corpus/split
integrity, and Streamlit page tests (Corpus, Results, Try-a-text prediction and empty-input warning).

## Experiment artefacts

```text
metrics.csv rows       100  (4 representations × 5 classifiers × 5 folds)
metrics_summary rows    20  (4 representations × 5 classifiers)
ablation_metrics rows   75  (3 configurations × 5 classifiers × 5 folds)
ablation_summary rows   15
predictions rows      1220  (20 pairs × 61 books)
NaN cells                0
```

- Best pair: `tfidf + knn` — mean macro-F1 1.000 ± 0.000, accuracy 1.000 ± 0.000.
- 10 of 20 pairs reach mean macro-F1 1.000; the designated best pair has the highest
  accuracy and lowest fit time among exact ties.
- Majority baseline: accuracy 0.5577, macro-F1 0.3577.
- OOV (canonical exact-word): 2.26% (raw surface 5.54%, after letter normalisation 3.67%).
- Feature coverage: BoW 91.2%, TF-IDF 96.0%, Word2Vec 96.6%, AOH-TF-IDF 100.0%.
- AOH-TF-IDF is the only representation covering 100.0% of test tokens; its accuracy is
  tied with the best classifiers (SVM/RF/KNN = 1.000, LR = 0.983), while the single
  decision tree is lower (0.866), which is reported transparently in Tables 5–7 and Section 7.

## Report

```text
Pages:           10
Page size:       595.276 x 841.89 pts (A4)
```

- `report/report.pdf` is 10 pages (limit 20), English only.
- All required sections present: Introduction, Reference paper, Corpus, Representations,
  Experimental protocol, Results, Comparison and discussion, Conclusion, Contribution
  statement, References.
- Report figures/tables are generated from `data/` and `results/` by `report/build_report.py`.

## Fresh-clone reproduction performed

A clean clone was created at `/tmp/opencode/verify`, a new Python 3.12 virtual environment
was created, and `pip install -r requirements.txt` succeeded. From that clone:

```bash
python scripts/03_validate_corpus.py --corpus data/corpus --metadata data/metadata.csv   # PASS
pytest -q                                                                                # 25 passed
streamlit run app/streamlit_app.py --server.headless true --server.port 8502             # HTTP 200
pdfinfo report/report.pdf | grep Pages                                                    # 10
```

## Application screenshots

- `submission/screenshots/01_corpus_browser.png`
- `submission/screenshots/02_results_dashboard.png`
- `submission/screenshots/03_try_a_text.png`

## Remaining human-only steps before emailing

1. Add the names/signatures of the submitting team member(s) to the contribution statement
   in `report/report.pdf` (and the corresponding source in `report/build_report.py`) if required.
2. Send the email draft in `submission/email_draft.md` to `skaliali.usthb@gmail.com` with
   `report/report.pdf` attached and the public GitHub link included.
