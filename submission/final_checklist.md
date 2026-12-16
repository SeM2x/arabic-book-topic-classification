# Final submission checklist

## Report (60%)
- [x] `report/report.pdf` exists and is 10 pages (≤ 20).
- [x] English throughout; all eight required sections present.
- [x] Abstract contains exact corpus and result numbers.
- [ ] Contribution statement included (add names/signatures before sending).
- [x] References cited for paper, Safahat/Hindawi, libraries and Arabic NLP background.
- [x] All tables/figures numbered and referenced in the text.

## GitHub repository (10%)
- [x] Public repository URL opens in an incognito/unauthenticated check: <https://github.com/SeM2x/arabic-book-topic-classification>.
- [x] `README.md` has description, source/licence note, structure, install/run commands and results summary.
- [x] `requirements.txt` works in a fresh Python 3.12 venv.
- [x] Corpus committed: `data/corpus/<label>/<book_id>.txt`, `data/metadata.csv`, `data/splits.json`.
- [x] `scripts/`, `src/`, `experiments/`, `app/`, `tests/`, `results/`, `report/` committed.
- [x] `pytest -q` passes (25 tests); corpus validator exits 0; no secrets or absolute paths.
- [x] Tag `v1-submission` pushed.

## Application / demo (30%)
- [x] `streamlit run app/streamlit_app.py` starts from a clean clone and returns HTTP 200.
- [x] Corpus page: totals, category counts, search, filters, book preview RTL.
- [x] Results page: KPIs, 20-pair table, heatmap, confusion matrix selector, OOV and ablation.
- [x] Try-a-text page works with `app/model.joblib` and handles empty input.
- [x] Backup screenshots stored in `submission/screenshots/`.

## Send
- [ ] Attach `report/report.pdf` (add team names/signatures first if required).
- [ ] Include the public GitHub link: <https://github.com/SeM2x/arabic-book-topic-classification>.
- [ ] Send to `skaliali.usthb@gmail.com` before the deadline (17 Dec 2026, 23:59; target 21:00).
