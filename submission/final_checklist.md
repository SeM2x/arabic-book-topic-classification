# Final submission checklist

## Report (60%)
- [ ] `report/report.pdf` exists and is ≤ 20 pages.
- [ ] English throughout; all eight required sections present.
- [ ] Abstract contains exact corpus and result numbers.
- [ ] Contribution statement included (names/signatures added before sending).
- [ ] References cited for paper, Safahat/Hindawi, libraries and Arabic NLP background.
- [ ] All tables/figures numbered and referenced in the text.

## GitHub repository (10%)
- [ ] Public repository URL opens in an incognito window.
- [ ] `README.md` has description, source/licence note, structure, install/run commands and results summary.
- [ ] `requirements.txt` works in a fresh venv.
- [ ] Corpus committed: `data/corpus/<label>/<book_id>.txt`, `data/metadata.csv`, `data/splits.json`.
- [ ] `scripts/`, `src/`, `experiments/`, `app/`, `tests/`, `results/`, `report/` committed.
- [ ] `pytest -q` passes; corpus validator exits 0; no secrets or absolute paths.
- [ ] Tag `v1-submission` pushed.

## Application / demo (30%)
- [ ] `streamlit run app/streamlit_app.py` starts from a clean clone.
- [ ] Corpus page: totals, category counts, search, filters, book preview RTL.
- [ ] Results page: KPIs, 20-pair table, heatmap, confusion matrix selector, OOV and ablation.
- [ ] Try-a-text page works with `app/model.joblib` (or clearly warns if the demo bundle is absent).
- [ ] Backup screenshots/recording of both required pages stored in `submission/`.

## Send
- [ ] Attach `report/report.pdf`.
- [ ] Include the public GitHub link.
- [ ] Send to `skaliali.usthb@gmail.com` before the deadline (17 Dec 2026, 23:59; target 21:00).
