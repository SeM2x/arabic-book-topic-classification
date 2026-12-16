# Data organisation

```
data/
├── metadata.csv              # one row per collected book (61 rows, all extraction_status=ok)
├── corpus_overview.csv       # compact table used by the app (book_id, title, label, words, ...)
├── splits.json               # shared 5-fold stratified splits (seed 42)
├── corpus/
│   ├── politics/<book_id>.txt   # 34 cleaned Arabic books (Safahat category سياسة)
│   └── business/<book_id>.txt   # 27 cleaned Arabic books (Safahat category إدارة أعمال)
├── interim/                  # extracted text before validation (gitignored)
└── raw/                      # cached HTML, EPUBs, catalog.jsonl (gitignored, reproducible)
```

## Label definition

A book's `label` is the Safahat category listing from which it was collected
(`politics` or `business`). The book page tags are also recorded in the raw
catalog; if a book had been tagged with both selected categories it would be
marked `conflict` and excluded from both. No conflicts occurred in this corpus.
No duplicates (same SHA-256 text) or short/low-Arabic books occurred either.

## `metadata.csv` columns

| Column | Meaning |
|---|---|
| `book_id` | Numeric Safahat book ID (string); source URL is `https://www.safahat.org/books/<book_id>/`. |
| `title`, `author` | Metadata parsed from the Safahat book page. |
| `category_slug`, `label` | Source category slug and training label (`politics` or `business`). |
| `source_url` | Safahat book page URL. |
| `download_url` | EPUB download URL (`https://downloads.hindawi.org/books/<id>.epub`). |
| `retrieved_at` | Collection date (UTC date of the run). |
| `format` | `epub`. |
| `text_path` | Repo-relative path to the cleaned UTF-8 corpus text. |
| `char_count`, `word_count` | Character length and whitespace word count of the cleaned text. |
| `arabic_char_ratio` | Arabic letters / non-whitespace characters (letters only, 0–1). |
| `sha256` | SHA-256 of the NFC-normalised cleaned text; used to detect duplicates. |
| `extraction_status` | `ok` for corpus rows; other values (`conflict`, `short`, `low_arabic`, `duplicate`, `failed`) are documented but excluded. |
| `notes` | Validation tags / provenance note. |

## Corpus facts (16 Dec 2026)

- Total: **61 books**, **3,808,024 words**, **22,904,985 characters**.
- Politics: 34 books, 1,960,550 words, mean 57,663 words/book.
- Business Administration: 27 books, 1,847,474 words, mean 68,425 words/book.
- Validation: 61/61 `ok`; no conflicts, duplicates, failures; all books ≥ 2,000 chars and Arabic ratio ≥ 0.50.

## Rebuilding from scratch

```bash
python scripts/01_collect.py --themes config/themes.yaml --out data/raw
python scripts/02_extract_text.py --raw data/raw --out data/corpus --metadata data/metadata.csv
python scripts/03_validate_corpus.py --corpus data/corpus --metadata data/metadata.csv
python scripts/04_make_splits.py
```

The collector caches pages/EPUBs and respects a polite delay. The committed
cleaned corpus and metadata make re-downloading unnecessary for reproducing
models or the app.
