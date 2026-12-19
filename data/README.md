# Data organisation

```
data/
├── metadata.csv              # one row per collected book (236 rows, all extraction_status=ok)
├── corpus_overview.csv       # compact table used by the app (book_id, title, label, words, ...)
├── splits.json               # shared 5-fold stratified splits (seed 42)
├── corpus/
│   ├── politics/<book_id>.txt
│   ├── business/<book_id>.txt
│   ├── psychology/<book_id>.txt
│   ├── detective.fiction/<book_id>.txt
│   ├── history/<book_id>.txt
│   ├── social_sciences/<book_id>.txt
│   ├── science/<book_id>.txt
│   └── economics/<book_id>.txt
├── interim/                  # extracted text before validation (generated, gitignored)
└── raw/                      # cached HTML, EPUBs, catalog.jsonl (generated, gitignored)
```

The committed cleaned corpus and `metadata.csv` make re-downloading unnecessary for
reproducing models, report or app. Run `scripts/01_collect.py` and
`scripts/02_extract_text.py` only to rebuild or extend the corpus from Safahat.

## Label definition

A book's `label` is the Safahat category listing from which it was collected
(one of the eight entries in `config/themes.yaml`). Safahat book pages can carry
additional category tags; those tags are recorded in `metadata.csv` notes, but a
book is assigned a single training label. For the small set of books listed in
more than one selected category, `02_extract_text.py` assigns one label by the
least-populated-theme balancing rule (ties by `themes.yaml` order) and records
the other listings in `notes` (`also_listed_in=...`). Every `book_id` appears once.

## `metadata.csv` columns

| Column | Meaning |
|---|---|
| `book_id` | Numeric Safahat book ID (string); source URL is `https://www.safahat.org/books/<book_id>/`. |
| `title`, `author` | Metadata parsed from the Safahat book page (`author` is empty for 3 pages that omit it). |
| `category_slug`, `label` | Source category slug and training label. |
| `source_url` | Safahat book page URL. |
| `download_url` | EPUB download URL (`https://downloads.hindawi.org/books/<id>.epub`). |
| `retrieved_at` | Collection date (UTC date of the run). |
| `format` | `epub`. |
| `text_path` | Repo-relative path to the cleaned UTF-8 corpus text. |
| `char_count`, `word_count` | Character length and whitespace word count of the cleaned text. |
| `arabic_char_ratio` | Arabic letters / non-whitespace characters (letters only, 0–1). |
| `sha256` | SHA-256 of the NFC-normalised cleaned text; used to detect duplicates. |
| `extraction_status` | `ok` for corpus rows; other possible values (`short`, `low_arabic`, `duplicate`, `failed`) are retained in metadata but excluded from modelling. |
| `notes` | Category tags / site word count / provenance note. |

## Corpus facts (8-theme merged corpus)

- Total: **236 books**, **15,066,175 words**, **90,443,183 characters**.
- Per category: Politics 30, Business Administration 27, Psychology 30,
  Detective Fiction 30, History 33, Social Sciences 30, Science 29, Economics 27.
- Shared 5-fold splits: test folds 48/47/47/47/47 books; seed 42.
- Validation: 236/236 `ok`; no duplicate IDs or text hashes; every book ≥ 2,000
  characters (minimum 7,149) and Arabic-letter ratio ≥ 0.50 (minimum 0.5069).
- Raw EPUB pages are not committed; `data/corpus/` is the committed source of truth.

## Rebuilding from scratch

```bash
python scripts/01_collect.py --themes config/themes.yaml --out data/raw
python scripts/02_extract_text.py --raw data/raw --out data/corpus --metadata data/metadata.csv
python scripts/03_validate_corpus.py --corpus data/corpus --metadata data/metadata.csv
python scripts/04_make_splits.py
```

The collector caches pages/EPUBs and respects a polite delay.
