#!/usr/bin/env python3
"""Validate the corpus against the project's hard quality gates.

Checks:
  * every selected theme has at least --min-books usable (status ok) books;
  * metadata rows, files and folders agree (no extras, no missing files);
  * no duplicate book IDs or duplicate text hashes;
  * stored counts/hash match the text recomputed from disk;
  * each book is long enough and sufficiently Arabic.

Exit code 0 means PASS; non-zero means the corpus must not be used for modelling.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARABIC_LETTER = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671-\u06D3\u06FA-\u06FF]")
METADATA_COLUMNS = [
    "book_id",
    "title",
    "author",
    "category_slug",
    "label",
    "source_url",
    "download_url",
    "retrieved_at",
    "format",
    "text_path",
    "char_count",
    "word_count",
    "arabic_char_ratio",
    "sha256",
    "extraction_status",
    "notes",
]


def text_stats(text: str) -> dict:
    non_space = re.sub(r"\s+", "", text)
    arabic_letters = len(ARABIC_LETTER.findall(text))
    return {
        "char_count": len(text),
        "word_count": len(text.split()),
        "arabic_char_ratio": round(arabic_letters / len(non_space), 4) if non_space else 0.0,
        "sha256": hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="data/corpus", help="Corpus root folder")
    parser.add_argument("--metadata", default="data/metadata.csv", help="Metadata CSV")
    parser.add_argument("--themes", default="config/themes.yaml", help="Theme YAML file")
    parser.add_argument("--min-books", type=int, default=25, help="Minimum ok books per theme")
    parser.add_argument("--min-chars", type=int, default=2000, help="Minimum cleaned characters per book")
    parser.add_argument("--min-arabic-ratio", type=float, default=0.50, help="Minimum Arabic-letter ratio")
    args = parser.parse_args(argv)

    corpus_dir = Path(args.corpus)
    metadata_path = Path(args.metadata)
    themes_path = Path(args.themes)
    if not corpus_dir.is_absolute():
        corpus_dir = ROOT / corpus_dir
    if not metadata_path.is_absolute():
        metadata_path = ROOT / metadata_path
    if not themes_path.is_absolute():
        themes_path = ROOT / themes_path

    errors: list[str] = []
    warnings: list[str] = []
    if not metadata_path.exists():
        print(f"ERROR: metadata not found: {metadata_path}", file=sys.stderr)
        return 2
    if not themes_path.exists():
        print(f"ERROR: themes config not found: {themes_path}", file=sys.stderr)
        return 2
    theme_cfg = yaml.safe_load(themes_path.read_text(encoding="utf-8")) or {}
    themes = theme_cfg.get("themes", theme_cfg)
    selected = list(themes)

    metadata = pd.read_csv(metadata_path, dtype={"book_id": str, "label": str})
    if list(metadata.columns) != METADATA_COLUMNS:
        errors.append(f"metadata columns differ: expected {METADATA_COLUMNS}, got {list(metadata.columns)}")
    missing_cols = set(METADATA_COLUMNS) - set(metadata.columns)
    if missing_cols:
        print(f"ERROR: metadata missing columns: {sorted(missing_cols)}", file=sys.stderr)
        return 2

    # Duplicate book IDs across all rows.
    duplicate_ids = metadata[metadata.duplicated("book_id", keep=False)]["book_id"].tolist()
    if duplicate_ids:
        errors.append(f"duplicate book_id rows: {sorted(set(duplicate_ids))}")

    label_values = set(metadata["label"].dropna().unique())
    unknown_labels = label_values - set(selected)
    if unknown_labels:
        errors.append(f"labels not present in themes config: {sorted(unknown_labels)}")

    ok = metadata[metadata["extraction_status"] == "ok"].copy()
    if ok.empty:
        errors.append("no rows with extraction_status == 'ok'")

    # Duplicate text hashes among accepted rows.
    dup_hashes = ok[ok.duplicated("sha256", keep=False)]["sha256"].tolist()
    if dup_hashes:
        errors.append(f"duplicate sha256 among ok books: {sorted(set(dup_hashes))[:5]}")

    # Folder checks.
    allowed_folders = set(selected)
    extra_folders = []
    if corpus_dir.exists():
        extra_folders = sorted(p.name for p in corpus_dir.iterdir() if p.is_dir() and p.name not in allowed_folders)
    if extra_folders:
        errors.append(f"unexpected corpus folders: {extra_folders}")

    expected_files: set[Path] = set()
    for _, row in ok.iterrows():
        label = str(row["label"])
        book_id = str(row["book_id"])
        rel_path = str(row["text_path"]) if pd.notna(row["text_path"]) else ""
        if not rel_path:
            errors.append(f"{label}/{book_id}: ok row has empty text_path")
            continue
        path = Path(rel_path)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            errors.append(f"{label}/{book_id}: missing text file {rel_path}")
            continue
        expected_files.add(path.resolve())
        if path.parent.name != label:
            errors.append(f"{label}/{book_id}: file parent folder {path.parent.name!r} != label {label!r}")
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"{label}/{book_id}: file is not valid UTF-8")
            continue
        if not text.strip():
            errors.append(f"{label}/{book_id}: file is empty")
            continue
        stats = text_stats(text)
        if stats["char_count"] < args.min_chars:
            errors.append(f"{label}/{book_id}: char_count {stats['char_count']} < {args.min_chars}")
        if stats["arabic_char_ratio"] < args.min_arabic_ratio:
            errors.append(f"{label}/{book_id}: arabic_char_ratio {stats['arabic_char_ratio']} < {args.min_arabic_ratio}")
        if int(row["char_count"]) != stats["char_count"]:
            errors.append(f"{label}/{book_id}: stored char_count {row['char_count']} != recomputed {stats['char_count']}")
        if int(row["word_count"]) != stats["word_count"]:
            errors.append(f"{label}/{book_id}: stored word_count {row['word_count']} != recomputed {stats['word_count']}")
        if abs(float(row["arabic_char_ratio"]) - stats["arabic_char_ratio"]) > 0.0002:
            errors.append(f"{label}/{book_id}: stored arabic_char_ratio differs from recomputed")
        if str(row["sha256"]) != stats["sha256"]:
            errors.append(f"{label}/{book_id}: stored sha256 differs from recomputed")
        if not str(row["source_url"]).startswith("https://www.safahat.org/books/"):
            errors.append(f"{label}/{book_id}: source_url is not a Safahat book URL")

    # No text files for non-ok rows; no orphan files in corpus folders.
    if corpus_dir.exists():
        actual_files = {p.resolve() for p in corpus_dir.glob("*/*.txt")}
        for extra in sorted(actual_files - expected_files):
            errors.append(f"orphan corpus file not referenced by an ok metadata row: {extra.relative_to(ROOT)}")
        non_ok = metadata[metadata["extraction_status"] != "ok"]
        for _, row in non_ok.iterrows():
            candidate = corpus_dir / str(row["label"]) / f"{row['book_id']}.txt"
            if candidate.exists():
                errors.append(f"non-ok row has a corpus file: {candidate.relative_to(corpus_dir)}")
        for rel_path in ok["text_path"].dropna():
            candidate = Path(str(rel_path))
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            if not candidate.exists():
                continue
            head_tail = candidate.read_text(encoding="utf-8")
            if len(head_tail) < args.min_chars:
                warnings.append(f"{candidate.name}: unexpectedly short")

    # Per-theme minimum counts and table.
    rows = []
    for slug in selected:
        block = ok[ok["label"] == slug]
        count = len(block)
        if count < args.min_books:
            errors.append(f"theme {slug!r} has {count} ok books; minimum is {args.min_books}")
        statuses = Counter(metadata[metadata["label"] == slug]["extraction_status"])
        row = {
            "label": slug,
            "label_ar": themes[slug].get("ar", ""),
            "books_ok": count,
            "excluded_short": statuses.get("short", 0),
            "excluded_conflict": statuses.get("conflict", 0),
            "excluded_duplicate": statuses.get("duplicate", 0),
            "excluded_failed": statuses.get("failed", 0) + statuses.get("low_arabic", 0),
            "total_words": int(block["word_count"].sum()) if count else 0,
            "mean_words": round(float(block["word_count"].mean()), 1) if count else 0.0,
            "median_words": round(float(block["word_count"].median()), 1) if count else 0.0,
            "min_words": int(block["word_count"].min()) if count else 0,
            "max_words": int(block["word_count"].max()) if count else 0,
            "mean_chars": round(float(block["char_count"].mean()), 1) if count else 0.0,
            "mean_arabic_ratio": round(float(block["arabic_char_ratio"].mean()), 4) if count else 0.0,
        }
        rows.append(row)

    table = pd.DataFrame(rows)
    print("\nCorpus validation summary")
    print("=" * 96)
    print(table[["label", "label_ar", "books_ok", "total_words", "mean_words", "median_words", "min_words", "max_words", "mean_arabic_ratio"]].to_string(index=False))
    print("=" * 96)
    print(f"Total ok books: {len(ok)} | total words: {int(ok['word_count'].sum()):,} | total chars: {int(ok['char_count'].sum()):,}")
    excluded = metadata[metadata["extraction_status"] != "ok"]
    print(f"Excluded rows: {len(excluded)} | {dict(Counter(excluded['extraction_status']))}")
    print(f"Checks passed: each theme >= {args.min_books} books, files match metadata, no duplicate hashes/IDs, Arabic ratio >= {args.min_arabic_ratio}, chars >= {args.min_chars}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print("  -", warning)
    if errors:
        print(f"\nFAIL: {len(errors)} error(s)")
        for error in errors[:50]:
            print("  -", error)
        return 1
    print("\nPASS: corpus is valid and ready for modelling.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
