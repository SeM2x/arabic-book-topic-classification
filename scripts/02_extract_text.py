#!/usr/bin/env python3
"""Extract, clean and validate Arabic book text from downloaded EPUB files.

Input:  data/raw/catalog.jsonl + data/raw/<label>/<book_id>.epub
Output: data/corpus/<label>/<book_id>.txt, data/interim/<label>/<book_id>.txt,
        data/metadata.csv (one row per attempted book, with extraction_status).

Only defensible cleaning is applied at this stage. Arabic NLP normalisation
(diacritics, letter unification, clitics) is kept in src/preprocessing.py so
the corpus viewer can display natural text and every representation shares one
preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import sys
import unicodedata
import warnings
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import xml.etree.ElementTree as ET

import pandas as pd
import yaml
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

ROOT = Path(__file__).resolve().parents[1]
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
ARABIC_LETTER = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671-\u06D3\u06FA-\u06FF]")
PAGE_NUMBER = re.compile(r"^(?:page\s*)?[0-9٠-٩]+(?:\s*/\s*[0-9٠-٩]+)?$", re.IGNORECASE)
SKIP_IDS = re.compile(r"^(cover|nav|toc|copyright|title|titlepage|halftitle|frontmatter|fp\d+)$", re.IGNORECASE)
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
BIDI_MARKS = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")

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

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
warnings.filterwarnings("ignore", message=".*In the future, the default.*")


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _read_epub_member(archive: zipfile.ZipFile, names: set[str], href: str) -> bytes | None:
    """Read an archive member trying raw, unquoted and case-insensitive paths."""
    candidates = [href, unquote(href)]
    for candidate in candidates:
        if candidate in names:
            return archive.read(candidate)
    lowered = {name.lower(): name for name in names}
    for candidate in candidates:
        match = lowered.get(candidate.lower())
        if match:
            return archive.read(match)
    return None


def extract_epub(path: Path) -> str:
    """Extract spine documents directly from the EPUB ZIP archive.

    Reading the ZIP directly (instead of ebooklib's strict loader) keeps the
    extraction robust when an EPUB manifest lists optional resources such as
    embedded fonts that are absent from the archive. Missing resources are
    skipped instead of aborting the whole book.
    """
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        container_name = "META-INF/container.xml"
        if container_name not in names:
            raise ValueError("EPUB is missing META-INF/container.xml")
        container = ET.fromstring(archive.read(container_name))
        rootfile = None
        for element in container.iter():
            if _local_name(element.tag) == "rootfile" and element.get("full-path"):
                rootfile = element.get("full-path")
                break
        if not rootfile:
            raise ValueError("EPUB container.xml has no rootfile")
        opf_dir = posixpath.dirname(rootfile)
        opf = ET.fromstring(archive.read(rootfile))

        manifest: dict[str, dict] = {}
        spine_ids: list[str] = []
        for element in opf.iter():
            tag = _local_name(element.tag)
            if tag == "item":
                item_id = element.get("id")
                href = element.get("href")
                if item_id and href:
                    manifest[item_id] = {
                        "href": posixpath.normpath(posixpath.join(opf_dir, unquote(href))),
                        "media_type": element.get("media-type", ""),
                        "properties": element.get("properties", ""),
                    }
            elif tag == "itemref" and element.get("idref"):
                spine_ids.append(element.get("idref"))

        def is_document(item: dict, item_id: str) -> bool:
            name = item["href"].lower()
            if SKIP_IDS.match(item_id.lower()):
                return False
            if "nav" in item["properties"].split():
                return False
            if any(part in name for part in ("/nav.", "nav.xhtml", "toc.xhtml", "/cover.", "copyright")):
                return False
            return "html" in item["media_type"] or name.endswith((".xhtml", ".html", ".htm"))

        ordered_ids = spine_ids or list(manifest)
        chunks: list[str] = []
        seen: set[str] = set()
        for item_id in ordered_ids:
            item = manifest.get(item_id)
            if not item or item_id in seen or not is_document(item, item_id):
                continue
            seen.add(item_id)
            content = _read_epub_member(archive, names, item["href"])
            if content is None:
                continue
            soup = BeautifulSoup(content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()
            text = soup.get_text("\n")
            if text.strip():
                chunks.append(text)

    return "\n\n".join(chunks)


def clean_extracted_text(text: str) -> str:
    """Conservative cleaning: NFC, bidi/control cleanup, page numbers, whitespace."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = BIDI_MARKS.sub("", text)
    text = CONTROL_CHARS.sub("", text)
    text = text.replace("\u00a0", " ").replace("\t", " ")

    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[ ]+", " ", raw_line).strip()
        if line and PAGE_NUMBER.match(line):
            continue
        cleaned_lines.append(line)

    # Collapse runs of blank lines, but keep paragraph breaks.
    output_lines: list[str] = []
    blank_run = 0
    for line in cleaned_lines:
        if line:
            blank_run = 0
            output_lines.append(line)
        else:
            blank_run += 1
            if blank_run <= 1:
                output_lines.append("")
    return "\n".join(output_lines).strip() + "\n"


def text_stats(text: str) -> dict:
    non_space = re.sub(r"\s+", "", text)
    arabic_letters = len(ARABIC_LETTER.findall(text))
    sha = hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()
    return {
        "char_count": len(text),
        "word_count": len(text.split()),
        "arabic_char_ratio": round(arabic_letters / len(non_space), 4) if non_space else 0.0,
        "sha256": sha,
    }


def metadata_row(record: dict, label: str) -> dict:
    return {
        "book_id": str(record.get("book_id", "")),
        "title": record.get("title", ""),
        "author": record.get("author", ""),
        "category_slug": label,
        "label": label,
        "source_url": record.get("source_url", ""),
        "download_url": record.get("epub_url", ""),
        "retrieved_at": record.get("retrieved_at", ""),
        "format": "epub",
        "text_path": "",
        "char_count": 0,
        "word_count": 0,
        "arabic_char_ratio": 0.0,
        "sha256": "",
        "extraction_status": "failed",
        "notes": "",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw", help="Raw directory containing catalog.jsonl and EPUBs")
    parser.add_argument("--out", default="data/corpus", help="Final cleaned corpus directory")
    parser.add_argument("--interim", default="data/interim", help="Raw extracted text directory")
    parser.add_argument("--metadata", default="data/metadata.csv", help="Output metadata CSV")
    parser.add_argument("--themes", default="config/themes.yaml", help="Theme YAML file (selected labels)")
    parser.add_argument("--min-chars", type=int, default=2000, help="Minimum cleaned character count")
    parser.add_argument("--min-arabic-ratio", type=float, default=0.50, help="Minimum Arabic-letter ratio")
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    interim_dir = Path(args.interim)
    metadata_path = Path(args.metadata)
    themes_path = Path(args.themes)
    if not raw_dir.is_absolute():
        raw_dir = ROOT / raw_dir
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if not interim_dir.is_absolute():
        interim_dir = ROOT / interim_dir
    if not metadata_path.is_absolute():
        metadata_path = ROOT / metadata_path
    if not themes_path.is_absolute():
        themes_path = ROOT / themes_path

    if not themes_path.exists():
        print(f"ERROR: theme config not found: {themes_path}", file=sys.stderr)
        return 2
    theme_cfg = yaml.safe_load(themes_path.read_text(encoding="utf-8")) or {}
    themes = theme_cfg.get("themes", theme_cfg)
    selected = set(themes)

    catalog_path = raw_dir / "catalog.jsonl"
    if not catalog_path.exists():
        print(f"ERROR: catalog not found: {catalog_path}. Run scripts/01_collect.py first.", file=sys.stderr)
        return 2
    catalog = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Remove stale corpus/interim text files so the CSV and folders always agree.
    for directory in (out_dir, interim_dir):
        if directory.exists():
            for old_file in directory.glob("*/*.txt"):
                old_file.unlink()

    # One row per unique book. A book can be listed under several selected
    # category pages and can carry extra category tags; extra tags alone are
    # not a conflict. Assign each book a single label: its only listed theme,
    # or for multi-listed books the least-populated candidate theme (then
    # config order) so every theme keeps enough unique books.
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in catalog:
        label = str(record.get("listed_label", ""))
        if label in selected:
            groups[str(record.get("book_id", ""))].append(record)

    theme_order = {slug: idx for idx, slug in enumerate(themes)}

    def usable(label: str, record: dict) -> bool:
        epub_path = raw_dir / label / f"{record.get('book_id', '')}.epub"
        return record.get("status") == "downloaded" and epub_path.exists() and epub_path.stat().st_size >= 1000

    assigned: dict[str, str] = {}
    label_counts: Counter = Counter()
    for book_id, records in sorted(groups.items()):
        labels = sorted({str(r.get("listed_label", "")) for r in records}, key=lambda s: theme_order.get(s, 999))
        if len(labels) == 1:
            assigned[book_id] = labels[0]
            label_counts[labels[0]] += 1

    for book_id, records in sorted(groups.items()):
        if book_id in assigned:
            continue
        labels = sorted({str(r.get("listed_label", "")) for r in records}, key=lambda s: theme_order.get(s, 999))
        available = [lbl for lbl in labels if any(usable(lbl, r) for r in records if str(r.get("listed_label", "")) == lbl)]
        candidates = available or labels
        chosen = min(candidates, key=lambda lbl: (label_counts[lbl], theme_order.get(lbl, 999)))
        assigned[book_id] = chosen
        label_counts[chosen] += 1

    rows = []
    seen_hashes: dict[str, tuple[str, str]] = {}
    ordered_books = sorted(groups.items(), key=lambda item: (assigned[item[0]], item[0]))
    for book_id, records in ordered_books:
        label = assigned[book_id]
        all_labels = sorted(
            {str(r.get("listed_label", "")) for r in records},
            key=lambda s: theme_order.get(s, 999),
        )
        candidates = [r for r in records if str(r.get("listed_label", "")) == label]
        record = next((r for r in candidates if usable(label, r)), candidates[0])
        row = metadata_row(record, label)
        tags = sorted(set(record.get("category_slugs", []) or []))
        tag_note = "category_tags=" + "|".join(tags) if tags else "category_tags="
        if record.get("site_word_count"):
            tag_note += f"; site_word_count={record['site_word_count']}"
        if len(all_labels) > 1:
            tag_note += f"; also_listed_in={'|'.join(all_labels)}"

        epub_path = raw_dir / label / f"{book_id}.epub"
        if record.get("status") != "downloaded" or not epub_path.exists() or epub_path.stat().st_size < 1000:
            row["extraction_status"] = "failed"
            row["notes"] = f"download missing or failed: {record.get('notes', '')}; {tag_note}"
            rows.append(row)
            continue

        try:
            raw_text = extract_epub(epub_path)
            text = clean_extracted_text(raw_text)
        except Exception as exc:  # noqa: BLE001 - log row as failed and continue
            row["extraction_status"] = "failed"
            row["notes"] = f"extraction error: {type(exc).__name__}: {exc}; {tag_note}"
            rows.append(row)
            continue

        interim_dir.joinpath(label).mkdir(parents=True, exist_ok=True)
        interim_path = interim_dir / label / f"{book_id}.txt"
        interim_path.write_text(text, encoding="utf-8")

        stats = text_stats(text)
        row.update(stats)
        if stats["char_count"] < args.min_chars:
            row["extraction_status"] = "short"
            row["notes"] = f"char_count {stats['char_count']} < {args.min_chars}; {tag_note}"
            rows.append(row)
            continue
        if stats["arabic_char_ratio"] < args.min_arabic_ratio:
            row["extraction_status"] = "low_arabic"
            row["notes"] = f"arabic_char_ratio {stats['arabic_char_ratio']} < {args.min_arabic_ratio}; {tag_note}"
            rows.append(row)
            continue
        if stats["sha256"] in seen_hashes:
            other_label, other_id = seen_hashes[stats["sha256"]]
            row["extraction_status"] = "duplicate"
            row["notes"] = f"duplicate of {other_label}/{other_id}; {tag_note}"
            rows.append(row)
            continue

        seen_hashes[stats["sha256"]] = (label, book_id)
        out_dir.joinpath(label).mkdir(parents=True, exist_ok=True)
        corpus_path = out_dir / label / f"{book_id}.txt"
        corpus_path.write_text(text, encoding="utf-8")
        row["text_path"] = corpus_path.relative_to(ROOT).as_posix()
        row["extraction_status"] = "ok"
        row["notes"] = tag_note
        rows.append(row)

    metadata = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    metadata = metadata.sort_values(["label", "book_id"], kind="mergesort").reset_index(drop=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(metadata_path, index=False, encoding="utf-8")

    print(f"Wrote {len(metadata)} metadata rows -> {metadata_path}")
    status_counts = Counter(metadata["extraction_status"])
    print("Status counts:", dict(sorted(status_counts.items())))
    ok = metadata[metadata["extraction_status"] == "ok"]
    for label in sorted(selected):
        block = ok[ok["label"] == label]
        print(
            f"  {label:10s}: {len(block):2d} ok books | "
            f"{int(block['word_count'].sum()):,} words | mean {block['word_count'].mean() if len(block) else 0:,.0f} words/book"
        )
    failed = metadata[metadata["extraction_status"] != "ok"]
    if len(failed):
        print("Non-ok rows:")
        for _, row in failed.iterrows():
            print(f"  {row['label']}/{row['book_id']}: {row['extraction_status']} ({row['notes'][:110]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
