#!/usr/bin/env python3
"""Generate corpus statistics, overview table and EDA figures."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DEFAULT_METADATA, load_themes  # noqa: E402
from src.plots import plot_corpus_counts, plot_corpus_lengths  # noqa: E402
from src.preprocessing import word_tokens  # noqa: E402

# A short Arabic function-word list used only for the descriptive top-word sanity
# check; the modelling pipeline keeps stopwords (documented in the report).
STOPWORDS_FOR_EDA = {
    "في", "من", "علي", "الي", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي",
    "الذين", "ما", "لا", "لم", "لن", "ان", "انه", "انها", "كان", "كانت", "يكون", "هو",
    "هي", "هم", "هما", "انا", "نحن", "انت", "او", "ثم", "بل", "قد", "كل", "بعض", "بين",
    "عند", "حيث", "كما", "اذا", "حتي", "منذ", "خلال", "بعد", "قبل", "غير", "سوي", "اي",
    "به", "بها", "له", "لها", "فيه", "فيها", "عليه", "عليها", "منه", "منها", "اليه",
    "اليها", "ذلك", "لذلك", "ايضا", "فقط", "اما", "اما", "نفس", "مثل", "دون", "عبر",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA), help="metadata.csv path")
    parser.add_argument("--out-dir", default=str(ROOT / "results"), help="Results directory")
    parser.add_argument("--figures-dir", default=str(ROOT / "results" / "figures"), help="Figures directory")
    parser.add_argument("--themes", default=str(ROOT / "config" / "themes.yaml"), help="Theme config")
    args = parser.parse_args(argv)

    metadata = pd.read_csv(args.metadata, dtype={"book_id": str, "label": str})
    themes = load_themes(args.themes)
    display = {slug: info.get("display", slug) for slug, info in themes.items()}
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ok = metadata[metadata["extraction_status"] == "ok"].copy()
    if ok.empty:
        print("ERROR: no ok rows in metadata", file=sys.stderr)
        return 1

    stats_rows = []
    for slug in themes:
        block = ok[ok["label"] == slug]
        statuses = Counter(metadata[metadata["label"] == slug]["extraction_status"])
        stats_rows.append(
            {
                "label": slug,
                "label_ar": themes[slug].get("ar", ""),
                "display": display.get(slug, slug),
                "books_ok": len(block),
                "total_words": int(block["word_count"].sum()),
                "mean_words": round(float(block["word_count"].mean()), 1),
                "median_words": round(float(block["word_count"].median()), 1),
                "min_words": int(block["word_count"].min()),
                "max_words": int(block["word_count"].max()),
                "total_chars": int(block["char_count"].sum()),
                "mean_arabic_ratio": round(float(block["arabic_char_ratio"].mean()), 4),
                "excluded_conflict": statuses.get("conflict", 0),
                "excluded_short": statuses.get("short", 0),
                "excluded_duplicate": statuses.get("duplicate", 0),
                "excluded_failed": statuses.get("failed", 0) + statuses.get("low_arabic", 0),
            }
        )
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_dir / "corpus_stats.csv", index=False, encoding="utf-8")

    overview = ok[["book_id", "title", "author", "label", "word_count", "char_count", "arabic_char_ratio", "source_url"]].copy()
    overview["label_ar"] = overview["label"].map({slug: themes[slug].get("ar", "") for slug in themes})
    overview = overview.sort_values(["label", "book_id"], kind="mergesort")
    overview.to_csv(ROOT / "data" / "corpus_overview.csv", index=False, encoding="utf-8")

    plot_corpus_counts(stats_df, fig_dir / "corpus_counts.png", display=display)
    plot_corpus_lengths(metadata, fig_dir / "corpus_lengths.png", display=display)

    # Top content words per category (descriptive sanity check only).
    top_rows = []
    for slug in themes:
        texts = []
        paths = ok[ok["label"] == slug]["text_path"].tolist()
        for rel in paths:
            path = Path(rel)
            if not path.is_absolute():
                path = ROOT / path
            texts.append(path.read_text(encoding="utf-8"))
        counter: Counter = Counter()
        for text in texts:
            counter.update(tok for tok in word_tokens(text) if tok not in STOPWORDS_FOR_EDA and len(tok) >= 3)
        for rank, (word, count) in enumerate(counter.most_common(25), start=1):
            top_rows.append({"label": slug, "rank": rank, "word": word, "count": int(count)})
    pd.DataFrame(top_rows).to_csv(out_dir / "top_words.csv", index=False, encoding="utf-8")

    print(f"Corpus stats written -> {out_dir / 'corpus_stats.csv'}")
    print(stats_df.to_string(index=False))
    print(f"Overview written -> {ROOT / 'data' / 'corpus_overview.csv'} ({len(overview)} rows)")
    print(f"Figures written -> {fig_dir / 'corpus_counts.png'}, {fig_dir / 'corpus_lengths.png'}")
    print(f"Top words written -> {out_dir / 'top_words.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
