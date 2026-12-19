#!/usr/bin/env python3
"""Collect Safahat category listings, book metadata and EPUB files.

The collector is polite and resumable:
  * listing pages, book pages and EPUBs are cached under ``data/raw``;
  * at least ``--delay`` seconds separate HTTP requests;
  * no CAPTCHA or Cloudflare challenge is bypassed; a blocked request stops
    with a clear message and the script can be resumed later.

Usage:
    python scripts/01_collect.py --themes config/themes.yaml --out data/raw
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

import requests
import yaml
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept-Language": "ar,en;q=0.9",
}
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


class PoliteSession:
    """requests session with a minimum delay between requests and caching."""

    def __init__(self, delay: float = 1.0, timeout: int = 45):
        self.delay = max(0.0, delay)
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._last_request = 0.0

    def _wait(self):
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self._last_request = time.monotonic()

    def get(self, url: str):
        self._wait()
        response = self.session.get(url, timeout=self.timeout, allow_redirects=True)
        return response


def is_challenge(response) -> bool:
    text = response.text[:5000].lower() if "text" in response.headers.get("content-type", "") else ""
    return (
        response.status_code in (403, 429, 503)
        or "just a moment" in text
        or "cf-chl" in text
        or "attention required" in text
    )


def fetch_text(url: str, cache_path: Path, client: PoliteSession, force: bool = False) -> str:
    """Fetch an HTML page into cache, reusing it on retries."""
    if cache_path.exists() and cache_path.stat().st_size > 0 and not force:
        return cache_path.read_text(encoding="utf-8", errors="replace")
    response = client.get(url)
    if response.status_code != 200 or is_challenge(response):
        raise RuntimeError(
            f"Request blocked or failed for {url} (HTTP {response.status_code}). "
            "No challenge was bypassed. Save the page/EPUB from a normal browser "
            "session or retry later; the collector is resumable."
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(response.text, encoding="utf-8")
    return response.text


def fetch_binary(url: str, target_path: Path, client: PoliteSession, force: bool = False) -> None:
    """Download an EPUB/PDF file atomically, reusing an existing non-empty file."""
    if target_path.exists() and target_path.stat().st_size > 1000 and not force:
        return
    response = client.get(url)
    content_type = response.headers.get("content-type", "")
    if response.status_code != 200 or "text/html" in content_type and b"<html" in response.content[:500].lower():
        raise RuntimeError(
            f"Download blocked or failed for {url} (HTTP {response.status_code}, {content_type}). "
            "No challenge was bypassed; use a normal browser download if needed."
        )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_suffix(target_path.suffix + ".part")
    temporary.write_bytes(response.content)
    temporary.replace(target_path)


def parse_arabic_int(text: str) -> int | None:
    translated = (text or "").translate(ARABIC_DIGITS)
    match = re.search(r"\d[\d,٬\s]*", translated)
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(0))
    return int(digits) if digits else None


def collect_listing(slug: str, category_url: str, raw_dir: Path, client: PoliteSession) -> list[str]:
    """Collect unique book IDs from all pages of one category listing."""
    ids: list[str] = []
    page = 1
    max_pages = 60
    # The folder label (slug) and the Safahat category slug can differ,
    # e.g. social_sciences -> /books/categories/social.sciences/.
    url_slug = category_url.rstrip("/").split("/")[-1]
    while page <= max_pages:
        if page == 1:
            url = category_url if category_url.endswith("/") else category_url + "/"
        else:
            url = category_url.rstrip("/") + f"/{page}/"
        cache_path = raw_dir / "html" / f"{slug}_p{page}.html"
        try:
            html = fetch_text(url, cache_path, client)
        except RuntimeError:
            if page > 1:
                break
            raise
        soup = BeautifulSoup(html, "lxml")
        found: list[str] = []
        for link in soup.find_all("a", href=True):
            match = re.fullmatch(r"/books/(\d+)/", link["href"])
            if match and match.group(1) not in found:
                found.append(match.group(1))
        new_ids = [book_id for book_id in found if book_id not in ids]
        if not new_ids:
            break
        ids.extend(new_ids)
        has_next = any(
            link.get("href") == f"/books/categories/{url_slug}/{page + 1}/"
            for link in soup.find_all("a", href=True)
        )
        if not has_next:
            break
        page += 1
    return ids


def parse_book_page(html: str, book_id: str) -> dict:
    """Extract metadata, category tags and download links from a book page."""
    soup = BeautifulSoup(html, "lxml")
    article = soup.find("article", class_="book") or soup
    details = article.find("div", class_="details") or article
    title_tag = details.find("h2")
    title = title_tag.get_text(" ", strip=True) if title_tag else ""
    author_tag = details.find("div", class_="author")
    author = author_tag.get_text(" ", strip=True) if author_tag else ""

    tags = []
    tags_tag = details.find("ul", class_="tags")
    if tags_tag:
        for li in tags_tag.find_all("li"):
            link = li.find("a", href=True)
            if link and "/books/categories/" in link["href"]:
                tags.append(
                    {
                        "slug": link["href"].rstrip("/").split("/")[-1],
                        "label_ar": link.get_text(" ", strip=True),
                    }
                )

    word_count = None
    if tags_tag:
        for li in tags_tag.find_all("li"):
            text = li.get_text(" ", strip=True)
            if "كلمة" in text:
                word_count = parse_arabic_int(text)
                break

    description = ""
    content = details.find("div", class_="content")
    if content:
        first = content.find("div")
        description = (first or content).get_text(" ", strip=True)

    epub_url = pdf_url = None
    for link in article.find_all("a", href=True):
        href = link["href"]
        if href.endswith(".epub"):
            epub_url = href
        elif href.endswith(".pdf"):
            pdf_url = href
    if not epub_url:
        epub_url = f"https://downloads.hindawi.org/books/{book_id}.epub"
    if not pdf_url:
        pdf_url = f"https://downloads.hindawi.org/books/{book_id}.pdf"

    meta = soup.find("meta", attrs={"property": "og:title"})
    return {
        "book_id": str(book_id),
        "title": title or (meta.get("content", "").split("|")[0].strip() if meta else ""),
        "author": author,
        "categories": tags,
        "category_slugs": [tag["slug"] for tag in tags],
        "site_word_count": word_count,
        "description": description,
        "source_url": f"https://www.safahat.org/books/{book_id}/",
        "epub_url": epub_url,
        "pdf_url": pdf_url,
    }


def load_catalog(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_catalog(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--themes", default="config/themes.yaml", help="Theme YAML file")
    parser.add_argument("--out", default="data/raw", help="Raw data output directory")
    parser.add_argument("--delay", type=float, default=1.0, help="Minimum seconds between HTTP requests")
    parser.add_argument("--max-per-theme", type=int, default=None, help="Override per-theme download cap")
    parser.add_argument("--force", action="store_true", help="Ignore cached pages/files")
    args = parser.parse_args(argv)

    themes_path = Path(args.themes)
    if not themes_path.is_absolute():
        themes_path = ROOT / themes_path
    config = yaml.safe_load(themes_path.read_text(encoding="utf-8")) or {}
    themes = config.get("themes", config)
    raw_dir = Path(args.out)
    if not raw_dir.is_absolute():
        raw_dir = ROOT / raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "html").mkdir(parents=True, exist_ok=True)

    client = PoliteSession(delay=args.delay)
    catalog_path = raw_dir / "catalog.jsonl"
    existing = load_catalog(catalog_path)
    by_key = {(row["listed_label"], row["book_id"]): row for row in existing}
    retrieved_at = dt.date.today().isoformat()

    for slug, theme in themes.items():
        category_url = theme["category_url"]
        print(f"[{slug}] listing {category_url}")
        try:
            ids = collect_listing(slug, category_url, raw_dir, client)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        ids_path = raw_dir / f"{slug}_book_ids.txt"
        ids_path.write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
        print(f"[{slug}] {len(ids)} book IDs found -> {ids_path}")

        limit = args.max_per_theme if args.max_per_theme is not None else int(theme.get("max_books", len(ids)))
        downloaded = 0
        attempted = 0
        for book_id in ids:
            if downloaded >= limit:
                break
            attempted += 1
            key = (slug, book_id)
            existing_row = by_key.get(key)
            epub_path = raw_dir / slug / f"{book_id}.epub"
            if (
                existing_row
                and existing_row.get("status") == "downloaded"
                and epub_path.exists()
                and epub_path.stat().st_size > 1000
                and not args.force
            ):
                downloaded += 1
                continue

            page_cache = raw_dir / "html" / f"book_{book_id}.html"
            try:
                html = fetch_text(f"https://www.safahat.org/books/{book_id}/", page_cache, client, force=args.force)
                book = parse_book_page(html, book_id)
            except Exception as exc:  # noqa: BLE001 - log and continue with next book
                print(f"[{slug}] {book_id}: page error: {exc}", file=sys.stderr)
                continue

            record = {
                "listed_label": slug,
                "listed_label_ar": theme.get("ar", ""),
                "owner": theme.get("owner", ""),
                "book_id": str(book_id),
                **book,
                "retrieved_at": retrieved_at,
                "format": "epub",
                "epub_path": str(epub_path.relative_to(ROOT)) if epub_path.is_relative_to(ROOT) else str(epub_path),
                "status": "pending",
            }
            try:
                fetch_binary(book["epub_url"], epub_path, client, force=args.force)
                record["status"] = "downloaded"
                record["notes"] = ""
                downloaded += 1
            except Exception as exc:  # noqa: BLE001
                record["status"] = "download_failed"
                record["notes"] = str(exc)
                print(f"[{slug}] {book_id}: download error: {exc}", file=sys.stderr)
            by_key[key] = record
            # Persist after each book so an interrupted run is resumable.
            save_catalog(list(by_key.values()), catalog_path)
            time.sleep(0)

        theme_downloads = sum(1 for (s, _), r in by_key.items() if s == slug and r.get("status") == "downloaded")
        print(
            f"[{slug}] attempted {attempted}; downloaded in catalog {theme_downloads} "
            f"(target {limit}, category total {len(ids)})"
        )

    rows = sorted(by_key.values(), key=lambda r: (r["listed_label"], r["book_id"]))
    save_catalog(rows, catalog_path)
    print(f"Catalog saved: {catalog_path} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
