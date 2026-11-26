"""Read heading page numbers from the report PDF for a pre-rendered TOC.

The DOCX report uses a static table of contents (Word's auto-update-fields flag
blocks COM automation and prompts the reader).  Page numbers therefore have to
be discovered from a first PDF pass and baked into the second DOCX build.

    python scripts/read_pdf_toc.py --pdf first_pass.pdf \\
        --source report/report_full.md --out report/toc_pages.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent


def parse_entries(source: Path) -> list[str]:
    entries: list[str] = []
    for raw in source.read_text(encoding="utf-8").splitlines():
        line = raw.strip().lstrip("\ufeff")
        if line.startswith("### "):
            entries.append(line[4:].strip())
        elif line.startswith("## "):
            entries.append(line[3:].strip())
        elif line.startswith("# "):
            entries.append(line[2:].strip())
    return entries


def find_body_start(document: pymupdf.Document) -> int:
    """First page that contains the abstract body (i.e. after the TOC)."""
    for index in range(len(document)):
        text = document[index].get_text()
        if "Online moderators need both a decision" in text:
            return index
    return 0


def locate_page(document: pymupdf.Document, heading: str, start: int) -> int | None:
    needles = [heading]
    if len(heading) > 40:
        needles.append(heading[:40])
    for page_index in range(start, len(document)):
        page = document[page_index]
        for needle in needles:
            if page.search_for(needle):
                return page_index + 1
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    document = pymupdf.open(args.pdf)
    start = find_body_start(document)
    entries = parse_entries(args.source)
    pages: dict[str, int] = {}
    missing: list[str] = []
    for heading in entries:
        page = locate_page(document, heading, start)
        if page is None:
            missing.append(heading)
        else:
            pages[heading] = page
    args.out.write_text(json.dumps(pages, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"resolved {len(pages)}/{len(entries)} headings -> {args.out}")
    if missing:
        print("WARNING: could not locate:", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
