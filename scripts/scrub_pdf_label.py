"""Remove the organisation sensitivity-label banner from an exported PDF.

Word in this environment stamps an information-protection label ("Public - عام")
into the header and footer of every page it exports, and the label cannot be
disabled from the document itself.  The DOCX is clean; only the PDF export needs
scrubbing, which is done here by redacting the label text (white boxes over the
label rectangles, then permanently applying the redactions).

    python scripts/scrub_pdf_label.py input.pdf output.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

LABELS = ("Public - عام", "Public", "عام")


def scrub(source: Path, destination: Path) -> int:
    document = pymupdf.open(source)
    removed = 0
    for page in document:
        rectangles = []
        for label in LABELS:
            rectangles.extend(page.search_for(label))
        for rectangle in rectangles:
            page.add_redact_annot(rectangle, fill=(1, 1, 1))
            removed += 1
        if rectangles:
            page.apply_redactions()
    document.save(destination, garbage=4, deflate=True)
    document.close()
    print(f"scrubbed {removed} label fragments -> {destination}")
    return removed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    scrub(Path(sys.argv[1]), Path(sys.argv[2]))
