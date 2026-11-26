"""Assemble the final report source: prose + generated tables + inventory.

`report/report.md` holds the hand-written body (with the Results sections that
reference the frozen artifacts), `report/tail.md` holds the sections after
Results (Related Work, Conclusion, References, AI disclosure, appendices).
`results/FINAL_TABLES.md` holds every table regenerated from `results/*.json` by
`scripts/report_artifacts.py`, including the Appendix B run inventory.

This script stitches the three together into `report/report_full.md`, appends
the generated run inventory to Appendix B, and refuses to build if any
``{{TOKEN}}`` placeholder or ``PLACEHOLDER`` marker is left:

    python scripts/fill_report_numbers.py
    python scripts/assemble_report.py
    python scripts/build_report_docx.py --source report/report_full.md
    pwsh scripts/docx_to_pdf.ps1
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
BODY = REPORT / "report.md"
TAIL = REPORT / "tail.md"
TABLES = ROOT / "results" / "FINAL_TABLES.md"
OUTPUT = REPORT / "report_full.md"

INVENTORY_HEADING = "## Run inventory (Appendix B)"


def extract_inventory() -> str:
    if not TABLES.is_file():
        raise SystemExit(f"missing {TABLES}; run scripts/report_artifacts.py first")
    text = TABLES.read_text(encoding="utf-8")
    start = text.find(INVENTORY_HEADING)
    if start < 0:
        raise SystemExit(f"{TABLES} has no '{INVENTORY_HEADING}' section")
    inventory = text[start:].splitlines()
    # Drop the heading itself (Appendix B already has one) and the blank line
    # after it; keep the intro paragraph and the table.
    lines = inventory[1:]
    while lines and not lines[0].strip():
        lines.pop(0)
    body = "\n".join(lines).strip()
    if not body:
        raise SystemExit("run inventory is empty")
    return body


def check_clean(text: str) -> None:
    tokens = sorted(set(re.findall(r"\{\{[A-Z0-9_]+\}\}", text)))
    placeholders = [line for line in text.splitlines() if "PLACEHOLDER" in line]
    problems = []
    if tokens:
        problems.append(f"unfilled tokens: {tokens}")
    if placeholders:
        problems.append(f"leftover placeholder markers: {placeholders}")
    if problems:
        raise SystemExit("report assembly failed:\n  " + "\n  ".join(problems))


def main() -> int:
    for path in (BODY, TAIL):
        if not path.is_file():
            raise SystemExit(f"missing report source: {path}")

    body = BODY.read_text(encoding="utf-8").rstrip() + "\n"
    tail = TAIL.read_text(encoding="utf-8").rstrip() + "\n"

    # Append the generated inventory under the Appendix B heading in the tail.
    inventory = extract_inventory()
    if "Appendix B. Run inventory" not in tail:
        raise SystemExit("tail.md has no 'Appendix B. Run inventory' section")
    tail = tail.rstrip() + "\n\n" + inventory + "\n"

    combined = body + "\n" + tail
    check_clean(combined)
    OUTPUT.write_text(combined, encoding="utf-8")
    words = len(re.findall(r"\w+", combined))
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes, ~{words:,} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
