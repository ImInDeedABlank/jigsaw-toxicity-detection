"""Copy a DOCX while removing Word's auto-update-fields flag.

`python-docx` writes `<w:updateFields w:val="true"/>` into settings.xml when the
report builder wants the table of contents refreshed on open.  In Word UI that
is a convenience; in Word COM automation it can block on an invisible modal
dialog (observed on this report), so the PDF exporter works on a copy with the
flag removed and refreshes the fields explicitly instead.

    python scripts/strip_update_fields.py input.docx output.docx
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path


def strip(source: Path, destination: Path) -> int:
    if not source.is_file():
        raise SystemExit(f"missing input: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as zin, zipfile.ZipFile(
        destination, "w", zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/settings.xml":
                text = data.decode("utf-8")
                text = re.sub(r"<w:updateFields[^>]*/>", "", text)
                data = text.encode("utf-8")
            zout.writestr(item, data)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    raise SystemExit(strip(Path(sys.argv[1]), Path(sys.argv[2])))
