from __future__ import annotations

import csv
from pathlib import Path


def write_excel_friendly_csv(source_csv: str | Path, target_csv: str | Path) -> None:
    """Convert a comma CSV to UTF-8-SIG semicolon CSV for Excel regional settings."""
    source_csv = Path(source_csv)
    target_csv = Path(target_csv)
    with source_csv.open("r", encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        rows = list(reader)

    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with target_csv.open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.writer(dst, delimiter=";")
        writer.writerows(rows)
