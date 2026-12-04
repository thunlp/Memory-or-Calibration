#!/usr/bin/env python3
"""Inventory checked-in result files and their row counts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PER = ROOT / "results/per_sample"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries = []
    for path in sorted(PER.rglob("*.jsonl")):
        line_count = sum(1 for line in path.read_text().splitlines() if line.strip())
        entries.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "rows": line_count,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "root": "results/per_sample",
        "n_files": len(entries),
        "total_rows": sum(item["rows"] for item in entries),
        "files": entries,
    }
    (PER / "MANIFEST.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"files": payload["n_files"], "rows": payload["total_rows"]}))


if __name__ == "__main__":
    main()
