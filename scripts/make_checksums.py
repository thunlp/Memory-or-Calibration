#!/usr/bin/env python3
"""Write SHA256SUMS for every file git would ship (run inside the git checkout)."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "SHA256SUMS"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    # Hash exactly what git would ship: tracked files plus new files that are
    # not ignored (so the list is right before `git add`), never local build
    # products, virtualenvs or caches.
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout.decode().split("\0")
    files = sorted({name for name in listed if name and name != "SHA256SUMS" and (ROOT / name).is_file()})
    lines = [f"{digest(ROOT / name)}  {name}" for name in files]
    DEST.write_text("\n".join(lines) + "\n")
    print(f"{DEST}: {len(lines)} files")


if __name__ == "__main__":
    main()
