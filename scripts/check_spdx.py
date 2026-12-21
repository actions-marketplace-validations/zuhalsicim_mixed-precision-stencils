# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Verify that every tracked Python source file carries a 2-line Apache-2.0 SPDX header."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("mpstencils", "tests", "examples", "scripts")
SKIP_PARTS = {".git", ".venv", "__pycache__", "smoke-results"}


def has_valid_header(path: Path) -> bool:
    lines = path.read_text(encoding="utf-8").splitlines()[:5]
    head = "\n".join(lines)
    return "Copyright" in head and "2026 Zuhal Karadavut" in head and "SPDX-License-Identifier: Apache-2.0" in head


def main() -> int:
    missing: list[str] = []
    checked = 0
    for folder in SCAN_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if any(part in SKIP_PARTS for part in path.parts):
                continue
            checked += 1
            if not has_valid_header(path):
                missing.append(path.relative_to(ROOT).as_posix())

    if missing:
        print("Missing 2-line Apache-2.0 SPDX header in:", file=sys.stderr)
        for rel in missing:
            print(f"  - {rel}", file=sys.stderr)
        return 1

    print(f"SPDX check passed across {checked} source files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
