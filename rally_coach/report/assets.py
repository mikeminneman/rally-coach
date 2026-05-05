from __future__ import annotations

from pathlib import Path


def relative_to_report(path: Path, report_dir: Path) -> str:
    try:
        return path.relative_to(report_dir).as_posix()
    except ValueError:
        return path.as_posix()

