from __future__ import annotations

from datetime import datetime
from pathlib import Path


def create_run_dir(out: Path | None = None) -> Path:
    run_dir = out or Path("output") / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for child in [
        "assets/frames",
        "assets/contact_sheets",
        "assets/crops",
        "assets/clips",
        "assets/thumbnails",
        "cache",
    ]:
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    return run_dir

