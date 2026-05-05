from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def create_clip(video: Path, start: float, duration: float, out: Path) -> None:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg is not available. Install ffmpeg and make sure it is on PATH.")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video),
        "-t",
        f"{duration:.3f}",
        "-c",
        "copy",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

