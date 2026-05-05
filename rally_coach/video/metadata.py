from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2

from rally_coach.models import VideoMetadata
from rally_coach.utils.ffmpeg import ffprobe_available


def read_metadata(video: Path) -> VideoMetadata:
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0
    cap.release()
    codec = None
    if ffprobe_available():
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "json",
                    str(video),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            streams = json.loads(result.stdout).get("streams", [])
            codec = streams[0].get("codec_name") if streams else None
        except Exception:
            codec = None
    return VideoMetadata(path=video, width=width, height=height, fps=fps, frame_count=frame_count, duration_seconds=duration, codec=codec)

