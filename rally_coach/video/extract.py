from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rally_coach.models import Segment


def read_frame_at(video: Path, seconds: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at {seconds:.2f}s")
    return frame


def sample_segment_frames(video: Path, segment: Segment, sample_fps: float) -> list[tuple[float, np.ndarray]]:
    times = []
    t = segment.start_seconds
    step = 1.0 / sample_fps
    while t < segment.end_seconds:
        times.append(t)
        t += step
    if not times:
        times = [segment.start_seconds]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    frames: list[tuple[float, np.ndarray]] = []
    for seconds in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, frame = cap.read()
        if ok:
            frames.append((seconds, frame))
    cap.release()
    return frames


def save_frames(frames: list[tuple[float, np.ndarray]], out_dir: Path, prefix: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx, (_, frame) in enumerate(frames):
        path = out_dir / f"{prefix}_{idx:03d}.jpg"
        cv2.imwrite(str(path), frame)
        paths.append(path)
    return paths

