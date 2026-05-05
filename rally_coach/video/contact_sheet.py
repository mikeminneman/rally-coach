from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_contact_sheet(frames: list[np.ndarray], labels: list[str] | None = None, max_width: int = 1600) -> np.ndarray:
    if not frames:
        raise ValueError("Cannot build contact sheet without frames")
    count = len(frames)
    cols = min(5, count)
    rows = int(np.ceil(count / cols))
    cell_w = max(220, max_width // cols)
    resized = []
    for i, frame in enumerate(frames):
        ratio = cell_w / frame.shape[1]
        cell_h = max(120, int(frame.shape[0] * ratio))
        image = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        if labels:
            cv2.rectangle(image, (0, 0), (120, 26), (0, 0, 0), -1)
            cv2.putText(image, labels[i], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        resized.append(image)
    cell_h = max(img.shape[0] for img in resized)
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)
    for i, image in enumerate(resized):
        y = (i // cols) * cell_h
        x = (i % cols) * cell_w
        sheet[y : y + image.shape[0], x : x + image.shape[1]] = image
    return sheet


def save_contact_sheet(frames: list[np.ndarray], out: Path, labels: list[str] | None = None, max_width: int = 1600, quality: int = 85) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet = make_contact_sheet(frames, labels=labels, max_width=max_width)
    cv2.imwrite(str(out), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return out

