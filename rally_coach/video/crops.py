from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rally_coach.models import CropConfig, CropSet


def crop_frame(frame: np.ndarray, crop: CropConfig) -> np.ndarray:
    height, width = frame.shape[:2]
    x, y, w, h = crop.to_pixels(width, height)
    return frame[y : y + h, x : x + w]


def save_crop_previews(frame: np.ndarray, crops: CropSet, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, crop in crops.model_dump().items():
        image = crop_frame(frame, CropConfig.model_validate(crop))
        path = out_dir / f"{name}.jpg"
        cv2.imwrite(str(path), image)
        paths[name] = path
    return paths


def draw_crop_overlay(frame: np.ndarray, crops: CropSet) -> np.ndarray:
    preview = frame.copy()
    colors = {
        "inputs_overlay": (0, 220, 255),
        "top_progress_overlay": (255, 80, 80),
        "road_view": (80, 255, 120),
        "dashboard_overlay": (255, 255, 255),
    }
    height, width = preview.shape[:2]
    for name, crop in crops.model_dump().items():
        x, y, w, h = CropConfig.model_validate(crop).to_pixels(width, height)
        color = colors.get(name, (220, 220, 220))
        cv2.rectangle(preview, (x, y), (x + w, y + h), color, 3)
        cv2.putText(preview, name, (x + 8, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return preview
