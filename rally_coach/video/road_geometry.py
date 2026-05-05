from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class CoarseRoadBand:
    """Coarse visual road-edge estimate at one vertical band."""

    y_ratio: float
    y: int
    left_x: int | None
    right_x: int | None
    confidence: float


@dataclass(frozen=True)
class CoarseRoadGeometry:
    """Coarse visual drivable-corridor estimate from a single road-view frame."""

    image_width: int
    image_height: int
    bands: list[CoarseRoadBand]
    center_offset: float | None
    road_width_ratio: float | None
    confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_BAND_RATIOS = (0.55, 0.65, 0.75, 0.85, 0.93)


def estimate_coarse_drivable_corridor(
    frame_bgr: np.ndarray,
    band_ratios: Iterable[float] = DEFAULT_BAND_RATIOS,
) -> CoarseRoadGeometry:
    """Estimate a coarse visual drivable corridor from a BGR road-view frame.

    This is intentionally heuristic and video-only: it estimates broad visual
    left/right road boundaries, not lane position, exact telemetry, or true
    vehicle pose.
    """

    _validate_bgr_frame(frame_bgr)
    height, width = frame_bgr.shape[:2]
    ratios = tuple(float(r) for r in band_ratios)

    contrast = _frame_contrast_score(frame_bgr)
    if contrast < 0.03:
        bands = [_empty_band(r, width, height) for r in ratios]
        return CoarseRoadGeometry(width, height, bands, None, None, 0.0)

    mask = _coarse_road_mask(frame_bgr)
    bands = [_estimate_band(mask, r) for r in ratios]
    valid_bands = [band for band in bands if band.left_x is not None and band.right_x is not None]

    if not valid_bands:
        return CoarseRoadGeometry(width, height, bands, None, None, 0.0)

    lower_bands = valid_bands[len(valid_bands) // 2 :] or valid_bands
    lower_centers = [((band.left_x or 0) + (band.right_x or 0)) / 2.0 for band in lower_bands]
    lower_widths = [(band.right_x or 0) - (band.left_x or 0) for band in lower_bands]
    center_x = float(np.median(lower_centers))
    road_width = float(np.median(lower_widths))

    center_offset = _clamp((center_x - (width / 2.0)) / (width / 2.0), -1.0, 1.0)
    road_width_ratio = _clamp(road_width / float(width), 0.0, 1.0)

    band_score = len(valid_bands) / max(1, len(bands))
    shape_score = _corridor_shape_score(valid_bands)
    width_score = _width_score(road_width_ratio)
    confidence = _clamp(0.45 * band_score + 0.30 * shape_score + 0.25 * width_score, 0.0, 1.0)
    confidence = _clamp(confidence * min(1.0, contrast / 0.18), 0.0, 1.0)

    return CoarseRoadGeometry(width, height, bands, center_offset, road_width_ratio, confidence)


def draw_coarse_corridor_overlay(
    frame_bgr: np.ndarray,
    estimate: CoarseRoadGeometry,
    *,
    color: tuple[int, int, int] = (0, 220, 255),
) -> np.ndarray:
    """Draw a debug overlay for a coarse visual corridor estimate."""

    _validate_bgr_frame(frame_bgr)
    overlay = frame_bgr.copy()
    valid = [band for band in estimate.bands if band.left_x is not None and band.right_x is not None]

    if len(valid) >= 2:
        left_points = np.array([(band.left_x, band.y) for band in valid], dtype=np.int32)
        right_points = np.array([(band.right_x, band.y) for band in valid], dtype=np.int32)
        polygon = np.vstack([left_points, right_points[::-1]])
        shaded = overlay.copy()
        cv2.fillPoly(shaded, [polygon], color)
        overlay = cv2.addWeighted(shaded, 0.20, overlay, 0.80, 0.0)
        cv2.polylines(overlay, [left_points], False, color, 2, cv2.LINE_AA)
        cv2.polylines(overlay, [right_points], False, color, 2, cv2.LINE_AA)

    for band in valid:
        cv2.circle(overlay, (int(band.left_x), band.y), 4, color, -1, cv2.LINE_AA)
        cv2.circle(overlay, (int(band.right_x), band.y), 4, color, -1, cv2.LINE_AA)
        center = int(round((int(band.left_x) + int(band.right_x)) / 2.0))
        cv2.circle(overlay, (center, band.y), 3, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.putText(
        overlay,
        f"coarse road confidence {estimate.confidence:.2f}",
        (12, max(24, int(frame_bgr.shape[0] * 0.08))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def _validate_bgr_frame(frame_bgr: np.ndarray) -> None:
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR frame with shape (height, width, 3).")
    if frame_bgr.shape[0] < 8 or frame_bgr.shape[1] < 8:
        raise ValueError("Frame is too small for coarse road geometry estimation.")


def _frame_contrast_score(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return _clamp(float(np.std(gray)) / 80.0, 0.0, 1.0)


def _coarse_road_mask(frame_bgr: np.ndarray) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    patch_half_w = max(6, width // 24)
    patch_half_h = max(4, height // 40)
    seed_x1 = max(0, width // 2 - patch_half_w)
    seed_x2 = min(width, width // 2 + patch_half_w)
    seed_y = int(height * 0.82)
    seed_y1 = max(0, seed_y - patch_half_h)
    seed_y2 = min(height, seed_y + patch_half_h)
    seed = np.median(lab[seed_y1:seed_y2, seed_x1:seed_x2].reshape(-1, 3), axis=0)

    distance = np.linalg.norm(lab - seed, axis=2)
    threshold = max(18.0, min(42.0, float(np.percentile(distance[int(height * 0.55) :, :], 42))))
    mask = (distance <= threshold).astype(np.uint8) * 255
    mask[: int(height * 0.42), :] = 0

    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return _largest_bottom_component(mask)


def _largest_bottom_component(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape[:2]
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if labels_count <= 1:
        return np.zeros_like(mask)

    center_label = labels[min(height - 1, int(height * 0.88)), width // 2]
    if center_label > 0:
        chosen = int(center_label)
    else:
        chosen = 0
        best_score = 0.0
        bottom_y = int(height * 0.72)
        for label in range(1, labels_count):
            area = float(stats[label, cv2.CC_STAT_AREA])
            if area < width * height * 0.01:
                continue
            component = labels == label
            bottom_pixels = float(np.count_nonzero(component[bottom_y:, :]))
            score = area + bottom_pixels * 3.0
            if score > best_score:
                chosen = label
                best_score = score

    if chosen <= 0:
        return np.zeros_like(mask)
    return ((labels == chosen).astype(np.uint8)) * 255


def _estimate_band(mask: np.ndarray, y_ratio: float) -> CoarseRoadBand:
    height, width = mask.shape[:2]
    y_ratio = _clamp(y_ratio, 0.0, 1.0)
    y = int(round((height - 1) * y_ratio))
    half_band = max(1, height // 120)
    y1 = max(0, y - half_band)
    y2 = min(height, y + half_band + 1)
    row = np.any(mask[y1:y2, :] > 0, axis=0)

    runs = _true_runs(row)
    if not runs:
        return CoarseRoadBand(y_ratio, y, None, None, 0.0)

    center_x = width / 2.0
    run = min(runs, key=lambda pair: (0 if pair[0] <= center_x <= pair[1] else 1, abs(((pair[0] + pair[1]) / 2.0) - center_x)))
    left, right = run
    run_width = right - left + 1
    if run_width < max(8, int(width * 0.08)):
        return CoarseRoadBand(y_ratio, y, None, None, 0.0)

    confidence = _clamp(run_width / max(1.0, width * 0.55), 0.15, 1.0)
    return CoarseRoadBand(y_ratio, y, int(left), int(right), confidence)


def _true_runs(values: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, active in enumerate(values):
        if active and start is None:
            start = index
        elif not active and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(values) - 1))
    return runs


def _corridor_shape_score(bands: list[CoarseRoadBand]) -> float:
    widths = [float((band.right_x or 0) - (band.left_x or 0)) for band in bands]
    if len(widths) < 2:
        return 0.4
    wider_toward_bottom = sum(1 for prev, current in zip(widths, widths[1:]) if current >= prev * 0.85)
    return _clamp(wider_toward_bottom / max(1, len(widths) - 1), 0.0, 1.0)


def _width_score(width_ratio: float) -> float:
    if width_ratio < 0.12 or width_ratio > 0.98:
        return 0.2
    if 0.25 <= width_ratio <= 0.90:
        return 1.0
    return 0.6


def _empty_band(y_ratio: float, width: int, height: int) -> CoarseRoadBand:
    del width
    y_ratio = _clamp(float(y_ratio), 0.0, 1.0)
    return CoarseRoadBand(y_ratio, int(round((height - 1) * y_ratio)), None, None, 0.0)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))
