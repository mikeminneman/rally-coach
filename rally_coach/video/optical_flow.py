from __future__ import annotations

import cv2
import numpy as np


def mean_abs_diff(frames: list[np.ndarray]) -> float:
    if len(frames) < 2:
        return 0.0
    diffs = []
    prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diffs.append(float(np.mean(cv2.absdiff(prev, gray))) / 255.0)
        prev = gray
    return float(np.mean(diffs)) if diffs else 0.0


def optical_flow_intensity(frames: list[np.ndarray]) -> float:
    if len(frames) < 2:
        return 0.0
    values = []
    prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 2, 15, 2, 5, 1.1, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        values.append(float(np.mean(mag)))
        prev = gray
    if not values:
        return 0.0
    return min(1.0, float(np.mean(values)) / 20.0)

