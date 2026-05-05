import cv2
import numpy as np

from rally_coach.video.road_geometry import (
    draw_coarse_corridor_overlay,
    estimate_coarse_drivable_corridor,
)


def _synthetic_trapezoid_road(width: int = 320, height: int = 180) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (45, 95, 45)
    cv2.rectangle(frame, (0, 0), (width, int(height * 0.45)), (155, 160, 170), -1)

    road = np.array(
        [
            (int(width * 0.42), int(height * 0.45)),
            (int(width * 0.58), int(height * 0.45)),
            (int(width * 0.88), height - 1),
            (int(width * 0.12), height - 1),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [road], (84, 84, 84))
    cv2.line(frame, road[0], road[3], (190, 190, 190), 2)
    cv2.line(frame, road[1], road[2], (190, 190, 190), 2)
    return frame


def test_estimates_coarse_edges_for_trapezoid_road_shape():
    estimate = estimate_coarse_drivable_corridor(_synthetic_trapezoid_road())

    assert estimate.confidence > 0.45
    assert estimate.center_offset is not None
    assert abs(estimate.center_offset) < 0.12
    assert estimate.road_width_ratio is not None
    assert 0.45 < estimate.road_width_ratio < 0.85

    valid = [band for band in estimate.bands if band.left_x is not None and band.right_x is not None]
    assert len(valid) >= 4
    assert valid[-1].left_x < valid[0].left_x
    assert valid[-1].right_x > valid[0].right_x
    assert estimate.to_dict()["bands"][0]["y_ratio"] == estimate.bands[0].y_ratio


def test_blank_frame_has_low_confidence_and_no_edges():
    blank = np.zeros((180, 320, 3), dtype=np.uint8)

    estimate = estimate_coarse_drivable_corridor(blank)

    assert estimate.confidence == 0.0
    assert estimate.center_offset is None
    assert estimate.road_width_ratio is None
    assert all(band.left_x is None and band.right_x is None for band in estimate.bands)


def test_overlay_keeps_frame_dimensions():
    frame = _synthetic_trapezoid_road()
    estimate = estimate_coarse_drivable_corridor(frame)

    overlay = draw_coarse_corridor_overlay(frame, estimate)

    assert overlay.shape == frame.shape
    assert overlay.dtype == frame.dtype
    assert np.any(overlay != frame)
