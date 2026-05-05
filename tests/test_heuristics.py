import cv2
import numpy as np

from rally_coach.analysis.heuristics import compute_metrics, enrich_metrics_with_telemetry
from rally_coach.app import _needs_second_pass
from rally_coach.models import MarkerTrackSummary, Segment, SegmentTelemetrySummary


def _road_frame(width: int = 320, height: int = 180, offset: int = 0) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (45, 95, 45)
    frame[: int(height * 0.45), :] = (150, 150, 160)
    road = np.array(
        [
            (int(width * 0.43) + offset, int(height * 0.45)),
            (int(width * 0.57) + offset, int(height * 0.45)),
            (int(width * 0.86) + offset, height - 1),
            (int(width * 0.14) + offset, height - 1),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [road], (82, 82, 82))
    return frame


def test_compute_metrics_includes_coarse_road_geometry_scores():
    segment = Segment(segment_index=0, start_seconds=0, end_seconds=15)
    road_frames = [_road_frame(offset=-10), _road_frame(offset=0), _road_frame(offset=10)]
    input_frames = [np.zeros((90, 160, 3), dtype=np.uint8) for _ in range(3)]
    progress_frames = [np.zeros((40, 160, 3), dtype=np.uint8) for _ in range(3)]

    metrics = compute_metrics(segment, road_frames, input_frames, progress_frames)

    assert metrics.road_corridor_confidence > 0.2
    assert metrics.road_width_usage_score > 0
    assert metrics.lateral_drift_score > 0


def test_enrich_metrics_with_telemetry_boosts_priority_and_records_reason():
    segment = Segment(segment_index=2, start_seconds=30, end_seconds=45)
    metrics = compute_metrics(
        segment,
        [_road_frame(), _road_frame()],
        [np.zeros((90, 160, 3), dtype=np.uint8) for _ in range(2)],
        [np.zeros((40, 160, 3), dtype=np.uint8) for _ in range(2)],
    )
    base_priority = metrics.review_priority_score
    summaries = [
        SegmentTelemetrySummary(
            segment_index=2,
            start_time="00:30.0",
            end_time="00:45.0",
            sample_count=15,
            speed_delta_kmh=-60,
            steering_reversal_count=4,
            gear_changes=4,
            marker_tracks=[
                MarkerTrackSummary(color="green", delta_x=0.2, coverage_ratio=1.0, mean_confidence=0.9)
            ],
        )
    ]

    enrich_metrics_with_telemetry([metrics], summaries)

    assert metrics.review_priority_score > base_priority
    assert metrics.telemetry_priority_score > 0
    assert "large_speed_drop" in metrics.ranking_reason
    assert _needs_second_pass(metrics)
