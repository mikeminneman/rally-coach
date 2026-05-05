from rally_coach.models import TelemetrySample
from rally_coach.models import Segment
from rally_coach.analysis.evidence import summarize_segment_telemetry, write_segment_telemetry_summaries_csv
import json

from rally_coach.video.telemetry import (
    _abs_icon_state,
    _frame_quality,
    _normalize_asymmetric,
    _normalize_centered,
    _normalize_range,
    _postprocess_samples,
    _rolling_median,
    write_telemetry_diagnostics,
)
from rally_coach.config import load_config


def test_visual_normalization_helpers():
    assert _normalize_range(0.76, 0.62, 0.90) == 0.5
    assert _normalize_range(1.2, 0.0, 0.7) == 1.0
    assert _normalize_centered(0.5, center=0.5, half_range=0.35) == 0.0
    assert _normalize_centered(0.15, center=0.5, half_range=0.35) == -1.0
    assert _normalize_asymmetric(0.25, left=0.2, center=0.5, right=0.8) == -0.83333
    assert _normalize_asymmetric(0.65, left=0.2, center=0.5, right=0.8) == 0.5


def test_telemetry_postprocess_rejects_impossible_spikes():
    samples = [
        TelemetrySample(time_seconds=0, speed_kmh=100, speed_confidence=0.9, rpm=5000, rpm_confidence=0.9),
        TelemetrySample(time_seconds=1, speed_kmh=440, speed_confidence=0.9, rpm=12000, rpm_confidence=0.9),
        TelemetrySample(time_seconds=2, speed_kmh=102, speed_confidence=0.9, rpm=5100, rpm_confidence=0.9),
    ]
    _postprocess_samples(samples, 1.0)
    assert samples[1].speed_kmh is None
    assert samples[1].rpm is None
    assert samples[1].speed_confidence <= 0.25


def test_telemetry_postprocess_gates_very_low_quality_samples():
    samples = [
        TelemetrySample(time_seconds=0, frame_quality_score=0.1, gear=3, speed_kmh=120, rpm=6000, gear_confidence=0.9, speed_confidence=0.9, rpm_confidence=0.9),
    ]
    _postprocess_samples(samples, 1.0)
    assert samples[0].gear is None
    assert samples[0].speed_kmh is None
    assert samples[0].rpm is None
    assert samples[0].speed_confidence <= 0.2


def test_postprocess_calibrates_visual_normalized_fields():
    samples = []
    for i in range(30):
        samples.append(TelemetrySample(
            time_seconds=i,
            steering_visual_x=0.25 + i * 0.01,
            steering_visual_confidence=0.8,
            turbo_visual_fraction=0.1 + i * 0.01,
            rpm_arc_fraction=0.7 + i * 0.002,
            rpm=3000 + i * 100,
            rpm_confidence=0.9,
        ))
    _postprocess_samples(samples, 1.0)
    assert samples[0].steering_normalized is not None
    assert samples[-1].turbo_normalized is not None
    assert samples[-1].rpm_arc_normalized is not None


def test_marker_tracks_are_smoothed_and_gapped():
    samples = [
        TelemetrySample(time_seconds=0, red_marker_x=0.1, red_marker_confidence=0.8, yellow_marker_x=0.5, yellow_marker_confidence=0.7),
        TelemetrySample(time_seconds=1, red_marker_x=0.2, red_marker_confidence=0.8, yellow_marker_x=0.4, yellow_marker_confidence=0.7),
        TelemetrySample(time_seconds=2, red_marker_x=0.9, red_marker_confidence=0.8, yellow_marker_x=0.3, yellow_marker_confidence=0.7),
    ]
    _postprocess_samples(samples, 1.0)
    assert samples[1].red_marker_x_smoothed is not None
    assert samples[1].red_yellow_marker_gap is not None
    assert samples[1].red_yellow_marker_gap_confidence == 0.7


def test_rolling_median_handles_missing_values():
    assert _rolling_median([0.1, None, 0.3], 3)[1] == 0.2


def test_abs_icon_state_reports_confidence():
    import numpy as np

    cluster = np.zeros((100, 100, 3), dtype=np.uint8)
    cluster[50:60, 60:75] = 255
    active, confidence = _abs_icon_state(cluster)
    assert active is True
    assert confidence > 0


def test_frame_quality_flags_blank_road_frame():
    import numpy as np

    config = load_config(None)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    score, flags = _frame_quality(frame, config)
    assert score < 0.2
    assert "dark_or_transition" in flags


def test_write_telemetry_diagnostics():
    from pathlib import Path

    path = Path("output") / "test_telemetry_diagnostics.json"
    write_telemetry_diagnostics(path, [TelemetrySample(time_seconds=0, gear=1, gear_confidence=0.9)])
    data = json.loads(path.read_text())
    assert data["sample_count"] == 1
    assert data["coverage"]["gear"] == 1
    path.unlink(missing_ok=True)


def test_segment_telemetry_summary_notes_speed_and_gears():
    segment = Segment(segment_index=0, start_seconds=0, end_seconds=3)
    samples = [
        TelemetrySample(time_seconds=0, speed_kmh=140, gear=4, steering_normalized=-0.5, red_marker_x_smoothed=0.2, red_marker_confidence=0.8),
        TelemetrySample(time_seconds=1, speed_kmh=100, gear=3, steering_normalized=0.5, red_marker_x_smoothed=0.3, red_marker_confidence=0.8),
        TelemetrySample(time_seconds=2, speed_kmh=60, gear=2, steering_normalized=-0.5, red_marker_x_smoothed=0.4, red_marker_confidence=0.8),
    ]
    summary = summarize_segment_telemetry(segment, samples)
    assert summary.speed_delta_kmh == -80
    assert summary.gear_changes == 2
    assert summary.marker_tracks[0].delta_x == 0.2
    assert summary.marker_tracks[0].coverage_ratio == 1.0
    assert summary.marker_tracks[0].trend == "gaining"
    assert summary.notes


def test_write_segment_telemetry_summaries_csv():
    from pathlib import Path

    segment = Segment(segment_index=0, start_seconds=0, end_seconds=2)
    summary = summarize_segment_telemetry(segment, [
        TelemetrySample(time_seconds=0, speed_kmh=80, red_marker_x_smoothed=0.1, red_marker_confidence=0.7),
        TelemetrySample(time_seconds=1, speed_kmh=90, red_marker_x_smoothed=0.15, red_marker_confidence=0.8),
    ])
    path = Path("output") / "test_segment_telemetry_summaries.csv"
    write_segment_telemetry_summaries_csv(path, [summary])
    text = path.read_text(encoding="utf-8")
    assert "red_marker_delta_x" in text
    assert "gaining" in text
    path.unlink(missing_ok=True)
