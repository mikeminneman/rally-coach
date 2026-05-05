from rally_coach.analysis.segment_analyzer import offline_segment_analysis
from rally_coach.models import MarkerTrackSummary, SegmentMetrics, SegmentTelemetrySummary


def test_offline_segment_analysis_uses_telemetry_before_generic_metrics():
    metrics = SegmentMetrics(
        segment_index=4,
        start_time="01:00.0",
        end_time="01:15.0",
        steering_volatility_score=0.01,
        road_motion_intensity=0.1,
        review_priority_score=0.5,
    )
    telemetry = SegmentTelemetrySummary(
        segment_index=4,
        start_time="01:00.0",
        end_time="01:15.0",
        sample_count=15,
        start_speed_kmh=140,
        end_speed_kmh=80,
        speed_delta_kmh=-60,
        gears_seen=[5, 4, 3],
        gear_changes=2,
        marker_tracks=[
            MarkerTrackSummary(color="red", first_x=0.2, last_x=0.25, delta_x=0.05, coverage_ratio=1.0, mean_confidence=0.9)
        ],
    )

    analysis = offline_segment_analysis(metrics, telemetry)

    assert analysis.observed_patterns[0].category == "braking"
    assert "speed=140->80km/h" in analysis.observed_patterns[0].evidence
    assert "OpenAI analysis was not run" in analysis.summary


def test_offline_segment_analysis_reports_marker_evidence_when_reliable():
    metrics = SegmentMetrics(
        segment_index=5,
        start_time="01:15.0",
        end_time="01:30.0",
        overlay_change_score=0.02,
        review_priority_score=0.4,
    )
    telemetry = SegmentTelemetrySummary(
        segment_index=5,
        start_time="01:15.0",
        end_time="01:30.0",
        sample_count=15,
        marker_tracks=[
            MarkerTrackSummary(color="yellow", first_x=0.1, last_x=0.3, delta_x=0.2, coverage_ratio=1.0, mean_confidence=0.85, trend="gaining")
        ],
    )

    analysis = offline_segment_analysis(metrics, telemetry)

    assert analysis.observed_patterns[0].category == "ghost_delta"
    assert "yellow_marker_delta=+0.200" in analysis.observed_patterns[0].evidence
