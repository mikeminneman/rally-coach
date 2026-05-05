from __future__ import annotations

from rally_coach.models import Segment, SegmentMetrics, SegmentTelemetrySummary
from rally_coach.video.optical_flow import mean_abs_diff, optical_flow_intensity
from rally_coach.video.road_geometry import estimate_coarse_drivable_corridor


def compute_metrics(segment: Segment, road_frames, input_frames, progress_frames) -> SegmentMetrics:
    steering_volatility = mean_abs_diff(input_frames)
    overlay_change = mean_abs_diff(progress_frames)
    road_motion = optical_flow_intensity(road_frames)
    visual_instability = mean_abs_diff(road_frames)
    road_geometry = _road_geometry_scores(road_frames)
    rapid_reversal = min(1.0, steering_volatility * 1.6)
    brake_activity = min(1.0, steering_volatility * 0.85)
    throttle_activity = min(1.0, steering_volatility * 0.75)
    hesitation = max(0.0, steering_volatility * 0.9 - road_motion * 0.45 + road_geometry["lateral_drift"] * 0.15)
    ghost_delta = overlay_change
    priority = (
        steering_volatility * 2.0
        + rapid_reversal * 1.3
        + hesitation * 1.4
        + road_motion * 0.9
        + visual_instability * 0.8
        + ghost_delta * 0.7
        + road_geometry["lateral_drift"] * 0.8
        + road_geometry["center_offset"] * 0.35
    )
    return SegmentMetrics(
        segment_index=segment.segment_index,
        start_time=segment.time_range.split("-")[0],
        end_time=segment.time_range.split("-")[1],
        steering_volatility_score=round(steering_volatility, 4),
        brake_activity_score=round(brake_activity, 4),
        throttle_activity_score=round(throttle_activity, 4),
        rapid_steering_reversal_score=round(rapid_reversal, 4),
        road_motion_intensity=round(road_motion, 4),
        visual_instability_score=round(visual_instability, 4),
        road_center_offset_score=round(road_geometry["center_offset"], 4),
        lateral_drift_score=round(road_geometry["lateral_drift"], 4),
        road_width_usage_score=round(road_geometry["width_usage"], 4),
        road_corridor_confidence=round(road_geometry["confidence"], 4),
        hesitation_score=round(hesitation, 4),
        overlay_change_score=round(overlay_change, 4),
        ghost_delta_visual_score=round(ghost_delta, 4),
        ranking_reason="vision_motion",
        review_priority_score=round(priority, 4),
    )


def enrich_metrics_with_telemetry(metrics: list[SegmentMetrics], summaries: list[SegmentTelemetrySummary]) -> list[SegmentMetrics]:
    summaries_by_index = {summary.segment_index: summary for summary in summaries}
    for metric in metrics:
        summary = summaries_by_index.get(metric.segment_index)
        if not summary:
            continue
        score, reasons = _telemetry_priority(summary)
        metric.telemetry_priority_score = round(score, 4)
        if reasons:
            metric.ranking_reason = "; ".join(reasons)
            metric.review_priority_score = round(metric.review_priority_score + score, 4)
    return metrics


def _telemetry_priority(summary: SegmentTelemetrySummary) -> tuple[float, list[str]]:
    score = 0.0
    reasons = []
    if summary.speed_delta_kmh is not None and summary.speed_delta_kmh <= -45:
        score += min(0.35, abs(summary.speed_delta_kmh) / 260.0)
        reasons.append(f"large_speed_drop_{summary.speed_delta_kmh}kmh")
    if summary.steering_reversal_count >= 3:
        score += min(0.35, summary.steering_reversal_count * 0.055)
        reasons.append(f"steering_reversals_{summary.steering_reversal_count}")
    if summary.gear_changes >= 4:
        score += min(0.18, summary.gear_changes * 0.035)
        reasons.append(f"busy_gears_{summary.gear_changes}")
    reliable_marker_moves = [
        track for track in summary.marker_tracks
        if track.delta_x is not None and abs(track.delta_x) >= 0.10 and track.coverage_ratio >= 0.50 and track.mean_confidence >= 0.45
    ]
    if reliable_marker_moves:
        largest = max(abs(track.delta_x or 0.0) for track in reliable_marker_moves)
        score += min(0.22, largest * 0.35)
        moved = ",".join(track.color for track in reliable_marker_moves)
        reasons.append(f"marker_movement_{moved}")
    if summary.max_turbo_normalized is not None and summary.max_turbo_normalized < 0.25 and summary.max_speed_kmh and summary.max_speed_kmh > 80:
        score += 0.08
        reasons.append("low_turbo_signal")
    return min(1.0, score), reasons


def rank_segments(metrics: list[SegmentMetrics], max_segments: int, always_first: bool, always_last: bool) -> list[int]:
    mandatory: list[int] = []
    if metrics and always_first:
        mandatory.append(metrics[0].segment_index)
    if metrics and always_last:
        last_moving = next(
            (
                m.segment_index
                for m in reversed(metrics)
                if _metric_duration(m) >= 8
                and (m.road_motion_intensity >= 0.08 or m.review_priority_score >= 0.30)
            ),
            metrics[-1].segment_index,
        )
        mandatory.append(last_moving)
    selected: list[int] = []
    for index in mandatory:
        if index not in selected:
            selected.append(index)
    sorted_metrics = sorted(metrics, key=lambda m: m.review_priority_score, reverse=True)
    high_flags = [
        m for m in metrics if m.steering_volatility_score >= 0.08 or m.hesitation_score >= 0.05
    ]
    for m in sorted_metrics[:8] + high_flags:
        if m.segment_index not in selected:
            selected.append(m.segment_index)
        if len(selected) >= max_segments:
            break
    remaining = [i for i in selected if i not in mandatory]
    remaining = sorted(remaining, key=lambda i: next((m.review_priority_score for m in metrics if m.segment_index == i), 0), reverse=True)
    return (mandatory + remaining)[:max_segments]


def _road_geometry_scores(road_frames) -> dict[str, float]:
    estimates = []
    for frame in road_frames:
        try:
            estimate = estimate_coarse_drivable_corridor(frame)
        except ValueError:
            continue
        if estimate.confidence >= 0.20 and estimate.center_offset is not None:
            estimates.append(estimate)
    if not estimates:
        return {"center_offset": 0.0, "lateral_drift": 0.0, "width_usage": 0.0, "confidence": 0.0}
    offsets = [float(estimate.center_offset) for estimate in estimates if estimate.center_offset is not None]
    widths = [float(estimate.road_width_ratio) for estimate in estimates if estimate.road_width_ratio is not None]
    confidence = sum(estimate.confidence for estimate in estimates) / len(estimates)
    center_offset = sum(abs(value) for value in offsets) / max(1, len(offsets))
    drift = 0.0
    if len(offsets) >= 2:
        drift = sum(abs(b - a) for a, b in zip(offsets, offsets[1:])) / (len(offsets) - 1)
    width_usage = sum(widths) / max(1, len(widths))
    return {
        "center_offset": min(1.0, center_offset),
        "lateral_drift": min(1.0, drift),
        "width_usage": min(1.0, width_usage),
        "confidence": min(1.0, confidence),
    }


def _metric_duration(metric: SegmentMetrics) -> float:
    return _timestamp_seconds(metric.end_time) - _timestamp_seconds(metric.start_time)


def _timestamp_seconds(value: str) -> float:
    minutes, seconds = value.split(":", 1)
    return int(minutes) * 60 + float(seconds)
