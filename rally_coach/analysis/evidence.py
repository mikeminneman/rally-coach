from __future__ import annotations

import hashlib
import csv
import json
from pathlib import Path

import cv2

from rally_coach.models import (
    AppConfig,
    MarkerTrackSummary,
    Segment,
    SegmentAssets,
    SegmentTelemetrySummary,
    TelemetrySample,
)
from rally_coach.video.contact_sheet import save_contact_sheet
from rally_coach.video.crops import crop_frame
from rally_coach.video.extract import sample_segment_frames


def _hash_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_segment_evidence(
    video: Path,
    segment: Segment,
    config: AppConfig,
    run_dir: Path,
    sample_fps: float | None = None,
) -> tuple[SegmentAssets, dict[str, str]]:
    sampled = sample_segment_frames(video, segment, sample_fps or config.video.sample_fps)
    labels = [f"{t:05.1f}s" for t, _ in sampled]
    frames = [f for _, f in sampled]
    contact_dir = run_dir / "assets" / "contact_sheets"
    thumb_dir = run_dir / "assets" / "thumbnails"
    prefix = f"segment_{segment.segment_index:03d}"

    full = save_contact_sheet(frames, contact_dir / f"{prefix}_full.jpg", labels, config.analysis.max_image_width, config.analysis.jpeg_quality)
    road = [crop_frame(f, config.crops.road_view) for f in frames]
    inputs = [crop_frame(f, config.crops.inputs_overlay) for f in frames]
    progress = [crop_frame(f, config.crops.top_progress_overlay) for f in frames]
    road_path = save_contact_sheet(road, contact_dir / f"{prefix}_road.jpg", labels, config.analysis.max_image_width, config.analysis.jpeg_quality)
    input_path = save_contact_sheet(inputs, contact_dir / f"{prefix}_inputs.jpg", labels, config.analysis.max_image_width, config.analysis.jpeg_quality)
    progress_path = save_contact_sheet(progress, contact_dir / f"{prefix}_progress.jpg", labels, config.analysis.max_image_width, config.analysis.jpeg_quality)
    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumb = thumb_dir / f"{prefix}.jpg"
    if frames:
        cv2.imwrite(str(thumb), frames[min(len(frames) - 1, len(frames) // 2)])
    assets = SegmentAssets(
        segment_index=segment.segment_index,
        full_contact_sheet=full,
        road_view_contact_sheet=road_path,
        input_overlay_contact_sheet=input_path,
        top_progress_contact_sheet=progress_path,
        thumbnail=thumb,
    )
    evidence_hash = _hash_files([full, road_path, input_path, progress_path])
    manifest = {"evidence_hash": evidence_hash, "assets": assets.model_dump(mode="json")}
    (run_dir / "cache" / f"{prefix}_evidence.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return assets, {"hash": evidence_hash}


def summarize_segment_telemetry(segment: Segment, samples: list[TelemetrySample]) -> SegmentTelemetrySummary:
    window = [sample for sample in samples if segment.start_seconds <= sample.time_seconds < segment.end_seconds]
    speeds = [sample.speed_kmh for sample in window if sample.speed_kmh is not None]
    rpms = [sample.rpm for sample in window if sample.rpm is not None]
    rpm_arcs = [sample.rpm_arc_normalized for sample in window if sample.rpm_arc_normalized is not None]
    turbos = [sample.turbo_normalized for sample in window if sample.turbo_normalized is not None]
    steering = [sample.steering_normalized for sample in window if sample.steering_normalized is not None]
    gears = [sample.gear for sample in window if sample.gear is not None]
    gear_changes = sum(1 for a, b in zip(gears, gears[1:]) if a != b)
    summary = SegmentTelemetrySummary(
        segment_index=segment.segment_index,
        start_time=segment.time_range.split("-")[0],
        end_time=segment.time_range.split("-")[1],
        sample_count=len(window),
        min_speed_kmh=min(speeds) if speeds else None,
        max_speed_kmh=max(speeds) if speeds else None,
        start_speed_kmh=_first(speeds),
        end_speed_kmh=_last(speeds),
        speed_delta_kmh=(_last(speeds) - _first(speeds)) if len(speeds) >= 2 else None,
        gears_seen=sorted(set(gears)),
        gear_changes=gear_changes,
        max_rpm=max(rpms) if rpms else None,
        max_rpm_arc_normalized=round(max(rpm_arcs), 4) if rpm_arcs else None,
        max_turbo_normalized=round(max(turbos), 4) if turbos else None,
        steering_min=round(min(steering), 4) if steering else None,
        steering_max=round(max(steering), 4) if steering else None,
        steering_reversal_count=_steering_reversals(steering),
        abs_active_samples=sum(1 for sample in window if sample.abs_visual_active is True),
        marker_tracks=[
            _marker_summary("red", window),
            _marker_summary("yellow", window),
            _marker_summary("green", window),
        ],
    )
    summary.notes = _telemetry_notes(summary)
    return summary


def write_segment_telemetry_summaries(path: Path, summaries: list[SegmentTelemetrySummary]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([summary.model_dump() for summary in summaries], indent=2), encoding="utf-8")
    return path


def write_segment_telemetry_summaries_csv(path: Path, summaries: list[SegmentTelemetrySummary]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "segment_index",
        "start_time",
        "end_time",
        "sample_count",
        "min_speed_kmh",
        "max_speed_kmh",
        "start_speed_kmh",
        "end_speed_kmh",
        "speed_delta_kmh",
        "gears_seen",
        "gear_changes",
        "max_rpm",
        "max_rpm_arc_normalized",
        "max_turbo_normalized",
        "steering_min",
        "steering_max",
        "steering_reversal_count",
        "abs_active_samples",
        "red_marker_delta_x",
        "red_marker_coverage",
        "red_marker_confidence",
        "red_marker_trend",
        "yellow_marker_delta_x",
        "yellow_marker_coverage",
        "yellow_marker_confidence",
        "yellow_marker_trend",
        "green_marker_delta_x",
        "green_marker_coverage",
        "green_marker_confidence",
        "green_marker_trend",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            tracks = {track.color: track for track in summary.marker_tracks}
            row = summary.model_dump(exclude={"marker_tracks", "notes", "gears_seen"})
            row["gears_seen"] = json.dumps(summary.gears_seen)
            row["notes"] = json.dumps(summary.notes)
            for color in ["red", "yellow", "green"]:
                track = tracks.get(color, MarkerTrackSummary(color=color))
                row[f"{color}_marker_delta_x"] = track.delta_x
                row[f"{color}_marker_coverage"] = track.coverage_ratio
                row[f"{color}_marker_confidence"] = track.mean_confidence
                row[f"{color}_marker_trend"] = track.trend
            writer.writerow(row)
    return path


def _first(values):
    return values[0] if values else None


def _last(values):
    return values[-1] if values else None


def _steering_reversals(values: list[float]) -> int:
    if len(values) < 3:
        return 0
    signs = []
    for a, b in zip(values, values[1:]):
        delta = b - a
        if abs(delta) >= 0.25:
            signs.append(1 if delta > 0 else -1)
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def _marker_summary(color: str, samples: list[TelemetrySample]) -> MarkerTrackSummary:
    values = [getattr(sample, f"{color}_marker_x_smoothed") for sample in samples]
    confidences = [
        float(getattr(sample, f"{color}_marker_confidence"))
        for sample in samples
        if getattr(sample, f"{color}_marker_x_smoothed") is not None
    ]
    valid = [value for value in values if value is not None]
    if not valid:
        return MarkerTrackSummary(color=color)
    coverage = len(valid) / max(1, len(values))
    mean_confidence = sum(confidences) / max(1, len(confidences))
    delta = (valid[-1] - valid[0]) if len(valid) >= 2 else 0.0
    return MarkerTrackSummary(
        color=color,
        sample_count=len(valid),
        first_x=round(valid[0], 5),
        last_x=round(valid[-1], 5),
        delta_x=round(delta, 5),
        min_x=round(min(valid), 5),
        max_x=round(max(valid), 5),
        confidence=round(coverage * max(0.05, mean_confidence), 4),
        coverage_ratio=round(coverage, 4),
        mean_confidence=round(mean_confidence, 4),
        trend=_marker_trend(delta),
    )


def _marker_trend(delta: float) -> str:
    if abs(delta) < 0.02:
        return "stable"
    return "gaining" if delta > 0 else "losing"


def _telemetry_notes(summary: SegmentTelemetrySummary) -> list[str]:
    notes = []
    if summary.speed_delta_kmh is not None and summary.speed_delta_kmh <= -40:
        notes.append(f"Large speed drop: {summary.start_speed_kmh}->{summary.end_speed_kmh} km/h.")
    if summary.gear_changes >= 3:
        notes.append(f"Busy gear sequence: {summary.gears_seen} with {summary.gear_changes} changes.")
    if summary.steering_reversal_count:
        notes.append(f"Steering reversal count: {summary.steering_reversal_count}.")
    if summary.max_turbo_normalized is not None and summary.max_turbo_normalized < 0.25 and summary.max_speed_kmh and summary.max_speed_kmh > 80:
        notes.append("Low turbo visual signal during a moving segment.")
    for track in summary.marker_tracks:
        if track.delta_x is not None and abs(track.delta_x) >= 0.08:
            notes.append(f"{track.color} marker moved {track.delta_x:+.2f} across the segment.")
    return notes
