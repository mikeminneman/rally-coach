from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
from rich.progress import track

from rally_coach.analysis.evidence import (
    build_segment_evidence,
    summarize_segment_telemetry,
    write_segment_telemetry_summaries,
    write_segment_telemetry_summaries_csv,
)
from rally_coach.analysis.heuristics import compute_metrics, enrich_metrics_with_telemetry, rank_segments
from rally_coach.analysis.openai_client import OpenAIClient
from rally_coach.analysis.report_aggregator import aggregate_report, offline_final_report
from rally_coach.analysis.segment_analyzer import analyze_segment, offline_segment_analysis
from rally_coach.config import load_config, write_config
from rally_coach.models import AppConfig, SegmentAnalysis, SegmentAssets, SegmentTelemetrySummary
from rally_coach.report.html import write_html_report
from rally_coach.report.markdown import write_markdown_report
from rally_coach.utils.ffmpeg import create_clip, ffmpeg_available
from rally_coach.utils.paths import create_run_dir
from rally_coach.video.crops import crop_frame, draw_crop_overlay, save_crop_previews
from rally_coach.video.extract import read_frame_at, sample_segment_frames
from rally_coach.video.metadata import read_metadata
from rally_coach.video.segment import make_segments
from rally_coach.video.telemetry import extract_telemetry


def _write_metrics(path: Path, metrics) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].model_dump().keys()) if metrics else [])
        if metrics:
            writer.writeheader()
            for row in metrics:
                writer.writerow(row.model_dump())


def _json_dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _needs_second_pass(metric) -> bool:
    return (
        metric.telemetry_priority_score >= 0.18
        or metric.hesitation_score >= 0.04
        or metric.steering_volatility_score >= 0.045
        or metric.lateral_drift_score >= 0.04
        or metric.ghost_delta_visual_score >= 0.10
    )


def analyze_video(
    video: Path,
    out: Path | None = None,
    config_path: Path | None = None,
    segment_seconds: float | None = None,
    sample_fps: float | None = None,
    max_openai_segments: int | None = None,
    model: str | None = None,
    second_pass_fps: float | None = None,
    adaptive_second_pass: bool | None = None,
    generate_clips: bool | None = None,
    dry_run: bool = False,
    no_openai: bool = False,
    force: bool = False,
) -> Path:
    config = load_config(config_path)
    if segment_seconds:
        config.video.segment_seconds = segment_seconds
    if sample_fps:
        config.video.sample_fps = sample_fps
    if max_openai_segments:
        config.video.max_segments_to_send_to_openai = max_openai_segments
    if model:
        config.analysis.model = model
    if second_pass_fps:
        config.video.second_pass_sample_fps = second_pass_fps
    if adaptive_second_pass is not None:
        config.video.adaptive_second_pass_enabled = adaptive_second_pass
    if generate_clips is not None:
        config.video.generate_clips = generate_clips

    run_dir = create_run_dir(out)
    metadata = read_metadata(video)
    _json_dump(run_dir / "metadata.json", metadata.model_dump(mode="json"))
    write_config(run_dir / "config.used.yaml", config)

    segments = make_segments(metadata.duration_seconds, config.video.segment_seconds)
    telemetry_samples = []
    telemetry_summaries: list[SegmentTelemetrySummary] = []
    telemetry_by_segment: dict[int, SegmentTelemetrySummary] = {}
    if config.telemetry.enabled:
        telemetry_samples = extract_telemetry(
            video,
            config,
            sample_fps=config.telemetry.sample_fps,
            out_csv=run_dir / "telemetry.csv",
            diagnostics_path=run_dir / "telemetry.diagnostics.json",
        )
        telemetry_summaries = [summarize_segment_telemetry(segment, telemetry_samples) for segment in segments]
        telemetry_by_segment = {summary.segment_index: summary for summary in telemetry_summaries}
        write_segment_telemetry_summaries(run_dir / "segment_telemetry_summaries.json", telemetry_summaries)
        write_segment_telemetry_summaries_csv(run_dir / "segment_telemetry_summaries.csv", telemetry_summaries)
    assets_by_segment: dict[int, SegmentAssets] = {}
    metrics = []
    for segment in track(segments, description="Extracting evidence"):
        assets, _ = build_segment_evidence(video, segment, config, run_dir)
        if config.video.generate_clips and ffmpeg_available():
            clip_path = run_dir / "assets" / "clips" / f"segment_{segment.segment_index:03d}.mp4"
            try:
                create_clip(video, segment.start_seconds, segment.end_seconds - segment.start_seconds, clip_path)
                assets.clip = clip_path
            except Exception:
                pass
        assets_by_segment[segment.segment_index] = assets
        sampled = sample_segment_frames(video, segment, config.video.sample_fps)
        frames = [f for _, f in sampled]
        road = [crop_frame(f, config.crops.road_view) for f in frames]
        inputs = [crop_frame(f, config.crops.inputs_overlay) for f in frames]
        progress = [crop_frame(f, config.crops.top_progress_overlay) for f in frames]
        metrics.append(compute_metrics(segment, road, inputs, progress))
    if telemetry_summaries:
        enrich_metrics_with_telemetry(metrics, telemetry_summaries)
    _write_metrics(run_dir / "segment_metrics.csv", metrics)

    selected = rank_segments(
        metrics,
        config.video.max_segments_to_send_to_openai,
        config.video.always_send_first_segment,
        config.video.always_send_last_segment,
    )
    _json_dump(run_dir / "ranked_segments.json", {"selected_for_openai": selected})
    if config.video.adaptive_second_pass_enabled:
        second_pass_fps = max(config.video.sample_fps, config.video.second_pass_sample_fps)
        adaptive_segments = [
            metric for metric in metrics
            if metric.segment_index in selected and _needs_second_pass(metric) and second_pass_fps > config.video.sample_fps
        ]
        adaptive_log = []
        for metric in track(adaptive_segments, description="Adaptive second-pass evidence"):
            segment = segments[metric.segment_index]
            assets, evidence = build_segment_evidence(video, segment, config, run_dir, sample_fps=second_pass_fps)
            assets_by_segment[segment.segment_index] = assets
            adaptive_log.append({
                "segment_index": segment.segment_index,
                "start_time": segment.time_range.split("-")[0],
                "end_time": segment.time_range.split("-")[1],
                "sample_fps": second_pass_fps,
                "reason": metric.ranking_reason or "high_review_priority",
                "evidence_hash": evidence["hash"],
            })
        _json_dump(run_dir / "adaptive_sampling.json", adaptive_log)
    if dry_run:
        return run_dir

    analyses: list[SegmentAnalysis] = []
    client = None if no_openai else OpenAIClient(config.analysis)
    for metric in track([m for m in metrics if m.segment_index in selected], description="Analyzing segments"):
        try:
            if client:
                analyses.append(analyze_segment(
                    client,
                    config.analysis,
                    metric,
                    assets_by_segment[metric.segment_index],
                    run_dir / "cache",
                    force,
                    telemetry_by_segment.get(metric.segment_index),
                ))
            else:
                analyses.append(offline_segment_analysis(metric, telemetry_by_segment.get(metric.segment_index)))
        except Exception as exc:
            fallback = offline_segment_analysis(metric, telemetry_by_segment.get(metric.segment_index))
            fallback.questions_or_uncertainties.append(f"OpenAI analysis failed for this segment: {exc}")
            analyses.append(fallback)
        _json_dump(run_dir / "segment_analyses.json", [a.model_dump() for a in analyses])

    if client:
        try:
            final = aggregate_report(
                client,
                metadata,
                metrics,
                analyses,
                {k: v.model_dump(mode="json") for k, v in assets_by_segment.items()},
                telemetry_summaries,
            )
        except Exception as exc:
            final = offline_final_report(metadata, metrics, analyses, telemetry_summaries)
            final.limitations.append(f"OpenAI final aggregation failed: {exc}")
    else:
        final = offline_final_report(metadata, metrics, analyses, telemetry_summaries)
    _json_dump(run_dir / "final_analysis.json", final.model_dump())
    write_markdown_report(run_dir / "report.md", metadata, final, analyses, assets_by_segment)
    write_html_report(run_dir / "report.html", metadata, final, analyses, assets_by_segment)
    return run_dir


def calibrate_video(video: Path, out: Path | None = None, config_path: Path | None = None) -> Path:
    config = load_config(config_path)
    run_dir = create_run_dir(out)
    frame = read_frame_at(video, 3.0)
    cv2.imwrite(str(run_dir / "calibration_frame.jpg"), frame)
    cv2.imwrite(str(run_dir / "calibration_overlay.jpg"), draw_crop_overlay(frame, config.crops))
    save_crop_previews(frame, config.crops, run_dir / "crop_previews")
    local = Path("config") / "local.yaml"
    if not local.exists():
        write_config(local, config)
    return run_dir
