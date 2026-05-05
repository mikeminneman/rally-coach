from __future__ import annotations

from pathlib import Path

from rally_coach.analysis.openai_client import OpenAIClient
from rally_coach.config import prompt_text
from rally_coach.models import FinalReport, SegmentAnalysis, SegmentMetrics, SegmentTelemetrySummary, VideoMetadata


def offline_final_report(
    metadata: VideoMetadata,
    metrics: list[SegmentMetrics],
    analyses: list[SegmentAnalysis],
    telemetry_summaries: list[SegmentTelemetrySummary] | None = None,
) -> FinalReport:
    ranked = sorted(metrics, key=lambda m: m.review_priority_score, reverse=True)[:3]
    analyses_by_index = {analysis.segment_index: analysis for analysis in analyses}
    losses = []
    for i, metric in enumerate(ranked, start=1):
        analysis = analyses_by_index.get(metric.segment_index)
        if analysis and analysis.coaching_points:
            point = analysis.coaching_points[0]
            issue = point.issue
            fix = point.specific_fix
            drill = point.drill
        elif metric.steering_volatility_score >= 0.045:
            issue = "Possible reactive steering/input changes"
            fix = "Review the input contact sheet for repeated corrections, then try earlier rotation and a calmer throttle squeeze."
            drill = "Run the section at 90% pace and require no mid-corner correction spikes before pushing."
        elif metric.overlay_change_score >= 0.10:
            issue = "Possible ghost/reference gain zone"
            fix = "Use the progress-overlay contact sheet to identify whether the marker gap changes on entry, apex, or exit."
            drill = "Repeat the segment with one focus: protect the phase where the marker appears to move most."
        else:
            issue = "High-priority visual-flow segment"
            fix = "Review road position and setup timing through the segment."
            drill = "Run one clean-line pass at 90% pace before increasing entry speed."
        losses.append({
            "rank": i,
            "issue": issue,
            "evidence_segments": [metric.segment_index],
            "fix": fix,
            "practice_drill": drill,
        })
    return FinalReport(
        executive_summary=_offline_summary(telemetry_summaries),
        dominant_pattern=_dominant_pattern(analyses),
        top_three_time_losses=losses,
        segment_notes=[{"segment_index": a.segment_index, "time_range": f"{a.start_time}-{a.end_time}", "note": a.summary} for a in analyses],
        next_session_plan=[{
            "step": 1,
            "instruction": "Review the top-ranked segment contact sheets before the next run.",
            "success_metric": "Identify one concrete braking, steering, throttle, or line change per reviewed segment.",
        }],
        limitations=[
            "No OpenAI visual analysis was performed.",
            "Local HUD telemetry comes from visual OCR/CV, so brake/throttle percentages and ghost timing deltas should be treated as approximate unless directly readable.",
        ],
    )


def _offline_summary(telemetry_summaries: list[SegmentTelemetrySummary] | None) -> str:
    if telemetry_summaries:
        covered = sum(1 for summary in telemetry_summaries if summary.sample_count > 0)
        return f"OpenAI analysis was not run. Evidence packets, local HUD telemetry, and heuristic rankings were generated for {covered} segments."
    return "OpenAI analysis was not run. Evidence packets and heuristic rankings were generated for manual review."


def _dominant_pattern(analyses: list[SegmentAnalysis]) -> str:
    categories: dict[str, int] = {}
    for analysis in analyses:
        for pattern in analysis.observed_patterns:
            categories[pattern.category] = categories.get(pattern.category, 0) + 1
    if not categories:
        return "Unknown until visual coaching analysis is run; highest-ranked segments show the most visual/input change."
    category = max(categories, key=categories.get)
    return f"Heuristic offline notes most often flagged {category}; review those segments first with the extracted HUD telemetry."


def aggregate_report(
    client: OpenAIClient,
    metadata: VideoMetadata,
    metrics: list[SegmentMetrics],
    analyses: list[SegmentAnalysis],
    assets: dict[int, dict | str],
    telemetry_summaries: list[SegmentTelemetrySummary] | None = None,
) -> FinalReport:
    payload = {
        "metadata": metadata.model_dump(mode="json"),
        "segment_metrics": [m.model_dump() for m in metrics],
        "segment_telemetry_summaries": [s.model_dump() for s in telemetry_summaries or []],
        "segment_analyses": [a.model_dump() for a in analyses],
        "assets": assets,
    }
    return client.parse_text(prompt_text("final_report.md"), payload, FinalReport)
