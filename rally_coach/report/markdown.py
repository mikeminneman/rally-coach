from __future__ import annotations

from pathlib import Path

from rally_coach.models import FinalReport, SegmentAnalysis, SegmentAssets, VideoMetadata


def write_markdown_report(path: Path, metadata: VideoMetadata, report: FinalReport, analyses: list[SegmentAnalysis], assets: dict[int, SegmentAssets]) -> Path:
    lines = [
        "# Rally Coach Report",
        "",
        "## Video Metadata",
        f"- File: `{metadata.path}`",
        f"- Resolution: {metadata.width}x{metadata.height}",
        f"- FPS: {metadata.fps:.2f}",
        f"- Duration: {metadata.duration_seconds:.1f}s",
        f"- Codec: {metadata.codec or 'unknown'}",
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
        "## Dominant Pattern",
        report.dominant_pattern,
        "",
        "## Top 3 Time Losses",
    ]
    for loss in report.top_three_time_losses:
        lines.extend([
            f"### {loss.rank}. {loss.issue}",
            f"- Evidence segments: {', '.join(map(str, loss.evidence_segments))}",
            f"- Fix: {loss.fix}",
            f"- Drill: {loss.practice_drill}",
            "",
        ])
    lines.append("## Segment-by-Segment Notes")
    for note in report.segment_notes:
        lines.append(f"- **Segment {note.segment_index} ({_format_time_range_text(note.time_range)})**: {note.note}")
    lines.extend(["", "## Evidence Links"])
    for analysis in analyses:
        asset = assets.get(analysis.segment_index)
        if not asset:
            continue
        lines.append(f"### Segment {analysis.segment_index}: {_format_time_range(analysis.start_time, analysis.end_time)}")
        for label, value in [
            ("Full", asset.full_contact_sheet),
            ("Road", asset.road_view_contact_sheet),
            ("Inputs", asset.input_overlay_contact_sheet),
            ("Progress", asset.top_progress_contact_sheet),
            ("Clip", asset.clip),
        ]:
            if value:
                lines.append(f"- {label}: `{value}`")
    lines.extend(["", "## Next Session Plan"])
    for step in report.next_session_plan:
        lines.append(f"{step.step}. {step.instruction} Success metric: {step.success_metric}")
    lines.extend(["", "## Limitations"])
    for item in report.limitations:
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _format_time_range_text(value: str) -> str:
    if "-" not in value:
        return value
    start, end = value.split("-", 1)
    return _format_time_range(start, end)


def _format_time_range(start: str, end: str) -> str:
    start_seconds = _timestamp_seconds(start)
    end_seconds = _timestamp_seconds(end)
    if start_seconds is None or end_seconds is None:
        return f"{start}-{end}"
    return f"{start}-{end} ({start_seconds:.1f}s-{end_seconds:.1f}s)"


def _timestamp_seconds(value: str) -> float | None:
    if ":" not in value:
        return None
    minutes, seconds = value.split(":", 1)
    try:
        return int(minutes) * 60 + float(seconds)
    except ValueError:
        return None
