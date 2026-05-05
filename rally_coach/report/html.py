from __future__ import annotations

import json
import csv
from html import escape
from pathlib import Path
from typing import Any

from jinja2 import Template

from rally_coach.models import FinalReport, SegmentAnalysis, SegmentAssets, VideoMetadata


TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rally Coach Report</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f5f7f8;color:#182026}
header{background:#1f2933;color:white;padding:28px 36px}
main{max-width:1180px;margin:0 auto;padding:24px}
h1,h2,h3{letter-spacing:0;margin-top:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
.panel,.card{background:white;border:1px solid #d9e2ec;border-radius:8px;padding:18px}
.loss{border-left:4px solid #d64545}
.muted{color:#52616b}
img{max-width:100%;border-radius:6px;border:1px solid #d9e2ec}
details{margin-top:10px}
summary{cursor:pointer;font-weight:600}
.evidence{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:10px}
.telemetry{margin:14px 0;border:1px solid #d9e2ec;border-radius:6px;overflow:hidden}
.telemetry table{width:100%;border-collapse:collapse;font-size:0.92rem}
.telemetry th,.telemetry td{padding:7px 9px;border-bottom:1px solid #eef2f5;text-align:left;vertical-align:middle}
.telemetry tr:last-child th,.telemetry tr:last-child td{border-bottom:0}
.telemetry th{width:34%;background:#f8fafb;color:#394b59;font-weight:600}
.telemetry-notes{margin:8px 0 0;padding-left:20px}
.telemetry-chart{padding:10px;background:#fbfcfd;border-top:1px solid #eef2f5}
.telemetry-chart svg{width:100%;height:120px;display:block}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:0.82rem;color:#52616b;margin-top:6px}
.legend span::before{content:"";display:inline-block;width:18px;height:3px;margin-right:5px;vertical-align:middle;background:var(--c)}
.spark{display:inline-block;vertical-align:middle;margin-left:6px}
</style>
</head>
<body>
<header><h1>Rally Coach Report</h1><div>{{ metadata.path }}</div></header>
<main>
<section class="panel"><h2>Executive Summary</h2><p>{{ report.executive_summary }}</p><p><b>Dominant pattern:</b> {{ report.dominant_pattern }}</p></section>
<h2>Top 3 Time Losses</h2>
<div class="grid">{% for loss in report.top_three_time_losses %}
<section class="card loss"><h3>{{ loss.rank }}. {{ loss.issue }}</h3><p>{{ loss.fix }}</p><p><b>Drill:</b> {{ loss.practice_drill }}</p><p class="muted">Segments: {{ loss.evidence_segments|join(', ') }}</p></section>
{% endfor %}</div>
<h2>Segments</h2>
{% for analysis in analyses %}
{% set asset = assets.get(analysis.segment_index) %}
<section class="card">
<h3>Segment {{ analysis.segment_index }} <span class="muted">{{ time_range(analysis.start_time, analysis.end_time) }}</span></h3>
<p>{{ analysis.summary }}</p>
{{ render_telemetry(telemetry_summaries.get(analysis.segment_index), telemetry_samples.get(analysis.segment_index)) }}
<details open><summary>Coaching details</summary>
{% for point in analysis.coaching_points %}
<p><b>{{ point.issue }}</b><br>{{ point.why_it_costs_time }}<br><b>Fix:</b> {{ point.specific_fix }}<br><b>Drill:</b> {{ point.drill }}</p>
{% endfor %}
</details>
{% if asset %}<div class="evidence">
{% for label, path in [('Full', asset.full_contact_sheet), ('Road', asset.road_view_contact_sheet), ('Inputs', asset.input_overlay_contact_sheet), ('Progress', asset.top_progress_contact_sheet)] %}
{% if path %}<a href="{{ href(path) }}"><img src="{{ href(path) }}" alt="{{ label }} contact sheet"></a>{% endif %}
{% endfor %}
</div>{% endif %}
</section>
{% endfor %}
<section class="panel"><h2>Next Session Plan</h2><ol>{% for step in report.next_session_plan %}<li>{{ step.instruction }} <span class="muted">Success: {{ step.success_metric }}</span></li>{% endfor %}</ol></section>
<section class="panel"><h2>Limitations</h2><ul>{% for item in report.limitations %}<li>{{ item }}</li>{% endfor %}</ul></section>
</main>
</body></html>"""
)


def write_html_report(
    path: Path,
    metadata: VideoMetadata,
    report: FinalReport,
    analyses: list[SegmentAnalysis],
    assets: dict[int, SegmentAssets],
    telemetry_summaries: dict[int, dict[str, Any]] | None = None,
) -> Path:
    def href(value: Path | None) -> str:
        if not value:
            return ""
        try:
            return value.resolve().relative_to(path.parent.resolve()).as_posix()
        except ValueError:
            return value.as_posix()

    summaries = telemetry_summaries if telemetry_summaries is not None else load_segment_telemetry_summaries(path.parent)
    samples = split_telemetry_samples_by_segment(path.parent, summaries)
    html = TEMPLATE.render(
        metadata=metadata,
        report=report,
        analyses=analyses,
        assets=assets,
        href=href,
        telemetry_summaries=summaries,
        telemetry_samples=samples,
        render_telemetry=render_segment_telemetry_html,
        time_range=format_time_range,
    )
    path.write_text(html, encoding="utf-8")
    return path


def load_segment_telemetry_summaries(report_dir: Path) -> dict[int, dict[str, Any]]:
    path = report_dir / "segment_telemetry_summaries.json"
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, list):
        return {}

    summaries: dict[int, dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        index = item.get("segment_index")
        if isinstance(index, int):
            summaries[index] = item
    return summaries


def load_telemetry_samples(report_dir: Path) -> list[dict[str, Any]]:
    path = report_dir / "telemetry.csv"
    if not path.exists():
        return []
    try:
        with path.open("r", newline="", encoding="utf-8") as f:
            return [dict(row) for row in csv.DictReader(f)]
    except OSError:
        return []


def split_telemetry_samples_by_segment(report_dir: Path, summaries: dict[int, dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    samples = load_telemetry_samples(report_dir)
    if not samples or not summaries:
        return {}
    result: dict[int, list[dict[str, Any]]] = {}
    for index, summary in summaries.items():
        start = _timestamp_seconds(summary.get("start_time"))
        end = _timestamp_seconds(summary.get("end_time"))
        if start is None or end is None:
            continue
        result[index] = [
            sample for sample in samples
            if (t := _coerce_float(sample.get("time_seconds"))) is not None and start <= t < end
        ]
    return result


def render_segment_telemetry_html(summary: dict[str, Any] | None, samples: list[dict[str, Any]] | None = None) -> str:
    if not summary:
        return ""

    rows = [
        ("Samples", _format_value(summary.get("sample_count"))),
        ("Speed", _speed_summary(summary)),
        ("Gears", _gear_summary(summary)),
        ("RPM / turbo", _rpm_turbo_summary(summary)),
        ("Steering", _steering_summary(summary)),
        ("ABS", _abs_summary(summary)),
        ("Markers", _marker_summary_html(summary.get("marker_tracks"))),
    ]
    row_html = "".join(
        f"<tr><th>{escape(label)}</th><td>{value}</td></tr>"
        for label, value in rows
        if value
    )
    notes = summary.get("notes")
    notes_html = ""
    if isinstance(notes, list) and notes:
        items = "".join(f"<li>{escape(str(note))}</li>" for note in notes[:4])
        notes_html = f'<ul class="telemetry-notes">{items}</ul>'
    trace_html = _telemetry_trace_svg(samples or [])
    if not row_html and not notes_html and not trace_html:
        return ""
    return f'<div class="telemetry"><table>{row_html}</table>{trace_html}{notes_html}</div>'


def _speed_summary(summary: dict[str, Any]) -> str:
    start = summary.get("start_speed_kmh")
    end = summary.get("end_speed_kmh")
    min_speed = summary.get("min_speed_kmh")
    max_speed = summary.get("max_speed_kmh")
    delta = summary.get("speed_delta_kmh")
    parts = []
    if start is not None and end is not None:
        parts.append(f"{escape(str(start))}-&gt;{escape(str(end))} km/h")
    if min_speed is not None and max_speed is not None:
        parts.append(f"range {escape(str(min_speed))}-{escape(str(max_speed))}")
    if delta is not None:
        parts.append(f"delta {escape(_signed(delta))}")
    return ", ".join(parts)


def _gear_summary(summary: dict[str, Any]) -> str:
    gears = summary.get("gears_seen")
    changes = summary.get("gear_changes")
    parts = []
    if isinstance(gears, list) and gears:
        parts.append("seen " + ", ".join(escape(str(gear)) for gear in gears))
    if changes is not None:
        parts.append(f"{escape(str(changes))} changes")
    return ", ".join(parts)


def _rpm_turbo_summary(summary: dict[str, Any]) -> str:
    parts = []
    if summary.get("max_rpm") is not None:
        parts.append(f"max {escape(str(summary['max_rpm']))} rpm")
    if summary.get("max_rpm_arc_normalized") is not None:
        parts.append(f"arc {_format_ratio(summary['max_rpm_arc_normalized'])}")
    if summary.get("max_turbo_normalized") is not None:
        parts.append(f"turbo {_format_ratio(summary['max_turbo_normalized'])}")
    return ", ".join(parts)


def _steering_summary(summary: dict[str, Any]) -> str:
    parts = []
    if summary.get("steering_min") is not None and summary.get("steering_max") is not None:
        parts.append(f"{_format_ratio(summary['steering_min'])} to {_format_ratio(summary['steering_max'])}")
    if summary.get("steering_reversal_count"):
        parts.append(f"{escape(str(summary['steering_reversal_count']))} reversals")
    return ", ".join(parts)


def _abs_summary(summary: dict[str, Any]) -> str:
    samples = summary.get("abs_active_samples")
    if samples is None:
        return ""
    return f"{escape(str(samples))} active samples"


def _marker_summary_html(tracks: Any) -> str:
    if not isinstance(tracks, list):
        return ""
    rendered = []
    for track in tracks:
        if not isinstance(track, dict) or track.get("delta_x") is None:
            continue
        color = str(track.get("color", "marker"))
        delta = _signed(track.get("delta_x"))
        trend = escape(str(track.get("trend", "unknown")))
        coverage = _format_ratio(track.get("coverage_ratio"))
        rendered.append(f"{escape(color)} {delta} ({trend}, cov {coverage}){_marker_sparkline(track)}")
    return "<br>".join(rendered)


def _marker_sparkline(track: dict[str, Any]) -> str:
    first = _coerce_float(track.get("first_x"))
    last = _coerce_float(track.get("last_x"))
    if first is None or last is None:
        return ""
    x1 = round(4 + max(0.0, min(1.0, first)) * 52, 2)
    x2 = round(4 + max(0.0, min(1.0, last)) * 52, 2)
    color = escape(str(track.get("color", "#52616b")))
    return (
        '<svg class="spark" width="60" height="14" viewBox="0 0 60 14" aria-hidden="true">'
        '<line x1="4" y1="7" x2="56" y2="7" stroke="#d9e2ec" stroke-width="2"/>'
        f'<line x1="{x1}" y1="7" x2="{x2}" y2="7" stroke="{color}" stroke-width="2"/>'
        f'<circle cx="{x1}" cy="7" r="2.5" fill="{color}"/>'
        f'<circle cx="{x2}" cy="7" r="2.5" fill="{color}"/>'
        "</svg>"
    )


def _telemetry_trace_svg(samples: list[dict[str, Any]]) -> str:
    if len(samples) < 2:
        return ""
    series = [
        ("speed_kmh", "speed", "#2563eb", 0.0, 220.0),
        ("steering_normalized", "steering", "#dc2626", -1.0, 1.0),
        ("rpm_arc_normalized", "rpm", "#16a34a", 0.0, 1.0),
        ("turbo_normalized", "turbo", "#d97706", 0.0, 1.0),
    ]
    width = 640
    height = 118
    padding = 10
    t_values = [_coerce_float(sample.get("time_seconds")) for sample in samples]
    times = [value for value in t_values if value is not None]
    if len(times) < 2:
        return ""
    t_min = min(times)
    t_max = max(times)
    if t_max <= t_min:
        return ""
    polylines = []
    legend = []
    for field, label, color, low, high in series:
        points = []
        for sample in samples:
            time_value = _coerce_float(sample.get("time_seconds"))
            value = _coerce_float(sample.get(field))
            if time_value is None or value is None:
                continue
            x = padding + ((time_value - t_min) / (t_max - t_min)) * (width - padding * 2)
            normalized = max(0.0, min(1.0, (value - low) / (high - low)))
            y = padding + (1.0 - normalized) * (height - padding * 2)
            points.append(f"{x:.1f},{y:.1f}")
        if len(points) >= 2:
            polylines.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
            legend.append(f'<span style="--c:{color}">{escape(label)}</span>')
    if not polylines:
        return ""
    grid = "".join(
        f'<line x1="{padding}" y1="{y}" x2="{width - padding}" y2="{y}" stroke="#eef2f5" stroke-width="1"/>'
        for y in (padding, height / 2, height - padding)
    )
    svg = f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Segment telemetry traces">{grid}{"".join(polylines)}</svg>'
    return f'<div class="telemetry-chart">{svg}<div class="legend">{"".join(legend)}</div></div>'


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    return escape(str(value))


def _format_ratio(value: Any) -> str:
    number = _coerce_float(value)
    if number is None:
        return ""
    return f"{number:.2f}"


def _signed(value: Any) -> str:
    number = _coerce_float(value)
    if number is None:
        return escape(str(value))
    return f"{number:+g}"


def _coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _timestamp_seconds(value: Any) -> float | None:
    if not isinstance(value, str) or ":" not in value:
        return None
    minutes, seconds = value.split(":", 1)
    try:
        return int(minutes) * 60 + float(seconds)
    except ValueError:
        return None


def format_time_range(start: Any, end: Any) -> str:
    start_text = str(start)
    end_text = str(end)
    start_seconds = _timestamp_seconds(start)
    end_seconds = _timestamp_seconds(end)
    if start_seconds is None or end_seconds is None:
        return f"{escape(start_text)}-{escape(end_text)}"
    return f"{escape(start_text)}-{escape(end_text)} ({start_seconds:.1f}s-{end_seconds:.1f}s)"
