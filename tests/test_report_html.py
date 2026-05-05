import json
from pathlib import Path

from rally_coach.models import (
    CoachingPoint,
    FinalReport,
    SegmentAnalysis,
    SegmentAssets,
    SessionPlanStep,
    TimeLoss,
    VideoMetadata,
)
from rally_coach.report.html import (
    format_time_range,
    load_segment_telemetry_summaries,
    split_telemetry_samples_by_segment,
    render_segment_telemetry_html,
    write_html_report,
)


BASE = Path("output") / "report_html_tests"


def _case_dir(name: str) -> Path:
    path = BASE / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_load_segment_telemetry_summaries_handles_missing_and_invalid():
    report_dir = _case_dir("missing_invalid")
    telemetry_path = report_dir / "segment_telemetry_summaries.json"
    telemetry_path.unlink(missing_ok=True)

    assert load_segment_telemetry_summaries(report_dir) == {}

    path = report_dir / "segment_telemetry_summaries.json"
    path.write_text("{not json", encoding="utf-8")

    assert load_segment_telemetry_summaries(report_dir) == {}


def test_load_segment_telemetry_summaries_indexes_valid_items():
    report_dir = _case_dir("valid_items")
    path = report_dir / "segment_telemetry_summaries.json"
    path.write_text(
        json.dumps([
            {"segment_index": 2, "sample_count": 5},
            {"segment_index": "3", "sample_count": 7},
            "skip me",
        ]),
        encoding="utf-8",
    )

    summaries = load_segment_telemetry_summaries(report_dir)

    assert list(summaries) == [2]
    assert summaries[2]["sample_count"] == 5


def test_render_segment_telemetry_html_outputs_compact_table_and_sparkline():
    html = render_segment_telemetry_html({
        "sample_count": 3,
        "start_speed_kmh": 120,
        "end_speed_kmh": 84,
        "min_speed_kmh": 80,
        "max_speed_kmh": 122,
        "speed_delta_kmh": -36,
        "gears_seen": [4, 3],
        "gear_changes": 1,
        "max_rpm": 7200,
        "steering_min": -0.4,
        "steering_max": 0.7,
        "steering_reversal_count": 2,
        "abs_active_samples": 1,
        "marker_tracks": [
            {
                "color": "red",
                "first_x": 0.2,
                "last_x": 0.35,
                "delta_x": 0.15,
                "coverage_ratio": 1.0,
                "trend": "gaining",
            }
        ],
        "notes": ["Large speed drop: 120->84 km/h."],
    }, [
        {"time_seconds": "0", "speed_kmh": "120", "steering_normalized": "-0.2", "rpm_arc_normalized": "0.5", "turbo_normalized": "0.1"},
        {"time_seconds": "1", "speed_kmh": "100", "steering_normalized": "0.5", "rpm_arc_normalized": "0.7", "turbo_normalized": "0.4"},
        {"time_seconds": "2", "speed_kmh": "84", "steering_normalized": "0.1", "rpm_arc_normalized": "0.6", "turbo_normalized": "0.8"},
    ])

    assert '<div class="telemetry">' in html
    assert "120-&gt;84 km/h" in html
    assert "red +0.15" in html
    assert '<svg class="spark"' in html
    assert "Segment telemetry traces" in html
    assert "speed" in html
    assert "Large speed drop" in html


def test_split_telemetry_samples_by_segment_reads_adjacent_csv():
    report_dir = _case_dir("telemetry_csv")
    (report_dir / "telemetry.csv").write_text(
        "time_seconds,speed_kmh,steering_normalized\n0,80,0.1\n1,90,0.2\n20,120,-0.3\n",
        encoding="utf-8",
    )
    summaries = {
        0: {"segment_index": 0, "start_time": "00:00.0", "end_time": "00:15.0"},
        1: {"segment_index": 1, "start_time": "00:15.0", "end_time": "00:30.0"},
    }

    split = split_telemetry_samples_by_segment(report_dir, summaries)

    assert len(split[0]) == 2
    assert len(split[1]) == 1


def test_format_time_range_includes_absolute_seconds():
    assert format_time_range("02:15.0", "02:30.0") == "02:15.0-02:30.0 (135.0s-150.0s)"


def test_write_html_report_discovers_adjacent_telemetry_json():
    report_dir = _case_dir("write_report")
    contact_sheet = report_dir / "assets" / "contact_sheets" / "segment_000_full.jpg"
    contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    contact_sheet.write_bytes(b"not really an image")
    (report_dir / "segment_telemetry_summaries.json").write_text(
        json.dumps([
                {
                    "segment_index": 0,
                    "start_time": "00:00.0",
                    "end_time": "00:02.0",
                    "sample_count": 2,
                "start_speed_kmh": 90,
                "end_speed_kmh": 100,
                "speed_delta_kmh": 10,
            }
        ]),
        encoding="utf-8",
    )
    (report_dir / "telemetry.csv").write_text(
        "time_seconds,speed_kmh,steering_normalized,rpm_arc_normalized,turbo_normalized\n0,90,0.1,0.4,0.2\n1,100,0.2,0.5,0.3\n",
        encoding="utf-8",
    )

    output = write_html_report(
        report_dir / "report.html",
        VideoMetadata(path=Path(r"C:\Videos\run.mp4"), width=1920, height=1080, fps=60, frame_count=120, duration_seconds=2),
        FinalReport(
            executive_summary="Summary",
            dominant_pattern="Pattern",
            top_three_time_losses=[TimeLoss(rank=1, issue="Issue", evidence_segments=[0], fix="Fix", practice_drill="Drill")],
            segment_notes=[],
            next_session_plan=[SessionPlanStep(step=1, instruction="Run", success_metric="Clean")],
            limitations=[],
        ),
        [
            SegmentAnalysis(
                segment_index=0,
                start_time="00:00.0",
                end_time="00:02.0",
                summary="Segment summary",
                confidence="medium",
                observed_patterns=[],
                coaching_points=[
                    CoachingPoint(issue="Late brake", why_it_costs_time="Unsettles entry", specific_fix="Brake earlier", drill="Repeat")
                ],
            )
        ],
        {0: SegmentAssets(segment_index=0, full_contact_sheet=contact_sheet)},
    )

    html = output.read_text(encoding="utf-8")
    assert "90-&gt;100 km/h" in html
    assert "00:00.0-00:02.0 (0.0s-2.0s)" in html
    assert "Segment telemetry traces" in html
    assert 'src="assets/contact_sheets/segment_000_full.jpg"' in html
