from pathlib import Path

from rally_coach.models import FinalReport, HudTelemetryFrame, SegmentAnalysis, TelemetrySignalEvidence


def test_segment_analysis_schema_validation():
    result = SegmentAnalysis.model_validate({
        "segment_index": 1,
        "start_time": "00:15.0",
        "end_time": "00:30.0",
        "summary": "Input overlay suggests corrections on exit.",
        "confidence": "medium",
        "observed_patterns": [{
            "category": "steering",
            "observation": "Multiple corrections",
            "evidence": "Bottom-right overlay changes between sampled frames",
            "likely_time_cost": "medium",
        }],
        "coaching_points": [{
            "issue": "Reactive steering",
            "why_it_costs_time": "It delays throttle commitment.",
            "specific_fix": "Rotate earlier and unwind before throttle.",
            "drill": "Run at 90% with zero mid-corner corrections.",
        }],
        "questions_or_uncertainties": [],
    })
    assert result.observed_patterns[0].category == "steering"


def test_final_report_schema_validation():
    report = FinalReport.model_validate({
        "executive_summary": "Good evidence quality.",
        "dominant_pattern": "Late throttle after corner exits.",
        "top_three_time_losses": [{
            "rank": 1,
            "issue": "Exit hesitation",
            "evidence_segments": [3],
            "fix": "Earlier rotation before apex.",
            "practice_drill": "90% pace exit throttle drill.",
        }],
        "segment_notes": [{"segment_index": 3, "time_range": "00:45.0-01:00.0", "note": "Exit issue."}],
        "next_session_plan": [{"step": 1, "instruction": "Practice exits.", "success_metric": "No correction spikes."}],
        "limitations": ["No true telemetry."],
    })
    assert report.top_three_time_losses[0].rank == 1

def test_output_path_creation():
    from rally_coach.utils.paths import create_run_dir

    run_dir = create_run_dir(Path("output") / "test_run_paths")
    assert (run_dir / "assets" / "contact_sheets").exists()


def test_hud_telemetry_contracts_validate():
    frame = HudTelemetryFrame.model_validate({
        "time_seconds": 12.0,
        "signals": [{
            "signal": "gear",
            "source": "ocr",
            "value": 3,
            "confidence": 0.98,
            "crop_name": "gear",
            "uncertainty_reason": None,
        }],
    })
    assert isinstance(frame.signals[0], TelemetrySignalEvidence)
    assert frame.signals[0].source == "ocr"
