from __future__ import annotations

import json
import hashlib
from pathlib import Path

from rally_coach.analysis.openai_client import OpenAIClient
from rally_coach.config import prompt_text
from rally_coach.models import AnalysisConfig, SegmentAnalysis, SegmentAssets, SegmentMetrics, SegmentTelemetrySummary


def offline_segment_analysis(metrics: SegmentMetrics, telemetry: SegmentTelemetrySummary | None = None) -> SegmentAnalysis:
    issue = "Visual evidence marked this segment for review"
    category = "unknown"
    fix = "Review the contact sheets and compare input activity against road position and corner phase."
    drill = "Run the same section at 90% pace and aim for earlier setup with fewer mid-corner corrections."
    cost_reason = "The exact driving cause is uncertain without model review, but this segment has visible changes worth checking."
    evidence_parts = [
        f"review_priority={metrics.review_priority_score}",
        f"steering_volatility={metrics.steering_volatility_score}",
        f"road_motion={metrics.road_motion_intensity}",
        f"overlay_change={metrics.overlay_change_score}",
        f"hesitation={metrics.hesitation_score}",
    ]
    if telemetry:
        evidence_parts.extend(_telemetry_evidence_parts(telemetry))
    if telemetry and telemetry.steering_reversal_count >= 3:
        issue = "Repeated steering corrections visible in extracted HUD telemetry"
        category = "steering"
        fix = "Use the dashboard trace and input sheet to find where the correction sequence starts, then rotate the car earlier and delay throttle until the wheel can unwind cleanly."
        drill = "Run this section at 90% pace with a zero-correction target from apex to exit; count the run successful only when the steering trace has no rapid reversals."
        cost_reason = "Multiple left-right reversals usually mean the car is being caught or re-aimed after turn-in, which delays throttle and costs exit speed."
    elif telemetry and telemetry.speed_delta_kmh is not None and telemetry.speed_delta_kmh <= -45:
        issue = "Large speed drop through the segment"
        category = "braking"
        fix = "Review whether the speed drop happens before turn-in or mid-corner; if the car is stable, move the braking release earlier and carry a small amount of roll speed."
        drill = "Do three 90% runs using one earlier brake-release marker, then compare whether the minimum speed rises without adding exit corrections."
        cost_reason = "A large visible speed loss can indicate over-braking, parking the car, or braking too deep into a section that needs earlier rotation."
    elif telemetry and telemetry.gear_changes >= 3:
        issue = "Busy gear sequence in a short segment"
        category = "consistency"
        fix = "Check whether the extra shift happens while the car is still turning; if so, choose a simpler gear plan before corner entry."
        drill = "Run the segment using the fewest practical shifts and compare whether steering corrections and speed drop reduce."
        cost_reason = "Frequent shifts can interrupt platform stability and delay throttle commitment, especially when they happen mid-corner."
    elif metrics.hesitation_score >= 0.04:
        issue = "Possible hesitation or over-slowing"
        category = "commitment"
        fix = "Check whether the car is stable while the throttle/gear display shows delayed commitment; if so, choose an earlier throttle pickup point next run."
        drill = "Use a 90% pace run and call out the throttle pickup point before each medium-speed exit."
        cost_reason = "Low road motion relative to input activity can indicate speed being parked while the driver waits for the car to settle."
    elif metrics.lateral_drift_score >= 0.04 and metrics.road_corridor_confidence >= 0.25:
        issue = "Possible line drift or late road positioning"
        category = "line"
        fix = "Use the road-view contact sheet to check whether the car drifts across the road late instead of being placed early for the next bend."
        drill = "Run the section at 90% pace and set the car on the intended side of the road one beat earlier than feels necessary."
        cost_reason = "Late lateral movement usually compresses braking/turn-in timing and forces extra steering correction."
    elif metrics.steering_volatility_score >= 0.045:
        issue = "Possible steering corrections or reactive inputs"
        category = "steering"
        fix = "Look for exits where the wheel/input display changes repeatedly; try rotating the car earlier and unwinding before adding throttle."
        drill = "Repeat the section with a zero-correction target from apex to exit; only increase pace after three clean exits."
        cost_reason = "Repeated steering changes usually delay throttle commitment and widen the exit line."
    elif _has_marker_movement(telemetry) or metrics.overlay_change_score >= 0.10:
        issue = "Progress/ghost marker movement is visible"
        category = "ghost_delta"
        fix = "Compare the red/yellow/green marker traces across the segment and note whether the reference gain appears before apex, mid-corner, or after exit."
        drill = "Run one comparison pass focused only on the phase where the marker gap visibly changes."
        cost_reason = "The top overlay is a visual comparison signal; it can show relative gain zones, but it is still not a calibrated timing delta."
    elif metrics.road_motion_intensity >= 0.18:
        issue = "High road-motion section worth reviewing"
        category = "line"
        fix = "Check road-width use and whether the car is positioned early enough for the next bend."
        drill = "Drive the segment at 90% pace and prioritize one clean road-width setup over maximum entry speed."
        cost_reason = "Fast visual-flow sections punish late setup and small line errors more heavily."
    return SegmentAnalysis(
        segment_index=metrics.segment_index,
        start_time=metrics.start_time,
        end_time=metrics.end_time,
        summary=f"{issue}. OpenAI analysis was not run, so this is a heuristic-only note.",
        confidence="low",
        observed_patterns=[{
            "category": category,
            "observation": issue,
            "evidence": "; ".join(evidence_parts),
            "likely_time_cost": "unknown",
        }],
        coaching_points=[{
            "issue": issue,
            "why_it_costs_time": cost_reason,
            "specific_fix": fix,
            "drill": drill,
        }],
        questions_or_uncertainties=[_offline_uncertainty(telemetry)],
    )


def _telemetry_evidence_parts(telemetry: SegmentTelemetrySummary) -> list[str]:
    parts = []
    if telemetry.start_speed_kmh is not None and telemetry.end_speed_kmh is not None:
        parts.append(f"speed={telemetry.start_speed_kmh}->{telemetry.end_speed_kmh}km/h")
    if telemetry.min_speed_kmh is not None and telemetry.max_speed_kmh is not None:
        parts.append(f"speed_range={telemetry.min_speed_kmh}-{telemetry.max_speed_kmh}km/h")
    if telemetry.gears_seen:
        parts.append(f"gears={telemetry.gears_seen}, gear_changes={telemetry.gear_changes}")
    if telemetry.max_rpm is not None:
        parts.append(f"max_rpm={telemetry.max_rpm}")
    if telemetry.steering_reversal_count:
        parts.append(f"steering_reversals={telemetry.steering_reversal_count}")
    for track in telemetry.marker_tracks:
        if track.delta_x is not None and track.coverage_ratio >= 0.5:
            parts.append(f"{track.color}_marker_delta={track.delta_x:+.3f}, trend={track.trend}, confidence={track.mean_confidence:.2f}")
    return parts


def _has_marker_movement(telemetry: SegmentTelemetrySummary | None) -> bool:
    if not telemetry:
        return False
    return any(track.delta_x is not None and abs(track.delta_x) >= 0.08 and track.coverage_ratio >= 0.5 for track in telemetry.marker_tracks)


def _offline_uncertainty(telemetry: SegmentTelemetrySummary | None) -> str:
    if telemetry:
        return "Offline analysis uses local visual OCR/CV telemetry; brake/throttle percentages and true ghost timing deltas are still approximate unless directly visible."
    return "Heuristic-only analysis cannot read exact telemetry or reliably infer ghost delta."


def analyze_segment(
    client: OpenAIClient,
    analysis_config: AnalysisConfig,
    metrics: SegmentMetrics,
    assets: SegmentAssets,
    cache_dir: Path,
    force: bool = False,
    telemetry: SegmentTelemetrySummary | None = None,
) -> SegmentAnalysis:
    cache_path = cache_dir / f"segment_{metrics.segment_index:03d}_analysis.json"
    prompt = prompt_text("segment_analysis.md")
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if "response" in cached:
            if (
                cached.get("model") == analysis_config.model
                and cached.get("prompt_hash") == prompt_hash
                and cached.get("telemetry_hash") == _telemetry_hash(telemetry)
            ):
                return SegmentAnalysis.model_validate(cached["response"])
        else:
            return SegmentAnalysis.model_validate(cached)
    image_paths = []
    if analysis_config.send_full_contact_sheet and assets.full_contact_sheet:
        image_paths.append(assets.full_contact_sheet)
    if analysis_config.send_road_view_sheet and assets.road_view_contact_sheet:
        image_paths.append(assets.road_view_contact_sheet)
    if analysis_config.send_input_overlay_sheet and assets.input_overlay_contact_sheet:
        image_paths.append(assets.input_overlay_contact_sheet)
    if analysis_config.send_progress_overlay_sheet and assets.top_progress_contact_sheet:
        image_paths.append(assets.top_progress_contact_sheet)
    payload = json.dumps({
        "segment_metrics": metrics.model_dump(),
        "segment_telemetry_summary": telemetry.model_dump() if telemetry else None,
        "asset_paths": assets.model_dump(mode="json"),
    }, indent=2)
    result = client.parse_with_images(prompt, payload, image_paths, SegmentAnalysis)
    cache_path.write_text(json.dumps({
        "model": analysis_config.model,
        "prompt_hash": prompt_hash,
        "telemetry_hash": _telemetry_hash(telemetry),
        "response": result.model_dump(),
    }, indent=2), encoding="utf-8")
    return result


def _telemetry_hash(telemetry: SegmentTelemetrySummary | None) -> str | None:
    if not telemetry:
        return None
    payload = json.dumps(telemetry.model_dump(), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
