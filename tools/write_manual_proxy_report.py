from __future__ import annotations

import csv
import json
from pathlib import Path

from rally_coach.models import (
    CoachingPoint,
    FinalReport,
    ObservedPattern,
    SegmentAnalysis,
    SegmentAssets,
    SegmentMetrics,
    SegmentNote,
    SessionPlanStep,
    TimeLoss,
    VideoMetadata,
)
from rally_coach.report.html import write_html_report
from rally_coach.report.markdown import write_markdown_report


RUN_DIR = Path("output/assetto_run_no_openai2")


SEGMENTS = [
    SegmentAnalysis(
        segment_index=2,
        start_time="00:30.0",
        end_time="00:45.0",
        summary="Clean acceleration from a lower-speed left/blue-arrow area into a fast forest lane; main opportunity is settling the car sooner before the long 3rd-4th-5th pull.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="commitment",
                observation="The car exits the early bend and accelerates steadily from 2nd to 5th.",
                evidence="Full contact sheet shows 2nd gear at 30-31s, 3rd at 32-34s, 4th at 35-40s, and 5th from 41s onward.",
                likely_time_cost="low",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Exit setup before acceleration",
                why_it_costs_time="Any small correction while the car is building speed delays the long uphill/forest acceleration phase.",
                specific_fix="Unwind the car fully before the 3rd-4th shift sequence and let the road open before asking for maximum commitment.",
                drill="Run 00:30-00:45 at 90% pace and only count the attempt if the car is settled before the 4th-gear phase.",
            )
        ],
        questions_or_uncertainties=["Cannot read exact throttle or steering angle from the overlay."],
    ),
    SegmentAnalysis(
        segment_index=3,
        start_time="00:45.0",
        end_time="01:00.0",
        summary="Fast 5th-gear flow where the reference/ghost marker appears repeatedly; likely time is tied to small positioning and steering precision rather than heavy braking.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="line",
                observation="The car remains in 5th through a sequence of shallow bends with multiple red comparison markers visible.",
                evidence="Full contact sheet shows 5th gear throughout 45-59s and red markers around 49-58s.",
                likely_time_cost="medium",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Fast-flow positioning",
                why_it_costs_time="In a 5th-gear section, late positioning or small mid-bend corrections cost speed without looking dramatic.",
                specific_fix="Place the car earlier for each shallow bend and use one small steering input instead of waiting until the road shape is obvious.",
                drill="Run this section with an 'early eyes, early placement' target: pick the outside edge before each bend and hold one clean arc.",
            )
        ],
        questions_or_uncertainties=["Red marker meaning is visible but exact ghost delta is not readable."],
    ),
    SegmentAnalysis(
        segment_index=6,
        start_time="01:30.0",
        end_time="01:45.0",
        summary="A flowing section with a visually odd 5th-to-4th gear transition around 01:37-01:38; review whether the upshift was useful or created extra workload.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="throttle",
                observation="The car goes 3rd to 5th briefly, then settles in 4th through the next bend/straight.",
                evidence="Full contact sheet shows 3rd through 96s, 5th at 97s, then 4th from 98-104s.",
                likely_time_cost="medium",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Possibly unnecessary brief upshift",
                why_it_costs_time="A short upshift immediately followed by a downshift can interrupt rhythm and attention in a section where the car should stay settled.",
                specific_fix="If the car is still loaded or the next bend is arriving, hold 4th rather than grabbing 5th for a moment.",
                drill="Repeat 01:35-01:40 using one planned gear choice; compare whether holding 4th improves entry calm and exit commitment.",
            )
        ],
        questions_or_uncertainties=["The contact sheet cannot prove whether the 5th-gear moment was intentional or just display timing."],
    ),
    SegmentAnalysis(
        segment_index=7,
        start_time="01:45.0",
        end_time="02:00.0",
        summary="Long staged slowdown from 5th to 1st into a marked right; likely coaching target is finishing braking/downshifts before turn-in.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="braking",
                observation="The car stays fast in 5th, then downshifts progressively 4th, 3rd, 2nd, and 1st approaching the right marker.",
                evidence="Full contact sheet shows 5th through 112s, 4th at 113s, 3rd at 114-117s, 2nd at 118s, and 1st at 119s.",
                likely_time_cost="medium",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Busy braking/downshift phase",
                why_it_costs_time="If downshifts are still happening at turn-in, the car is harder to rotate and throttle pickup is delayed.",
                specific_fix="Start the speed reduction a touch earlier, complete most gear changes before turn-in, and enter the right with the car already settled.",
                drill="Brake-marker drill: choose one earlier lift/brake cue for 01:53-01:59 and judge success by being done with downshifts before the blue/right marker.",
            )
        ],
        questions_or_uncertainties=["No exact brake pressure or lockup/slip can be seen."],
    ),
    SegmentAnalysis(
        segment_index=11,
        start_time="02:45.0",
        end_time="03:00.0",
        summary="Barrier-lined right followed by a long acceleration zone; the important time is likely in rotation before the 2nd-gear section and throttle commitment after 02:51.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="rotation",
                observation="The car slows/downshifts to 2nd for a tighter section, then builds back to 5th on the exit road.",
                evidence="Full contact sheet shows 3rd at 165-166s, 2nd around 167-170s, then acceleration back to 5th by 176-179s.",
                likely_time_cost="high",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Rotation before long exit",
                why_it_costs_time="A small delay getting the car pointed before the 2nd-gear section compounds across the long 3rd-4th-5th exit.",
                specific_fix="Prioritize an earlier, cleaner rotation before apex so the wheel can open and throttle can come in sooner after 02:51.",
                drill="Exit-speed drill: run 02:45-03:00 focusing only on being straight enough for a confident throttle squeeze by the first clear exit frame.",
            )
        ],
        questions_or_uncertainties=["Ghost markers are visible but exact gap movement is unclear."],
    ),
    SegmentAnalysis(
        segment_index=14,
        start_time="03:30.0",
        end_time="03:45.0",
        summary="Heavy slowdown into a tight roadside bend, then a recovery phase and another downshift near the end; likely issue is entry busyness and exit drive.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="braking",
                observation="The car approaches in 4th, drops to 2nd/1st for the tightest section, then rebuilds before another 2nd-gear moment.",
                evidence="Full contact sheet shows 4th at 210-211s, 2nd/1st around 212-214s, then 2nd-4th recovery and 2nd again at 224s.",
                likely_time_cost="high",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Slow-corner entry and reset",
                why_it_costs_time="Arriving still busy with brake/steering/downshift makes it harder to rotate and reduces the quality of the exit drive.",
                specific_fix="Use a calmer, slightly earlier entry setup and choose a wider approach where possible so the car is ready to drive out straight.",
                drill="Slow-corner drill: deliberately brake 5% earlier and focus on one clean release/rotation before adding throttle.",
            )
        ],
        questions_or_uncertainties=["Cannot separate braking efficiency from line choice from these frames alone."],
    ),
    SegmentAnalysis(
        segment_index=15,
        start_time="03:45.0",
        end_time="04:00.0",
        summary="Village rhythm section mostly in 2nd gear; time loss is likely from linking short corners and keeping the car positioned early rather than chasing speed between them.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="consistency",
                observation="The car stays mostly in 2nd through a narrow village sequence, then shifts to 3rd once the road opens.",
                evidence="Full/input sheets show 2nd gear through 225-235s and 3rd from 236s onward.",
                likely_time_cost="high",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Rhythm through linked slow corners",
                why_it_costs_time="Short bursts between corners can leave the car late for the next bend, costing more than the small speed gained.",
                specific_fix="Treat 03:45-03:56 as one linked rhythm section: place the car for the next corner before accelerating hard out of the current one.",
                drill="No-rush village drill: run this section at 90% and score only whether each exit leaves you correctly placed for the next entry.",
            )
        ],
        questions_or_uncertainties=["Cockpit view makes exact apex placement difficult to judge."],
    ),
    SegmentAnalysis(
        segment_index=19,
        start_time="04:45.0",
        end_time="05:00.0",
        summary="Final tight complex after a fast approach; the visible sequence suggests planning the 04:52-04:55 slowdown earlier so the car is settled before the barrier/spectator area.",
        confidence="medium",
        observed_patterns=[
            ObservedPattern(
                category="braking",
                observation="The car runs 4th through the flowing approach, then downshifts to 3rd and 2nd for the tighter final complex.",
                evidence="Full contact sheet shows 4th through 291s, 3rd around 292-294s, and 2nd by 295s.",
                likely_time_cost="medium",
            )
        ],
        coaching_points=[
            CoachingPoint(
                issue="Late-stage braking setup",
                why_it_costs_time="If the slowdown is still being managed near turn-in, the car has less margin to rotate cleanly and accelerate out.",
                specific_fix="Pick an earlier visual braking cue before the final complex and complete the downshift/brake phase before committing to turn-in.",
                drill="Final-complex drill: repeat 04:50-04:57 with a fixed earlier brake cue and judge success by a calm, single steering arc through the tight area.",
            )
        ],
        questions_or_uncertainties=["Cannot tell whether the car is sliding, understeering, or simply being driven cautiously."],
    ),
]


def main() -> None:
    metadata = VideoMetadata.model_validate_json((RUN_DIR / "metadata.json").read_text(encoding="utf-8"))
    metrics = [
        SegmentMetrics.model_validate(row)
        for row in csv.DictReader((RUN_DIR / "segment_metrics.csv").open(newline="", encoding="utf-8"))
    ]
    selected = [19, 15, 11, 6, 3, 14, 2, 7]
    assets = {
        i: SegmentAssets(
            segment_index=i,
            full_contact_sheet=RUN_DIR / "assets" / "contact_sheets" / f"segment_{i:03d}_full.jpg",
            road_view_contact_sheet=RUN_DIR / "assets" / "contact_sheets" / f"segment_{i:03d}_road.jpg",
            input_overlay_contact_sheet=RUN_DIR / "assets" / "contact_sheets" / f"segment_{i:03d}_inputs.jpg",
            top_progress_contact_sheet=RUN_DIR / "assets" / "contact_sheets" / f"segment_{i:03d}_progress.jpg",
            thumbnail=RUN_DIR / "assets" / "thumbnails" / f"segment_{i:03d}.jpg",
        )
        for i in selected
    }
    ordered = [next(segment for segment in SEGMENTS if segment.segment_index == i) for i in selected]
    report = FinalReport(
        executive_summary=(
            "Manual proxy analysis found the strongest repeat pattern around speed-transition zones: "
            "fast approaches into 2nd/1st-gear sections, then delayed or delicate exit commitment. "
            "The highest-value work is not generic smoothness; it is earlier setup, finishing braking/downshifts before turn-in, "
            "and linking slow corners so the car is ready for the next exit."
        ),
        dominant_pattern="Braking/downshift phases appear to run close to turn-in, which makes rotation and exit throttle commitment the main coaching target.",
        top_three_time_losses=[
            TimeLoss(
                rank=1,
                issue="Slow-corner setup before long exits",
                evidence_segments=[11, 14, 19],
                fix="Brake a touch earlier, finish downshifts before turn-in, rotate the car earlier, and prioritize being straight enough to accelerate out.",
                practice_drill="Run 02:45-03:00 and 03:30-03:45 at 90% with a fixed earlier brake cue; success is throttle-ready by apex exit, not minimum entry speed.",
            ),
            TimeLoss(
                rank=2,
                issue="Fast-flow positioning in 5th gear",
                evidence_segments=[3, 6],
                fix="Use earlier road placement and smaller steering inputs before shallow bends; avoid waiting until the bend is obvious.",
                practice_drill="On 00:45-01:00, call the outside setup point before each bend and hold one clean arc with no extra correction.",
            ),
            TimeLoss(
                rank=3,
                issue="Rhythm through linked slow sections",
                evidence_segments=[7, 15],
                fix="Treat connected corners as one sequence: sacrifice small between-corner bursts if they leave the car late for the next entry.",
                practice_drill="Run 03:45-04:00 at 90%; score each corner by whether the exit places the car correctly for the next bend.",
            ),
        ],
        segment_notes=[
            SegmentNote(segment_index=s.segment_index, time_range=f"{s.start_time}-{s.end_time}", note=s.summary)
            for s in ordered
        ],
        next_session_plan=[
            SessionPlanStep(
                step=1,
                instruction="Start with 02:45-03:00 and make the 2nd-gear section exit-focused: earlier rotation, earlier wheel unwind, earlier throttle.",
                success_metric="By the first clear exit frame after the tight section, the car should be straight enough for a confident throttle squeeze.",
            ),
            SessionPlanStep(
                step=2,
                instruction="Practice 01:53-01:59 and 04:52-04:57 with one earlier braking cue and all downshifts finished before turn-in.",
                success_metric="No visible gear-change scramble at the final turn-in point.",
            ),
            SessionPlanStep(
                step=3,
                instruction="Run the village sequence at 03:45-04:00 as a rhythm drill rather than a sprint between corners.",
                success_metric="Each exit leaves the car placed for the next entry, even if the immediate exit speed feels slightly conservative.",
            ),
        ],
        limitations=[
            "This is a manual proxy analysis of contact sheets, not an OpenAI API run.",
            "No exact brake pressure, throttle percentage, steering angle, tire slip, or ghost delta was available.",
            "Frames are sampled at 1 fps, so short mistakes between sampled frames may be missed.",
        ],
    )
    (RUN_DIR / "segment_analyses.manual.json").write_text(
        json.dumps([s.model_dump() for s in ordered], indent=2),
        encoding="utf-8",
    )
    (RUN_DIR / "final_analysis.manual.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    write_markdown_report(RUN_DIR / "report.manual.md", metadata, report, ordered, assets)
    write_html_report(RUN_DIR / "report.manual.html", metadata, report, ordered, assets)


if __name__ == "__main__":
    main()
