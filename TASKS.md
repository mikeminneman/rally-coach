# Rally Coach Robustness DAG

This file is the project task ledger. Keep it current as work lands:

- `[ ]` not started
- `[~]` in progress
- `[x]` done
- `depends:` lists blocking task IDs
- `parallel:` names tasks that can be worked at the same time

## Current Milestone

Make Rally Coach robust enough that a local Assetto Corsa Rally video produces trusted telemetry traces, well-ranked evidence segments, and coaching notes grounded in visible data.

## Workflow In Codex

1. Pick an unblocked task from the DAG.
2. Mark it `[~]` before editing.
3. Implement in the smallest useful slice.
4. Run targeted tests or a real-video smoke test.
5. Mark it `[x]` with the verification command/result.
6. Fan out agents only for independent workstreams with disjoint files or research questions.

Good fanout pattern:

- Agent A: HUD telemetry implementation/tests
- Agent B: road/line CV metrics implementation/tests
- Agent C: report/schema/UI integration
- Main Codex thread: integration, review, final verification

Avoid fanout when the next step depends on one shared file changing in multiple incompatible ways.

## Phase 0: Baseline

- [x] T0.1 Build CLI evidence pipeline.
  - done: `analyze`, `calibrate`, contact sheets, heuristics, reports

- [x] T0.2 Validate on real Assetto Corsa Rally video.
  - done: `output/assetto_run_no_openai2`

- [x] T0.3 Add first local telemetry CSV extractor.
  - done: `rally-coach extract-telemetry`
  - output: `output/assetto_run_no_openai2/telemetry.csv`

## Phase 1: HUD Telemetry Robustness

- [x] H1.1 Define explicit HUD geometry model.
  - depends: T0.3
  - files: `rally_coach/video/telemetry.py`, `rally_coach/models.py`, `config/default.yaml`
  - acceptance: dashboard cluster, steering strip, progress overlay, and optional input overlay regions are named and configurable.
  - parallel: R1.1, C1.1
  - verified: HUD geometry moved to `telemetry.hud_geometry` config with Pydantic `PixelRoi` boxes.

- [x] H1.1a Define HUD telemetry contracts.
  - depends: H1.1
  - acceptance: typed models distinguish raw frame samples, segment summaries, confidence, source crop, uncertainty reason, and evidence artifact path.
  - verified: added `TelemetrySignalEvidence`, `HudTelemetryFrame`, and `HudTelemetrySegment`; tests validate contract shape.

- [x] H1.2 Create calibration/debug image export for HUD signals.
  - depends: H1.1
  - acceptance: command writes annotated crops for gear, speed, RPM text, RPM arc, turbo arc, steering arc, ABS icon, and ghost markers.
  - verified: `debug-hud` wrote 105 artifacts to `output/assetto_hud_debug1`; manifest and annotated dashboard visually checked.

- [x] H1.3 Harden template OCR for gear/speed/RPM.
  - depends: H1.1
  - acceptance: produces confidence-scored values, rejects impossible speed/RPM jumps, handles red gear digits, and supports neutral/reverse where visible.
  - subtasks: digit segmentation, template matching, temporal smoothing, impossible-jump rejection, evidence crop links.
  - verified: added postprocess rejection for impossible speed/RPM spikes; `telemetry_wave1_calibrated.csv` generated from real video.

- [x] H1.4 Convert steering arc to normalized signed signal.
  - depends: H1.2
  - acceptance: `steering_normalized` is approximately `-1..+1`, with center calibration and confidence.
  - verified: per-run calibration produces `steering_normalized` for 231 samples, range `-1.0..1.0`.

- [x] H1.5 Convert turbo and RPM arcs to normalized physical-ish signals.
  - depends: H1.2
  - acceptance: `turbo_normalized` and `rpm_arc_normalized` are stable across sampled frames and agree directionally with RPM text.
  - verified: per-run calibration writes `turbo_normalized` and `rpm_arc_normalized` with `0..1` ranges; tests pass.

- [x] H1.6 Extract ABS/traction/assist icon activity with confidence.
  - depends: H1.2
  - acceptance: icon states are not reported when uncertain; active/inactive labels are validated on sample frames.
  - subtasks: icon templates, color-state detection, blink aggregation, false-positive tests.
  - verified: `abs_visual_active` plus `abs_visual_confidence` emitted to CSV; real-video diagnostics show 253/303 active-state coverage.

- [x] H1.7 Track ghost/reference markers over time.
  - depends: H1.1
  - acceptance: red/yellow/green marker positions are smoothed and converted into relative visual deltas where reliable.
  - verified: marker confidence, smoothed tracks, and red/yellow/green gap fields written to `telemetry.csv`; real-video smoke extracted 303 samples with no diagnostics warnings.

- [x] H1.8 Add telemetry validation metrics.
  - depends: H1.3, H1.4, H1.5, H1.6, H1.7
  - acceptance: extractor writes coverage, confidence, rejected samples, and warning summary.
  - verified: `extract-telemetry` writes diagnostics JSON; `telemetry_wave1_diag.json` includes coverage, confidence, and warnings.

- [x] H1.8a Add frame-quality gating.
  - depends: H1.8
  - acceptance: telemetry extractor flags or skips blurry, occluded, paused, and transition frames without corrupting the time series.
  - verified: telemetry rows now include `frame_quality_score` and `frame_quality_flags`; very low-quality samples retain timestamps but suppress OCR values; tests pass.

- [x] H1.9 Add HUD telemetry tests/fixtures.
  - depends: H1.3
  - acceptance: tests cover OCR segmentation, arc normalization, marker detection, CSV fields, and invalid/blank frames.
  - verified: added synthetic tests for normalization, marker smoothing/gaps, diagnostics, frame quality, segment summaries, and summary CSV output.

- [ ] H1.10 Build small labeled HUD validation fixture set.
  - depends: H1.2
  - acceptance: fixtures cover neutral/gear digits, red gear state, steering left/right/center, turbo low/high, ABS/traction states, ghost visibility, and weak evidence.

## Phase 2: Road, Line, And Motion CV

- [x] R1.1 Define road-view metric schema.
  - depends: T0.1
  - files: `rally_coach/models.py`, `rally_coach/analysis/heuristics.py`
  - acceptance: metrics distinguish road motion, camera shake, lateral drift, and line confidence.
  - parallel: H1.1, C1.1
  - verified: `SegmentMetrics` now carries coarse road center offset, lateral drift, width usage, and corridor confidence.

- [ ] R1.2 Improve optical-flow features.
  - depends: R1.1
  - acceptance: segment metrics include motion direction, instability spikes, and low-speed/high-input hesitation.

- [x] R1.3 Prototype road-edge/drivable-corridor detection.
  - depends: R1.1
  - acceptance: debug image overlays estimated road corridor on representative frames with confidence.
  - verified: added `rally_coach/video/road_geometry.py` with coarse corridor estimator and debug overlay; synthetic road tests pass.

- [x] R1.4 Estimate lateral road position and road-width usage.
  - depends: R1.3
  - acceptance: outputs coarse `left/center/right`, road-width use, and confidence per sampled frame.
  - verified: heuristics integrate coarse center offset, lateral drift, width usage, and confidence from sampled road frames.

- [ ] R1.5 Detect corner phases.
  - depends: H1.4, R1.2, R1.4
  - acceptance: labels approach, braking, turn-in, apex-ish, exit-ish phases using speed/gear/steering/road curvature proxies.

- [ ] R1.6 Add line-quality segment heuristics.
  - depends: R1.5
  - acceptance: segment ranking can prioritize likely late turn-in, exit hesitation, over-slowing, and busy correction zones.

- [ ] R1.7 Evaluate optional segmentation model.
  - depends: R1.3
  - acceptance: short decision note: keep OpenCV only, or add optional lightweight segmentation dependency.

## Phase 3: Evidence Packet And Ranking

- [x] E1.1 Add telemetry summaries to segment evidence.
  - depends: H1.8
  - files: `rally_coach/analysis/evidence.py`, `rally_coach/analysis/heuristics.py`
  - acceptance: each segment has min/max speed, gear changes, steering volatility, turbo/RPM arc summaries, ghost marker summary.
  - subtasks: braking/accel hints, gear-change summaries, steering consistency, assist activation summary, source confidence summary.
  - verified: app writes `segment_telemetry_summaries.json` and `.csv`; summaries include speed range, gear changes, RPM/turbo, steering reversals, ABS samples, and marker trends.

- [x] E1.2 Rank segments using telemetry plus vision.
  - depends: E1.1, R1.6
  - acceptance: top segments are not dominated by finish screens or harmless high motion; reasons are written to CSV.
  - subtasks: braking-zone ranking, throttle/boost hesitation ranking, steering-correction ranking, ghost-gain visibility ranking, diversity sampling.
  - verified: `segment_metrics.csv` now includes `telemetry_priority_score` and `ranking_reason`; real-video run selected segments from combined CV/HUD evidence.

- [ ] E1.3 Generate focused evidence images.
  - depends: H1.2, R1.3
  - acceptance: report assets include dashboard closeups, steering/turbo/RPM strips, road corridor debug images, and ghost marker strips.
  - progress: adaptive second-pass contact sheets now regenerate selected/high-event segments at denser FPS; dedicated debug strips/road overlays still pending.

- [~] E1.4 Add clips around ranked moments.
  - depends: E1.2
  - acceptance: optional short clips around highest-priority events are generated when ffmpeg is available.
  - progress: CLI exposes `--generate-clips`; current machine does not have ffmpeg on `PATH`, so clip generation could not be validated locally.

## Phase 4: Coaching Logic And Reports

- [ ] C1.1 Define report contract and update schemas for telemetry-grounded coaching.
  - depends: T0.3
  - files: `rally_coach/models.py`, `rally_coach/analysis/schemas.py`
  - acceptance: schemas separate observed facts, inference, uncertainty, evidence links, confidence, and actionable advice.
  - parallel: H1.1, R1.1

- [x] C1.2 Rewrite prompts around evidence hierarchy.
  - depends: C1.1, E1.1
  - acceptance: prompts tell the model to prefer extracted telemetry, then visual evidence, then inference.
  - verified: segment and final-report prompts now define an evidence hierarchy and caution against treating visual CV as ground-truth telemetry.

- [x] C1.3 Add deterministic coaching pre-analysis.
  - depends: E1.2
  - acceptance: offline mode produces specific notes like downshift-late, steering-correction spike, exit-throttle delay, and ghost-marker gain zone.
  - subtasks: speed-drop events, late downshift events, steering reversal spikes, turbo/exit commitment hints, ABS/traction activation hints.
  - verified: offline segment analysis now prioritizes local telemetry speed drops, steering reversals, busy gear sequences, marker movement, and road-line drift.

- [x] C1.4 Integrate telemetry charts into HTML report.
  - depends: E1.1
  - acceptance: report shows speed/gear/steering/RPM/turbo traces per reviewed segment.
  - verified: HTML report auto-discovers `segment_telemetry_summaries.json` and `telemetry.csv`, then renders compact tables, marker sparklines, and speed/steering/RPM/turbo SVG traces.

- [ ] C1.5 Add confidence and limitations per finding.
  - depends: C1.1
  - acceptance: report distinguishes exact OCR, calibrated visual signal, and inferred driving cause.

- [ ] C1.5a Add report merge layer.
  - depends: C1.3, O1.1
  - acceptance: deterministic facts, model/manual notes, and uncertainty are reconciled before rendering; conflicts lower confidence.

- [ ] C1.6 Improve Streamlit review UI.
  - depends: C1.4
  - acceptance: UI can inspect segment contact sheets, telemetry traces, debug crops, and final notes.

## Phase 5: OpenAI Integration

- [x] O1.1 Add telemetry JSON to OpenAI segment payloads.
  - depends: E1.1, C1.2
  - files: `rally_coach/analysis/segment_analyzer.py`, `rally_coach/analysis/openai_client.py`
  - acceptance: model receives compact telemetry summaries, not raw full time series unless needed.
  - verified: `analyze_segment` payload includes `segment_telemetry_summary` and cache metadata includes telemetry hash.

- [ ] O1.2 Add final-report aggregation with telemetry citations.
  - depends: O1.1
  - acceptance: final report cites segments and signals like speed drop, gear sequence, steering spike, and ghost marker trend.

- [ ] O1.3 Harden caching.
  - depends: O1.1
  - acceptance: cache key includes model, prompt hash, evidence hash, telemetry summary hash, and schema version.

## Phase 6: Packaging And Reliability

- [x] P1.1 Add `.gitignore`.
  - depends: T0.1
  - acceptance: ignores `.venv`, caches, generated outputs, temp folders, `.env`, and video files.
  - verified: `.gitignore` added with local env, cache, video, and output exclusions.

- [ ] P1.2 Add fixture-based tests.
  - depends: H1.9, R1.6
  - acceptance: tests run without the 2.4 GB source video.

- [ ] P1.3 Add a sample-data mini fixture generator.
  - depends: H1.2
  - acceptance: can create tiny frame fixtures from local video for tests without committing private footage.

- [ ] P1.4 Add run diagnostics.
  - depends: H1.8, E1.2
  - acceptance: every run writes `diagnostics.json` with extractor coverage, warnings, runtime, and skipped features.

- [ ] P1.4a Add cache and resume layer.
  - depends: E1.1, O1.3
  - acceptance: video/config/telemetry/evidence hashes allow interrupted runs to resume from the last valid artifact.

- [~] P1.5 Document the robust workflow.
  - depends: P1.4
  - acceptance: README explains local CV, telemetry calibration, offline mode, OpenAI mode, and limitations.
  - progress: README documents telemetry extraction, adaptive second-pass sampling, output artifacts, offline mode, and current limitations.

## Suggested Parallel Execution Plan

Wave 1:

- H1.1 HUD geometry model
- H1.1a HUD telemetry contracts
- R1.1 road-view metric schema
- C1.1 telemetry-grounded schemas
- P1.1 `.gitignore`

Wave 2:

- H1.2 calibration/debug export
- H1.3 OCR hardening
- R1.2 optical-flow features
- R1.3 road-corridor prototype
- C1.2 prompt rewrite

Wave 3:

- H1.4 steering normalization
- H1.5 turbo/RPM normalization
- H1.7 ghost marker tracking
- R1.4 lateral position
- E1.1 telemetry summaries

Wave 4:

- R1.5 corner phases
- R1.6 line-quality ranking
- E1.2 segment ranking
- C1.3 deterministic coaching
- C1.4 report charts

Wave 5:

- O1.1 OpenAI payload integration
- O1.2 final aggregation
- C1.6 Streamlit review UI
- P1.2 fixture tests
- P1.4 diagnostics
- P1.4a cache/resume

## Agent Fanout Plan

Recommended fanout once Wave 1 starts:

- Worker HUD: owns `rally_coach/video/telemetry.py`, HUD fixture/debug images, and HUD telemetry tests.
- Worker Road CV: owns `rally_coach/video/optical_flow.py`, new road-corridor modules, and road metric tests.
- Worker Reports: owns schemas, report rendering, telemetry summaries, prompts, and HTML charts.
- Main Codex thread: owns integration, CLI wiring, conflict resolution, and final real-video verification.

Rules for parallel edits:

- Workers must not edit the same files unless explicitly reassigned.
- Shared model/schema changes should land before workers depend on them.
- Each worker updates this file before and after its slice.
- Main thread runs the final real-video smoke test and `pytest`.
