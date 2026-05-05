# Rally Coach

Rally Coach is a local, evidence-first Python app for turning Assetto Corsa Rally videos into timestamped driving feedback. The core idea is an intake pipeline: process the video locally with OpenCV, convert a long recording into compact evidence packets, rank the moments most worth reviewing, and then hand only selected visual/telemetry summaries to an LLM for coaching.

This is not a "send the whole video to AI" project. The app does the boring but valuable work first: metadata extraction, segmentation, HUD crop calibration, frame sampling, visual telemetry extraction, optical-flow heuristics, ghost-marker tracking, and adaptive second-pass evidence generation. The LLM layer is deliberately late in the pipeline.

> Project status: portfolio/experimental. The CLI pipeline works end to end on local Assetto Corsa Rally recordings, but the computer-vision telemetry is calibrated for this HUD style and should not be treated as production-grade telemetry.

It is designed for NVIDIA App / ShadowPlay style sim-rally recordings with:

- bottom-right steering, brake, and throttle/input overlay
- top stage progress and ghost comparison markers
- red reference/ghost diamond and yellow previous-run marker

The app does not upload the whole video as one giant file.

## High-Level Architecture

```text
Video file
  -> metadata + crop config
  -> fixed-length segments
  -> OpenCV evidence extraction
       - sampled frames
       - HUD crops
       - road-view crops
       - progress/ghost overlay crops
       - contact sheets
       - telemetry-like CSV from visible HUD signals
  -> deterministic scoring
       - steering volatility
       - speed/gear/RPM/marker summaries
       - road motion and coarse road-position signals
       - hesitation and high-event ranking
  -> adaptive second pass
       - denser sampling for hairpins, heavy decel, busy steering, marker movement
  -> selected segment packets
  -> OpenAI vision/structured analysis or offline heuristic report
  -> Markdown + HTML coaching report
```

The important design choice is separation of responsibilities:

- `rally_coach/video/` handles local video and OpenCV work.
- `rally_coach/analysis/` ranks evidence, builds model payloads, caches model outputs, and aggregates coaching.
- `rally_coach/report/` renders Markdown/HTML reports with telemetry tables, marker sparklines, and simple traces.
- `rally_coach/ui/` provides an optional Streamlit wrapper around the CLI flow.

## Intake Pipeline

The intake pipeline is built to reduce a 5-10 minute rally run into a small set of reviewable packets:

1. **Read video metadata** with OpenCV/ffmpeg helpers: resolution, FPS, frame count, duration, and codec when available.
2. **Apply crop configuration** from YAML. Crops are normalized coordinates for the road view, dashboard/input overlay, and top progress/ghost overlay.
3. **Segment the run** into fixed windows, defaulting to 15 seconds.
4. **Sample representative frames** for each segment and build contact sheets for full-frame, road-view, dashboard/input, and progress-overlay evidence.
5. **Extract local HUD telemetry-like signals** from the rendered video. This includes OCR/template matching for visible gear/speed/RPM, visual steering arc position, RPM/turbo arc estimates, ABS/icon activity, and red/yellow/green progress marker positions.
6. **Compute deterministic heuristics** from both video frames and extracted signals. These heuristics rank likely coaching moments before any LLM call.
7. **Run adaptive second-pass sampling** on selected/high-event segments, producing denser contact sheets around heavy deceleration, busy steering, marker movement, or potential hairpin/acute-turn sections.
8. **Build compact evidence packets** containing contact sheets, segment metrics, telemetry summaries, asset paths, and uncertainty notes.
9. **Call the LLM only on selected evidence**. The model receives images and structured telemetry summaries, not the raw full video.
10. **Aggregate coaching** into Markdown and HTML reports. Offline mode uses deterministic coaching notes when OpenAI is disabled.

## What OpenCV Does Before The LLM

OpenCV is the first analysis layer. It is used to turn pixels into measurable, auditable signals:

- **Frame extraction:** seek into the video at configured sample times and decode frames locally.
- **Crop handling:** convert normalized crop coordinates to frame pixels and produce targeted HUD/road/progress evidence.
- **Contact sheets:** compress many frames into a single image the LLM or human can inspect efficiently.
- **HUD OCR/template matching:** read visible gear, speed, and RPM digits from the dashboard cluster.
- **Color/shape masks:** estimate RPM arcs, turbo arcs, ABS/icon activity, and top progress marker positions from rendered HUD colors.
- **Steering estimate:** track the visual steering arc and normalize it into an approximate `-1..1` signal.
- **Optical flow and frame differences:** estimate road motion, visual instability, input-overlay change, and progress-overlay movement.
- **Coarse road geometry:** estimate broad drivable-corridor position and lateral drift from the road-view crop.
- **Quality diagnostics:** flag low-quality frames and write coverage/confidence diagnostics so weak evidence is visible.

Those signals are intentionally treated as **video-derived evidence**, not simulator ground-truth telemetry. The report language should say "HUD extraction suggests" or "visual marker movement shows" when precision is limited.

## LLM Handoff

The LLM layer receives a compact packet per selected segment:

- segment index and time range in both `MM:SS` and absolute seconds
- full-frame, road-view, dashboard/input, and progress-overlay contact sheets
- local telemetry summary: speed range, gear changes, RPM/turbo, steering reversals, ABS samples, marker trends
- deterministic ranking scores and reasons
- instructions to analyze only visible evidence and state uncertainty

The model is asked for structured JSON matching Pydantic schemas, which keeps downstream reports parseable. The OpenAI integration is isolated behind `rally_coach/analysis/openai_client.py` so the rest of the app can run offline or swap model/payload strategy later.

## Prerequisites

- Python 3.11+
- ffmpeg and ffprobe on `PATH` recommended for metadata and optional clips
- An OpenAI API key for model analysis, optional if using `--no-openai`

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"
```

Create `.env`:

```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-5.5
```

## Analyze A Video

```powershell
rally-coach analyze "C:\Users\Mike\Videos\assetto_run.mp4" --out output/run1 --max-openai-segments 8
```

Equivalent module command:

```powershell
python -m rally_coach.cli analyze "path\to\run.mp4" --out output/my_run
```

Useful cost controls:

```powershell
rally-coach analyze "run.mp4" --no-openai
rally-coach analyze "run.mp4" --dry-run
rally-coach analyze "run.mp4" --segment-seconds 10 --sample-fps 1 --max-openai-segments 5
rally-coach analyze "run.mp4" --sample-fps 1 --second-pass-fps 4 --max-openai-segments 8
```

Rally Coach uses adaptive evidence sampling by default: it performs a cheap first pass across the whole video, then regenerates denser contact sheets for selected/high-event segments such as large speed drops, busy steering, marker movement, or other high-priority sections. Use `--no-adaptive-second-pass` to disable that behavior or `--second-pass-fps` to tune the denser pass.

If ffmpeg is installed on `PATH`, `--generate-clips` can also write segment clips.

## Extract Dashboard Telemetry

For Assetto Corsa Rally cockpit recordings with the digital dash visible, Rally Coach can extract a telemetry-like CSV from the rendered video:

```powershell
rally-coach extract-telemetry "C:\Users\Mike\Videos\assetto_run.mp4" --out output/run1/telemetry.csv --sample-fps 1
```

By default this also writes `telemetry.diagnostics.json` beside the CSV. Use `--diagnostics path\to\diagnostics.json` to choose the path explicitly.

Current extraction targets:

- gear from the large center digit
- speed and RPM from dash text using calibrated template OCR
- colored dash-bar activity as raw visual signals
- top progress/ghost marker color positions when visible
- normalized visual steering, RPM arc, and turbo signals
- ABS visual activity with confidence

Pedal pressure, steering angle, and tire slip require additional calibration unless a recording exposes those values directly in a readable HUD overlay.

## Debug HUD Calibration

Use `debug-hud` to inspect exactly what the extractor is reading:

```powershell
rally-coach debug-hud "C:\Users\Mike\Videos\assetto_run.mp4" --out output/hud_debug --times 30,45,90,119
```

This writes one folder per timestamp with annotated dashboard crops, signal crops, masks for RPM/turbo/steering/progress markers, and `manifest.json` with detected values and confidence.

## Calibrate Crops

```powershell
rally-coach calibrate "C:\Users\Mike\Videos\assetto_run.mp4"
```

This writes:

- `calibration_frame.jpg`
- `calibration_overlay.jpg`
- crop preview images
- `config/local.yaml` if one does not already exist

Edit normalized crop coordinates in `config/local.yaml` and rerun analysis. Coordinates are fractions of the full frame: `x`, `y`, `w`, `h`.

## UI

```powershell
rally-coach ui
```

The Streamlit UI provides a path input, model selector, segment controls, calibration preview, run button, progress state, and report viewer.

## Outputs

Each run writes a folder like:

```text
output/run_YYYYMMDD_HHMMSS/
  metadata.json
  config.used.yaml
  telemetry.csv
  telemetry.diagnostics.json
  segment_metrics.csv
  segment_telemetry_summaries.json
  segment_telemetry_summaries.csv
  segment_analyses.json
  final_analysis.json
  adaptive_sampling.json
  ranked_segments.json
  report.md
  report.html
  assets/contact_sheets/
  assets/thumbnails/
  cache/
```

Generated output folders are ignored by Git. Keep only `output/.gitkeep` in the repository.

## How Analysis Works

1. Read local video metadata.
2. Split video into configurable segments, default 15 seconds.
3. Extract local HUD telemetry-like signals from visible OCR/CV evidence.
4. Sample representative frames, default 2 fps.
5. Build full-frame, road-view, input-overlay, and progress-overlay contact sheets.
6. Compute approximate visual heuristics for input volatility, road motion, hesitation, overlay change, road position, and review priority.
7. Run an adaptive second pass on selected/high-event segments to produce denser evidence packets.
8. Send only selected evidence packets plus compact telemetry summaries to OpenAI.
9. Aggregate structured segment analyses into `report.md` and `report.html`.

## Limitations

Rally Coach analyzes visible evidence only. It can extract telemetry-like signals from the rendered HUD, including speed/gear/RPM OCR and visual estimates for steering, RPM arc, turbo arc, ABS/icon state, and ghost marker movement. These are not simulator ground-truth telemetry; brake/throttle percentages, tire slip, and precise ghost timing deltas remain approximate unless directly visible in the video. Reports should distinguish observation from inference and avoid pretending impossible precision.

## Tests

```powershell
pytest
```

On some Windows setups, pytest may emit cache-directory warnings if temporary cache folders have restricted ACLs. The tests can still pass; these cache folders are ignored by Git.
