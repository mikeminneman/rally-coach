# Rally Coach Agent Notes

## Project Purpose

Rally Coach is a local Python application for Assetto Corsa Rally video coaching. It preprocesses videos locally, creates compact visual evidence packets, ranks interesting segments with deterministic heuristics, sends selected images to OpenAI, and produces timestamped coaching reports.

## Commands

- Install dev dependencies: `pip install -e ".[dev,ui]"`
- Run tests: `pytest`
- Run CLI without OpenAI: `rally-coach analyze "path\to\run.mp4" --no-openai`
- Calibrate crops: `rally-coach calibrate "path\to\run.mp4"`
- Run UI: `rally-coach ui`

## Style Conventions

- Use `pathlib.Path` for filesystem paths.
- Keep Windows compatibility in commands, path handling, and subprocess calls.
- Keep OpenAI API usage isolated behind `rally_coach/analysis/openai_client.py`.
- Preserve structured Pydantic schemas in `rally_coach/models.py` and `rally_coach/analysis/schemas.py`.
- Prefer deterministic local preprocessing and heuristics before model calls.
- Save partial outputs whenever possible so long video runs remain recoverable.

## Analysis Requirements

- Do not upload whole videos as the default analysis path.
- Do not claim exact telemetry from video-only evidence.
- Do not overstate ghost deltas unless they are visibly clear.
- Coaching feedback must be timestamped, evidence-linked, and actionable.
- Distinguish observed facts from inference and list uncertainties when evidence is weak.

## Definition Of Done

A completed change should keep the CLI pipeline working end to end:

```powershell
rally-coach analyze "C:\Users\Mike\Videos\assetto_run.mp4" --out output/run1 --max-openai-segments 8
```

Expected outputs include `report.md`, `report.html`, `segment_metrics.csv`, `segment_analyses.json`, and contact sheets under `assets/contact_sheets/`.

