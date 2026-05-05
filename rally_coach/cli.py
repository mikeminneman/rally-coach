from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from rally_coach.app import analyze_video, calibrate_video
from rally_coach.utils.logging import console
from rally_coach.config import load_config
from rally_coach.video.telemetry import export_hud_debug_images, extract_telemetry

app = typer.Typer(help="Evidence-first Assetto Corsa Rally video coaching.")


@app.command()
def analyze(
    video: Path = typer.Argument(..., exists=True, readable=True, help="Path to rally video."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output run folder."),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional YAML config override."),
    segment_seconds: Optional[float] = typer.Option(None, "--segment-seconds", help="Segment length in seconds."),
    sample_fps: Optional[float] = typer.Option(None, "--sample-fps", help="Representative frame sampling FPS."),
    max_openai_segments: Optional[int] = typer.Option(None, "--max-openai-segments", help="Maximum segments sent to OpenAI."),
    model: Optional[str] = typer.Option(None, "--model", help="OpenAI model name."),
    second_pass_fps: Optional[float] = typer.Option(None, "--second-pass-fps", help="Adaptive second-pass evidence sampling FPS."),
    adaptive_second_pass: Optional[bool] = typer.Option(None, "--adaptive-second-pass/--no-adaptive-second-pass", help="Enable or disable denser evidence extraction for selected/high-event segments."),
    generate_clips: bool = typer.Option(False, "--generate-clips", help="Generate ffmpeg clips for segments when ffmpeg is available."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Generate evidence and rankings but skip reports."),
    no_openai: bool = typer.Option(False, "--no-openai", help="Do not call OpenAI; generate heuristic report shell."),
    force: bool = typer.Option(False, "--force", help="Ignore cached OpenAI segment analyses."),
) -> None:
    run_dir = analyze_video(
        video=video,
        out=out,
        config_path=config,
        segment_seconds=segment_seconds,
        sample_fps=sample_fps,
        max_openai_segments=max_openai_segments,
        model=model,
        second_pass_fps=second_pass_fps,
        adaptive_second_pass=adaptive_second_pass,
        generate_clips=generate_clips,
        dry_run=dry_run,
        no_openai=no_openai,
        force=force,
    )
    console.print(f"[green]Done.[/green] Output written to {run_dir.resolve()}")
    if not dry_run:
        console.print(f"Report: {run_dir.resolve() / 'report.html'}")


@app.command()
def calibrate(
    video: Path = typer.Argument(..., exists=True, readable=True, help="Path to rally video."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output calibration folder."),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional YAML config override."),
) -> None:
    run_dir = calibrate_video(video, out, config)
    console.print(f"[green]Calibration assets written to {run_dir.resolve()}[/green]")
    console.print("Edit config/local.yaml crop coordinates, then rerun analyze.")


@app.command("extract-telemetry")
def extract_telemetry_command(
    video: Path = typer.Argument(..., exists=True, readable=True, help="Path to rally video."),
    out: Path = typer.Option(Path("output") / "telemetry.csv", "--out", "-o", help="Telemetry CSV path."),
    diagnostics: Optional[Path] = typer.Option(None, "--diagnostics", help="Optional telemetry diagnostics JSON path."),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional YAML config override."),
    sample_fps: float = typer.Option(1.0, "--sample-fps", help="Telemetry sampling FPS."),
) -> None:
    app_config = load_config(config)
    diagnostics_path = diagnostics or out.with_suffix(".diagnostics.json")
    samples = extract_telemetry(video, app_config, sample_fps=sample_fps, out_csv=out, diagnostics_path=diagnostics_path)
    console.print(f"[green]Extracted {len(samples)} telemetry samples.[/green] {out.resolve()}")
    console.print(f"Diagnostics: {diagnostics_path.resolve()}")


@app.command("debug-hud")
def debug_hud(
    video: Path = typer.Argument(..., exists=True, readable=True, help="Path to rally video."),
    out: Path = typer.Option(Path("output") / "hud_debug", "--out", "-o", help="HUD debug output folder."),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional YAML config override."),
    times: str = typer.Option("30,45,90,119,165,210,225,285", "--times", help="Comma-separated timestamps in seconds."),
) -> None:
    app_config = load_config(config)
    timestamps = [float(item.strip()) for item in times.split(",") if item.strip()]
    written = export_hud_debug_images(video, app_config, out, timestamps=timestamps)
    console.print(f"[green]Wrote {len(written)} HUD debug artifacts.[/green] {out.resolve()}")


@app.command()
def ui() -> None:
    import subprocess
    import sys

    subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).parent / "ui" / "streamlit_app.py")], check=False)


if __name__ == "__main__":
    app()
