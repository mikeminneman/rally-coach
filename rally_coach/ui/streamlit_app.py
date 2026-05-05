from __future__ import annotations

from pathlib import Path

import streamlit as st

from rally_coach.app import analyze_video, calibrate_video
from rally_coach.config import load_config


st.set_page_config(page_title="Rally Coach", layout="wide")
st.title("Rally Coach")

config = load_config()
video_path = st.text_input("Video path")
model = st.text_input("Model", value=config.analysis.model)
col1, col2, col3 = st.columns(3)
segment_seconds = col1.number_input("Segment seconds", min_value=5, max_value=60, value=int(config.video.segment_seconds))
sample_fps = col2.number_input("Sample FPS", min_value=1, max_value=5, value=int(config.video.sample_fps))
max_segments = col3.number_input("Max OpenAI segments", min_value=1, max_value=30, value=int(config.video.max_segments_to_send_to_openai))
no_openai = st.checkbox("Run without OpenAI")
out_dir = st.text_input("Output folder", value="")

if st.button("Generate calibration preview", disabled=not video_path):
    with st.spinner("Creating calibration assets..."):
        run_dir = calibrate_video(Path(video_path), Path(out_dir) if out_dir else None)
    st.success(f"Calibration written to {run_dir.resolve()}")
    overlay = run_dir / "calibration_overlay.jpg"
    if overlay.exists():
        st.image(str(overlay), caption="Crop overlay")

if st.button("Run analysis", disabled=not video_path):
    with st.spinner("Analyzing video..."):
        run_dir = analyze_video(
            Path(video_path),
            out=Path(out_dir) if out_dir else None,
            segment_seconds=float(segment_seconds),
            sample_fps=float(sample_fps),
            max_openai_segments=int(max_segments),
            model=model,
            no_openai=no_openai,
        )
    st.success(f"Report written to {run_dir.resolve()}")
    report_md = run_dir / "report.md"
    if report_md.exists():
        st.markdown(report_md.read_text(encoding="utf-8"))

