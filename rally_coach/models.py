from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


Confidence = Literal["low", "medium", "high"]
Cost = Literal["low", "medium", "high", "unknown"]
PatternCategory = Literal[
    "braking",
    "throttle",
    "steering",
    "line",
    "rotation",
    "commitment",
    "ghost_delta",
    "consistency",
    "unknown",
]


class CropConfig(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1 = max(0, min(width - 1, round(self.x * width)))
        y1 = max(0, min(height - 1, round(self.y * height)))
        x2 = max(x1 + 1, min(width, round((self.x + self.w) * width)))
        y2 = max(y1 + 1, min(height, round((self.y + self.h) * height)))
        return x1, y1, x2 - x1, y2 - y1


class CropSet(BaseModel):
    inputs_overlay: CropConfig
    top_progress_overlay: CropConfig
    road_view: CropConfig
    dashboard_overlay: CropConfig | None = None


class VideoConfig(BaseModel):
    segment_seconds: float = Field(default=15, gt=0)
    sample_fps: float = Field(default=2, gt=0)
    max_segments_to_send_to_openai: int = Field(default=12, gt=0)
    always_send_first_segment: bool = False
    always_send_last_segment: bool = True
    generate_clips: bool = False
    adaptive_second_pass_enabled: bool = True
    second_pass_sample_fps: float = Field(default=4.0, gt=0)


class AnalysisConfig(BaseModel):
    model: str = "gpt-5.5"
    reasoning_effort: str = "medium"
    temperature: float = 0.2
    send_full_contact_sheet: bool = True
    send_input_overlay_sheet: bool = True
    send_progress_overlay_sheet: bool = True
    send_road_view_sheet: bool = True
    max_image_width: int = 1600
    jpeg_quality: int = Field(default=85, ge=1, le=100)


class PixelRoi(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)

    def to_box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h


class HudGeometryConfig(BaseModel):
    cluster: PixelRoi = Field(default_factory=lambda: PixelRoi(x=590, y=110, w=350, h=410))
    gear: PixelRoi = Field(default_factory=lambda: PixelRoi(x=760, y=270, w=105, h=140))
    speed: PixelRoi = Field(default_factory=lambda: PixelRoi(x=735, y=217, w=140, h=43))
    rpm_text: PixelRoi = Field(default_factory=lambda: PixelRoi(x=730, y=397, w=140, h=55))
    color_bars: PixelRoi = Field(default_factory=lambda: PixelRoi(x=600, y=130, w=330, h=370))
    steering_arc: PixelRoi = Field(default_factory=lambda: PixelRoi(x=675, y=155, w=235, h=80))
    abs_icon: PixelRoi | None = None


class TelemetryConfig(BaseModel):
    enabled: bool = True
    sample_fps: float = Field(default=1.0, gt=0)
    hud_geometry: HudGeometryConfig = Field(default_factory=HudGeometryConfig)


class AppConfig(BaseModel):
    video: VideoConfig
    crops: CropSet
    analysis: AnalysisConfig
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)


class TelemetrySignalEvidence(BaseModel):
    signal: str
    source: Literal["ocr", "visual_arc", "color_mask", "icon", "marker", "derived"]
    value: int | float | str | bool | None
    confidence: float = Field(ge=0, le=1)
    crop_name: str | None = None
    uncertainty_reason: str | None = None


class HudTelemetryFrame(BaseModel):
    time_seconds: float
    signals: list[TelemetrySignalEvidence]
    frame_path: Path | None = None


class HudTelemetrySegment(BaseModel):
    segment_index: int
    start_time: str
    end_time: str
    sample_count: int
    signals: dict[str, TelemetrySignalEvidence]
    warnings: list[str] = []


class VideoMetadata(BaseModel):
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    codec: str | None = None


class Segment(BaseModel):
    segment_index: int
    start_seconds: float
    end_seconds: float

    @property
    def time_range(self) -> str:
        return f"{format_timestamp(self.start_seconds)}-{format_timestamp(self.end_seconds)}"


class SegmentMetrics(BaseModel):
    segment_index: int
    start_time: str
    end_time: str
    steering_volatility_score: float = 0
    brake_activity_score: float = 0
    throttle_activity_score: float = 0
    rapid_steering_reversal_score: float = 0
    road_motion_intensity: float = 0
    visual_instability_score: float = 0
    road_center_offset_score: float = 0
    lateral_drift_score: float = 0
    road_width_usage_score: float = 0
    road_corridor_confidence: float = 0
    hesitation_score: float = 0
    overlay_change_score: float = 0
    ghost_delta_visual_score: float = 0
    telemetry_priority_score: float = 0
    ranking_reason: str = ""
    review_priority_score: float = 0


class SegmentAssets(BaseModel):
    segment_index: int
    full_contact_sheet: Path | None = None
    road_view_contact_sheet: Path | None = None
    input_overlay_contact_sheet: Path | None = None
    top_progress_contact_sheet: Path | None = None
    thumbnail: Path | None = None
    clip: Path | None = None


class TelemetrySample(BaseModel):
    time_seconds: float
    frame_quality_score: float = Field(default=1.0, ge=0, le=1)
    frame_quality_flags: list[str] = Field(default_factory=list)
    gear: int | None = None
    gear_confidence: float = 0.0
    speed_kmh: int | None = None
    speed_confidence: float = 0.0
    rpm: int | None = None
    rpm_confidence: float = 0.0
    rpm_arc_fraction: float | None = None
    rpm_arc_normalized: float | None = None
    rpm_arc_confidence: float = 0.0
    green_bar_activity: float = 0.0
    red_bar_activity: float = 0.0
    blue_bar_activity: float = 0.0
    orange_bar_activity: float = 0.0
    turbo_visual_fraction: float | None = None
    turbo_normalized: float | None = None
    abs_visual_active: bool | None = None
    abs_visual_confidence: float = 0.0
    steering_visual_x: float | None = None
    steering_normalized: float | None = None
    steering_visual_confidence: float = 0.0
    red_marker_x: float | None = None
    red_marker_confidence: float = 0.0
    yellow_marker_x: float | None = None
    yellow_marker_confidence: float = 0.0
    green_marker_x: float | None = None
    green_marker_confidence: float = 0.0
    red_marker_x_smoothed: float | None = None
    yellow_marker_x_smoothed: float | None = None
    green_marker_x_smoothed: float | None = None
    red_yellow_marker_gap: float | None = None
    red_yellow_marker_gap_confidence: float = 0.0
    red_green_marker_gap: float | None = None
    red_green_marker_gap_confidence: float = 0.0
    yellow_green_marker_gap: float | None = None
    yellow_green_marker_gap_confidence: float = 0.0


class MarkerTrackSummary(BaseModel):
    color: Literal["red", "yellow", "green"]
    sample_count: int = 0
    first_x: float | None = None
    last_x: float | None = None
    delta_x: float | None = None
    min_x: float | None = None
    max_x: float | None = None
    confidence: float = Field(default=0.0, ge=0, le=1)
    coverage_ratio: float = Field(default=0.0, ge=0, le=1)
    mean_confidence: float = Field(default=0.0, ge=0, le=1)
    trend: Literal["gaining", "losing", "stable", "unknown"] = "unknown"


class SegmentTelemetrySummary(BaseModel):
    segment_index: int
    start_time: str
    end_time: str
    sample_count: int
    min_speed_kmh: int | None = None
    max_speed_kmh: int | None = None
    start_speed_kmh: int | None = None
    end_speed_kmh: int | None = None
    speed_delta_kmh: int | None = None
    gears_seen: list[int] = []
    gear_changes: int = 0
    max_rpm: int | None = None
    max_rpm_arc_normalized: float | None = None
    max_turbo_normalized: float | None = None
    steering_min: float | None = None
    steering_max: float | None = None
    steering_reversal_count: int = 0
    abs_active_samples: int = 0
    marker_tracks: list[MarkerTrackSummary] = []
    notes: list[str] = []


class ObservedPattern(BaseModel):
    category: PatternCategory
    observation: str
    evidence: str
    likely_time_cost: Cost


class CoachingPoint(BaseModel):
    issue: str
    why_it_costs_time: str
    specific_fix: str
    drill: str


class SegmentAnalysis(BaseModel):
    segment_index: int
    start_time: str
    end_time: str
    summary: str
    confidence: Confidence
    observed_patterns: list[ObservedPattern]
    coaching_points: list[CoachingPoint]
    questions_or_uncertainties: list[str] = []


class TimeLoss(BaseModel):
    rank: int
    issue: str
    evidence_segments: list[int]
    fix: str
    practice_drill: str


class SegmentNote(BaseModel):
    segment_index: int
    time_range: str
    note: str


class SessionPlanStep(BaseModel):
    step: int
    instruction: str
    success_metric: str


class FinalReport(BaseModel):
    executive_summary: str
    dominant_pattern: str
    top_three_time_losses: list[TimeLoss]
    segment_notes: list[SegmentNote]
    next_session_plan: list[SessionPlanStep]
    limitations: list[str]


def format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    rem = seconds - minutes * 60
    return f"{minutes:02d}:{rem:04.1f}"
