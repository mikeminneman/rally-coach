from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from rally_coach.models import AppConfig, HudGeometryConfig, TelemetrySample
from rally_coach.video.contact_sheet import save_contact_sheet
from rally_coach.video.crops import crop_frame


DEFAULT_TRAINING = {
    "gear": {30.0: "2", 45.0: "5", 90.0: "3", 119.0: "1", 210.0: "4"},
    "speed": {30.0: "50", 45.0: "153", 90.0: "76", 119.0: "56", 165.0: "110", 210.0: "132", 225.0: "84", 285.0: "124"},
    "rpm": {30.0: "5325", 45.0: "6191", 90.0: "5082", 119.0: "6858", 165.0: "6925", 210.0: "6593", 225.0: "6989", 285.0: "6206"},
}


class TemplateOcr:
    def __init__(self) -> None:
        self.templates: dict[str, list[np.ndarray]] = {}

    def add_training_crop(self, crop: np.ndarray, label: str, min_height: int = 10, top_margin: int = 2) -> None:
        chars = _segment_digit_images(crop, min_height=min_height, top_margin=top_margin)
        if len(chars) != len(label):
            return
        for char, digit in zip(chars, label):
            self.templates.setdefault(digit, []).append(_normalize_digit(char))

    def read(self, crop: np.ndarray, min_height: int = 10, top_margin: int = 2) -> tuple[str | None, float]:
        chars = _segment_digit_images(crop, min_height=min_height, top_margin=top_margin)
        if not chars or not self.templates:
            return None, 0.0
        result = []
        scores = []
        for char in chars:
            normalized = _normalize_digit(char)
            best_digit = None
            best_score = -1.0
            for digit, templates in self.templates.items():
                for template in templates:
                    score = float(cv2.matchTemplate(normalized, template, cv2.TM_CCOEFF_NORMED)[0, 0])
                    if score > best_score:
                        best_digit = digit
                        best_score = score
            if best_digit is None:
                return None, 0.0
            result.append(best_digit)
            scores.append(best_score)
        return "".join(result), float(np.mean(scores))


def extract_telemetry(
    video: Path,
    config: AppConfig,
    sample_fps: float = 1.0,
    out_csv: Path | None = None,
    diagnostics_path: Path | None = None,
    training: dict[str, dict[float, str]] | None = None,
) -> list[TelemetrySample]:
    geometry = config.telemetry.hud_geometry
    training = training or DEFAULT_TRAINING
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0
    gear_ocr, speed_ocr, rpm_ocr = _train_readers(cap, config, geometry, training)
    samples: list[TelemetrySample] = []
    step = 1.0 / sample_fps
    t = 0.0
    while t <= duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        sample = read_telemetry_frame(frame, config, geometry, gear_ocr, speed_ocr, rpm_ocr, t)
        samples.append(sample)
        t += step
    cap.release()
    _postprocess_samples(samples, step)
    if out_csv:
        write_telemetry_csv(out_csv, samples)
    if diagnostics_path:
        write_telemetry_diagnostics(diagnostics_path, samples)
    return samples


def read_telemetry_frame(
    frame: np.ndarray,
    config: AppConfig,
    geometry: HudGeometryConfig,
    gear_ocr: TemplateOcr,
    speed_ocr: TemplateOcr,
    rpm_ocr: TemplateOcr,
    time_seconds: float,
) -> TelemetrySample:
    quality_score, quality_flags = _frame_quality(frame, config)
    dashboard_crop = config.crops.dashboard_overlay or config.crops.inputs_overlay
    dash = crop_frame(frame, dashboard_crop)
    gear_text, gear_conf = gear_ocr.read(_roi(dash, geometry.gear.to_box()), min_height=20, top_margin=0)
    speed_text, speed_conf = speed_ocr.read(_roi(dash, geometry.speed.to_box()), min_height=8, top_margin=8)
    rpm_text, rpm_conf = rpm_ocr.read(_roi(dash, geometry.rpm_text.to_box()), min_height=8, top_margin=2)
    colors = _color_activity(_roi(dash, geometry.color_bars.to_box()))
    steering_x, steering_confidence = _steering_visual_position(_roi(dash, geometry.steering_arc.to_box()))
    cluster = _roi(dash, geometry.cluster.to_box())
    rpm_arc_fraction, rpm_arc_confidence = _rpm_arc_fraction(cluster)
    turbo_fraction = _turbo_fraction(cluster)
    abs_active, abs_confidence = _abs_icon_state(cluster, geometry.abs_icon.to_box() if geometry.abs_icon else None)
    markers = _marker_positions(crop_frame(frame, config.crops.top_progress_overlay))
    confidence_multiplier = 0.5 if quality_score < 0.25 else 1.0
    return TelemetrySample(
        time_seconds=round(time_seconds, 3),
        frame_quality_score=quality_score,
        frame_quality_flags=quality_flags,
        gear=int(gear_text) if gear_text and gear_conf * confidence_multiplier >= 0.60 else None,
        gear_confidence=round(max(0.0, gear_conf * confidence_multiplier), 4),
        speed_kmh=int(speed_text) if speed_text and speed_conf * confidence_multiplier >= 0.78 and 1 <= len(speed_text) <= 3 else None,
        speed_confidence=round(max(0.0, speed_conf * confidence_multiplier), 4),
        rpm=int(rpm_text) if rpm_text and rpm_conf * confidence_multiplier >= 0.72 and 3 <= len(rpm_text) <= 4 else None,
        rpm_confidence=round(max(0.0, rpm_conf * confidence_multiplier), 4),
        rpm_arc_fraction=rpm_arc_fraction,
        rpm_arc_normalized=_normalize_range(rpm_arc_fraction, 0.62, 0.90),
        rpm_arc_confidence=rpm_arc_confidence,
        green_bar_activity=colors["green"],
        red_bar_activity=colors["red"],
        blue_bar_activity=colors["blue"],
        orange_bar_activity=colors["orange"],
        turbo_visual_fraction=turbo_fraction,
        turbo_normalized=_normalize_range(turbo_fraction, 0.0, 0.70),
        abs_visual_active=abs_active,
        abs_visual_confidence=abs_confidence,
        steering_visual_x=steering_x,
        steering_normalized=_normalize_centered(steering_x, center=0.50, half_range=0.35),
        steering_visual_confidence=steering_confidence,
        red_marker_x=markers.get("red", {}).get("x"),
        red_marker_confidence=markers.get("red", {}).get("confidence", 0.0),
        yellow_marker_x=markers.get("yellow", {}).get("x"),
        yellow_marker_confidence=markers.get("yellow", {}).get("confidence", 0.0),
        green_marker_x=markers.get("green", {}).get("x"),
        green_marker_confidence=markers.get("green", {}).get("confidence", 0.0),
    )


def write_telemetry_csv(path: Path, samples: list[TelemetrySample]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(TelemetrySample.model_fields.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample.model_dump())
    return path


def write_telemetry_diagnostics(path: Path, samples: list[TelemetrySample]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(TelemetrySample.model_fields.keys())
    coverage = {}
    confidence = {}
    for field in fields:
        values = [getattr(sample, field) for sample in samples]
        coverage[field] = sum(value is not None and value != "" and value != [] for value in values)
    for field in fields:
        if field.endswith("_confidence"):
            vals = [float(getattr(sample, field)) for sample in samples]
            confidence[field] = {
                "min": round(min(vals), 4) if vals else 0,
                "max": round(max(vals), 4) if vals else 0,
                "mean": round(float(np.mean(vals)), 4) if vals else 0,
            }
    warnings = []
    total = max(1, len(samples))
    for important in ["gear", "speed_kmh", "rpm", "steering_normalized", "turbo_normalized", "rpm_arc_normalized"]:
        if coverage.get(important, 0) / total < 0.6:
            warnings.append(f"Low coverage for {important}: {coverage.get(important, 0)}/{len(samples)} samples.")
    quality_flags: dict[str, int] = {}
    low_quality_samples = 0
    for sample in samples:
        if sample.frame_quality_score < 0.35:
            low_quality_samples += 1
        for flag in sample.frame_quality_flags:
            quality_flags[flag] = quality_flags.get(flag, 0) + 1
    if low_quality_samples / total > 0.2:
        warnings.append(f"Many low-quality frames: {low_quality_samples}/{len(samples)} samples.")
    path.write_text(json.dumps({
        "sample_count": len(samples),
        "coverage": coverage,
        "confidence": confidence,
        "frame_quality": {
            "low_quality_samples": low_quality_samples,
            "flags": quality_flags,
        },
        "warnings": warnings,
    }, indent=2), encoding="utf-8")
    return path


def _postprocess_samples(samples: list[TelemetrySample], step_seconds: float) -> None:
    max_speed = 260
    max_rpm = 9000
    max_speed_delta = max(70.0, 90.0 * step_seconds)
    max_rpm_delta = max(1800.0, 2600.0 * step_seconds)
    for index, sample in enumerate(samples):
        if sample.frame_quality_score < 0.15:
            sample.gear = None
            sample.speed_kmh = None
            sample.rpm = None
            sample.gear_confidence = min(sample.gear_confidence, 0.20)
            sample.speed_confidence = min(sample.speed_confidence, 0.20)
            sample.rpm_confidence = min(sample.rpm_confidence, 0.20)
        if sample.speed_kmh is not None and (sample.speed_kmh < 0 or sample.speed_kmh > max_speed):
            sample.speed_kmh = None
            sample.speed_confidence = min(sample.speed_confidence, 0.25)
        if sample.rpm is not None and (sample.rpm < 0 or sample.rpm > max_rpm):
            sample.rpm = None
            sample.rpm_confidence = min(sample.rpm_confidence, 0.25)
        previous = samples[index - 1] if index > 0 else None
        next_sample = samples[index + 1] if index + 1 < len(samples) else None
        if previous and next_sample and sample.speed_kmh is not None and previous.speed_kmh is not None and next_sample.speed_kmh is not None:
            if abs(sample.speed_kmh - previous.speed_kmh) > max_speed_delta and abs(sample.speed_kmh - next_sample.speed_kmh) > max_speed_delta:
                sample.speed_kmh = None
                sample.speed_confidence = min(sample.speed_confidence, 0.25)
        if previous and next_sample and sample.rpm is not None and previous.rpm is not None and next_sample.rpm is not None:
            if abs(sample.rpm - previous.rpm) > max_rpm_delta and abs(sample.rpm - next_sample.rpm) > max_rpm_delta:
                sample.rpm = None
                sample.rpm_confidence = min(sample.rpm_confidence, 0.25)
    _calibrate_visual_normalized_fields(samples)


def _frame_quality(frame: np.ndarray, config: AppConfig) -> tuple[float, list[str]]:
    road = crop_frame(frame, config.crops.road_view)
    gray = cv2.cvtColor(road, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dark_fraction = float(np.count_nonzero(gray < 12)) / float(gray.size)
    bright_fraction = float(np.count_nonzero(gray > 245)) / float(gray.size)
    flags: list[str] = []
    if brightness < 22 or dark_fraction > 0.65:
        flags.append("dark_or_transition")
    if brightness > 238 or bright_fraction > 0.70:
        flags.append("overbright_or_transition")
    if contrast < 10:
        flags.append("low_contrast")
    if blur_var < 18:
        flags.append("blurred")
    blur_score = _normalize_range(blur_var, 18.0, 140.0) or 0.0
    contrast_score = _normalize_range(contrast, 8.0, 45.0) or 0.0
    brightness_score = 1.0 - min(1.0, abs(brightness - 110.0) / 130.0)
    occlusion_penalty = min(1.0, max(dark_fraction, bright_fraction) * 1.2)
    score = 0.40 * blur_score + 0.35 * contrast_score + 0.25 * brightness_score
    score = max(0.0, min(1.0, score * (1.0 - occlusion_penalty * 0.65)))
    return round(score, 4), flags


def _calibrate_visual_normalized_fields(samples: list[TelemetrySample]) -> None:
    _smooth_marker_tracks(samples)
    steering_values = [
        sample.steering_visual_x
        for sample in samples
        if sample.steering_visual_x is not None and sample.steering_visual_confidence >= 0.35
    ]
    if len(steering_values) >= 20:
        left = _percentile(steering_values, 2)
        right = _percentile(steering_values, 98)
        center = _percentile(steering_values, 50)
        if right - left >= 0.18:
            for sample in samples:
                sample.steering_normalized = _normalize_asymmetric(sample.steering_visual_x, left, center, right)

    turbo_values = [sample.turbo_visual_fraction for sample in samples if sample.turbo_visual_fraction is not None]
    if len(turbo_values) >= 20:
        low = _percentile(turbo_values, 5)
        high = _percentile(turbo_values, 95)
        if high - low >= 0.05:
            for sample in samples:
                sample.turbo_normalized = _normalize_range(sample.turbo_visual_fraction, low, high)

    rpm_pairs = [
        (sample.rpm_arc_fraction, sample.rpm)
        for sample in samples
        if sample.rpm_arc_fraction is not None and sample.rpm is not None and sample.rpm_confidence >= 0.72
    ]
    if len(rpm_pairs) >= 20:
        rpm_values = [rpm for _, rpm in rpm_pairs]
        rpm_min = _percentile(rpm_values, 5)
        rpm_max = _percentile(rpm_values, 95)
        if rpm_max - rpm_min >= 1000:
            for sample in samples:
                if sample.rpm is not None and sample.rpm_confidence >= 0.72:
                    sample.rpm_arc_normalized = _normalize_range(float(sample.rpm), rpm_min, rpm_max)
    else:
        arc_values = [sample.rpm_arc_fraction for sample in samples if sample.rpm_arc_fraction is not None]
        if len(arc_values) >= 20:
            low = _percentile(arc_values, 5)
            high = _percentile(arc_values, 95)
            if high - low >= 0.05:
                for sample in samples:
                    sample.rpm_arc_normalized = _normalize_range(sample.rpm_arc_fraction, low, high)


def _smooth_marker_tracks(samples: list[TelemetrySample]) -> None:
    tracks = [
        ("red_marker_x", "red_marker_x_smoothed", "red_marker_confidence"),
        ("yellow_marker_x", "yellow_marker_x_smoothed", "yellow_marker_confidence"),
        ("green_marker_x", "green_marker_x_smoothed", "green_marker_confidence"),
    ]
    for raw_field, smooth_field, _ in tracks:
        values = [getattr(sample, raw_field) for sample in samples]
        smoothed = _rolling_median(values, window=5)
        for sample, value in zip(samples, smoothed):
            setattr(sample, smooth_field, value)
    for sample in samples:
        _set_marker_gap(sample, "red", "yellow")
        _set_marker_gap(sample, "red", "green")
        _set_marker_gap(sample, "yellow", "green")


def _set_marker_gap(sample: TelemetrySample, first: str, second: str) -> None:
    first_x = getattr(sample, f"{first}_marker_x_smoothed")
    second_x = getattr(sample, f"{second}_marker_x_smoothed")
    gap_field = f"{first}_{second}_marker_gap"
    confidence_field = f"{first}_{second}_marker_gap_confidence"
    if first_x is None or second_x is None:
        setattr(sample, gap_field, None)
        setattr(sample, confidence_field, 0.0)
        return
    first_conf = float(getattr(sample, f"{first}_marker_confidence"))
    second_conf = float(getattr(sample, f"{second}_marker_confidence"))
    setattr(sample, gap_field, round(first_x - second_x, 5))
    setattr(sample, confidence_field, round(min(first_conf, second_conf), 4))


def _rolling_median(values: list[float | None], window: int) -> list[float | None]:
    result: list[float | None] = []
    radius = max(0, window // 2)
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        candidates = [value for value in values[start:end] if value is not None]
        if not candidates:
            result.append(None)
        else:
            result.append(round(_percentile(candidates, 50), 5))
    return result


def _normalize_range(value: float | None, minimum: float, maximum: float) -> float | None:
    if value is None:
        return None
    if maximum <= minimum:
        return None
    return round(max(0.0, min(1.0, (value - minimum) / (maximum - minimum))), 5)


def _normalize_centered(value: float | None, center: float, half_range: float) -> float | None:
    if value is None or half_range <= 0:
        return None
    return round(max(-1.0, min(1.0, (value - center) / half_range)), 5)


def _normalize_asymmetric(value: float | None, left: float, center: float, right: float) -> float | None:
    if value is None:
        return None
    if value < center:
        span = center - left
        if span <= 0:
            return None
        return round(-max(0.0, min(1.0, (center - value) / span)), 5)
    span = right - center
    if span <= 0:
        return None
    return round(max(0.0, min(1.0, (value - center) / span)), 5)


def _percentile(values: list[float] | list[int], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (percentile / 100.0)
    lower = int(np.floor(position))
    upper = int(np.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def export_hud_debug_images(video: Path, config: AppConfig, out_dir: Path, timestamps: list[float] | None = None) -> list[Path]:
    timestamps = timestamps or [30.0, 45.0, 90.0, 119.0, 165.0, 210.0, 225.0, 285.0]
    geometry = config.telemetry.hud_geometry
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    written: list[Path] = []
    sheets: list[np.ndarray] = []
    sheet_labels: list[str] = []
    dashboard_crop = config.crops.dashboard_overlay or config.crops.inputs_overlay
    gear_ocr, speed_ocr, rpm_ocr = _train_readers(cap, config, geometry, DEFAULT_TRAINING)
    for seconds in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        dash = crop_frame(frame, dashboard_crop)
        prefix = f"hud_{seconds:06.1f}s".replace(".", "_")
        sample_dir = out_dir / prefix
        sample_dir.mkdir(parents=True, exist_ok=True)
        annotated_dash = _annotate_hud_geometry(dash, geometry, seconds)
        dashboard_path = sample_dir / "dashboard_annotated.jpg"
        cv2.imwrite(str(dashboard_path), annotated_dash)
        written.append(dashboard_path)
        sheets.append(cv2.resize(annotated_dash, (900, max(1, int(900 * annotated_dash.shape[0] / annotated_dash.shape[1])))))
        sheet_labels.append(f"{seconds:.1f}s")
        roi_map = {
            "cluster": geometry.cluster.to_box(),
            "gear": geometry.gear.to_box(),
            "speed": geometry.speed.to_box(),
            "rpm_text": geometry.rpm_text.to_box(),
            "color_bars": geometry.color_bars.to_box(),
            "steering_arc": geometry.steering_arc.to_box(),
        }
        manifest = {
            "timestamp_seconds": seconds,
            "source_video": str(video),
            "source_frame_size": {"width": int(frame.shape[1]), "height": int(frame.shape[0])},
            "dashboard_crop": dashboard_crop.model_dump(),
            "hud_geometry": config.telemetry.hud_geometry.model_dump(),
            "artifacts": {"dashboard_annotated": str(dashboard_path)},
            "detected": read_telemetry_frame(frame, config, geometry, gear_ocr, speed_ocr, rpm_ocr, seconds).model_dump(),
        }
        for name, box in roi_map.items():
            crop = _roi(dash, box)
            path = sample_dir / f"{name}.jpg"
            cv2.imwrite(str(path), crop)
            written.append(path)
            manifest["artifacts"][name] = str(path)
        cluster = _roi(dash, geometry.cluster.to_box())
        debug_masks = {
            "rpm_arc_mask": _rpm_arc_mask(cluster),
            "turbo_mask": _turbo_mask(cluster),
            "steering_mask": _steering_mask(_roi(dash, geometry.steering_arc.to_box())),
        }
        progress = crop_frame(frame, config.crops.top_progress_overlay)
        progress_annotated = _annotate_progress_markers(progress)
        progress_path = sample_dir / "progress_annotated.jpg"
        cv2.imwrite(str(progress_path), progress_annotated)
        written.append(progress_path)
        manifest["artifacts"]["progress_annotated"] = str(progress_path)
        debug_masks["progress_marker_mask"] = _progress_marker_mask(progress)
        for name, mask in debug_masks.items():
            path = sample_dir / f"{name}.jpg"
            cv2.imwrite(str(path), mask)
            written.append(path)
            manifest["artifacts"][name] = str(path)
        manifest_path = sample_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        written.append(manifest_path)
    if sheets:
        sheet_path = out_dir / "hud_debug_sheet.jpg"
        save_contact_sheet(sheets, sheet_path, sheet_labels, max_width=1800, quality=config.analysis.jpeg_quality)
        written.append(sheet_path)
    cap.release()
    return written


def _train_readers(cap, config: AppConfig, geometry: HudGeometryConfig, training) -> tuple[TemplateOcr, TemplateOcr, TemplateOcr]:
    readers = {"gear": TemplateOcr(), "speed": TemplateOcr(), "rpm": TemplateOcr()}
    rois = {"gear": geometry.gear.to_box(), "speed": geometry.speed.to_box(), "rpm": geometry.rpm_text.to_box()}
    min_heights = {"gear": 20, "speed": 8, "rpm": 8}
    top_margins = {"gear": 0, "speed": 8, "rpm": 2}
    dashboard_crop = config.crops.dashboard_overlay or config.crops.inputs_overlay
    for kind, labels in training.items():
        for seconds, label in labels.items():
            cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            dash = crop_frame(frame, dashboard_crop)
            readers[kind].add_training_crop(_roi(dash, rois[kind]), label, min_height=min_heights[kind], top_margin=top_margins[kind])
    return readers["gear"], readers["speed"], readers["rpm"]


def _roi(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


def _annotate_hud_geometry(dash: np.ndarray, geometry: HudGeometryConfig, seconds: float) -> np.ndarray:
    annotated = dash.copy()
    boxes = {
        "cluster": (geometry.cluster.to_box(), (255, 255, 255)),
        "gear": (geometry.gear.to_box(), (0, 220, 255)),
        "speed": (geometry.speed.to_box(), (120, 255, 120)),
        "rpm_text": (geometry.rpm_text.to_box(), (255, 120, 120)),
        "color_bars": (geometry.color_bars.to_box(), (255, 180, 0)),
        "steering_arc": (geometry.steering_arc.to_box(), (0, 255, 255)),
    }
    cv2.putText(annotated, f"{seconds:.1f}s", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    for label, (box, color) in boxes.items():
        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return annotated


def _rpm_arc_mask(cluster: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cluster, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 150), (180, 70, 255))
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 70, 80), (10, 255, 255)),
        cv2.inRange(hsv, (170, 70, 80), (180, 255, 255)),
    )
    return cv2.bitwise_or(white, red)


def _turbo_mask(cluster: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cluster, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (5, 70, 70), (28, 255, 255))


def _steering_mask(crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 35, 55), (42, 255, 255))
    green = cv2.inRange(hsv, (40, 45, 55), (95, 255, 255))
    return cv2.bitwise_or(yellow, green)


def _progress_marker_mask(progress_crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(progress_crop, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 90, 90), (8, 255, 255)),
        cv2.inRange(hsv, (170, 90, 90), (180, 255, 255)),
    )
    yellow = cv2.inRange(hsv, (20, 90, 90), (38, 255, 255))
    green = cv2.inRange(hsv, (40, 90, 90), (90, 255, 255))
    return cv2.bitwise_or(cv2.bitwise_or(red, yellow), green)


def _annotate_progress_markers(progress_crop: np.ndarray) -> np.ndarray:
    annotated = progress_crop.copy()
    positions = _marker_positions(progress_crop)
    colors = {"red": (0, 0, 255), "yellow": (0, 220, 255), "green": (0, 255, 0)}
    h, w = annotated.shape[:2]
    for name, detected in positions.items():
        x_norm = detected["x"]
        x = int(x_norm * w)
        cv2.line(annotated, (x, 0), (x, h), colors.get(name, (255, 255, 255)), 3)
        label = f"{name} {detected['confidence']:.2f}"
        cv2.putText(annotated, label, (min(w - 130, x + 6), 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colors.get(name, (255, 255, 255)), 2)
    return annotated


def _segment_digit_images(crop: np.ndarray, min_height: int, top_margin: int) -> list[np.ndarray]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, 145, 255, cv2.THRESH_BINARY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 60), (10, 255, 255)),
        cv2.inRange(hsv, (170, 60, 60), (180, 255, 255)),
    )
    threshold = cv2.bitwise_or(bright, red)
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h >= min_height and w >= 3 and y >= top_margin:
            boxes.append((x, y, w, h))
    boxes = sorted(boxes, key=lambda b: b[0])
    if len(boxes) > 1:
        median_h = float(np.median([b[3] for b in boxes]))
        boxes = [b for b in boxes if b[3] >= median_h * 0.65]
    return [threshold[y : y + h, x : x + w] for x, y, w, h in boxes]


def _normalize_digit(image: np.ndarray) -> np.ndarray:
    canvas = np.zeros((40, 28), dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(24 / max(w, 1), 36 / max(h, 1))
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    y = (canvas.shape[0] - resized.shape[0]) // 2
    x = (canvas.shape[1] - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def _color_activity(crop: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    masks = {
        "green": cv2.inRange(hsv, (40, 80, 80), (90, 255, 255)),
        "blue": cv2.inRange(hsv, (90, 60, 60), (130, 255, 255)),
        "orange": cv2.inRange(hsv, (5, 70, 70), (25, 255, 255)),
    }
    red1 = cv2.inRange(hsv, (0, 80, 80), (8, 255, 255))
    red2 = cv2.inRange(hsv, (170, 80, 80), (180, 255, 255))
    masks["red"] = cv2.bitwise_or(red1, red2)
    return {name: round(float(np.count_nonzero(mask)) / float(mask.size), 5) for name, mask in masks.items()}


def _steering_visual_position(crop: np.ndarray) -> tuple[float | None, float]:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 35, 55), (42, 255, 255))
    green = cv2.inRange(hsv, (40, 45, 55), (95, 255, 255))
    mask = cv2.bitwise_or(yellow, green)
    # Ignore the outer warning ring and keep the inner steering arc region.
    h, w = mask.shape[:2]
    mask[: int(h * 0.35), :] = 0
    mask[int(h * 0.85) :, :] = 0
    count = int(np.count_nonzero(mask))
    if count < 4:
        return None, 0.0
    ys, xs = np.nonzero(mask)
    center = float(np.mean(xs)) / max(1, w - 1)
    confidence = min(1.0, count / 80.0)
    return round(center, 5), round(confidence, 4)


def _rpm_arc_fraction(cluster: np.ndarray) -> tuple[float | None, float]:
    # Approximate RPM from the bright outer arc. This is a rendered-gauge signal,
    # not calibrated engine RPM; text OCR remains the exact RPM source when visible.
    hsv = cv2.cvtColor(cluster, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 150), (180, 70, 255))
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 70, 80), (10, 255, 255)),
        cv2.inRange(hsv, (170, 70, 80), (180, 255, 255)),
    )
    mask = cv2.bitwise_or(white, red)
    h, w = mask.shape[:2]
    # Keep the outer ring: left/top/right portions of the circular gauge.
    yy, xx = np.indices(mask.shape)
    cx, cy = w * 0.48, h * 0.48
    radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (radius > min(w, h) * 0.36) & (radius < min(w, h) * 0.52)
    mask = np.where(ring, mask, 0).astype(np.uint8)
    cols = np.where(np.count_nonzero(mask, axis=0) > 2)[0]
    if cols.size < 10:
        return None, 0.0
    fraction = float((cols.max() - cols.min()) / max(1, w))
    confidence = min(1.0, float(cols.size) / 220.0)
    return round(fraction, 5), round(confidence, 4)


def _turbo_fraction(cluster: np.ndarray) -> float | None:
    hsv = cv2.cvtColor(cluster, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (5, 70, 70), (28, 255, 255))
    h, w = orange.shape[:2]
    bottom = orange[int(h * 0.70) :, :]
    count = int(np.count_nonzero(bottom))
    if count < 8:
        return None
    return round(min(1.0, count / 1800.0), 5)


def _abs_icon_state(cluster: np.ndarray, configured_box: tuple[int, int, int, int] | None = None) -> tuple[bool | None, float]:
    roi = _roi(cluster, configured_box) if configured_box else _default_abs_roi(cluster)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bright = int(np.count_nonzero(gray > 145))
    confidence = min(1.0, bright / 80.0)
    if bright < 8:
        return None, 0.0
    return bright > 35, round(confidence, 4)


def _default_abs_roi(cluster: np.ndarray) -> np.ndarray:
    h, w = cluster.shape[:2]
    return cluster[int(h * 0.50) : int(h * 0.68), int(w * 0.58) : int(w * 0.78)]


def _marker_positions(progress_crop: np.ndarray) -> dict[str, dict[str, float]]:
    h, w = progress_crop.shape[:2]
    hud = progress_crop[: max(1, int(h * 0.55)), :]
    hsv = cv2.cvtColor(hud, cv2.COLOR_BGR2HSV)
    ranges = {
        "green": [(40, 90, 90), (90, 255, 255)],
        "yellow": [(20, 90, 90), (38, 255, 255)],
    }
    masks = {
        name: cv2.inRange(hsv, np.array(low), np.array(high))
        for name, (low, high) in ranges.items()
    }
    masks["red"] = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 90, 90), (8, 255, 255)),
        cv2.inRange(hsv, (170, 90, 90), (180, 255, 255)),
    )
    positions: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if 8 <= bw <= 120 and 6 <= bh <= 80 and area >= 20:
                area_score = min(1.0, float(area) / 80.0)
                height_score = min(1.0, float(bh) / 18.0)
                aspect = float(bw) / max(1.0, float(bh))
                shape_score = max(0.0, 1.0 - min(1.0, abs(aspect - 1.0)))
                confidence = 0.5 * area_score + 0.3 * height_score + 0.2 * shape_score
                candidates.append((confidence, area, x + bw / 2))
        if candidates:
            confidence, _, center_x = max(candidates, key=lambda item: (item[0], item[1]))
            positions[name] = {"x": round(center_x / w, 5), "confidence": round(confidence, 4)}
    return positions
