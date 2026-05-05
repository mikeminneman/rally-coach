from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from rally_coach.models import AppConfig


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"
LOCAL_CONFIG = ROOT / "config" / "local.yaml"


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return re.sub(r"\$\{([^}]+)\}", lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path | None = None) -> AppConfig:
    load_dotenv()
    with DEFAULT_CONFIG.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for candidate in [LOCAL_CONFIG, path]:
        if candidate and candidate.exists():
            with candidate.open("r", encoding="utf-8") as f:
                data = _deep_merge(data, yaml.safe_load(f) or {})
    expanded = _expand_env(data)
    if not expanded["analysis"].get("model"):
        expanded["analysis"]["model"] = "gpt-5.5"
    return AppConfig.model_validate(expanded)


def write_config(path: Path, config: AppConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.model_dump(mode="json"), f, sort_keys=False)


def prompt_text(name: str) -> str:
    path = ROOT / "config" / "prompts" / name
    return path.read_text(encoding="utf-8")

